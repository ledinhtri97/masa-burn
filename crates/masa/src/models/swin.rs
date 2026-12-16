//! Swin transformer used as the Grounding DINO image backbone, as
//! `mmdet.models.backbones.SwinTransformer`.
//!
//! Field paths are the checkpoint keys under `detector.backbone.`, except the
//! two FFN linears: the checkpoint calls them `ffn.layers.0.0` and
//! `ffn.layers.1`, this module `ffn.fc1` and `ffn.fc2`. The outputs are stages
//! 1, 2 and 3 before their patch merge, each through its own LayerNorm, in
//! `N, C, H, W`. [`SwinConfig::swin_b`] is the checkpoint shape.

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::store::{ApplyResult, ModuleSnapshot, PytorchStore};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Int, Tensor, TensorData};

/// Score added between tokens from different regions of a shifted window.
const SHIFT_MASK: f32 = -100.0;

#[derive(Clone, Debug)]
pub struct SwinConfig {
    pub embed_dim: usize,
    pub depths: [usize; 4],
    pub heads: [usize; 4],
    pub window: usize,
    pub patch_size: usize,
    pub in_channels: usize,
}

impl SwinConfig {
    pub fn swin_b() -> Self {
        Self {
            embed_dim: 128,
            depths: [2, 2, 18, 2],
            heads: [4, 8, 16, 32],
            window: 12,
            patch_size: 4,
            in_channels: 3,
        }
    }

    pub fn tiny() -> Self {
        Self {
            embed_dim: 8,
            depths: [2, 2, 2, 2],
            heads: [2, 2, 4, 4],
            window: 2,
            patch_size: 4,
            in_channels: 3,
        }
    }
}

#[derive(Module, Debug)]
pub struct PatchEmbed {
    projection: Conv2d,
    norm: LayerNorm,
    #[module(skip)]
    patch: usize,
}

impl PatchEmbed {
    fn forward(&self, image: Tensor<4>) -> (Tensor<3>, [usize; 2]) {
        let image = pad_to_multiple(image, [2, 3], self.patch);
        let x = self.projection.forward(image);
        let [batch, channels, height, width] = x.dims();
        let tokens = x.reshape([batch, channels, height * width]).swap_dims(1, 2);
        (self.norm.forward(tokens), [height, width])
    }
}

#[derive(Module, Debug)]
pub struct WindowMsa {
    relative_position_bias_table: Param<Tensor<2>>,
    qkv: Linear,
    proj: Linear,
    #[module(skip)]
    heads: usize,
    #[module(skip)]
    window: usize,
}

impl WindowMsa {
    fn new(dim: usize, heads: usize, window: usize, device: &Device) -> Self {
        let table = Tensor::<2>::zeros([(2 * window - 1) * (2 * window - 1), heads], device);
        Self {
            relative_position_bias_table: Param::from_tensor(table),
            qkv: LinearConfig::new(dim, dim * 3).init(device),
            proj: LinearConfig::new(dim, dim).init(device),
            heads,
            window,
        }
    }

    /// `[heads, window², window²]`.
    fn relative_bias(&self) -> Tensor<3> {
        let table = self.relative_position_bias_table.val();
        let n = self.window * self.window;
        let index = Tensor::<1, Int>::from_data(
            TensorData::new(relative_position_index(self.window), [n * n]),
            &table.device(),
        );
        table.select(0, index).reshape([n, n, self.heads]).permute([2, 0, 1])
    }

    /// `x` is `[windows, window², C]`. `mask` is `[windows per image, window², window²]`.
    fn forward(&self, x: Tensor<3>, mask: Option<Tensor<3>>) -> Tensor<3> {
        let [batch, n, channels] = x.dims();
        let heads = self.heads;
        let d_head = channels / heads;
        let qkv =
            self.qkv.forward(x).reshape([batch, n, 3, heads, d_head]).permute([2, 0, 3, 1, 4]);
        let part =
            |index: usize| qkv.clone().narrow(0, index, 1).reshape([batch, heads, n, d_head]);
        let q = part(0) * (d_head as f32).powf(-0.5);
        let mut attn =
            q.matmul(part(1).swap_dims(2, 3)) + self.relative_bias().unsqueeze_dim::<4>(0);
        if let Some(mask) = mask {
            let windows = mask.dims()[0];
            attn = (attn.reshape([batch / windows, windows, heads, n, n])
                + mask.unsqueeze_dim::<4>(1).unsqueeze_dim::<5>(0))
            .reshape([batch, heads, n, n]);
        }
        let mixed = softmax(attn, 3).matmul(part(2));
        self.proj.forward(mixed.swap_dims(1, 2).reshape([batch, n, channels]))
    }
}

/// `WindowMSA.relative_position_index` for a square window, row-major.
pub fn relative_position_index(window: usize) -> Vec<i64> {
    let n = window * window;
    let coords: Vec<i64> =
        (0..n).map(|a| ((a / window) * (2 * window - 1) + a % window) as i64).collect();
    let mut index = Vec::with_capacity(n * n);
    for a in 0..n {
        for b in 0..n {
            index.push(coords[a] + coords[n - 1 - b]);
        }
    }
    index
}

#[derive(Module, Debug)]
pub struct ShiftWindowMsa {
    w_msa: WindowMsa,
    #[module(skip)]
    window: usize,
    #[module(skip)]
    shift: usize,
}

impl ShiftWindowMsa {
    fn forward(&self, x: Tensor<3>, [height, width]: [usize; 2]) -> Tensor<3> {
        let [batch, _, channels] = x.dims();
        let window = self.window;
        let x = pad_to_multiple(x.reshape([batch, height, width, channels]), [1, 2], window);
        let [_, padded_h, padded_w, _] = x.dims();
        let shift = self.shift as i64;
        let (x, mask) = if shift > 0 {
            let mask = shift_mask(padded_h, padded_w, window, self.shift, &x.device());
            (x.roll(&[-shift, -shift], &[1, 2]), Some(mask))
        } else {
            (x, None)
        };
        let attended = self.w_msa.forward(window_partition(x, window), mask);
        let x = window_reverse(attended, window, batch, padded_h, padded_w);
        let x = if shift > 0 { x.roll(&[shift, shift], &[1, 2]) } else { x };
        let x = if padded_h != height || padded_w != width {
            x.slice([0..batch, 0..height, 0..width, 0..channels])
        } else {
            x
        };
        x.reshape([batch, height * width, channels])
    }
}

/// Region ids after the cyclic shift, per window: `0` where two tokens came
/// from the same region, [`SHIFT_MASK`] where they did not.
fn shift_mask(
    height: usize,
    width: usize,
    window: usize,
    shift: usize,
    device: &Device,
) -> Tensor<3> {
    let region = |at: usize, len: usize| {
        if at < len - window {
            0
        } else if at < len - shift {
            1
        } else {
            2
        }
    };
    let (rows, cols, n) = (height / window, width / window, window * window);
    let mut mask = vec![0.0_f32; rows * cols * n * n];
    for wy in 0..rows {
        for wx in 0..cols {
            let ids: Vec<usize> = (0..n)
                .map(|t| {
                    region(wy * window + t / window, height) * 3
                        + region(wx * window + t % window, width)
                })
                .collect();
            let base = (wy * cols + wx) * n * n;
            for i in 0..n {
                for j in 0..n {
                    if ids[i] != ids[j] {
                        mask[base + i * n + j] = SHIFT_MASK;
                    }
                }
            }
        }
    }
    Tensor::<3>::from_data(TensorData::new(mask, [rows * cols, n, n]), device)
}

fn window_partition(x: Tensor<4>, window: usize) -> Tensor<3> {
    let [batch, height, width, channels] = x.dims();
    x.reshape([batch, height / window, window, width / window, window, channels])
        .permute([0, 1, 3, 2, 4, 5])
        .reshape([batch * (height / window) * (width / window), window * window, channels])
}

fn window_reverse(
    windows: Tensor<3>,
    window: usize,
    batch: usize,
    height: usize,
    width: usize,
) -> Tensor<4> {
    let channels = windows.dims()[2];
    windows
        .reshape([batch, height / window, width / window, window, window, channels])
        .permute([0, 1, 3, 2, 4, 5])
        .reshape([batch, height, width, channels])
}

/// Zero-pad the bottom and right of two dims up to a multiple.
fn pad_to_multiple(x: Tensor<4>, dims: [usize; 2], multiple: usize) -> Tensor<4> {
    let mut x = x;
    for dim in dims {
        let size = x.dims()[dim];
        let extra = (multiple - size % multiple) % multiple;
        if extra > 0 {
            let mut shape = x.dims();
            shape[dim] = extra;
            let zeros = Tensor::<4>::zeros(shape, &x.device());
            x = Tensor::cat(vec![x, zeros], dim);
        }
    }
    x
}

#[derive(Module, Debug)]
pub struct Ffn {
    fc1: Linear,
    fc2: Linear,
}

impl Ffn {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.fc2.forward(gelu(self.fc1.forward(x)))
    }
}

#[derive(Module, Debug)]
pub struct SwinBlock {
    norm1: LayerNorm,
    attn: ShiftWindowMsa,
    norm2: LayerNorm,
    ffn: Ffn,
}

impl SwinBlock {
    fn new(dim: usize, heads: usize, window: usize, shift: usize, device: &Device) -> Self {
        Self {
            norm1: LayerNormConfig::new(dim).init(device),
            attn: ShiftWindowMsa {
                w_msa: WindowMsa::new(dim, heads, window, device),
                window,
                shift,
            },
            norm2: LayerNormConfig::new(dim).init(device),
            ffn: Ffn {
                fc1: LinearConfig::new(dim, dim * 4).init(device),
                fc2: LinearConfig::new(dim * 4, dim).init(device),
            },
        }
    }

    fn forward(&self, x: Tensor<3>, hw: [usize; 2]) -> Tensor<3> {
        let x = x.clone() + self.attn.forward(self.norm1.forward(x), hw);
        x.clone() + self.ffn.forward(self.norm2.forward(x))
    }
}

#[derive(Module, Debug)]
pub struct PatchMerging {
    norm: LayerNorm,
    reduction: Linear,
}

impl PatchMerging {
    fn forward(&self, x: Tensor<3>, [height, width]: [usize; 2]) -> (Tensor<3>, [usize; 2]) {
        let [batch, _, channels] = x.dims();
        let x = pad_to_multiple(x.reshape([batch, height, width, channels]), [1, 2], 2);
        let [_, padded_h, padded_w, _] = x.dims();
        let (out_h, out_w) = (padded_h / 2, padded_w / 2);
        // The checkpoint was trained with `nn.Unfold`: channel-major, then the
        // kernel row, then the kernel column.
        let merged = x
            .reshape([batch, out_h, 2, out_w, 2, channels])
            .permute([0, 1, 3, 5, 2, 4])
            .reshape([batch, out_h * out_w, 4 * channels]);
        (self.reduction.forward(self.norm.forward(merged)), [out_h, out_w])
    }
}

#[derive(Module, Debug)]
pub struct SwinStage {
    blocks: Vec<SwinBlock>,
    downsample: Option<PatchMerging>,
}

impl SwinStage {
    /// The merged tokens for the next stage, then this stage's own output.
    fn forward(&self, x: Tensor<3>, hw: [usize; 2]) -> (Tensor<3>, [usize; 2], Tensor<3>) {
        let mut x = x;
        for block in &self.blocks {
            x = block.forward(x, hw);
        }
        match &self.downsample {
            Some(merge) => {
                let (down, down_hw) = merge.forward(x.clone(), hw);
                (down, down_hw, x)
            }
            None => (x.clone(), hw, x),
        }
    }
}

#[derive(Module, Debug)]
pub struct Swin {
    patch_embed: PatchEmbed,
    stages: Vec<SwinStage>,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
}

impl Swin {
    pub fn new(config: SwinConfig, device: &Device) -> Self {
        let dims: Vec<usize> = (0..4).map(|i| config.embed_dim << i).collect();
        let stages = (0..4)
            .map(|i| SwinStage {
                blocks: (0..config.depths[i])
                    .map(|j| {
                        let shift = if j % 2 == 0 { 0 } else { config.window / 2 };
                        SwinBlock::new(dims[i], config.heads[i], config.window, shift, device)
                    })
                    .collect(),
                downsample: (i < 3).then(|| PatchMerging {
                    norm: LayerNormConfig::new(4 * dims[i]).init(device),
                    reduction: LinearConfig::new(4 * dims[i], 2 * dims[i])
                        .with_bias(false)
                        .init(device),
                }),
            })
            .collect();
        let patch = config.patch_size;
        Self {
            patch_embed: PatchEmbed {
                projection: Conv2dConfig::new(
                    [config.in_channels, config.embed_dim],
                    [patch, patch],
                )
                .with_stride([patch, patch])
                .init(device),
                norm: LayerNormConfig::new(config.embed_dim).init(device),
                patch,
            },
            stages,
            norm1: LayerNormConfig::new(dims[1]).init(device),
            norm2: LayerNormConfig::new(dims[2]).init(device),
            norm3: LayerNormConfig::new(dims[3]).init(device),
        }
    }

    /// Copy `detector.backbone.*` from `gdino_masa.pth`. Other keys come back
    /// in `unused`. The store is dropped before this returns.
    pub fn load_masa(&mut self, path: impl AsRef<Path>) -> Result<ApplyResult, String> {
        let mut store = PytorchStore::from_file(path.as_ref())
            .with_top_level_key("state_dict")
            .with_key_remapping(r"^detector\.backbone\.", "")
            .with_key_remapping(r"\.ffn\.layers\.0\.0\.", ".ffn.fc1.")
            .with_key_remapping(r"\.ffn\.layers\.1\.", ".ffn.fc2.")
            .allow_partial(true)
            .validate(false)
            .map_indices_contiguous(false);
        self.load_from(&mut store).map_err(|err| err.to_string())
    }

    /// `image` is normalized `N, 3, H, W`. Returns strides 8, 16 and 32.
    pub fn forward(&self, image: Tensor<4>) -> Vec<Tensor<4>> {
        let (mut x, mut hw) = self.patch_embed.forward(image);
        let mut outs = Vec::with_capacity(3);
        for (index, stage) in self.stages.iter().enumerate() {
            let (next, next_hw, out) = stage.forward(x, hw);
            let norm = match index {
                1 => Some(&self.norm1),
                2 => Some(&self.norm2),
                3 => Some(&self.norm3),
                _ => None,
            };
            if let Some(norm) = norm {
                let [batch, _, channels] = out.dims();
                outs.push(
                    norm.forward(out)
                        .reshape([batch, hw[0], hw[1], channels])
                        .permute([0, 3, 1, 2]),
                );
            }
            x = next;
            hw = next_hw;
        }
        outs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_position_index_matches_mmdet_for_a_2x2_window() {
        assert_eq!(relative_position_index(2), [4, 3, 1, 0, 5, 4, 2, 1, 7, 6, 4, 3, 8, 7, 5, 4]);
    }

    #[test]
    fn a_shifted_window_masks_tokens_from_other_regions() {
        let mask = shift_mask(4, 4, 2, 1, &Device::flex()).into_data().try_to_vec::<f32>().unwrap();
        // The last window holds one token from each of four regions.
        let last = &mask[3 * 16..4 * 16];
        assert_eq!(last.iter().filter(|v| **v == 0.0).count(), 4);
        // The first window is one region.
        assert!(mask[..16].iter().all(|v| *v == 0.0));
    }

    #[test]
    fn a_tiny_swin_returns_three_levels_with_padding() {
        let device = Device::flex();
        let swin = Swin::new(SwinConfig::tiny(), &device);
        let image = Tensor::<4>::zeros([1, 3, 40, 56], &device);
        let dims: Vec<_> = swin.forward(image).iter().map(|t| t.dims()).collect();
        assert_eq!(dims, [[1, 16, 5, 7], [1, 32, 3, 4], [1, 64, 2, 2]]);
    }
}
