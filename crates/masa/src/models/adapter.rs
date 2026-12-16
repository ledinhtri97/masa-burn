//! The MASA adapter: an FPN over the Swin features, then `DeformFusion`
//! (three DyHead blocks of modulated deformable convolutions).
//!
//! The checkpoint keys are `masa_adapter.0.*` for the FPN and
//! `masa_adapter.1.*` for the fusion, remapped to `masa_adapter.fpn` and
//! `masa_adapter.fusion` on load.

use burn::module::{Module, Param};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{BatchNorm, BatchNormConfig, GroupNorm, GroupNormConfig, PaddingConfig2d};
use burn::tensor::activation::sigmoid;
use burn::tensor::module::{deform_conv2d, interpolate};
use burn::tensor::ops::{
    DeformConvOptions, GridSampleOptions, InterpolateMode, InterpolateOptions,
};
use burn::tensor::{Device, Int, Tensor, TensorData};

const CHANNELS: usize = 256;
/// `DyDCNv2` normalizes with `GN(num_groups=16)`.
const DCN_GROUPS: usize = 16;
/// `(offset_x, offset_y)` for each of the 3×3 taps.
const OFFSET_CHANNELS: usize = 18;
const MASK_CHANNELS: usize = 9;

/// mmcv `ConvModule` with BatchNorm and no bias.
#[derive(Module, Debug)]
pub struct ConvBn {
    conv: Conv2d,
    bn: BatchNorm,
}

impl ConvBn {
    fn new(input: usize, kernel: usize, device: &Device) -> Self {
        let pad = kernel / 2;
        Self {
            conv: Conv2dConfig::new([input, CHANNELS], [kernel, kernel])
                .with_padding(PaddingConfig2d::Explicit(pad, pad, pad, pad))
                .with_bias(false)
                .init(device),
            bn: BatchNormConfig::new(CHANNELS).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        self.bn.forward(self.conv.forward(x))
    }
}

/// mmdet `FPN(in_channels=[256, 512, 1024], out_channels=256, num_outs=5)`
/// with BatchNorm and no extra convolutions.
#[derive(Module, Debug)]
pub struct Fpn {
    lateral_convs: Vec<ConvBn>,
    fpn_convs: Vec<ConvBn>,
}

impl Fpn {
    fn new(inputs: &[usize], device: &Device) -> Self {
        Self {
            lateral_convs: inputs.iter().map(|&c| ConvBn::new(c, 1, device)).collect(),
            fpn_convs: inputs.iter().map(|_| ConvBn::new(CHANNELS, 3, device)).collect(),
        }
    }

    pub fn forward(&self, inputs: Vec<Tensor<4>>) -> Vec<Tensor<4>> {
        let mut laterals: Vec<Tensor<4>> =
            self.lateral_convs.iter().zip(inputs).map(|(conv, x)| conv.forward(x)).collect();
        for i in (1..laterals.len()).rev() {
            let [_, _, h, w] = laterals[i - 1].dims();
            let up = resize_nearest(laterals[i].clone(), [h, w]);
            laterals[i - 1] = laterals[i - 1].clone() + up;
        }
        let mut outs: Vec<Tensor<4>> =
            self.fpn_convs.iter().zip(laterals).map(|(conv, x)| conv.forward(x)).collect();
        // Two more levels by `max_pool2d(kernel=1, stride=2)`: every other pixel.
        for _ in 0..2 {
            let last = outs.last().expect("at least one level").clone();
            outs.push(stride_two(last));
        }
        outs
    }
}

/// The weight of mmcv `ModulatedDeformConv2d`, `[out, in, 3, 3]`, no bias.
#[derive(Module, Debug)]
pub struct DcnWeights {
    weight: Param<Tensor<4>>,
}

/// `DyDCNv2`: a 3×3 modulated deformable convolution, then GroupNorm.
#[derive(Module, Debug)]
pub struct DyDcn {
    conv: DcnWeights,
    norm: GroupNorm,
    #[module(skip)]
    stride: usize,
}

impl DyDcn {
    fn new(stride: usize, device: &Device) -> Self {
        Self {
            conv: DcnWeights {
                weight: Param::from_tensor(Tensor::zeros([CHANNELS, CHANNELS, 3, 3], device)),
            },
            norm: GroupNormConfig::new(DCN_GROUPS, CHANNELS).init(device),
            stride,
        }
    }

    /// `offset` and `mask` are flat buffers as mmcv reads them: the first
    /// `18 * h_out * w_out` and `9 * h_out * w_out` values, channel-major,
    /// `(dy, dx)` per tap.
    fn forward(&self, x: Tensor<4>, offset: Tensor<1>, mask: Tensor<1>) -> Tensor<4> {
        let [batch, _, h, w] = x.dims();
        debug_assert_eq!(batch, 1);
        let (h_out, w_out) = ((h - 1) / self.stride + 1, (w - 1) / self.stride + 1);
        let positions = h_out * w_out;
        let offset = offset.narrow(0, 0, OFFSET_CHANNELS * positions).reshape([
            1,
            OFFSET_CHANNELS,
            h_out,
            w_out,
        ]);
        let mask =
            mask.narrow(0, 0, MASK_CHANNELS * positions).reshape([1, MASK_CHANNELS, h_out, w_out]);
        let weight = self.conv.weight.val();
        // Flex runs `deform_conv2d` on one thread for a batch of one; its
        // `grid_sample` and matmul use every core.
        let out = if x.device() == crate::cpu_device() {
            deform_conv_by_grid_sample(x, offset, mask, weight, self.stride)
        } else {
            let options = DeformConvOptions::new([self.stride; 2], [1, 1], [1, 1], 1, 1);
            deform_conv2d(x, offset, weight, Some(mask), None, options)
        };
        self.norm.forward(out)
    }
}

/// mmcv `modulated_deform_conv2d` with a 3×3 kernel, padding 1, no bias, as
/// Burn's `deform_conv2d` computes it: each tap samples `x` bilinearly at its
/// offset position (zero outside `(-1, size)`), is scaled by its mask, and the
/// columns go through one matmul. `align_corners=True` `grid_sample` with zero
/// padding samples pixel coordinates exactly that way.
fn deform_conv_by_grid_sample(
    x: Tensor<4>,
    offset: Tensor<4>,
    mask: Tensor<4>,
    weight: Tensor<4>,
    stride: usize,
) -> Tensor<4> {
    let [_, channels, h, w] = x.dims();
    let [_, _, h_out, w_out] = offset.dims();
    let positions = h_out * w_out;
    let device = x.device();
    let offset = offset.reshape([9, 2, positions]);
    let dy = offset.clone().narrow(1, 0, 1).reshape([9, positions]);
    let dx = offset.narrow(1, 1, 1).reshape([9, positions]);
    let mut base_y = Vec::with_capacity(9 * positions);
    let mut base_x = Vec::with_capacity(9 * positions);
    for tap in 0..9 {
        for oy in 0..h_out {
            for ox in 0..w_out {
                base_y.push((oy * stride + tap / 3) as f32 - 1.0);
                base_x.push((ox * stride + tap % 3) as f32 - 1.0);
            }
        }
    }
    let base_y = Tensor::<2>::from_data(TensorData::new(base_y, [9, positions]), &device);
    let base_x = Tensor::<2>::from_data(TensorData::new(base_x, [9, positions]), &device);
    // `align_corners=True` maps pixel `p` to `2p / (size - 1) - 1`.
    let gy = (base_y + dy) * (2.0 / (h as f32 - 1.0)) - 1.0;
    let gx = (base_x + dx) * (2.0 / (w as f32 - 1.0)) - 1.0;
    let grid = Tensor::stack::<3>(vec![gx, gy], 2).unsqueeze::<4>();
    let options = GridSampleOptions::default().with_align_corners(true);
    let sampled = x.grid_sample_2d(grid, options) * mask.reshape([1, 1, 9, positions]);
    let columns = sampled.reshape([channels * 9, positions]);
    let [out_channels, ..] = weight.dims();
    let weight = weight.reshape([out_channels, channels * 9]);
    weight.matmul(columns).reshape([1, out_channels, h_out, w_out])
}

/// `DyHeadBlock` with `fix_upsample=False`: the coarser level is convolved
/// first and the result is upsampled.
#[derive(Module, Debug)]
pub struct DyHeadBlock {
    spatial_conv_offset: Conv2d,
    spatial_conv_high: DyDcn,
    spatial_conv_mid: DyDcn,
    spatial_conv_low: DyDcn,
}

impl DyHeadBlock {
    fn new(device: &Device) -> Self {
        Self {
            spatial_conv_offset: Conv2dConfig::new(
                [CHANNELS, 3 * (OFFSET_CHANNELS + MASK_CHANNELS)],
                [3, 3],
            )
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device),
            spatial_conv_high: DyDcn::new(1, device),
            spatial_conv_mid: DyDcn::new(1, device),
            spatial_conv_low: DyDcn::new(2, device),
        }
    }

    pub fn forward(&self, x: &[Tensor<4>]) -> Vec<Tensor<4>> {
        let mut outs = Vec::with_capacity(x.len());
        for level in 0..x.len() {
            let offset_and_mask = self.spatial_conv_offset.forward(x[level].clone());
            let offset = offset_and_mask.clone().narrow(1, 0, 3 * OFFSET_CHANNELS);
            let mask = sigmoid(offset_and_mask.narrow(1, 3 * OFFSET_CHANNELS, 3 * MASK_CHANNELS));
            // The three branches read their offset and mask chunks as flat
            // buffers. The upper branch's output is smaller than the chunk,
            // and mmcv reads only its leading part, so this keeps the layout.
            let chunk = |t: &Tensor<4>, size: usize, k: usize| {
                t.clone().narrow(1, k * size, size).flatten::<1>(0, 3)
            };
            let mut sum = self.spatial_conv_mid.forward(
                x[level].clone(),
                chunk(&offset, OFFSET_CHANNELS, 0),
                chunk(&mask, MASK_CHANNELS, 0),
            );
            let mut summed = 1.0;
            if level > 0 {
                sum = sum
                    + self.spatial_conv_low.forward(
                        x[level - 1].clone(),
                        chunk(&offset, OFFSET_CHANNELS, 1),
                        chunk(&mask, MASK_CHANNELS, 1),
                    );
                summed += 1.0;
            }
            if level + 1 < x.len() {
                let [_, _, h, w] = x[level].dims();
                let high = self.spatial_conv_high.forward(
                    x[level + 1].clone(),
                    chunk(&offset, OFFSET_CHANNELS, 2),
                    chunk(&mask, MASK_CHANNELS, 2),
                );
                sum = sum + resize_bilinear_aligned(high, [h, w]);
                summed += 1.0;
            }
            outs.push(sum / summed);
        }
        outs
    }
}

#[derive(Module, Debug)]
pub struct DeformFusion {
    dyhead_blocks: Vec<DyHeadBlock>,
}

#[derive(Module, Debug)]
pub struct MasaAdapter {
    fpn: Fpn,
    fusion: DeformFusion,
}

impl MasaAdapter {
    pub fn new(device: &Device) -> Self {
        Self {
            fpn: Fpn::new(&[256, 512, 1024], device),
            fusion: DeformFusion {
                dyhead_blocks: (0..3).map(|_| DyHeadBlock::new(device)).collect(),
            },
        }
    }

    pub fn fpn(&self, feats: Vec<Tensor<4>>) -> Vec<Tensor<4>> {
        self.fpn.forward(feats)
    }

    pub fn fusion_block(&self, index: usize, feats: &[Tensor<4>]) -> Vec<Tensor<4>> {
        self.fusion.dyhead_blocks[index].forward(feats)
    }

    /// Five 256-channel levels at strides 8 to 128.
    pub fn forward(&self, feats: Vec<Tensor<4>>) -> Vec<Tensor<4>> {
        let mut x = self.fpn.forward(feats);
        for block in &self.fusion.dyhead_blocks {
            x = block.forward(&x);
        }
        x
    }
}

fn index(values: Vec<i64>, device: &Device) -> Tensor<1, Int> {
    let len = values.len();
    Tensor::<1, Int>::from_data(TensorData::new(values, [len]), device)
}

/// `F.interpolate(x, size, mode="nearest")`: source index `floor(i * in / out)`.
fn resize_nearest(x: Tensor<4>, [h, w]: [usize; 2]) -> Tensor<4> {
    let [_, _, in_h, in_w] = x.dims();
    let device = x.device();
    let pick = |out: usize, len: usize| {
        let scale = len as f32 / out as f32;
        (0..out).map(|i| ((i as f32 * scale).floor() as i64).min(len as i64 - 1)).collect()
    };
    x.select(2, index(pick(h, in_h), &device)).select(3, index(pick(w, in_w), &device))
}

/// `F.max_pool2d(x, 1, stride=2)`.
fn stride_two(x: Tensor<4>) -> Tensor<4> {
    let [_, _, h, w] = x.dims();
    let device = x.device();
    let every_other = |len: usize| (0..len).step_by(2).map(|i| i as i64).collect();
    x.select(2, index(every_other(h), &device)).select(3, index(every_other(w), &device))
}

/// `F.interpolate(x, size, mode="bilinear", align_corners=True)`.
fn resize_bilinear_aligned(x: Tensor<4>, size: [usize; 2]) -> Tensor<4> {
    let options = InterpolateOptions::new(InterpolateMode::Bilinear)
        .with_align_corners(true)
        .with_output_size(size);
    interpolate(x, options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::Distribution;

    /// The CPU path and Burn's `deform_conv2d` (the CUDA path) agree,
    /// including taps pushed past the border by large offsets.
    #[test]
    fn grid_sample_deform_conv_matches_deform_conv2d() {
        let device = crate::cpu_device();
        let x = Tensor::<4>::random([1, 4, 9, 11], Distribution::Normal(0.0, 1.0), &device);
        let weight = Tensor::<4>::random([5, 4, 3, 3], Distribution::Normal(0.0, 1.0), &device);
        for stride in [1, 2] {
            let (h_out, w_out) = ((9 - 1) / stride + 1, (11 - 1) / stride + 1);
            let offset = Tensor::<4>::random(
                [1, 18, h_out, w_out],
                Distribution::Uniform(-3.0, 3.0),
                &device,
            );
            let mask =
                Tensor::<4>::random([1, 9, h_out, w_out], Distribution::Uniform(0.0, 1.0), &device);
            let ours = deform_conv_by_grid_sample(
                x.clone(),
                offset.clone(),
                mask.clone(),
                weight.clone(),
                stride,
            );
            let options = DeformConvOptions::new([stride; 2], [1, 1], [1, 1], 1, 1);
            let burn = deform_conv2d(x.clone(), offset, weight.clone(), Some(mask), None, options);
            assert_eq!(ours.dims(), burn.dims());
            let (ours, burn) = (super::super::to_host(ours), super::super::to_host(burn));
            for (a, b) in ours.iter().zip(&burn) {
                assert!((a - b).abs() < 1e-4, "stride {stride}: {a} vs {b}");
            }
        }
    }
}
