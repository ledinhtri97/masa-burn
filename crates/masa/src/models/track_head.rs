//! `MasaTrackHead`: RoIAlign each box from the adapter's first three levels,
//! then `QuasiDenseEmbedHead` turns it into a 256-d appearance embedding.
//!
//! RoIAlign follows mmcv's kernel with `aligned=True`, `sampling_ratio=0`, and
//! average pooling, and picks the level as mmdet's `SingleRoIExtractor` does.
//! mmcv's bilinear weights are a product of a row weight and a column weight,
//! so one box's 7×7 pool is `Wy · F · Wxᵀ` per channel. The two small weight
//! matrices are built on the host from the box alone; the feature maps stay on
//! the device.

use std::path::Path;

use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::{GroupNorm, GroupNormConfig, Linear, LinearConfig, PaddingConfig2d};
use burn::store::{ApplyResult, ModuleSnapshot, PytorchStore};
use burn::tensor::activation::relu;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::adapter::MasaAdapter;

const CHANNELS: usize = 256;
const POOLED: usize = 7;
const STRIDES: [f32; 3] = [8.0, 16.0, 32.0];
/// `SingleRoIExtractor.finest_scale`.
const FINEST_SCALE: f32 = 56.0;
/// Boxes pooled per matmul; bounds the `[C·H, boxes·7]` intermediate. A short
/// chunk is padded with empty boxes so the matmul shapes are the same on every
/// frame; a new shape would be autotuned and compiled mid-video.
const ROI_CHUNK: usize = 64;
pub const EMBED_DIM: usize = 256;

/// mmcv `ConvModule` with GroupNorm(32), no bias, then ReLU.
#[derive(Module, Debug)]
pub struct ConvGnRelu {
    conv: Conv2d,
    gn: GroupNorm,
}

impl ConvGnRelu {
    fn new(device: &Device) -> Self {
        Self {
            conv: Conv2dConfig::new([CHANNELS, CHANNELS], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_bias(false)
                .init(device),
            gn: GroupNormConfig::new(32, CHANNELS).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        relu(self.gn.forward(self.conv.forward(x)))
    }
}

/// mmdet `QuasiDenseEmbedHead(num_convs=4, num_fcs=1, embed_channels=256)`.
#[derive(Module, Debug)]
pub struct EmbedHead {
    convs: Vec<ConvGnRelu>,
    fcs: Vec<Linear>,
    fc_embed: Linear,
}

impl EmbedHead {
    fn new(device: &Device) -> Self {
        Self {
            convs: (0..4).map(|_| ConvGnRelu::new(device)).collect(),
            fcs: vec![LinearConfig::new(CHANNELS * POOLED * POOLED, 1024).init(device)],
            fc_embed: LinearConfig::new(1024, EMBED_DIM).init(device),
        }
    }

    /// `[boxes, 256, 7, 7]` to `[boxes, 256]`.
    pub fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        let mut x = x;
        for conv in &self.convs {
            x = conv.forward(x);
        }
        let mut x: Tensor<2> = x.flatten(1, 3);
        for fc in &self.fcs {
            x = relu(fc.forward(x));
        }
        self.fc_embed.forward(x)
    }
}

#[derive(Module, Debug)]
pub struct TrackHead {
    embed_head: EmbedHead,
}

/// The MASA half of `gdino_masa.pth`: `masa_adapter.*` and `track_head.*`.
#[derive(Module, Debug)]
pub struct MasaTracking {
    masa_adapter: MasaAdapter,
    track_head: TrackHead,
}

impl MasaTracking {
    pub fn new(device: &Device) -> Self {
        Self {
            masa_adapter: MasaAdapter::new(device),
            track_head: TrackHead { embed_head: EmbedHead::new(device) },
        }
    }

    /// Copy `masa_adapter.*` and `track_head.*` by name. The detector comes
    /// back in `unused`.
    pub fn load_masa(&mut self, path: impl AsRef<Path>) -> Result<ApplyResult, String> {
        let mut store = PytorchStore::from_file(path.as_ref())
            .with_top_level_key("state_dict")
            .with_key_remapping(r"^masa_adapter\.0\.", "masa_adapter.fpn.")
            .with_key_remapping(r"^masa_adapter\.1\.", "masa_adapter.fusion.")
            .allow_partial(true)
            .validate(false)
            .map_indices_contiguous(false);
        self.load_from(&mut store).map_err(|err| err.to_string())
    }

    pub fn adapter(&self) -> &MasaAdapter {
        &self.masa_adapter
    }

    /// RoIAlign of `boxes` (`x0 y0 x1 y1` in network-input pixels) from the
    /// first three adapter levels: `[boxes, 256, 7, 7]`.
    pub fn roi_features(&self, feats: &[Tensor<4>], boxes: &[[f32; 4]]) -> Tensor<4> {
        let device = feats[0].device();
        let mut pooled = Vec::new();
        let mut row = vec![0_i64; boxes.len()];
        let mut rows = 0;
        for (level, feat) in feats.iter().take(STRIDES.len()).enumerate() {
            let members: Vec<usize> =
                (0..boxes.len()).filter(|&n| roi_level(&boxes[n]) == level).collect();
            for chunk in members.chunks(ROI_CHUNK) {
                let mut rois: Vec<[f32; 4]> = chunk.iter().map(|&n| boxes[n]).collect();
                rois.resize(ROI_CHUNK, [0.0; 4]);
                pooled.push(roi_align(feat.clone(), &rois, 1.0 / STRIDES[level]));
                for (i, &n) in chunk.iter().enumerate() {
                    row[n] = (rows + i) as i64;
                }
                rows += ROI_CHUNK;
            }
        }
        let row = Tensor::<1, Int>::from_data(TensorData::new(row, [boxes.len()]), &device);
        Tensor::cat(pooled, 0).select(0, row)
    }

    pub fn embed(&self, roi_feats: Tensor<4>) -> Tensor<2> {
        self.track_head.embed_head.forward(roi_feats)
    }

    /// Adapter features for the Swin outputs, then one embedding per box.
    pub fn embeddings(&self, adapter_feats: &[Tensor<4>], boxes: &[[f32; 4]]) -> Vec<Vec<f32>> {
        if boxes.is_empty() {
            return Vec::new();
        }
        let embeds = self.embed(self.roi_features(adapter_feats, boxes));
        let values = super::to_host(embeds);
        values.chunks(EMBED_DIM).map(|c| c.to_vec()).collect()
    }
}

/// `SingleRoIExtractor.map_roi_levels` for three levels.
fn roi_level(roi: &[f32; 4]) -> usize {
    let scale = ((roi[2] - roi[0]) * (roi[3] - roi[1])).sqrt();
    let level = (scale / FINEST_SCALE + 1e-6).log2().floor();
    level.clamp(0.0, 2.0) as usize
}

/// mmcv `roi_align_forward`, `aligned=True`, adaptive sampling, average, of
/// `rois` from one level `[1, C, H, W]`: `[rois, C, 7, 7]`.
fn roi_align(feat: Tensor<4>, rois: &[[f32; 4]], scale: f32) -> Tensor<4> {
    let [_, channels, height, width] = feat.dims();
    let device = feat.device();
    let n = rois.len();
    let mut wy = vec![0.0_f32; n * POOLED * height];
    let mut wx = vec![0.0_f32; n * POOLED * width];
    for (i, roi) in rois.iter().enumerate() {
        let [y, x] = axis_weights(roi, scale, height, width);
        wy[i * POOLED * height..(i + 1) * POOLED * height].copy_from_slice(&y);
        wx[i * POOLED * width..(i + 1) * POOLED * width].copy_from_slice(&x);
    }
    // Columns first: `[C·H, W] × [W, n·7]`, then rows per box.
    let wx = Tensor::<3>::from_data(TensorData::new(wx, [n, POOLED, width]), &device)
        .permute([2, 0, 1])
        .reshape([width, n * POOLED]);
    let wy = Tensor::<3>::from_data(TensorData::new(wy, [n, POOLED, height]), &device);
    let cols = feat.reshape([channels * height, width]).matmul(wx);
    let cols = cols.reshape([channels, height, n, POOLED]).permute([2, 1, 0, 3]);
    let pooled = wy.matmul(cols.reshape([n, height, channels * POOLED]));
    pooled.reshape([n, POOLED, channels, POOLED]).permute([0, 2, 1, 3])
}

/// One box's row and column weights, `[7, H]` and `[7, W]` row-major. Their
/// outer product is mmcv's per-bin sum of bilinear taps over the sampling
/// grid, divided by the grid size; a sample outside `[-1, size]` adds nothing.
fn axis_weights(roi: &[f32; 4], scale: f32, height: usize, width: usize) -> [Vec<f32>; 2] {
    let start_w = roi[0] * scale - 0.5;
    let start_h = roi[1] * scale - 0.5;
    let roi_w = roi[2] * scale - 0.5 - start_w;
    let roi_h = roi[3] * scale - 0.5 - start_h;
    [axis(start_h, roi_h, height), axis(start_w, roi_w, width)]
}

fn axis(start: f32, extent: f32, size: usize) -> Vec<f32> {
    let bin = extent / POOLED as f32;
    let grid = bin.ceil().max(0.0) as usize;
    let mut weights = vec![0.0_f32; POOLED * size];
    for p in 0..POOLED {
        let row = &mut weights[p * size..(p + 1) * size];
        for i in 0..grid {
            let at = start + p as f32 * bin + (i as f32 + 0.5) * bin / grid as f32;
            for (index, weight) in bilinear_taps(at, size) {
                row[index] += weight / grid as f32;
            }
        }
    }
    weights
}

/// mmcv `bilinear_interpolate` along one axis: two `(index, weight)` taps,
/// none outside `[-1, size]`.
fn bilinear_taps(at: f32, size: usize) -> Vec<(usize, f32)> {
    if at < -1.0 || at > size as f32 {
        return Vec::new();
    }
    let at = at.max(0.0);
    let low = at as usize;
    if low >= size - 1 {
        return vec![(size - 1, 1.0)];
    }
    let frac = at - low as f32;
    vec![(low, 1.0 - frac), (low + 1, frac)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_boxes_pool_from_stride_8_and_large_from_stride_32() {
        assert_eq!(roi_level(&[0.0, 0.0, 50.0, 50.0]), 0);
        assert_eq!(roi_level(&[0.0, 0.0, 120.0, 120.0]), 1);
        assert_eq!(roi_level(&[0.0, 0.0, 400.0, 400.0]), 2);
    }

    #[test]
    fn a_flat_map_pools_to_its_value() {
        let device = crate::cpu_device();
        let feat = Tensor::<4>::full([1, 4, 8, 8], 2.0, &device);
        let out = super::super::to_host(roi_align(feat, &[[8.0, 8.0, 40.0, 40.0]], 1.0 / 8.0));
        assert_eq!(out.len(), 4 * POOLED * POOLED);
        assert!(out.iter().all(|v| (v - 2.0).abs() < 1e-5));
    }

    /// mmcv `roi_align_forward_cpu` as written: per bin, per sample, four taps.
    fn mmcv_roi_align(
        map: &[f32],
        channels: usize,
        h: usize,
        w: usize,
        roi: &[f32; 4],
        scale: f32,
    ) -> Vec<f32> {
        let start_w = roi[0] * scale - 0.5;
        let start_h = roi[1] * scale - 0.5;
        let roi_w = roi[2] * scale - 0.5 - start_w;
        let roi_h = roi[3] * scale - 0.5 - start_h;
        let (bin_h, bin_w) = (roi_h / POOLED as f32, roi_w / POOLED as f32);
        let grid_h = bin_h.ceil().max(0.0) as usize;
        let grid_w = bin_w.ceil().max(0.0) as usize;
        let count = (grid_h * grid_w).max(1) as f32;
        let mut out = vec![0.0; channels * POOLED * POOLED];
        for c in 0..channels {
            for ph in 0..POOLED {
                for pw in 0..POOLED {
                    let mut acc = 0.0;
                    for iy in 0..grid_h {
                        let y =
                            start_h + ph as f32 * bin_h + (iy as f32 + 0.5) * bin_h / grid_h as f32;
                        for ix in 0..grid_w {
                            let x = start_w
                                + pw as f32 * bin_w
                                + (ix as f32 + 0.5) * bin_w / grid_w as f32;
                            if y < -1.0 || y > h as f32 || x < -1.0 || x > w as f32 {
                                continue;
                            }
                            let (mut y, mut x) = (y.max(0.0), x.max(0.0));
                            let (mut y0, mut x0) = (y as usize, x as usize);
                            let (y1, x1);
                            if y0 >= h - 1 {
                                y0 = h - 1;
                                y1 = y0;
                                y = y0 as f32;
                            } else {
                                y1 = y0 + 1;
                            }
                            if x0 >= w - 1 {
                                x0 = w - 1;
                                x1 = x0;
                                x = x0 as f32;
                            } else {
                                x1 = x0 + 1;
                            }
                            let (ly, lx) = (y - y0 as f32, x - x0 as f32);
                            let at = |yy: usize, xx: usize| map[(c * h + yy) * w + xx];
                            acc += (1.0 - ly) * (1.0 - lx) * at(y0, x0)
                                + (1.0 - ly) * lx * at(y0, x1)
                                + ly * (1.0 - lx) * at(y1, x0)
                                + ly * lx * at(y1, x1);
                        }
                    }
                    out[(c * POOLED + ph) * POOLED + pw] = acc / count;
                }
            }
        }
        out
    }

    #[test]
    fn separable_roi_align_matches_the_mmcv_loop() {
        let device = crate::cpu_device();
        let (channels, h, w) = (3, 12, 20);
        let map: Vec<f32> =
            (0..channels * h * w).map(|i| ((i * 37 % 101) as f32 / 50.0) - 1.0).collect();
        // Inside, across the right and bottom edges, partly outside the top-left,
        // wide enough for a 3-sample grid, and degenerate.
        let rois = [
            [10.0, 12.0, 60.0, 50.0],
            [120.0, 70.0, 165.0, 99.0],
            [-20.0, -12.0, 30.0, 25.0],
            [0.0, 0.0, 160.0, 96.0],
            [40.0, 40.0, 40.0, 41.0],
        ];
        let feat =
            Tensor::<4>::from_data(TensorData::new(map.clone(), [1, channels, h, w]), &device);
        let got = super::super::to_host(roi_align(feat, &rois, 1.0 / 8.0));
        let per_roi = channels * POOLED * POOLED;
        for (i, roi) in rois.iter().enumerate() {
            let want = mmcv_roi_align(&map, channels, h, w, roi, 1.0 / 8.0);
            for (g, e) in got[i * per_roi..(i + 1) * per_roi].iter().zip(&want) {
                assert!((g - e).abs() < 1e-5, "roi {i}: {g} vs {e}");
            }
        }
    }
}
