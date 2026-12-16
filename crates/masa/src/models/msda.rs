//! mmcv `MultiScaleDeformableAttention`, through its PyTorch reference path
//! (`multi_scale_deformable_attn_pytorch`).
//!
//! Each head of each query reads `points` bilinear samples from every level,
//! around a reference point moved by a learned offset, and mixes them with a
//! softmax over all `levels * points` samples. Sampling is `grid_sample` with
//! zero padding and `align_corners=False`, as upstream.

use burn::module::Module;
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::softmax;
use burn::tensor::ops::GridSampleOptions;
use burn::tensor::{Device, Tensor, TensorData};

#[derive(Module, Debug)]
pub struct MsDeformAttn {
    sampling_offsets: Linear,
    attention_weights: Linear,
    value_proj: Linear,
    output_proj: Linear,
    #[module(skip)]
    heads: usize,
    #[module(skip)]
    levels: usize,
    #[module(skip)]
    points: usize,
}

impl MsDeformAttn {
    pub fn new(dim: usize, heads: usize, levels: usize, points: usize, device: &Device) -> Self {
        Self {
            sampling_offsets: LinearConfig::new(dim, heads * levels * points * 2).init(device),
            attention_weights: LinearConfig::new(dim, heads * levels * points).init(device),
            value_proj: LinearConfig::new(dim, dim).init(device),
            output_proj: LinearConfig::new(dim, dim).init(device),
            heads,
            levels,
            points,
        }
    }

    /// `reference` is `[batch, queries, levels, 2]` as `(x, y)` in `[0, 1]`, or
    /// `[batch, queries, levels, 4]` as `(cx, cy, w, h)`. `value_keep` is
    /// `[batch, values, 1]` with `0` on padded values. `shapes` are `(h, w)`.
    pub fn forward(
        &self,
        query: Tensor<3>,
        query_pos: Option<Tensor<3>>,
        value: Tensor<3>,
        value_keep: Option<Tensor<3>>,
        reference: Tensor<4>,
        shapes: &[[usize; 2]],
    ) -> Tensor<3> {
        let identity = query.clone();
        let query = match query_pos {
            Some(pos) => query + pos,
            None => query,
        };
        let [batch, queries, dim] = query.dims();
        let values = value.dims()[1];
        let (heads, levels, points) = (self.heads, self.levels, self.points);
        let d_head = dim / heads;
        let device = query.device();

        let mut value = self.value_proj.forward(value);
        if let Some(keep) = value_keep {
            value = value * keep;
        }
        let value = value.reshape([batch, values, heads, d_head]);
        let offsets = self
            .sampling_offsets
            .forward(query.clone())
            .reshape([batch, queries, heads, levels, points, 2]);
        let weights = softmax(
            self.attention_weights.forward(query).reshape([batch, queries, heads, levels * points]),
            3,
        )
        .reshape([batch, queries, heads, levels, points]);

        let locations = match reference.dims()[3] {
            2 => {
                let normalizer: Vec<f32> =
                    shapes.iter().flat_map(|&[h, w]| [w as f32, h as f32]).collect();
                let normalizer = Tensor::<6>::from_data(
                    TensorData::new(normalizer, [1, 1, 1, levels, 1, 2]),
                    &device,
                );
                reference.reshape([batch, queries, 1, levels, 1, 2]) + offsets / normalizer
            }
            4 => {
                let reference = reference.reshape([batch, queries, 1, levels, 1, 4]);
                let center = reference.clone().narrow(5, 0, 2);
                let size = reference.narrow(5, 2, 2);
                center + offsets / points as f32 * size * 0.5
            }
            other => panic!("reference points have {other} coordinates"),
        };
        let grids = locations * 2.0 - 1.0;

        let mut output: Option<Tensor<4>> = None;
        let mut start = 0;
        for (level, &[h, w]) in shapes.iter().enumerate() {
            let value_l = value.clone().narrow(1, start, h * w).permute([0, 2, 3, 1]).reshape([
                batch * heads,
                d_head,
                h,
                w,
            ]);
            start += h * w;
            let grid_l = grids
                .clone()
                .narrow(3, level, 1)
                .reshape([batch, queries, heads, points, 2])
                .permute([0, 2, 1, 3, 4])
                .reshape([batch * heads, queries, points, 2]);
            let sampled = value_l.grid_sample_2d(grid_l, GridSampleOptions::default());
            let weight_l = weights
                .clone()
                .narrow(3, level, 1)
                .reshape([batch, queries, heads, points])
                .permute([0, 2, 1, 3])
                .reshape([batch * heads, 1, queries, points]);
            let mixed = (sampled * weight_l).sum_dim(3);
            output = Some(match output {
                Some(acc) => acc + mixed,
                None => mixed,
            });
        }
        let output = output
            .expect("at least one level")
            .reshape([batch, heads * d_head, queries])
            .swap_dims(1, 2);
        identity + self.output_proj.forward(output)
    }
}
