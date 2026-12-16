//! Attention and feed-forward blocks with the checkpoint's field names.
//!
//! [`MultiheadAttention`] is mmcv's wrapper around `torch.nn.MultiheadAttention`
//! (`attn.in_proj_weight`, `attn.out_proj`). [`Ffn`] is mmcv's `FFN` with two
//! linears and ReLU; the checkpoint calls them `ffn.layers.0.0` and
//! `ffn.layers.1`, remapped to `ffn.fc1` and `ffn.fc2` on load.

use burn::module::{Module, Param};
use burn::nn::{Linear, LinearConfig};
use burn::tensor::activation::{relu, softmax};
use burn::tensor::{Device, Tensor, TensorData};

/// `torch.nn.MultiheadAttention` with one packed input projection.
#[derive(Module, Debug)]
pub struct TorchMha {
    in_proj_weight: Param<Tensor<2>>,
    in_proj_bias: Param<Tensor<1>>,
    out_proj: Linear,
    #[module(skip)]
    heads: usize,
}

impl TorchMha {
    pub fn new(dim: usize, heads: usize, device: &Device) -> Self {
        Self {
            in_proj_weight: Param::from_tensor(Tensor::zeros([3 * dim, dim], device)),
            in_proj_bias: Param::from_tensor(Tensor::zeros([3 * dim], device)),
            out_proj: LinearConfig::new(dim, dim).init(device),
            heads,
        }
    }

    /// `mask` is added to the scores and broadcasts to `[batch, heads, Lq, Lk]`.
    pub fn forward(
        &self,
        query: Tensor<3>,
        key: Tensor<3>,
        value: Tensor<3>,
        mask: Option<Tensor<4>>,
    ) -> Tensor<3> {
        let [batch, length, dim] = query.dims();
        let weight = self.in_proj_weight.val();
        let bias = self.in_proj_bias.val();
        let project = |x: Tensor<3>, part: usize| {
            let w = weight.clone().narrow(0, part * dim, dim).transpose().unsqueeze::<3>();
            let b = bias.clone().narrow(0, part * dim, dim).unsqueeze::<3>();
            split_heads(x.matmul(w) + b, self.heads)
        };
        let d_head = dim / self.heads;
        let q = project(query, 0) * (d_head as f32).powf(-0.5);
        let k = project(key, 1);
        let v = project(value, 2);
        let mut scores = q.matmul(k.swap_dims(2, 3));
        if let Some(mask) = mask {
            scores = scores + mask;
        }
        let mixed = softmax(scores, 3).matmul(v);
        self.out_proj.forward(mixed.swap_dims(1, 2).reshape([batch, length, dim]))
    }
}

/// `[batch, length, heads * d]` to `[batch, heads, length, d]`.
pub fn split_heads(x: Tensor<3>, heads: usize) -> Tensor<4> {
    let [batch, length, dim] = x.dims();
    x.reshape([batch, length, heads, dim / heads]).swap_dims(1, 2)
}

/// mmcv `MultiheadAttention`: positions are added to the query and the key,
/// not the value, and the result is added back to the query.
#[derive(Module, Debug)]
pub struct MultiheadAttention {
    attn: TorchMha,
}

impl MultiheadAttention {
    pub fn new(dim: usize, heads: usize, device: &Device) -> Self {
        Self { attn: TorchMha::new(dim, heads, device) }
    }

    pub fn forward(
        &self,
        query: Tensor<3>,
        query_pos: Option<Tensor<3>>,
        key: Tensor<3>,
        key_pos: Option<Tensor<3>>,
        value: Tensor<3>,
        mask: Option<Tensor<4>>,
    ) -> Tensor<3> {
        let q = match query_pos {
            Some(pos) => query.clone() + pos,
            None => query.clone(),
        };
        let k = match key_pos {
            Some(pos) => key + pos,
            None => key,
        };
        query + self.attn.forward(q, k, value, mask)
    }
}

/// mmcv `FFN`: `x + fc2(relu(fc1(x)))`.
#[derive(Module, Debug)]
pub struct Ffn {
    fc1: Linear,
    fc2: Linear,
}

impl Ffn {
    pub fn new(dim: usize, hidden: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(dim, hidden).init(device),
            fc2: LinearConfig::new(hidden, dim).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        x.clone() + self.fc2.forward(relu(self.fc1.forward(x)))
    }
}

/// An additive key mask `[1, 1, 1, len]`: `-inf` where `keep` is false.
pub fn key_mask(keep: &[bool], device: &Device) -> Tensor<4> {
    let values: Vec<f32> = keep.iter().map(|&k| if k { 0.0 } else { f32::NEG_INFINITY }).collect();
    Tensor::<4>::from_data(TensorData::new(values, [1, 1, 1, keep.len()]), device)
}

/// An additive mask `[1, 1, rows, cols]` from a row-major `allowed` grid.
pub fn pair_mask(allowed: &[bool], rows: usize, cols: usize, device: &Device) -> Tensor<4> {
    let values: Vec<f32> =
        allowed.iter().map(|&a| if a { 0.0 } else { f32::NEG_INFINITY }).collect();
    Tensor::<4>::from_data(TensorData::new(values, [1, 1, rows, cols]), device)
}
