//! `GroundingDinoTransformerDecoder` with iterative box refinement, and the
//! box regression branches of `GroundingDINOHead`.

use burn::module::Module;
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{relu, sigmoid};
use burn::tensor::{Device, Tensor};

use super::attention::{Ffn, MultiheadAttention};
use super::msda::MsDeformAttn;
use super::position::box_sine;

/// `inverse_sigmoid` from `mmdet/models/layers/transformer/utils.py`.
pub fn inverse_sigmoid(x: Tensor<3>, eps: f32) -> Tensor<3> {
    let x = x.clamp(0.0, 1.0);
    let x1 = x.clone().clamp_min(eps);
    let x2 = (x.neg() + 1.0).clamp_min(eps);
    (x1 / x2).log()
}

/// One `reg_branches` entry: `Linear, ReLU, Linear, ReLU, Linear`. The
/// checkpoint indexes the linears `0`, `2`, `4`; they are `fc1` to `fc3` here.
#[derive(Module, Debug)]
pub struct RegBranch {
    fc1: Linear,
    fc2: Linear,
    fc3: Linear,
}

impl RegBranch {
    fn new(dim: usize, device: &Device) -> Self {
        Self {
            fc1: LinearConfig::new(dim, dim).init(device),
            fc2: LinearConfig::new(dim, dim).init(device),
            fc3: LinearConfig::new(dim, 4).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        self.fc3.forward(relu(self.fc2.forward(relu(self.fc1.forward(x)))))
    }
}

/// `GroundingDINOHead` weights: seven box branches, one per decoder layer and
/// one for the encoder proposals. The class branch is a dot product with the
/// text and has no weights.
#[derive(Module, Debug)]
pub struct BboxHead {
    reg_branches: Vec<RegBranch>,
}

impl BboxHead {
    pub fn new(device: &Device) -> Self {
        Self { reg_branches: (0..7).map(|_| RegBranch::new(256, device)).collect() }
    }

    pub fn reg(&self, layer: usize) -> &RegBranch {
        &self.reg_branches[layer]
    }
}

/// `ContrastiveEmbed` without scale or bias: `[batch, queries, text tokens]`.
pub fn contrastive(visual: Tensor<3>, text: Tensor<3>) -> Tensor<3> {
    visual.matmul(text.swap_dims(1, 2))
}

/// mmdet `MLP` with ReLU between layers.
#[derive(Module, Debug)]
pub struct Mlp {
    layers: Vec<Linear>,
}

impl Mlp {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let last = self.layers.len() - 1;
        let mut x = x;
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(x);
            if i < last {
                x = relu(x);
            }
        }
        x
    }
}

#[derive(Module, Debug)]
pub struct DecoderLayer {
    self_attn: MultiheadAttention,
    cross_attn_text: MultiheadAttention,
    cross_attn: MsDeformAttn,
    ffn: Ffn,
    norms: Vec<LayerNorm>,
}

/// What every decoder layer reads besides the queries.
pub struct DecoderMemory<'a> {
    pub memory: Tensor<3>,
    /// `[1, tokens, 1]`, `0` on padding.
    pub value_keep: Option<Tensor<3>>,
    pub memory_text: Tensor<3>,
    /// `[1, 1, 1, text tokens]`, `-inf` on padding tokens.
    pub text_mask: Option<Tensor<4>>,
    pub shapes: &'a [[usize; 2]],
    /// `(w, h)` per level.
    pub valid_ratios: &'a [[f32; 2]],
}

/// Normalized output of every layer, and the boxes entering every layer plus
/// the last refined boxes.
pub struct DecoderOutput {
    pub hidden: Vec<Tensor<3>>,
    pub references: Vec<Tensor<3>>,
}

#[derive(Module, Debug)]
pub struct GroundingDecoder {
    layers: Vec<DecoderLayer>,
    ref_point_head: Mlp,
    norm: LayerNorm,
}

impl GroundingDecoder {
    pub fn new(device: &Device) -> Self {
        let dim = 256;
        Self {
            layers: (0..6)
                .map(|_| DecoderLayer {
                    self_attn: MultiheadAttention::new(dim, 8, device),
                    cross_attn_text: MultiheadAttention::new(dim, 8, device),
                    cross_attn: MsDeformAttn::new(dim, 8, 4, 4, device),
                    ffn: Ffn::new(dim, 2048, device),
                    norms: (0..4).map(|_| LayerNormConfig::new(dim).init(device)).collect(),
                })
                .collect(),
            ref_point_head: Mlp {
                layers: vec![
                    LinearConfig::new(2 * dim, dim).init(device),
                    LinearConfig::new(dim, dim).init(device),
                ],
            },
            norm: LayerNormConfig::new(dim).init(device),
        }
    }

    /// `query` is `[1, queries, 256]`; `reference` is `[1, queries, 4]` boxes in `[0, 1]`.
    pub fn forward(
        &self,
        query: Tensor<3>,
        reference: Tensor<3>,
        memory: &DecoderMemory<'_>,
        head: &BboxHead,
    ) -> DecoderOutput {
        let device = query.device();
        let levels = memory.valid_ratios.len();
        let ratios: Vec<f32> =
            memory.valid_ratios.iter().flat_map(|&[w, h]| [w, h, w, h]).collect();
        let ratios = Tensor::<4>::from_data(
            burn::tensor::TensorData::new(ratios, [1, 1, levels, 4]),
            &device,
        );
        let mut query = query;
        let mut reference = reference;
        let mut hidden = Vec::with_capacity(self.layers.len());
        let mut references = vec![reference.clone()];
        for (index, layer) in self.layers.iter().enumerate() {
            let [batch, queries, _] = reference.dims();
            let reference_input = reference.clone().unsqueeze_dim::<4>(2) * ratios.clone();
            let sine =
                box_sine(reference_input.clone().narrow(2, 0, 1).reshape([batch, queries, 4]));
            let query_pos = self.ref_point_head.forward(sine);

            let q = layer.self_attn.forward(
                query.clone(),
                Some(query_pos.clone()),
                query.clone(),
                Some(query_pos.clone()),
                query,
                None,
            );
            let q = layer.norms[0].forward(q);
            let q = layer.cross_attn_text.forward(
                q,
                Some(query_pos.clone()),
                memory.memory_text.clone(),
                None,
                memory.memory_text.clone(),
                memory.text_mask.clone(),
            );
            let q = layer.norms[1].forward(q);
            let q = layer.cross_attn.forward(
                q,
                Some(query_pos),
                memory.memory.clone(),
                memory.value_keep.clone(),
                reference_input,
                memory.shapes,
            );
            let q = layer.norms[2].forward(q);
            query = layer.norms[3].forward(layer.ffn.forward(q));

            let refined =
                sigmoid(head.reg(index).forward(query.clone()) + inverse_sigmoid(reference, 1e-3));
            hidden.push(self.norm.forward(query.clone()));
            references.push(refined.clone());
            reference = refined;
        }
        DecoderOutput { hidden, references }
    }
}
