//! BERT text tower, as Hugging Face `BertModel` without the pooler.
//!
//! Field paths are the checkpoint keys under
//! `detector.language_model.language_backbone.body.model.`, except
//! `attention.self` and `LayerNorm`, which are `attention.self_attn` and
//! `layer_norm` here. [`BertConfig::base`] is `bert-base-uncased`.

use burn::module::Module;
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::{gelu, softmax};
use burn::tensor::{Device, Int, Tensor};

use super::attention::split_heads;

/// `layer_norm_eps` of `bert-base-uncased`.
const LAYER_NORM_EPS: f64 = 1e-12;

#[derive(Clone, Debug)]
pub struct BertConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub intermediate: usize,
    pub vocab: usize,
    pub max_position: usize,
}

impl BertConfig {
    pub fn base() -> Self {
        Self {
            hidden: 768,
            layers: 12,
            heads: 12,
            intermediate: 3072,
            vocab: 30522,
            max_position: 512,
        }
    }

    pub fn tiny() -> Self {
        Self { hidden: 16, layers: 1, heads: 2, intermediate: 32, vocab: 32, max_position: 16 }
    }
}

fn layer_norm(dim: usize, device: &Device) -> LayerNorm {
    LayerNormConfig::new(dim).with_epsilon(LAYER_NORM_EPS).init(device)
}

#[derive(Module, Debug)]
pub struct BertEmbeddings {
    word_embeddings: Embedding,
    position_embeddings: Embedding,
    token_type_embeddings: Embedding,
    layer_norm: LayerNorm,
}

#[derive(Module, Debug)]
pub struct BertSelfAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    #[module(skip)]
    heads: usize,
}

/// A dense layer, a residual, then LayerNorm.
#[derive(Module, Debug)]
pub struct BertOutput {
    dense: Linear,
    layer_norm: LayerNorm,
}

impl BertOutput {
    fn new(input: usize, hidden: usize, device: &Device) -> Self {
        Self {
            dense: LinearConfig::new(input, hidden).init(device),
            layer_norm: layer_norm(hidden, device),
        }
    }

    fn forward(&self, x: Tensor<3>, residual: Tensor<3>) -> Tensor<3> {
        self.layer_norm.forward(self.dense.forward(x) + residual)
    }
}

#[derive(Module, Debug)]
pub struct BertAttention {
    self_attn: BertSelfAttention,
    output: BertOutput,
}

#[derive(Module, Debug)]
pub struct BertIntermediate {
    dense: Linear,
}

#[derive(Module, Debug)]
pub struct BertLayer {
    attention: BertAttention,
    intermediate: BertIntermediate,
    output: BertOutput,
}

impl BertLayer {
    fn new(config: &BertConfig, device: &Device) -> Self {
        let h = config.hidden;
        Self {
            attention: BertAttention {
                self_attn: BertSelfAttention {
                    query: LinearConfig::new(h, h).init(device),
                    key: LinearConfig::new(h, h).init(device),
                    value: LinearConfig::new(h, h).init(device),
                    heads: config.heads,
                },
                output: BertOutput::new(h, h, device),
            },
            intermediate: BertIntermediate {
                dense: LinearConfig::new(h, config.intermediate).init(device),
            },
            output: BertOutput::new(config.intermediate, h, device),
        }
    }

    fn forward(&self, x: Tensor<3>, mask: Tensor<4>) -> Tensor<3> {
        let [batch, length, dim] = x.dims();
        let attn = &self.attention.self_attn;
        let d_head = dim / attn.heads;
        let q = split_heads(attn.query.forward(x.clone()), attn.heads);
        let k = split_heads(attn.key.forward(x.clone()), attn.heads);
        let v = split_heads(attn.value.forward(x.clone()), attn.heads);
        let scores = q.matmul(k.swap_dims(2, 3)) / (d_head as f32).sqrt() + mask;
        let context = softmax(scores, 3).matmul(v).swap_dims(1, 2).reshape([batch, length, dim]);
        let x = self.attention.output.forward(context, x);
        let hidden = gelu(self.intermediate.dense.forward(x.clone()));
        self.output.forward(hidden, x)
    }
}

#[derive(Module, Debug)]
pub struct BertEncoder {
    layer: Vec<BertLayer>,
}

#[derive(Module, Debug)]
pub struct Bert {
    embeddings: BertEmbeddings,
    encoder: BertEncoder,
}

impl Bert {
    pub fn new(config: BertConfig, device: &Device) -> Self {
        Self {
            embeddings: BertEmbeddings {
                word_embeddings: EmbeddingConfig::new(config.vocab, config.hidden).init(device),
                position_embeddings: EmbeddingConfig::new(config.max_position, config.hidden)
                    .init(device),
                token_type_embeddings: EmbeddingConfig::new(2, config.hidden).init(device),
                layer_norm: layer_norm(config.hidden, device),
            },
            encoder: BertEncoder {
                layer: (0..config.layers).map(|_| BertLayer::new(&config, device)).collect(),
            },
        }
    }

    /// The last hidden state. `ids` and `positions` are `[batch, length]`.
    /// `mask` is added to the attention scores, `[batch or 1, 1, length, length]`.
    pub fn forward(
        &self,
        ids: Tensor<2, Int>,
        positions: Tensor<2, Int>,
        mask: Tensor<4>,
    ) -> Tensor<3> {
        let types = Tensor::<2, Int>::zeros(ids.dims(), &ids.device());
        let e = &self.embeddings;
        let mut x = e.layer_norm.forward(
            e.word_embeddings.forward(ids)
                + e.position_embeddings.forward(positions)
                + e.token_type_embeddings.forward(types),
        );
        for layer in &self.encoder.layer {
            x = layer.forward(x, mask.clone());
        }
        x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;

    #[test]
    fn a_tiny_bert_encodes_two_tokens() {
        let device = Device::flex();
        let bert = Bert::new(BertConfig::tiny(), &device);
        let ids = Tensor::<2, Int>::from_data(TensorData::new(vec![1_i64, 2], [1, 2]), &device);
        let positions =
            Tensor::<2, Int>::from_data(TensorData::new(vec![0_i64, 1], [1, 2]), &device);
        let out = bert.forward(ids, positions, Tensor::zeros([1, 1, 2, 2], &device));
        assert_eq!(out.dims(), [1, 2, 16]);
    }
}
