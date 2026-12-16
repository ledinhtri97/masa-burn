//! `GroundingDinoTransformerEncoder`: six rounds of image–text fusion, text
//! self-attention, and deformable self-attention over the image tokens.

use burn::module::{Module, Param};
use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::tensor::activation::softmax;
use burn::tensor::{Device, Tensor};

use super::attention::{split_heads, Ffn, MultiheadAttention};
use super::msda::MsDeformAttn;

/// `MAX_CLAMP_VALUE` in `mmdet/models/utils/vlfuse_helper.py`.
const MAX_CLAMP: f32 = 50000.0;

/// `BiMultiHeadAttention`: image tokens attend to text tokens and text tokens
/// attend to image tokens, from one score matrix.
#[derive(Module, Debug)]
pub struct BiAttention {
    v_proj: Linear,
    l_proj: Linear,
    values_v_proj: Linear,
    values_l_proj: Linear,
    out_v_proj: Linear,
    out_l_proj: Linear,
    #[module(skip)]
    heads: usize,
    #[module(skip)]
    embed: usize,
}

impl BiAttention {
    fn new(v_dim: usize, l_dim: usize, embed: usize, heads: usize, device: &Device) -> Self {
        Self {
            v_proj: LinearConfig::new(v_dim, embed).init(device),
            l_proj: LinearConfig::new(l_dim, embed).init(device),
            values_v_proj: LinearConfig::new(v_dim, embed).init(device),
            values_l_proj: LinearConfig::new(l_dim, embed).init(device),
            out_v_proj: LinearConfig::new(embed, v_dim).init(device),
            out_l_proj: LinearConfig::new(embed, l_dim).init(device),
            heads,
            embed,
        }
    }

    /// `image_mask` is `[1, 1, 1, image tokens]`, `-inf` on padding. Upstream
    /// also passes a text mask, but it is filled into a bool tensor and only
    /// adds a constant to every score, which the softmax ignores.
    fn forward(
        &self,
        vision: Tensor<3>,
        lang: Tensor<3>,
        image_mask: Option<Tensor<4>>,
    ) -> (Tensor<3>, Tensor<3>) {
        let [batch, nv, _] = vision.dims();
        let nl = lang.dims()[1];
        let (heads, embed) = (self.heads, self.embed);
        let scale = ((embed / heads) as f32).powf(-0.5);
        let query = split_heads(self.v_proj.forward(vision.clone()) * scale, heads);
        let key = split_heads(self.l_proj.forward(lang.clone()), heads);
        let value_v = split_heads(self.values_v_proj.forward(vision), heads);
        let value_l = split_heads(self.values_l_proj.forward(lang), heads);

        let scores = query.matmul(key.swap_dims(2, 3)).clamp(-MAX_CLAMP, MAX_CLAMP);
        let scores_l = scores.clone().swap_dims(2, 3);
        let mut scores_l = (scores_l.clone() - scores_l.max_dim(3)).clamp(-MAX_CLAMP, MAX_CLAMP);
        if let Some(mask) = image_mask {
            scores_l = scores_l + mask;
        }
        let out_v = softmax(scores, 3).matmul(value_l).swap_dims(1, 2).reshape([batch, nv, embed]);
        let out_l =
            softmax(scores_l, 3).matmul(value_v).swap_dims(1, 2).reshape([batch, nl, embed]);
        (self.out_v_proj.forward(out_v), self.out_l_proj.forward(out_l))
    }
}

/// `SingleScaleBiAttentionBlock`. The residual is added to the normalized
/// features, as upstream does.
#[derive(Module, Debug)]
pub struct FusionLayer {
    gamma_v: Param<Tensor<1>>,
    gamma_l: Param<Tensor<1>>,
    layer_norm_v: LayerNorm,
    layer_norm_l: LayerNorm,
    attn: BiAttention,
}

impl FusionLayer {
    fn new(dim: usize, embed: usize, heads: usize, device: &Device) -> Self {
        Self {
            gamma_v: Param::from_tensor(Tensor::zeros([dim], device)),
            gamma_l: Param::from_tensor(Tensor::zeros([dim], device)),
            layer_norm_v: LayerNormConfig::new(dim).init(device),
            layer_norm_l: LayerNormConfig::new(dim).init(device),
            attn: BiAttention::new(dim, dim, embed, heads, device),
        }
    }

    pub fn forward(
        &self,
        visual: Tensor<3>,
        lang: Tensor<3>,
        image_mask: Option<Tensor<4>>,
    ) -> (Tensor<3>, Tensor<3>) {
        let visual = self.layer_norm_v.forward(visual);
        let lang = self.layer_norm_l.forward(lang);
        let (delta_v, delta_l) = self.attn.forward(visual.clone(), lang.clone(), image_mask);
        (
            visual + self.gamma_v.val().unsqueeze::<3>() * delta_v,
            lang + self.gamma_l.val().unsqueeze::<3>() * delta_l,
        )
    }
}

fn norms(count: usize, dim: usize, device: &Device) -> Vec<LayerNorm> {
    (0..count).map(|_| LayerNormConfig::new(dim).init(device)).collect()
}

/// `DeformableDetrTransformerEncoderLayer`.
#[derive(Module, Debug)]
pub struct DeformableEncoderLayer {
    self_attn: MsDeformAttn,
    ffn: Ffn,
    norms: Vec<LayerNorm>,
}

/// `DetrTransformerEncoderLayer` on the text tokens.
#[derive(Module, Debug)]
pub struct TextEncoderLayer {
    self_attn: MultiheadAttention,
    ffn: Ffn,
    norms: Vec<LayerNorm>,
}

/// The image tokens of every level and what the layers need to read them.
pub struct ImageTokens<'a> {
    pub feat: Tensor<3>,
    pub pos: Tensor<3>,
    /// `[1, 1, 1, tokens]`, `-inf` on padding, for the fusion layer.
    pub padding_mask: Option<Tensor<4>>,
    /// `[1, tokens, 1]`, `0` on padding, for deformable attention values.
    pub value_keep: Option<Tensor<3>>,
    pub reference: Tensor<4>,
    pub shapes: &'a [[usize; 2]],
}

/// Text tokens entering the encoder.
pub struct TextTokens {
    pub feat: Tensor<3>,
    pub pos: Tensor<3>,
    /// `[1, 1, length, length]`, `-inf` across phrases.
    pub self_mask: Tensor<4>,
}

#[derive(Module, Debug)]
pub struct GroundingEncoder {
    layers: Vec<DeformableEncoderLayer>,
    text_layers: Vec<TextEncoderLayer>,
    fusion_layers: Vec<FusionLayer>,
}

impl GroundingEncoder {
    pub fn new(device: &Device) -> Self {
        let dim = 256;
        Self {
            layers: (0..6)
                .map(|_| DeformableEncoderLayer {
                    self_attn: MsDeformAttn::new(dim, 8, 4, 4, device),
                    ffn: Ffn::new(dim, 2048, device),
                    norms: norms(2, dim, device),
                })
                .collect(),
            text_layers: (0..6)
                .map(|_| TextEncoderLayer {
                    self_attn: MultiheadAttention::new(dim, 4, device),
                    ffn: Ffn::new(dim, 1024, device),
                    norms: norms(2, dim, device),
                })
                .collect(),
            fusion_layers: (0..6).map(|_| FusionLayer::new(dim, 1024, 4, device)).collect(),
        }
    }

    /// The image memory and the text memory.
    pub fn forward(&self, image: &ImageTokens<'_>, text: TextTokens) -> (Tensor<3>, Tensor<3>) {
        let mut output = image.feat.clone();
        let mut memory_text = text.feat;
        for ((layer, text_layer), fusion) in
            self.layers.iter().zip(&self.text_layers).zip(&self.fusion_layers)
        {
            let (v, l) = fusion.forward(output, memory_text, image.padding_mask.clone());
            output = v;
            let attended = text_layer.self_attn.forward(
                l.clone(),
                Some(text.pos.clone()),
                l.clone(),
                Some(text.pos.clone()),
                l,
                Some(text.self_mask.clone()),
            );
            let x = text_layer.norms[0].forward(attended);
            memory_text = text_layer.norms[1].forward(text_layer.ffn.forward(x));

            let attended = layer.self_attn.forward(
                output.clone(),
                Some(image.pos.clone()),
                output,
                image.value_keep.clone(),
                image.reference.clone(),
                image.shapes,
            );
            let x = layer.norms[0].forward(attended);
            output = layer.norms[1].forward(layer.ffn.forward(x));
        }
        (output, memory_text)
    }
}
