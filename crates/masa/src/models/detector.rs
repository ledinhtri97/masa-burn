//! Grounding DINO Swin-B as MASA runs it: the detector half of
//! `gdino_masa.pth`, everything under `detector.`.
//!
//! The stages are public so each can be checked against upstream on its own:
//! [`GroundingDino::neck`], [`GroundingDino::encode_text`],
//! [`GroundingDino::encoder_inputs`], [`GroundingDino::encode`],
//! [`GroundingDino::decode`], [`GroundingDino::predict`].
//! [`GroundingDino::detect`] runs all of them on one prepared frame.

use std::path::Path;

use burn::module::{Module, Param};
use burn::nn::{Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::store::{ApplyResult, ModuleSnapshot, PytorchStore};
use burn::tensor::activation::sigmoid;
use burn::tensor::{Device, Int, Tensor, TensorData};

use super::attention::{key_mask, pair_mask};
use super::bert::{Bert, BertConfig};
use super::decoder::{
    contrastive, inverse_sigmoid, BboxHead, DecoderMemory, DecoderOutput, GroundingDecoder,
};
use super::encoder::{GroundingEncoder, ImageTokens, TextTokens};
use super::neck::ChannelMapper;
use super::position::{encoder_reference, image_sine, level_padding, text_sine, valid_size};
use super::swin::{Swin, SwinConfig};
use crate::tokenizer::Prompt;

const EMBED: usize = 256;
const QUERIES: usize = 900;
/// `test_cfg=dict(max_per_img=300)`.
const MAX_PER_IMAGE: usize = 300;
/// Encoder proposals outside `(0.01, 0.99)` are not selected.
const PROPOSAL_MARGIN: f32 = 0.01;

/// The geometry of one prepared frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageMeta {
    /// `(h, w)` of the padded network input.
    pub padded: [usize; 2],
    /// `(h, w)` of the resized image inside the padding.
    pub content: [usize; 2],
    /// `(w, h)` of resized over source size, as mmcv's `scale_factor`.
    pub scale: [f32; 2],
}

/// Text tokens after BERT and `text_feat_map`, or after the encoder.
#[derive(Debug, Clone)]
pub struct TextFeatures {
    /// BERT's last hidden state, `[1, length, 768]`.
    pub hidden: Tensor<3>,
    /// `[1, length, 256]`.
    pub embedded: Tensor<3>,
    pub position_ids: Vec<i64>,
    pub self_attention_mask: Vec<bool>,
    pub positive_tokens: Vec<Vec<usize>>,
}

impl TextFeatures {
    pub fn len(&self) -> usize {
        self.position_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.position_ids.is_empty()
    }
}

/// Flattened image tokens of the four levels and their geometry.
#[derive(Debug, Clone)]
pub struct EncoderInputs {
    pub feat: Tensor<3>,
    /// Sine encoding plus `level_embed`, `[1, tokens, 256]`.
    pub query_pos: Tensor<3>,
    /// `true` on padded tokens.
    pub padding: Vec<bool>,
    pub shapes: Vec<[usize; 2]>,
    /// `(w, h)` per level.
    pub valid_ratios: Vec<[f32; 2]>,
    reference: Tensor<4>,
}

/// One box in source pixels, `x0 y0 x1 y1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Detected {
    pub bbox: [f32; 4],
    pub score: f32,
    /// Index into [`Prompt::entities`].
    pub label: usize,
}

#[derive(Module, Debug)]
pub struct GroundingDino {
    backbone: Swin,
    neck: ChannelMapper,
    language_model: Bert,
    text_feat_map: Linear,
    level_embed: Param<Tensor<2>>,
    encoder: GroundingEncoder,
    memory_trans_fc: Linear,
    memory_trans_norm: LayerNorm,
    query_embedding: Embedding,
    decoder: GroundingDecoder,
    bbox_head: BboxHead,
}

impl GroundingDino {
    /// Allocates the network with placeholder weights. Load before use.
    pub fn new(device: &Device) -> Self {
        Self {
            backbone: Swin::new(SwinConfig::swin_b(), device),
            neck: ChannelMapper::new(&[256, 512, 1024], EMBED, device),
            language_model: Bert::new(BertConfig::base(), device),
            text_feat_map: LinearConfig::new(768, EMBED).init(device),
            level_embed: Param::from_tensor(Tensor::zeros([4, EMBED], device)),
            encoder: GroundingEncoder::new(device),
            memory_trans_fc: LinearConfig::new(EMBED, EMBED).init(device),
            memory_trans_norm: LayerNormConfig::new(EMBED).init(device),
            query_embedding: EmbeddingConfig::new(QUERIES, EMBED).init(device),
            decoder: GroundingDecoder::new(device),
            bbox_head: BboxHead::new(device),
        }
    }

    /// Copy every `detector.*` tensor from `gdino_masa.pth` by name. The MASA
    /// adapter and heads come back in `unused`.
    pub fn load_masa(&mut self, path: impl AsRef<Path>) -> Result<ApplyResult, String> {
        let mut store = PytorchStore::from_file(path.as_ref())
            .with_top_level_key("state_dict")
            .with_key_remapping(
                r"^detector\.language_model\.language_backbone\.body\.model\.",
                "language_model.",
            )
            .with_key_remapping(r"^detector\.", "")
            .with_key_remapping(r"\.ffn\.layers\.0\.0\.", ".ffn.fc1.")
            .with_key_remapping(r"\.ffn\.layers\.1\.", ".ffn.fc2.")
            .with_key_remapping(r"\.attention\.self\.", ".attention.self_attn.")
            .with_key_remapping(r"\.LayerNorm\.", ".layer_norm.")
            .with_key_remapping(
                r"^bbox_head\.reg_branches\.(\d+)\.0\.",
                "bbox_head.reg_branches.${1}.fc1.",
            )
            .with_key_remapping(
                r"^bbox_head\.reg_branches\.(\d+)\.2\.",
                "bbox_head.reg_branches.${1}.fc2.",
            )
            .with_key_remapping(
                r"^bbox_head\.reg_branches\.(\d+)\.4\.",
                "bbox_head.reg_branches.${1}.fc3.",
            )
            .allow_partial(true)
            .validate(false)
            .map_indices_contiguous(false);
        self.load_from(&mut store).map_err(|err| err.to_string())
    }

    pub fn backbone(&self, image: Tensor<4>) -> Vec<Tensor<4>> {
        self.backbone.forward(image)
    }

    pub fn neck(&self, feats: Vec<Tensor<4>>) -> Vec<Tensor<4>> {
        self.neck.forward(feats)
    }

    /// BERT with per-phrase attention, then `text_feat_map`.
    pub fn encode_text(&self, prompt: &Prompt) -> TextFeatures {
        let device = self.level_embed.val().device();
        let length = prompt.len();
        let ids = Tensor::<2, Int>::from_data(
            TensorData::new(prompt.input_ids.clone(), [1, length]),
            &device,
        );
        let positions = Tensor::<2, Int>::from_data(
            TensorData::new(prompt.position_ids.clone(), [1, length]),
            &device,
        );
        let mask = pair_mask(&prompt.self_attention_mask, length, length, &device);
        let hidden = self.language_model.forward(ids, positions, mask);
        let embedded = self.text_feat_map.forward(hidden.clone());
        TextFeatures {
            hidden,
            embedded,
            position_ids: prompt.position_ids.clone(),
            self_attention_mask: prompt.self_attention_mask.clone(),
            positive_tokens: prompt.positive_tokens.clone(),
        }
    }

    /// Text features of `prompt` with `embedded` supplied, for checking one
    /// stage against upstream tensors.
    pub fn text_from(&self, prompt: &Prompt, embedded: Tensor<3>) -> TextFeatures {
        TextFeatures {
            hidden: embedded.clone(),
            embedded,
            position_ids: prompt.position_ids.clone(),
            self_attention_mask: prompt.self_attention_mask.clone(),
            positive_tokens: prompt.positive_tokens.clone(),
        }
    }

    /// `DeformableDETR.pre_transformer`: flatten the levels, add position and
    /// level encodings, and mark padding.
    pub fn encoder_inputs(&self, feats: &[Tensor<4>], meta: &ImageMeta) -> EncoderInputs {
        let device = feats[0].device();
        let level_embed = self.level_embed.val();
        let mut flat = Vec::with_capacity(feats.len());
        let mut pos = Vec::with_capacity(feats.len());
        let mut padding = Vec::new();
        let mut shapes = Vec::with_capacity(feats.len());
        let mut valid_ratios = Vec::with_capacity(feats.len());
        for (level, feat) in feats.iter().enumerate() {
            let [batch, channels, h, w] = feat.dims();
            let mask = level_padding(meta.padded, meta.content, [h, w]);
            let [valid_w, valid_h] = valid_size(&mask, [h, w]);
            valid_ratios.push([valid_w as f32 / w as f32, valid_h as f32 / h as f32]);
            let sine = Tensor::<3>::from_data(
                TensorData::new(image_sine(&mask, [h, w]), [1, h * w, channels]),
                &device,
            );
            let embed = level_embed.clone().narrow(0, level, 1).unsqueeze::<3>();
            pos.push(sine + embed);
            flat.push(feat.clone().reshape([batch, channels, h * w]).swap_dims(1, 2));
            padding.extend(mask);
            shapes.push([h, w]);
        }
        let reference = encoder_reference(&shapes, &valid_ratios, &device);
        EncoderInputs {
            feat: Tensor::cat(flat, 1),
            query_pos: Tensor::cat(pos, 1),
            padding,
            shapes,
            valid_ratios,
            reference,
        }
    }

    fn value_keep(&self, padding: &[bool], device: &Device) -> Option<Tensor<3>> {
        padding.iter().any(|p| *p).then(|| {
            let keep: Vec<f32> = padding.iter().map(|&p| if p { 0.0 } else { 1.0 }).collect();
            Tensor::<3>::from_data(TensorData::new(keep, [1, padding.len(), 1]), device)
        })
    }

    /// The encoder: image memory and text memory.
    pub fn encode(&self, inputs: &EncoderInputs, text: &TextFeatures) -> (Tensor<3>, Tensor<3>) {
        let device = inputs.feat.device();
        let length = text.len();
        let keep: Vec<bool> = inputs.padding.iter().map(|p| !p).collect();
        let image = ImageTokens {
            feat: inputs.feat.clone(),
            pos: inputs.query_pos.clone(),
            padding_mask: inputs.padding.iter().any(|p| *p).then(|| key_mask(&keep, &device)),
            value_keep: self.value_keep(&inputs.padding, &device),
            reference: inputs.reference.clone(),
            shapes: &inputs.shapes,
        };
        let text = TextTokens {
            feat: text.embedded.clone(),
            pos: Tensor::<3>::from_data(
                TensorData::new(text_sine(&text.position_ids), [1, length, EMBED]),
                &device,
            ),
            self_mask: pair_mask(&text.self_attention_mask, length, length, &device),
        };
        self.encoder.forward(&image, text)
    }

    /// `pre_decoder` (proposals from the encoder memory, top 900 by text
    /// score) and the decoder. `text.embedded` is the encoder's text memory.
    pub fn decode(
        &self,
        inputs: &EncoderInputs,
        memory: Tensor<3>,
        text: &TextFeatures,
    ) -> DecoderOutput {
        let device = memory.device();
        let (proposals, usable) = proposals(&inputs.shapes, &inputs.padding);
        let tokens = usable.len();
        let usable_mask: Vec<f32> = usable.iter().map(|&u| if u { 1.0 } else { 0.0 }).collect();
        let usable_mask =
            Tensor::<3>::from_data(TensorData::new(usable_mask, [1, tokens, 1]), &device);
        let output_memory = self
            .memory_trans_norm
            .forward(self.memory_trans_fc.forward(memory.clone() * usable_mask));
        let scores = contrastive(output_memory.clone(), text.embedded.clone()).max_dim(2);
        let scores = super::to_host(scores);
        let top = top_k(&scores, QUERIES);
        let index = Tensor::<1, Int>::from_data(
            TensorData::new(top.iter().map(|&i| i as i64).collect::<Vec<_>>(), [top.len()]),
            &device,
        );
        let picked: Vec<f32> =
            top.iter().flat_map(|&i| proposals[i * 4..i * 4 + 4].to_vec()).collect();
        let picked = Tensor::<3>::from_data(TensorData::new(picked, [1, top.len(), 4]), &device);
        let coords = self.bbox_head.reg(6).forward(output_memory.select(1, index)) + picked;
        let reference = sigmoid(coords);
        let query = self.query_embedding.weight.val().unsqueeze::<3>();
        let memory = DecoderMemory {
            memory,
            value_keep: self.value_keep(&inputs.padding, &device),
            memory_text: text.embedded.clone(),
            text_mask: None,
            shapes: &inputs.shapes,
            valid_ratios: &inputs.valid_ratios,
        };
        self.decoder.forward(query, reference, &memory, &self.bbox_head)
    }

    /// `GroundingDINOHead.predict` on the last decoder layer: `hidden` is that
    /// layer's normalized output and `reference` the boxes that entered it.
    pub fn predict(
        &self,
        hidden: Tensor<3>,
        reference: Tensor<3>,
        text: &TextFeatures,
        meta: &ImageMeta,
    ) -> Vec<Detected> {
        let layer = 5;
        let logits = contrastive(hidden.clone(), text.embedded.clone());
        let boxes =
            sigmoid(self.bbox_head.reg(layer).forward(hidden) + inverse_sigmoid(reference, 1e-5));
        let [_, queries, length] = logits.dims();
        let probs = super::to_host(sigmoid(logits));
        let boxes = super::to_host(boxes);
        let labels = text.positive_tokens.len();
        let mut scores = vec![0.0_f32; queries * labels];
        for q in 0..queries {
            for (label, tokens) in text.positive_tokens.iter().enumerate() {
                if tokens.is_empty() {
                    continue;
                }
                let sum: f32 = tokens.iter().map(|&t| probs[q * length + t]).sum();
                scores[q * labels + label] = sum / tokens.len() as f32;
            }
        }
        let [img_h, img_w] = meta.content;
        let (img_w, img_h) = (img_w as f32, img_h as f32);
        top_k(&scores, MAX_PER_IMAGE.min(scores.len()))
            .into_iter()
            .map(|flat| {
                let q = flat / labels;
                let [cx, cy, w, h] =
                    [boxes[q * 4], boxes[q * 4 + 1], boxes[q * 4 + 2], boxes[q * 4 + 3]];
                let x0 = ((cx - 0.5 * w) * img_w).clamp(0.0, img_w) / meta.scale[0];
                let y0 = ((cy - 0.5 * h) * img_h).clamp(0.0, img_h) / meta.scale[1];
                let x1 = ((cx + 0.5 * w) * img_w).clamp(0.0, img_w) / meta.scale[0];
                let y1 = ((cy + 0.5 * h) * img_h).clamp(0.0, img_h) / meta.scale[1];
                Detected { bbox: [x0, y0, x1, y1], score: scores[flat], label: flat % labels }
            })
            .collect()
    }

    /// Every stage on one prepared frame.
    pub fn detect(&self, frame: &crate::PreparedFrame, prompt: &Prompt) -> Vec<Detected> {
        let text = self.encode_text(prompt);
        self.detect_with_text(frame, &text)
    }

    /// [`GroundingDino::detect`] with text features already computed, as
    /// upstream reuses them while the prompt does not change.
    pub fn detect_with_text(
        &self,
        frame: &crate::PreparedFrame,
        text: &TextFeatures,
    ) -> Vec<Detected> {
        let feats = self.backbone(self.image(frame));
        self.detect_from_backbone(feats, &frame.meta(), text)
    }

    /// The prepared frame as a `[1, 3, H, W]` tensor on this model's device.
    pub fn image(&self, frame: &crate::PreparedFrame) -> Tensor<4> {
        Tensor::<4>::from_data(
            TensorData::new(frame.chw.clone(), [1, 3, frame.height as usize, frame.width as usize]),
            &self.level_embed.val().device(),
        )
    }

    /// Everything after Swin-B, so the backbone output can also feed the MASA adapter.
    pub fn detect_from_backbone(
        &self,
        backbone: Vec<Tensor<4>>,
        meta: &ImageMeta,
        text: &TextFeatures,
    ) -> Vec<Detected> {
        let meta = *meta;
        let feats = self.neck(backbone);
        let inputs = self.encoder_inputs(&feats, &meta);
        drop(feats);
        let (memory, memory_text) = self.encode(&inputs, text);
        let text = TextFeatures { embedded: memory_text, ..text.clone() };
        let decoded = self.decode(&inputs, memory, &text);
        let last = decoded.hidden.len() - 1;
        self.predict(decoded.hidden[last].clone(), decoded.references[last].clone(), &text, &meta)
    }
}

/// `gen_encoder_output_proposals`: one box per token in logit space, and
/// whether the token may be selected (not padding, box inside the margin).
fn proposals(shapes: &[[usize; 2]], padding: &[bool]) -> (Vec<f32>, Vec<bool>) {
    let tokens: usize = shapes.iter().map(|[h, w]| h * w).sum();
    let mut boxes = Vec::with_capacity(tokens * 4);
    let mut usable = Vec::with_capacity(tokens);
    let mut start = 0;
    for (level, &[h, w]) in shapes.iter().enumerate() {
        let mask = &padding[start..start + h * w];
        let [valid_w, valid_h] = valid_size(mask, [h, w]);
        let size = 0.05 * 2.0_f32.powi(level as i32);
        for y in 0..h {
            for x in 0..w {
                let p = [
                    (x as f32 + 0.5) / valid_w as f32,
                    (y as f32 + 0.5) / valid_h as f32,
                    size,
                    size,
                ];
                let inside = p.iter().all(|&v| v > PROPOSAL_MARGIN && v < 1.0 - PROPOSAL_MARGIN);
                let ok = inside && !mask[y * w + x];
                usable.push(ok);
                for v in p {
                    boxes.push(if ok { (v / (1.0 - v)).ln() } else { f32::INFINITY });
                }
            }
        }
        start += h * w;
    }
    (boxes, usable)
}

/// Indices of the `k` largest values, largest first.
fn top_k(values: &[f32], k: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    order.truncate(k);
    order
}
