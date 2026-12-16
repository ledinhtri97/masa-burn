//! MASA-GroundingDINO inference on [Burn](https://burn.dev).
//!
//! The supported detector is Grounding DINO Swin-B with the MASA adapter,
//! checkpoint `gdino_masa.pth`. SAM, Detic, and the ResNet-50 variant are
//! outside this crate. [`Masa::track_frame`] runs Grounding DINO, the MASA
//! adapter and track head, and `MasaTaoTracker`, and returns boxes with ids.

mod config;
mod error;
mod infer;
mod local_paths;
mod models;
mod preprocess;
mod text;
mod tokenizer;

pub use config::{GdinoInference, TaoTrackerConfig};
pub use error::Error;
pub use infer::{Detection, FrameRequest};
pub use local_paths::LocalPaths;
pub use models::bert::{Bert, BertConfig};
pub use models::decoder::DecoderOutput;
pub use models::detector::{Detected, EncoderInputs, GroundingDino, ImageMeta, TextFeatures};
pub use models::gdino::{
    inspect_checkpoint, CheckpointInfo, BERT_NAME, EMBED_CHANNELS, FEATURE_LEVELS, SWIN_DEPTHS,
    SWIN_HEADS, SWIN_WINDOW, TRANSFORMER_LAYERS,
};
pub use models::swin::{Swin, SwinConfig};
pub use models::track_head::MasaTracking;
pub use models::tracker::{Observation, TaoTracker, Tracked};
pub use preprocess::{prepare_bgr, PreparedFrame};
pub use text::clean_label_name;
pub use tokenizer::{Prompt, Tokenizer};

/// Pure-Rust CPU device. The forward pass will take a [`burn::tensor::Device`]
/// once the network exists. CUDA is a Burn feature for that pass, not a second model.
pub fn cpu_device() -> burn::tensor::Device {
    burn::tensor::Device::flex()
}

/// CUDA 0 when this crate is built with `--features cuda`, otherwise Flex.
/// `MASA_DEVICE=cpu` keeps a CUDA build on Flex. This function does not allocate.
pub fn inference_device() -> burn::tensor::Device {
    #[cfg(feature = "cuda")]
    if std::env::var("MASA_DEVICE").map_or(true, |device| device != "cpu") {
        return burn::tensor::Device::cuda(0);
    }
    cpu_device()
}

/// Float type of the network's weights and activations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    F16,
    Bf16,
}

impl Precision {
    fn float_dtype(self) -> burn::tensor::FloatDType {
        match self {
            Precision::F32 => burn::tensor::FloatDType::F32,
            Precision::F16 => burn::tensor::FloatDType::F16,
            Precision::Bf16 => burn::tensor::FloatDType::BF16,
        }
    }
}

/// Make every float tensor created on `device` use `precision`. This must run
/// before any tensor exists on that device; Burn fixes the default on first use.
pub fn set_precision(device: &burn::tensor::Device, precision: Precision) -> Result<(), String> {
    let mut device = device.clone();
    device
        .configure(precision.float_dtype())
        .map_err(|err| format!("cannot use {precision:?} on {device:?}: {err:?}"))
}

/// Cast a loaded module to its device's float type. Checkpoints keep their
/// own float type on load, so an f32 file stays f32 on an F16 device until this runs.
pub fn match_device_precision<M: burn::module::Module>(
    module: M,
    device: &burn::tensor::Device,
) -> M {
    let dtype = device.settings().float_dtype;
    if dtype == burn::tensor::FloatDType::F32 {
        module
    } else {
        module.map(&mut CastFloats(dtype))
    }
}

/// Casts every float parameter, including running statistics.
struct CastFloats(burn::tensor::FloatDType);

impl burn::module::ModuleMapper for CastFloats {
    fn map_float<const D: usize>(
        &mut self,
        param: burn::module::Param<burn::tensor::Tensor<D>>,
    ) -> burn::module::Param<burn::tensor::Tensor<D>> {
        let dtype = self.0;
        param.map(|tensor| tensor.cast(dtype))
    }
}

/// How far a piece of the Grounding DINO stack has been ported.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Progress {
    /// Behavior matches the upstream function it was taken from.
    Ready,
    /// The type exists. The forward pass does not.
    Scaffold,
}

/// One stage of MASA-GroundingDINO.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    TextPrompt,
    TrackerMemory,
    Preprocess,
    SwinBackbone,
    BertEncoder,
    DeformableAttention,
    DeformFusion,
    RoiAlign,
    TrackHead,
    WeightLoad,
    FrameForward,
}

impl Stage {
    pub const ALL: [Stage; 11] = [
        Stage::TextPrompt,
        Stage::TrackerMemory,
        Stage::Preprocess,
        Stage::SwinBackbone,
        Stage::BertEncoder,
        Stage::DeformableAttention,
        Stage::DeformFusion,
        Stage::RoiAlign,
        Stage::TrackHead,
        Stage::WeightLoad,
        Stage::FrameForward,
    ];

    pub fn progress(self) -> Progress {
        match self {
            Stage::TextPrompt
            | Stage::TrackerMemory
            | Stage::Preprocess
            | Stage::SwinBackbone
            | Stage::BertEncoder
            | Stage::DeformableAttention
            | Stage::DeformFusion
            | Stage::RoiAlign
            | Stage::TrackHead
            | Stage::WeightLoad
            | Stage::FrameForward => Progress::Ready,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Stage::TextPrompt => "text prompt",
            Stage::TrackerMemory => "tracker memory",
            Stage::Preprocess => "resize and pad",
            Stage::SwinBackbone => "Swin-B backbone",
            Stage::BertEncoder => "BERT encoder",
            Stage::DeformableAttention => "multi-scale deformable attention",
            Stage::DeformFusion => "deformable fusion",
            Stage::RoiAlign => "RoIAlign",
            Stage::TrackHead => "track head",
            Stage::WeightLoad => "gdino_masa.pth",
            Stage::FrameForward => "frame forward",
        }
    }
}

/// Grounding DINO Swin-B plus the MASA adapter.
///
/// Constructing the value does not load weights and does not allocate the network.
pub struct Masa {
    config: GdinoInference,
    tracker: TaoTracker,
    tokenizer: Tokenizer,
    /// Grounding DINO and the MASA adapter with its track head, after a
    /// name-for-name load. Absent until [`Masa::load_checkpoint`].
    detector: Option<GroundingDino>,
    tracking: Option<MasaTracking>,
    /// Text features of the last prompt, reused while the prompt is the same.
    text: Option<(String, TextFeatures)>,
}

impl Masa {
    /// The inference setup from `configs/masa-gdino/masa_gdino_swinb_inference.py`.
    pub fn grounding_dino_swinb() -> Self {
        Self {
            config: GdinoInference::swin_b(),
            tracker: TaoTracker::new(TaoTrackerConfig::grounding_dino_swinb()),
            tokenizer: Tokenizer::bert_base_uncased(),
            detector: None,
            tracking: None,
            text: None,
        }
    }

    /// Load the detector, the MASA adapter, and the track head from
    /// `gdino_masa.pth` by checkpoint name onto [`inference_device`]. Returns
    /// how many tensors were copied. The checkpoint bytes are not kept.
    pub fn load_checkpoint(&mut self, path: &std::path::Path) -> Result<usize, String> {
        self.load_checkpoint_on(path, &inference_device())
    }

    /// [`Masa::load_checkpoint`] onto `device`. The weights are stored in
    /// the device's float type, see [`set_precision`].
    pub fn load_checkpoint_on(
        &mut self,
        path: &std::path::Path,
        device: &burn::tensor::Device,
    ) -> Result<usize, String> {
        let check = |report: burn::store::ApplyResult| -> Result<usize, String> {
            if let Some(error) = report.errors.first() {
                return Err(format!("{error}"));
            }
            if let Some((key, _)) = report.missing.first() {
                return Err(format!("{key} is not in the checkpoint"));
            }
            Ok(report.applied.len())
        };
        let mut detector = GroundingDino::new(device);
        let mut applied = check(detector.load_masa(path)?)?;
        let mut tracking = MasaTracking::new(device);
        applied += check(tracking.load_masa(path)?)?;
        self.detector = Some(match_device_precision(detector, device));
        self.tracking = Some(match_device_precision(tracking, device));
        self.text = None;
        Ok(applied)
    }

    /// The caption and phrases Grounding DINO will see for `text`.
    pub fn prompt(&self, text: &str) -> Prompt {
        Prompt::new(&self.tokenizer, text)
    }

    pub fn config(&self) -> &GdinoInference {
        &self.config
    }

    pub fn tracker(&self) -> &TaoTracker {
        &self.tracker
    }

    pub fn tracker_mut(&mut self) -> &mut TaoTracker {
        &mut self.tracker
    }

    /// One frame of video, as upstream `inference_masa`: Grounding DINO boxes
    /// for `request.text`, MASA appearance embeddings for those boxes, and
    /// `MasaTaoTracker` ids. Returns the boxes that have an id, in source
    /// pixels, highest score first. `frame_id == 0` clears the tracker.
    ///
    /// Without a loaded checkpoint this returns no boxes.
    pub fn track_frame(&mut self, request: FrameRequest<'_>) -> Result<Vec<Detection>, Error> {
        if request.frame_id == 0 {
            self.tracker.reset();
        }
        let prepared = prepare_bgr(request.bgr, request.width, request.height)?;
        let (Some(detector), Some(tracking)) = (&self.detector, &self.tracking) else {
            return Ok(Vec::new());
        };
        let text = match &self.text {
            Some((prompt, text)) if prompt == request.text => text.clone(),
            _ => {
                let text = detector.encode_text(&Prompt::new(&self.tokenizer, request.text));
                self.text = Some((request.text.to_string(), text.clone()));
                text
            }
        };
        let meta = prepared.meta();
        let backbone = detector.backbone(detector.image(&prepared));
        let detections = detector.detect_from_backbone(backbone.clone(), &meta, &text);
        let adapted = tracking.adapter().forward(backbone);
        let [sx, sy] = meta.scale;
        let boxes: Vec<[f32; 4]> = detections
            .iter()
            .map(|d| [d.bbox[0] * sx, d.bbox[1] * sy, d.bbox[2] * sx, d.bbox[3] * sy])
            .collect();
        let embeds = tracking.embeddings(&adapted, &boxes);
        let observations = detections
            .into_iter()
            .zip(embeds)
            .map(|(d, embed)| Observation {
                bbox: d.bbox,
                score: d.score,
                label: d.label as i64,
                embed,
            })
            .collect();
        Ok(self
            .tracker
            .assign(observations, request.frame_id)?
            .into_iter()
            .map(|t| Detection {
                track_id: t.id,
                score: t.score,
                x0: t.bbox[0],
                y0: t.bbox[1],
                x1: t.bbox[2],
                y1: t.bbox[3],
            })
            .collect())
    }
}

impl Default for Masa {
    fn default() -> Self {
        Self::grounding_dino_swinb()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_without_weights_returns_no_boxes_and_drops_its_tensor() {
        let _device = cpu_device();
        let mut model = Masa::grounding_dino_swinb();
        let boxes = model
            .track_frame(FrameRequest {
                bgr: &[0, 0, 0],
                width: 1,
                height: 1,
                frame_id: 0,
                video_len: 1,
                text: "person",
            })
            .unwrap();
        assert!(boxes.is_empty());
    }

    #[test]
    fn a_frame_slot_on_the_inference_device_is_dropped() {
        let device = inference_device();
        let slot = burn::tensor::Tensor::<1>::from_data(
            burn::tensor::TensorData::new(vec![1.0_f32], [1]),
            &device,
        );
        let value = slot.into_data().as_slice::<f32>().unwrap()[0];
        assert!((value - 1.0).abs() < 1e-5);
    }
}
