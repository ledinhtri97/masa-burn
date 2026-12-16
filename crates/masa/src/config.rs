//! The published MASA-GroundingDINO inference setup.
//!
//! Numbers come from `configs/masa-gdino/masa_gdino_swinb_inference.py` in
//! [siyuanliii/masa](https://github.com/siyuanliii/masa). The image side is
//! resized to 800×1333, keeping aspect ratio. The tracker is `MasaTaoTracker`.

/// Resize used by the upstream inference pipeline, `(height, width)`.
pub const INPUT_SCALE: (u32, u32) = (800, 1333);

/// Channels of the appearance vector `MasaTrackHead` returns.
pub const EMBED_DIM: usize = 256;

/// RoIAlign window on the track head, in feature pixels.
pub const ROI_ALIGN_OUTPUT: u32 = 7;

/// Tracker hyperparameters for the Swin-B demo and benchmark config.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TaoTrackerConfig {
    pub init_score_thr: f32,
    pub obj_score_thr: f32,
    pub match_score_thr: f32,
    pub memo_tracklet_frames: u32,
    pub memo_momentum: f32,
    pub with_cats: bool,
    pub max_distance: f32,
    pub fps: f32,
    /// Upstream default. The Swin-B config does not override it.
    pub distractor_score_thr: f32,
    pub distractor_nms_thr: f32,
}

impl TaoTrackerConfig {
    /// `tracker=dict(type='MasaTaoTracker', ...)` in the Swin-B inference config.
    pub fn grounding_dino_swinb() -> Self {
        Self {
            init_score_thr: 0.1,
            obj_score_thr: 0.01,
            match_score_thr: 0.5,
            memo_tracklet_frames: 10,
            memo_momentum: 0.8,
            with_cats: false,
            max_distance: 100.0,
            fps: 30.0,
            distractor_score_thr: 0.5,
            distractor_nms_thr: 0.3,
        }
    }
}

impl Default for TaoTrackerConfig {
    fn default() -> Self {
        Self::grounding_dino_swinb()
    }
}

/// What this crate is willing to run: one detector, one checkpoint, one tracker.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GdinoInference {
    pub tracker: TaoTrackerConfig,
}

impl GdinoInference {
    pub fn swin_b() -> Self {
        Self { tracker: TaoTrackerConfig::grounding_dino_swinb() }
    }

    pub fn checkpoint_file(self) -> &'static str {
        "gdino_masa.pth"
    }

    pub fn config_name(self) -> &'static str {
        "masa_gdino_swinb_inference.py"
    }

    /// `(height, width)` of the upstream `Resize` transform, aspect ratio kept.
    pub fn input_scale(self) -> (u32, u32) {
        INPUT_SCALE
    }

    /// RoIAlign window on `MasaTrackHead`, in feature pixels.
    pub fn roi_align_output(self) -> u32 {
        ROI_ALIGN_OUTPUT
    }

    pub fn embed_dim(self) -> usize {
        EMBED_DIM
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn swin_b_matches_the_upstream_tracker_block() {
        let config = TaoTrackerConfig::grounding_dino_swinb();
        assert_eq!(config.init_score_thr, 0.1);
        assert_eq!(config.obj_score_thr, 0.01);
        assert_eq!(config.match_score_thr, 0.5);
        assert_eq!(config.memo_tracklet_frames, 10);
        assert_eq!(config.memo_momentum, 0.8);
        assert!(!config.with_cats);
        assert_eq!(config.max_distance, 100.0);
        assert_eq!(config.fps, 30.0);
        let model = GdinoInference::swin_b();
        assert_eq!(model.input_scale(), (800, 1333));
        assert_eq!(model.embed_dim(), 256);
        assert_eq!(model.roi_align_output(), 7);
        assert_eq!(GdinoInference::swin_b().checkpoint_file(), "gdino_masa.pth");
    }
}
