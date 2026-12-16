//! One-frame tracking request.
//!
//! Upstream `inference_masa` takes a BGR image, `frame_id`, `video_len`, an
//! optional text prompt, and an `fp16` flag. The keyframe box is applied by the
//! caller after the call, by overlap with `pred_track_instances`. This crate
//! does not draw that box into the network.
//!
//! There is no `fp16` field: precision belongs to the device and is fixed
//! before the weights load, with [`crate::set_precision`].

/// What the caller has for one frame.
pub struct FrameRequest<'a> {
    /// BGR bytes, row-major, `height * width * 3`.
    pub bgr: &'a [u8],
    pub width: u32,
    pub height: u32,
    /// Passed through to the model. `0` is the upstream reset signal.
    pub frame_id: i64,
    pub video_len: i64,
    /// Class text. Several classes use `" . "` between them.
    pub text: &'a str,
}

/// One detection the tracker kept. Coordinates are pixels, `x0 y0 x1 y1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Detection {
    pub track_id: i64,
    pub score: f32,
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}
