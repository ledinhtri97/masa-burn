//! Resize and normalize before Grounding DINO.
//!
//! Upstream `inference_masa` casts the frame to float32 before `Resize`, so the
//! bilinear result is not rounded back to bytes. `Resize` uses
//! `scale=(1333, 800)` and `keep_ratio=True`: the shorter result side is
//! limited by 800 and the longer by 1333, rounding as mmcv does,
//! `int(edge * factor + 0.5)`. `TrackDataPreprocessor` then turns BGR into RGB,
//! subtracts the ImageNet mean, divides by the std, and pads the bottom and the
//! right to a multiple of 32 with zeros, after normalization.
//!
//! This stays on the CPU. It does not build a Burn tensor and it does not
//! allocate the network.

use crate::config::INPUT_SCALE;
use crate::error::Error;
use crate::models::detector::ImageMeta;

const PAD_DIVISOR: u32 = 32;

/// RGB order.
const MEAN: [f32; 3] = [123.675, 116.28, 103.53];
const STD: [f32; 3] = [58.395, 57.12, 57.375];

/// One frame after resize, normalization, and pad.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedFrame {
    pub source_width: u32,
    pub source_height: u32,
    pub content_width: u32,
    pub content_height: u32,
    pub width: u32,
    pub height: u32,
    pub scale: f32,
    /// Normalized RGB, `3 * height * width`, channel-major. The pad is zero.
    pub chw: Vec<f32>,
}

impl PreparedFrame {
    /// Padded and resized sizes, and mmcv's per-axis `scale_factor`.
    pub fn meta(&self) -> ImageMeta {
        ImageMeta {
            padded: [self.height as usize, self.width as usize],
            content: [self.content_height as usize, self.content_width as usize],
            scale: [
                self.content_width as f32 / self.source_width as f32,
                self.content_height as f32 / self.source_height as f32,
            ],
        }
    }
}

/// Fit `(width, height)` inside the Swin-B inference scale.
pub fn fit_size(width: u32, height: u32) -> (u32, u32, f32) {
    let (max_h, max_w) = INPUT_SCALE;
    let long = max_w.max(max_h) as f32;
    let short = max_w.min(max_h) as f32;
    let max_edge = width.max(height) as f32;
    let min_edge = width.min(height) as f32;
    let scale = (long / max_edge).min(short / min_edge);
    let fitted_w = (width as f32 * scale + 0.5) as u32;
    let fitted_h = (height as f32 * scale + 0.5) as u32;
    (fitted_w.max(1), fitted_h.max(1), scale)
}

fn pad_up(n: u32) -> u32 {
    let rest = n % PAD_DIVISOR;
    if rest == 0 {
        n
    } else {
        n + (PAD_DIVISOR - rest)
    }
}

/// `bgr` is row-major `width * height * 3`.
pub fn prepare_bgr(bgr: &[u8], width: u32, height: u32) -> Result<PreparedFrame, Error> {
    let expected = width as usize * height as usize * 3;
    if bgr.len() != expected {
        return Err(Error::Shape { what: "bgr", expected, got: bgr.len() });
    }
    let (content_width, content_height, scale) = fit_size(width, height);
    let padded_w = pad_up(content_width);
    let padded_h = pad_up(content_height);
    let mut chw = vec![0.0_f32; 3 * padded_w as usize * padded_h as usize];
    bilinear_normalized(
        bgr,
        (width, height),
        (content_width, content_height),
        (padded_w, padded_h),
        &mut chw,
    );
    Ok(PreparedFrame {
        source_width: width,
        source_height: height,
        content_width,
        content_height,
        width: padded_w,
        height: padded_h,
        scale,
        chw,
    })
}

/// Source taps for one output coordinate, as `cv::resize` with `INTER_LINEAR`.
fn taps(dst: u32, src_len: u32, ratio: f64) -> (usize, usize, f32) {
    let f = (dst as f64 + 0.5) * ratio - 0.5;
    let mut i = f.floor() as i64;
    let mut w = (f - i as f64) as f32;
    if i < 0 {
        i = 0;
        w = 0.0;
    }
    if i >= src_len as i64 - 1 {
        i = src_len as i64 - 1;
        w = 0.0;
    }
    let i = i as usize;
    (i, (i + 1).min(src_len as usize - 1), w)
}

fn bilinear_normalized(
    src: &[u8],
    (src_w, src_h): (u32, u32),
    (content_w, content_h): (u32, u32),
    (padded_w, padded_h): (u32, u32),
    chw: &mut [f32],
) {
    let x_ratio = src_w as f64 / content_w as f64;
    let y_ratio = src_h as f64 / content_h as f64;
    let plane = padded_w as usize * padded_h as usize;
    let x_taps: Vec<_> = (0..content_w).map(|x| taps(x, src_w, x_ratio)).collect();
    let src_w = src_w as usize;
    for y in 0..content_h {
        let (y0, y1, wy) = taps(y, src_h, y_ratio);
        let row = y as usize * padded_w as usize;
        for (x, &(x0, x1, wx)) in x_taps.iter().enumerate() {
            for bgr_channel in 0..3 {
                let at = |yy: usize, xx: usize| src[(yy * src_w + xx) * 3 + bgr_channel] as f32;
                let top = at(y0, x0) * (1.0 - wx) + at(y0, x1) * wx;
                let bottom = at(y1, x0) * (1.0 - wx) + at(y1, x1) * wx;
                let value = top * (1.0 - wy) + bottom * wy;
                let rgb = 2 - bgr_channel;
                chw[rgb * plane + row + x] = (value - MEAN[rgb]) / STD[rgb];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_1080p_frame_fits_the_swin_b_canvas() {
        let (w, h, _) = fit_size(1920, 1080);
        assert_eq!((w, h), (1333, 750));
        let prepared = prepare_bgr(&vec![0; 1920 * 1080 * 3], 1920, 1080).unwrap();
        assert_eq!((prepared.width, prepared.height), (1344, 768));
        assert_eq!(prepared.chw.len(), 3 * 1344 * 768);
    }

    #[test]
    fn a_flat_color_is_normalized_in_rgb_order_and_the_pad_is_zero() {
        let mut raw = vec![0u8; 16 * 9 * 3];
        for px in raw.chunks_exact_mut(3) {
            px.copy_from_slice(&[10, 20, 30]);
        }
        let prepared = prepare_bgr(&raw, 16, 9).unwrap();
        assert_eq!((prepared.content_width, prepared.content_height), (1333, 750));
        let plane = (prepared.width * prepared.height) as usize;
        let red = (30.0 - MEAN[0]) / STD[0];
        let blue = (10.0 - MEAN[2]) / STD[2];
        assert!((prepared.chw[0] - red).abs() < 1e-5);
        assert!((prepared.chw[2 * plane] - blue).abs() < 1e-5);
        let last_row = (prepared.height as usize - 1) * prepared.width as usize;
        assert_eq!(prepared.chw[last_row], 0.0);
        assert_eq!(prepared.chw[prepared.width as usize - 1], 0.0);
    }

    #[test]
    fn a_short_buffer_is_rejected() {
        let error = prepare_bgr(&[0, 0, 0], 2, 2).unwrap_err();
        assert_eq!(error, Error::Shape { what: "bgr", expected: 12, got: 3 });
    }
}
