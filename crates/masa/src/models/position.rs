//! Sine position encodings and the padding geometry Grounding DINO derives
//! from the image size.
//!
//! The arithmetic is float32 in the order upstream uses, so the encodings
//! agree with mmdet to rounding.

use burn::tensor::{Device, Tensor, TensorData};

use std::f32::consts::TAU;

/// `SinePositionalEncoding(num_feats=128, normalize=True, temperature=20)`.
const IMAGE_FEATS: usize = 128;
const IMAGE_TEMPERATURE: f32 = 20.0;
const NORMALIZE_EPS: f32 = 1e-6;
/// `get_text_sine_pos_embed` and `coordinate_to_encoding`.
const SINE_TEMPERATURE: f32 = 10000.0;

fn dim_t(feats: usize, temperature: f32) -> Vec<f32> {
    (0..feats).map(|i| temperature.powf(2.0 * (i / 2) as f32 / feats as f32)).collect()
}

/// Interleaved `sin` on even and `cos` on odd features of `value / dim_t`.
fn interleave(value: f32, dim_t: &[f32], out: &mut Vec<f32>) {
    for (i, d) in dim_t.iter().enumerate() {
        let v = value / d;
        out.push(if i % 2 == 0 { v.sin() } else { v.cos() });
    }
}

/// Padding of one level: `true` where the image was padded, row-major `h × w`,
/// as `F.interpolate(mask, size, mode="nearest")` of the input-size mask.
pub fn level_padding(padded: [usize; 2], content: [usize; 2], level: [usize; 2]) -> Vec<bool> {
    let [h, w] = level;
    let scale_h = padded[0] as f32 / h as f32;
    let scale_w = padded[1] as f32 / w as f32;
    let source =
        |at: usize, scale: f32, len: usize| ((at as f32 * scale).floor() as usize).min(len - 1);
    let mut mask = Vec::with_capacity(h * w);
    for y in 0..h {
        let row_padded = source(y, scale_h, padded[0]) >= content[0];
        for x in 0..w {
            mask.push(row_padded || source(x, scale_w, padded[1]) >= content[1]);
        }
    }
    mask
}

/// `(valid width, valid height)` of one level, in pixels.
pub fn valid_size(padding: &[bool], [h, w]: [usize; 2]) -> [usize; 2] {
    let valid_h = (0..h).filter(|&y| !padding[y * w]).count();
    let valid_w = (0..w).filter(|&x| !padding[x]).count();
    [valid_w, valid_h]
}

/// The image encoding of one level, `[h * w, 256]`: 128 features of y, then 128 of x.
pub fn image_sine(padding: &[bool], [h, w]: [usize; 2]) -> Vec<f32> {
    let mut y_embed = vec![0.0_f32; h * w];
    let mut x_embed = vec![0.0_f32; h * w];
    for x in 0..w {
        let mut sum = 0.0;
        for y in 0..h {
            sum += if padding[y * w + x] { 0.0 } else { 1.0 };
            y_embed[y * w + x] = sum;
        }
    }
    for y in 0..h {
        let mut sum = 0.0;
        for x in 0..w {
            sum += if padding[y * w + x] { 0.0 } else { 1.0 };
            x_embed[y * w + x] = sum;
        }
    }
    let dim_t = dim_t(IMAGE_FEATS, IMAGE_TEMPERATURE);
    let mut out = Vec::with_capacity(h * w * 2 * IMAGE_FEATS);
    for y in 0..h {
        for x in 0..w {
            let ye = y_embed[y * w + x] / (y_embed[(h - 1) * w + x] + NORMALIZE_EPS) * TAU;
            let xe = x_embed[y * w + x] / (x_embed[y * w + w - 1] + NORMALIZE_EPS) * TAU;
            interleave(ye, &dim_t, &mut out);
            interleave(xe, &dim_t, &mut out);
        }
    }
    out
}

/// `get_text_sine_pos_embed(position_ids[..., None], 256, exchange_xy=False)`, `[len, 256]`.
pub fn text_sine(position_ids: &[i64]) -> Vec<f32> {
    let dim_t = dim_t(256, SINE_TEMPERATURE);
    let mut out = Vec::with_capacity(position_ids.len() * 256);
    for &p in position_ids {
        interleave(p as f32 * TAU, &dim_t, &mut out);
    }
    out
}

/// `coordinate_to_encoding` of `(cx, cy, w, h)` boxes: 128 features each of
/// y, x, w, h. `boxes` is `[batch, queries, 4]`; the result is `[batch, queries, 512]`.
pub fn box_sine(boxes: Tensor<3>) -> Tensor<3> {
    let [batch, queries, _] = boxes.dims();
    let device = boxes.device();
    let feats = IMAGE_FEATS;
    let dim_t = Tensor::<3>::from_data(
        TensorData::new(dim_t(feats, SINE_TEMPERATURE), [1, 1, feats]),
        &device,
    );
    let even: Vec<f32> = (0..feats).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let even = Tensor::<3>::from_data(TensorData::new(even, [1, 1, feats]), &device);
    let odd = even.clone().neg() + 1.0;
    let encode = |coord: usize| {
        let v = boxes.clone().narrow(2, coord, 1) * TAU / dim_t.clone();
        v.clone().sin() * even.clone() + v.cos() * odd.clone()
    };
    let out = Tensor::cat(vec![encode(1), encode(0), encode(2), encode(3)], 2);
    debug_assert_eq!(out.dims(), [batch, queries, 4 * feats]);
    out
}

/// Encoder reference points `[1, tokens, levels, 2]`: every pixel center of
/// every level, scaled into each level's valid area.
pub fn encoder_reference(
    shapes: &[[usize; 2]],
    valid_ratios: &[[f32; 2]],
    device: &Device,
) -> Tensor<4> {
    let levels = shapes.len();
    let tokens: usize = shapes.iter().map(|[h, w]| h * w).sum();
    let mut out = Vec::with_capacity(tokens * levels * 2);
    for (level, &[h, w]) in shapes.iter().enumerate() {
        let [rw, rh] = valid_ratios[level];
        for y in 0..h {
            for x in 0..w {
                let ref_x = (x as f32 + 0.5) / (rw * w as f32);
                let ref_y = (y as f32 + 0.5) / (rh * h as f32);
                for &[vw, vh] in valid_ratios {
                    out.push(ref_x * vw);
                    out.push(ref_y * vh);
                }
            }
        }
    }
    Tensor::<4>::from_data(TensorData::new(out, [1, tokens, levels, 2]), device)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_1080p_canvas_pads_two_rows_and_one_column_at_stride_8() {
        let mask = level_padding([768, 1344], [750, 1333], [96, 168]);
        assert_eq!(valid_size(&mask, [96, 168]), [167, 94]);
        assert_eq!(mask.iter().filter(|m| **m).count(), 96 * 168 - 94 * 167);
    }

    #[test]
    fn text_position_zero_is_sin_zero_cos_zero() {
        let pos = text_sine(&[0]);
        assert_eq!(pos.len(), 256);
        assert_eq!(pos[0], 0.0);
        assert_eq!(pos[1], 1.0);
    }
}
