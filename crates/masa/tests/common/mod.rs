//! Frame fixtures written by `tools/reference_frame.py`.
//!
//! The fixture and the checkpoint are not in git. A test that needs one and
//! does not find it prints why and returns.

#![allow(dead_code)]

use std::path::{Path, PathBuf};

use burn::tensor::{Device, Tensor, TensorData};
use safetensors::{Dtype, SafeTensors};

pub struct Reference {
    bytes: Vec<u8>,
}

impl Reference {
    /// `MASA_REFERENCE`, or `reference` in `masa.local.toml`, or
    /// `demo_outputs/reference/frame0.safetensors`.
    pub fn open() -> Option<Self> {
        let paths = paths()?;
        Self::read(paths.reference())
    }

    pub fn read(path: &Path) -> Option<Self> {
        match std::fs::read(path) {
            Ok(bytes) => Some(Self { bytes }),
            Err(err) => {
                eprintln!("skip: no reference at {} ({err})", path.display());
                None
            }
        }
    }

    pub fn f32(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let (shape, data) = self.view(name, Dtype::F32);
        let values =
            data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        (shape, values)
    }

    pub fn i64(&self, name: &str) -> (Vec<usize>, Vec<i64>) {
        let (shape, data) = self.view(name, Dtype::I64);
        let values = data
            .chunks_exact(8)
            .map(|b| i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
            .collect();
        (shape, values)
    }

    pub fn u8(&self, name: &str) -> (Vec<usize>, Vec<u8>) {
        let (shape, data) = self.view(name, Dtype::U8);
        (shape, data.to_vec())
    }

    /// A float fixture as a tensor on `device`.
    pub fn tensor<const D: usize>(&self, name: &str, device: &Device) -> Tensor<D> {
        let (shape, values) = self.f32(name);
        assert_eq!(shape.len(), D, "{name} rank");
        Tensor::<D>::from_data(TensorData::new(values, shape), device)
    }

    fn view(&self, name: &str, dtype: Dtype) -> (Vec<usize>, &[u8]) {
        let tensors = SafeTensors::deserialize(&self.bytes).expect("reference is safetensors");
        let view = tensors.tensor(name).unwrap_or_else(|err| panic!("{name}: {err}"));
        assert_eq!(view.dtype(), dtype, "{name} dtype");
        let shape = view.shape().to_vec();
        let start = view.data().as_ptr() as usize - self.bytes.as_ptr() as usize;
        (shape, &self.bytes[start..start + view.data().len()])
    }
}

/// `MASA_CHECKPOINT`, or `checkpoint` in `masa.local.toml`, or
/// `saved_models/masa_models/gdino_masa.pth`.
pub fn checkpoint() -> Option<PathBuf> {
    let paths = paths()?;
    let path = paths.checkpoint().to_path_buf();
    if path.exists() {
        Some(path)
    } else {
        eprintln!("skip: no checkpoint at {}", path.display());
        None
    }
}

fn paths() -> Option<masa::LocalPaths> {
    match masa::LocalPaths::load() {
        Ok(paths) => Some(paths),
        Err(err) => {
            eprintln!("skip: {err}");
            None
        }
    }
}

/// `masa::inference_device()` with `MASA_PRECISION` (`f32`, `f16`, `bf16`;
/// default `f32`) applied. Tests in one process share the device, so a second
/// call finds the precision already set.
pub fn device() -> Device {
    let device = masa::inference_device();
    let precision = match std::env::var("MASA_PRECISION").as_deref() {
        Ok("f16") => masa::Precision::F16,
        Ok("bf16") => masa::Precision::Bf16,
        _ => masa::Precision::F32,
    };
    let _ = masa::set_precision(&device, precision);
    // Each test loads its own model; give back what the previous test freed.
    device.memory_cleanup();
    device
}

/// Whether this run should reproduce upstream's CPU float32 numbers closely:
/// Flex at f32. CUDA reorders sums (and may use TF32 in matmuls), and half
/// precision rounds every activation, so their stage checks are looser.
pub fn exact() -> bool {
    let device = device();
    format!("{device:?}").contains("Flex")
        && device.settings().float_dtype == burn::tensor::FloatDType::F32
}

pub fn values<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().try_to_vec::<f32>().unwrap()
}

/// `torch.allclose` semantics: every `|got - want| <= atol + rtol * |want|`.
/// The panic names the worst element and the mean error.
pub fn assert_close(name: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut worst = (0_usize, 0.0_f32);
    let mut failures = 0_usize;
    let mut sum = 0.0_f64;
    for (index, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs();
        sum += err as f64;
        if err.is_nan() || err > atol + rtol * w.abs() {
            failures += 1;
        }
        if err.is_nan() || err > worst.1 {
            worst = (index, err);
        }
    }
    let mean = sum / got.len().max(1) as f64;
    eprintln!("{name}: max abs err {:.3e} at {}, mean {mean:.3e}", worst.1, worst.0);
    assert_eq!(
        failures,
        0,
        "{name}: {failures} of {} outside atol {atol} rtol {rtol}; worst {} vs {} at {}",
        got.len(),
        got[worst.0],
        want[worst.0],
        worst.0
    );
}

/// One stage against upstream: `torch.allclose(atol, rtol)` when [`exact`],
/// otherwise mean absolute error at most `loose.0` and no element past `loose.1`.
pub fn check_stage(
    name: &str,
    got: &[f32],
    want: &[f32],
    (atol, rtol): (f32, f32),
    loose: (f64, f32),
) {
    if exact() {
        assert_close(name, got, want, atol, rtol);
    } else {
        assert_mean_and_max(name, got, want, loose.0, loose.1);
    }
}

/// Mean absolute error at most `mean`, and no element further than `max`.
pub fn assert_mean_and_max(name: &str, got: &[f32], want: &[f32], mean: f64, max: f32) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    let mut worst = 0.0_f32;
    let mut sum = 0.0_f64;
    for (g, w) in got.iter().zip(want) {
        let err = (g - w).abs();
        assert!(!err.is_nan(), "{name}: NaN");
        worst = worst.max(err);
        sum += err as f64;
    }
    let average = sum / got.len().max(1) as f64;
    eprintln!("{name}: max abs err {worst:.3e}, mean {average:.3e}");
    assert!(
        average <= mean && worst <= max,
        "{name}: mean {average:.3e} (<= {mean:.0e}), max {worst:.3e} (<= {max:.0e})"
    );
}

pub fn iou(a: [f32; 4], b: [f32; 4]) -> f32 {
    let w = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let h = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = w * h;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 {
        inter / union
    } else {
        0.0
    }
}

/// Every upstream box at or above `threshold` has a Rust box with IoU at
/// least `min_iou` and a score within `score_tol`.
pub fn assert_boxes_match(
    got: &[([f32; 4], f32)],
    want_boxes: &[f32],
    want_scores: &[f32],
    threshold: f32,
    min_iou: f32,
    score_tol: f32,
) {
    let mut checked = 0;
    for (index, &score) in want_scores.iter().enumerate() {
        if score < threshold {
            continue;
        }
        checked += 1;
        let want = [
            want_boxes[index * 4],
            want_boxes[index * 4 + 1],
            want_boxes[index * 4 + 2],
            want_boxes[index * 4 + 3],
        ];
        // Among boxes that overlap enough, take the closest score: a duplicate
        // with a lower score can overlap marginally more than the true match.
        let overlaps: Vec<(f32, f32)> = got.iter().map(|(b, s)| (iou(*b, want), *s)).collect();
        let best = overlaps
            .iter()
            .filter(|(o, _)| *o >= min_iou)
            .min_by(|a, b| (a.1 - score).abs().total_cmp(&(b.1 - score).abs()))
            .or_else(|| overlaps.iter().max_by(|a, b| a.0.total_cmp(&b.0)))
            .copied()
            .expect("no boxes");
        assert!(
            best.0 >= min_iou && (best.1 - score).abs() <= score_tol,
            "upstream box {index} {want:?} score {score}: best IoU {} score {}",
            best.0,
            best.1
        );
    }
    let ours = got.iter().filter(|(_, s)| *s >= threshold).count();
    eprintln!("boxes at >= {threshold}: upstream {checked}, rust {ours}");
    assert!(checked > 0);
}
