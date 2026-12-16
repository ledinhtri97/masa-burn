//! Model stages for MASA-GroundingDINO.
//!
//! [`detector`] is Grounding DINO, [`track_head`] the MASA adapter and
//! appearance head, and [`tracker`] assigns ids from those embeddings.

/// A float tensor read back as `f32`, whatever float type it has on the device.
pub(crate) fn to_host<const D: usize>(tensor: burn::tensor::Tensor<D>) -> Vec<f32> {
    tensor.into_data().convert::<f32>().try_to_vec::<f32>().expect("float tensor")
}

pub mod adapter;
pub mod attention;
pub mod bert;
pub mod decoder;
pub mod detector;
pub mod encoder;
pub mod gdino;
pub mod msda;
pub mod neck;
pub mod position;
pub mod swin;
pub mod track_head;
pub mod tracker;
