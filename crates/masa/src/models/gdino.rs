//! Grounding DINO Swin-B plus the MASA adapter.
//!
//! The pieces are the ones named in `configs/masa-gdino/masa_gdino_swinb_inference.py`
//! and `projects/grounding_dino/grounding_dino_swin-b_pretrain_mixeddata_masa.py`.
//! Sampling goes through [`super::ops`]. The checkpoint is recognized here and
//! not retained: loading every tensor would keep a second copy of the weights
//! beside the live module, which is the cache this demo refuses.

/// Channels of the adapter and the track embedding.
pub const EMBED_CHANNELS: usize = 256;

/// Encoder and decoder depth.
pub const TRANSFORMER_LAYERS: usize = 6;

/// Feature levels in the deformable encoder.
pub const FEATURE_LEVELS: usize = 4;

/// Swin-B shape used by this checkpoint: depths and heads.
pub const SWIN_DEPTHS: [usize; 4] = [2, 2, 18, 2];
pub const SWIN_HEADS: [usize; 4] = [4, 8, 16, 32];
pub const SWIN_WINDOW: usize = 12;

/// BERT checkpoint name the text tower loads.
pub const BERT_NAME: &str = "bert-base-uncased";

/// What a checkpoint file is, without keeping its tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointInfo {
    pub bytes: u64,
    pub pytorch_zip: bool,
}

/// Read the file header only. The bytes of the weights are not stored.
pub fn inspect_checkpoint(path: &std::path::Path) -> std::io::Result<CheckpointInfo> {
    let file = std::fs::File::open(path)?;
    let bytes = file.metadata()?.len();
    let mut header = [0u8; 2];
    use std::io::Read;
    let mut file = file;
    let n = file.read(&mut header)?;
    Ok(CheckpointInfo { bytes, pytorch_zip: n == 2 && header == [0x50, 0x4b] })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_checkpoint_is_an_io_error() {
        let missing = std::path::Path::new("saved_models/masa_models/does-not-exist.pth");
        assert!(inspect_checkpoint(missing).is_err());
    }
}
