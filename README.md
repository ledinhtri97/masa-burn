# masa-burn

Inference for [MASA](https://arxiv.org/abs/2406.04221) on [Burn](https://github.com/tracel-ai/burn). The first model is **MASA-GroundingDINO**: Grounding DINO Swin-B detects a class written as text, and the MASA adapter keeps a track id across frames.

The upstream project is [siyuanliii/masa](https://github.com/siyuanliii/masa) (CVPR 2024 Highlight, Apache-2.0). This repository is a Rust port of that inference path. It does not retrain the model and it does not ship the weights.

## Scope

| In this repository | Left on the upstream project |
| --- | --- |
| MASA-GroundingDINO, checkpoint `gdino_masa.pth` | MASA-R50, MASA-SAM, MASA-Detic |
| Swin-B, BERT text encoder, MASA adapter, `MasaTaoTracker` | Training, SAM mask demos, benchmark runners |
| One frame in, boxes and track ids out | The Python 3.11 / mmcv 2.1 / mmdet 3.3 stack |

The reference config is `configs/masa-gdino/masa_gdino_swinb_inference.py`. The reference call is `init_masa` then `inference_masa` in `masa/apis/masa_inference.py`. A keyframe box is not a model input. The caller picks the track whose box overlaps that keyframe.

## Status

`cargo run --release -p masa-burn --example video_demo -- <clip.mp4> [text] [frames]` tracks the prompt through the clip and writes `demo_outputs/<clip>.mp4` and `demo_outputs/<clip>_frame0.png`, with tracks at score 0.2 or higher colored and labeled by id. Frames are decoded by ffmpeg with BT.601 color conversion, which gives the same pixels as OpenCV and so as upstream. On the CPU a frame takes about 22 s on the Flex backend: detection 19 s (Swin-B 9 s, encoder 10 s, decoder 0.7 s), the MASA adapter 3 s, the track head and tracker under 1 s. Upstream PyTorch takes about 14 s on the same CPU. On the GPU it takes 0.5 s in fp16 and 0.9 s in f32; see [CUDA](#cuda). `cargo run --release -p masa-burn --example frame_timing -- <clip.mp4>` prints the time of each detection block.

On frames 0 to 7 of `minions_rush_out.mp4` with the prompt `yellow_minions`, `Masa::track_frame` returns the same track ids as upstream on every frame, with boxes within 0.05 px and scores within 0.001.

Frames 0 and 3. The same id stays on the same minion. Id 23 is new on frame 3.

![Frames 0 and 3 of minions_rush_out.mp4 with track ids](docs/minions_tracks.jpg)

| Stage | State |
| --- | --- |
| Text prompt | Ready. A plain string is used as written with `". "` appended, as upstream. Each `.`-separated part is one phrase (upstream uses an NLTK noun-phrase chunker, which gives the same phrases for class names). WordPiece for `bert-base-uncased` is in the crate, with `BertTokenizerFast`'s normalization (accents stripped, format characters dropped); ids and spans match it on accented, Vietnamese, CJK, and Devanagari text. |
| Resize, normalize, pad | Ready. A 1920×1080 frame becomes 1333×750, then 1344×768, as float32 like upstream. Matches the upstream input tensor within 1e-6. |
| Swin-B backbone | Ready. Output levels match upstream within 6e-4. |
| Neck, BERT, encoder | Ready. Within 1.1e-4, 4e-5, and 2e-5. |
| Query selection, decoder, head | Ready. The 900 selected queries match exactly. Decoder layer 0 matches within 3e-5; float32 rounding grows about 3× per layer after that, to 1e-2 at layer 6 (mean 3e-5). |
| MASA adapter | Ready. FPN within 3e-6, the full adapter (FPN and three DyHead blocks of modulated deformable convolutions) within 3.4e-5. The upper DyHead branch reads its offsets as mmcv does, from a buffer sized for the finer level. On CUDA the deformable convolution is Burn's fused `deform_conv2d`; on Flex, which runs that op on one thread, it is `grid_sample` and a matmul. A unit test holds the two to each other. |
| Track head | Ready. RoIAlign (mmcv `aligned=True`, adaptive sampling) within 5e-7, embeddings within 2e-6. It runs on the device as two matmuls per box, `Wy · F · Wxᵀ`, since mmcv's bilinear weights factor into a row and a column part. |
| Tracker | Ready. Given upstream embeddings it reproduces upstream ids and boxes exactly on eight frames. |
| Checkpoint | All 1,044 detection tensors and 79 adapter and track head tensors load by name. The RPN, RoI head, BERT pooler, and denoising queries are not used. |

Stage parity is checked against `tools/reference_frame.py`, which runs upstream MASA (CPU, fp32) and writes `demo_outputs/reference/frame0.safetensors`; with `--frames 8` it also writes `frames0-7.safetensors` with each frame's ids. Then `cargo test --release -p masa-burn -- --include-ignored`.

Weights come from [gdino_masa.pth](https://huggingface.co/dereksiyuanli/masa/resolve/main/gdino_masa.pth). Put the file in `saved_models/masa_models/`. That directory is gitignored.

Paths that differ per machine stay out of the source. Copy `masa.local.toml.example` to `masa.local.toml` and set `checkpoint` when the weights are somewhere else, and set `masa_root` to the upstream checkout before running `tools/reference_frame.py`. A relative path is relative to the repository root. `MASA_CHECKPOINT`, `MASA_REFERENCE`, `MASA_REFERENCE_FRAMES`, and `MASA_ROOT` override the file. `MASA_CONFIG` names a different file.

## Layout

```text
masa.local.toml.example  checkpoint, fixtures, upstream checkout
crates/masa/src
  lib.rs                 Masa, stage list
  tokenizer.rs           WordPiece, Prompt (caption, phrases, masks)
  preprocess.rs          resize, normalize, pad
  models/detector.rs     GroundingDino: load, stages, detect
  models/swin.rs         Swin-B
  models/neck.rs         ChannelMapper
  models/bert.rs         BERT
  models/encoder.rs      fusion, text, and deformable encoder layers
  models/decoder.rs      decoder, box branches
  models/msda.rs         multi-scale deformable attention
  models/position.rs     sine encodings, padding geometry
  models/adapter.rs      MASA adapter: FPN, DyHead deformable fusion
  models/track_head.rs   RoIAlign, embedding head, MasaTracking load
  models/tracker.rs      MasaTaoTracker
crates/masa/tests/frame0.rs  stage parity on one frame
crates/masa/tests/frames.rs  track ids on eight frames
tools/reference_frame.py     upstream fixture for those tests
examples/video_demo.rs   annotated video with track ids
examples/frame_timing.rs time per block, memory
tools/setup_cuda.sh      libdevice for --features cuda
cubecl.toml              CUDA kernel and autotune caches
vendor/pliron-llvm/      patched dependency for --features cuda
docs/architecture.md     what a frame does
docs/model-zoo.md        the one checkpoint
docs/minions_tracks.jpg  frames 0 and 3, track ids
```

## Build

Burn 0.22.1 asks for Rust 1.95. `rust-toolchain.toml` pins that toolchain.

```bash
cargo test
cargo test --release -p masa-burn -- --include-ignored
cargo run --release -p masa-burn --example video_demo -- /path/to/clip.mp4
cargo clippy --all-targets -- -D warnings
```

Without features the network runs on Burn's Flex backend, pure Rust on the CPU.

### CUDA

`--features cuda` runs it on the GPU. Burn's CUDA backend compiles kernels at run time through LLVM's NVPTX target, which is linked into the binary, and the driver loads the PTX. The binary is 156 MB with symbols stripped; the statically linked LLVM is about 77 MB of it, and the LLVM bundle has no shared library to link instead. The only CUDA file the driver lacks is libdevice, the math-function bitcode: `tools/setup_cuda.sh` copies it from NVIDIA's `nvidia-cuda-nvcc-cu12` wheel to `~/.local/share/masa-burn/cuda-12.9` (no sudo, the driver is not touched), and any CUDA toolkit has it too. `tools/cuda_env.sh` sets `CUDA_PATH` for that, `CUDARC_CUDA_VERSION` so the build does not look for `nvcc`, and `LLVM_SYS_231_PREFIX` for the LLVM the build downloads.

```bash
tools/setup_cuda.sh
source tools/cuda_env.sh
cargo run --release --features cuda -p masa-burn --example video_demo -- /path/to/clip.mp4 --fp16
MASA_PRECISION=f16 cargo test --release --features cuda -p masa-burn -- --include-ignored
```

`cubecl-cuda` 0.11.4 and `pliron-llvm` 0.19.0 do not build together as published; `vendor/pliron-llvm` is the one-line fix, applied through `[patch.crates-io]`. `MASA_DEVICE=cpu` keeps a CUDA build on the CPU. `cargo test` without `--features cuda` rebuilds the examples for the CPU, so build them again with the feature before running them on the GPU.

The crate's `cuda` feature also turns on Burn's `autotune`, `fusion`, and `persistence`, which `default-features = false` would otherwise drop; without autotuning, Burn's convolutions ran 10 to 60 times slower. Autotune results and compiled kernels are kept in `target/environment` (`cubecl.toml`, read from the working directory or a parent). What the first frame costs therefore depends on the cache:

| Situation | First frame |
| --- | --- |
| New machine, frame size, or precision (autotuning) | 2 to 6 minutes, once |
| After a rebuild (kernels recompile, autotune results kept) | about 20 s |
| Later runs of the same binary | about 1 s |

Kernels are cached per binary build and old ones are not pruned, so the cache grows with every rebuild (356 MB after a day of rebuilding here). Deleting `target/environment` clears both caches.

The PTX version is picked at run time from the driver. `CUDARC_CUDA_VERSION` only sets which driver API the bindings declare and which optional features cubecl may use; the driver functions cubecl calls date from CUDA 11.4 or earlier (the tensor-map ones, used only on Hopper and newer, from 12.0). So the default build should load on older drivers too, but it has only been run on driver 620 (CUDA 13).

On an RTX A2000 Laptop (4 GB), on `minions_rush_out.mp4`:

| Precision | Frame | Peak GPU memory | Against upstream |
| --- | --- | --- | --- |
| f32 | 0.9 s | 2.7 GB | 30/30 boxes on frame 0, scores within 0.02; 182 of 183 tracks on frames 0–7 with consistent ids |
| f16 (`--fp16`) | 0.53 s | 2.0 GB | 30/30 boxes, scores within 0.02; 182 of 183 tracks with consistent ids |
| bf16 (`--bf16`) | 0.50 s | 1.5 GB | less accurate: 29 of 30 boxes on frame 0; earlier, 763 of the 900 decoder queries and boxes down to IoU 0.89 |

f32 on CUDA is not bit-close to the CPU: Burn runs f32 matmuls and convolutions on TF32 tensor cores, about 1e-3 relative error, and there is no setting to turn that off. The tests check stages by mean and maximum error off Flex f32, compare the decoder's query selection as a set, and compare track ids by identity rather than number.

In fp16 a frame is 0.53 s against upstream's 0.44 s under autocast: Swin-B 0.20 s, the encoder 0.18 s, the MASA adapter 0.044 s, the track head 0.019 s. The whole 91-frame clip takes 48 s.

## License

Code in this repository is MIT. See [LICENSE](LICENSE).

The MASA method, the config, and `gdino_masa.pth` belong to their authors under Apache-2.0. Cite the paper if you use the model:

```text
@inproceedings{li2024matching,
  title={Matching Anything by Segmenting Anything},
  author={Li, Siyuan and Ke, Lei and Danelljan, Martin and Piccinelli, Luigi and Segu, Mattia and Van Gool, Luc and Yu, Fisher},
  booktitle={CVPR},
  year={2024}
}
```
