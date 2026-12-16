# masa-burn: from no boxes to MASA tracking on the GPU

Date: 2026-12-16. Clip: `minions_rush_out.mp4` (1920×1080, 91 frames, 23.976 fps). Prompt: `yellow_minions`. Checkpoint: `gdino_masa.pth`. Follows [issue-001](issue-001.md), where the demo wrote the clip with no boxes because only four patch-embed tensors loaded and the detection head never ran.

## Result

`Masa::track_frame` now runs the whole upstream inference path: Grounding DINO Swin-B detection, the MASA adapter, the track head, and `MasaTaoTracker`. All 1,123 tensors it needs load from the checkpoint by name.

- On the CPU (Flex), frames 0 to 7 return the same track ids as upstream MASA on every frame, boxes within 0.05 px, scores within 0.001.
- On the RTX A2000 (4 GB), the full 91-frame clip runs in 153 s in fp16, 1.6 to 1.7 s per frame, peak 1,967 MiB. Output: `demo_outputs/minions_rush_out.mp4`, tracks drawn at score 0.2 or higher, colored and labeled by id.

```bash
tools/setup_cuda.sh          # once: libdevice for the CUDA backend
source tools/cuda_env.sh
cargo run --release --features cuda -p masa-burn --example video_demo -- minions_rush_out.mp4 --fp16
```

## How it was checked

`tools/reference_frame.py` runs upstream MASA (CPU, fp32) in the `2026-12-masa-next-box` environment and writes every stage's tensors to `demo_outputs/reference/frame0.safetensors`, and with `--frames 8` each frame's pixels, boxes, embeddings, and ids to `frames0-7.safetensors`. Each Rust stage was written test-first against those tensors, fed the upstream input of that stage so errors do not compound.

On Flex f32, frame 0:

| Stage | Max abs error against upstream |
| --- | --- |
| Resize, normalize, pad | 8e-7 |
| Swin-B (3 levels) | 5e-4 |
| Neck | 1.1e-4 |
| BERT, `text_feat_map` | 3e-6, 4e-5 |
| Encoder (memory, text memory) | 2e-5, 1e-5 |
| Query selection (900 queries) | 4e-7, same queries in the same order |
| Decoder layer 0 / layer 6 | 3e-5 / 1e-2 (mean 3e-5); float32 rounding grows about 3× per layer |
| Head | all 30 boxes at score ≥ 0.2, IoU ≥ 0.99, score within 0.001 |
| FPN / full adapter | 3e-6 / 3.4e-5 |
| RoIAlign / embeddings | 6e-7 / 2e-6 |
| Tracker (upstream embeddings in) | identical ids and boxes on 8 frames |

Tests: `crates/masa/tests/frame0.rs` (14) and `tests/frames.rs` (2), plus 27 unit tests. `cargo test --release -p masa-burn -- --include-ignored`. Clippy is clean with and without `--features cuda`.

## What was built

| Piece | File |
| --- | --- |
| Float32 resize like `inference_masa` (it casts frames to float32 before `cv2.resize`), ImageNet normalize, pad after normalize | `preprocess.rs` |
| `bert-base-uncased` WordPiece (vocab bundled), caption with `". "` appended, per-phrase attention mask, position ids, phrase tokens | `tokenizer.rs` |
| Swin-B with checkpoint field names, padding, shifted-window mask, mmcv patch-merge order | `models/swin.rs` |
| ChannelMapper neck | `models/neck.rs` |
| BERT as Hugging Face `BertModel` | `models/bert.rs` |
| Multi-scale deformable attention (mmcv PyTorch path) | `models/msda.rs` |
| Encoder: fusion, text, and deformable layers | `models/encoder.rs` |
| Query selection, decoder with box refinement, box branches | `models/decoder.rs`, `models/detector.rs` |
| Sine encodings, padding masks, valid ratios | `models/position.rs` |
| MASA adapter: FPN with BatchNorm, three DyHead blocks of modulated deformable convolution | `models/adapter.rs` |
| RoIAlign (mmcv `aligned=True`, adaptive sampling) on the host, QuasiDense embedding head | `models/track_head.rs` |
| Whole frame: one Swin pass shared by detector and adapter, text features cached per prompt | `lib.rs` (`Masa::track_frame`) |
| Device and precision: `inference_device()`, `set_precision()`, `load_checkpoint_on()`, `match_device_precision()` | `lib.rs` |
| Demo with ids, per-frame timing, PNG of frame 0; per-block timing with GPU memory | `examples/video_demo.rs`, `examples/frame_timing.rs` |

Removed: the placeholder `GroundingStack`, `MsDeformAttn`, `ModulatedDeformConv`, the patch-embed-only loader, and the single-sample `roi_align` / `deform_sample` / `ms_deform_attn` in `models/ops.rs`.

## Issues found and fixed

Bugs in the earlier scaffold:

- The frame went into the network as RGB / 255. Upstream normalizes with the ImageNet mean and std on 0–255 RGB, and pads with zeros after normalizing.
- The Swin block had no attention residual, rolled only the height axis, had no shifted-window mask, and merged patches in timm's channel order instead of mmcv's `nn.Unfold` order.
- The tracker's distractor removal compared a low-score box only with kept boxes. Upstream compares with every higher-scoring box, dropped or not. On frame 1 this kept an extra track (id 21).
- The demo cleaned `yellow_minions` to `yellow minions`. Upstream sends a plain string as written with `". "` appended, which tokenizes differently.
- `burn` was built with `default-features = false`, so Flex ran on one thread with no SIMD. Adding `rayon` and `simd` took a CPU frame from 35.9 s to 21.1 s of detection with identical boxes.
- ffmpeg converted YUV with the file's BT.709 tag; OpenCV, and so upstream, uses BT.601. `-vf scale=in_color_matrix=bt601` makes the decoded frame identical to OpenCV's in every pixel. Frame 0 went from 29 boxes (top 0.408) to upstream's 30 (top 0.405).

Upstream behavior that had to be copied, not fixed:

- The fusion layer's text "mask" is filled into a bool tensor, so it adds 1.0 to every score; the softmax ignores it.
- The fusion residual is added to the normalized features.
- DyHead's upper branch convolves the coarser level with an offset and mask sized for the finer level. mmcv reads the leading part of that buffer as if it were the smaller size; the port reads it the same way. The adapter matched only with this.
- A plain-string prompt picks phrases with an NLTK noun-phrase chunker. The port splits on `.` instead, which gives the same phrases for class names.

GPU setup:

- The CUDA toolkit is not installed and `sudo` was not available. The backend turned out to need only the driver and libdevice (`nvvm/libdevice/libdevice.10.bc`, 475 KB). `tools/setup_cuda.sh` copies it from NVIDIA's `nvidia-cuda-nvcc-cu12` wheel to `~/.local/share/masa-burn/cuda-12.9`. `nvcc` is replaced at build time by `CUDARC_CUDA_VERSION=12090`. NVRTC and the CUDA headers, which the first version of the script also installed, are not used by the default LLVM backend.
- `llvm-sys` could not find the LLVM 23.1 that `tracel-llvm-bundler` downloads; `cuda_env.sh` sets `LLVM_SYS_231_PREFIX` to it.
- `cubecl-llvm` 0.11.4 builds `llvm-sys` with `disable-alltargets-init`, and `pliron-llvm` 0.19.0, the only 0.19 release, imports the functions that feature removes. The published crates do not build together. `vendor/pliron-llvm` declares those ten functions `extern "C"` (the bundler compiles them), applied through `[patch.crates-io]`.
- The prediction was that fp32 would not fit in 4 GB. It fits: 2.6 GB peak. fp16 peaks at 2.0 GB.
- GPU tests ran out of memory when run one after another, each loading its own model; the test helper now calls `memory_cleanup()` first.
- f32 on CUDA is not bit-close to the CPU because Burn's matmul uses TF32 tensor cores (about 1e-3 relative). Near-ties among the 900 query scores then rank differently. Off Flex f32 the tests check stages by mean and maximum error, compare the selected queries as a set, and compare track ids by identity.

## Speed

Per frame, with a device sync after each block. Python is upstream MASA in the same environment.

| | Python | Rust |
| --- | --- | --- |
| CPU fp32 | 13.5 s | 26 s (detection 19–21 s, adapter 3 s) |
| GPU fp32 | 861 ms | 2,130–2,290 ms |
| GPU fp16 (Python: autocast) | 437 ms | 1,580 ms |

GPU fp16 by block:

| Block | Python | Rust |
| --- | --- | --- |
| Swin-B | 175 ms | 358 ms |
| Neck | 2 ms | 82 ms |
| Encoder | 125 ms | 386 ms |
| Decoder | 20 ms | 41 ms |
| MASA adapter | 41 ms | 349 ms |
| Track head | 10 ms | 288 ms |

Accuracy on the GPU:

| Precision | Frame 0 boxes at ≥ 0.2 | Tracks on frames 0–7 with consistent ids |
| --- | --- | --- |
| f32 | 30 / 30 | 182 / 183 |
| f16 | 30 / 30, scores within 0.015 | 181 / 183 |
| bf16 | IoU down to 0.89; 763 of 900 decoder queries | not recommended |

## Open issues

Status on 2026-12-16. Four are fixed, one was a wrong claim, one is partly fixed, and the last two are not code problems.

- **Fixed: GPU speed.** A frame is 0.53 s in fp16 (was 1.58 s; PyTorch 0.44 s) and 0.9 s in f32 (was 2.2 s; PyTorch 0.86 s). The 91-frame clip takes 48 s (was 153 s). The main cause was not where this list put it: `burn` is built with `default-features = false`, which also dropped the CUDA backend's `autotune` and `fusion`. Without autotuning, every convolution took a slow fallback kernel: a 1×1 conv on the neck's first level took 31 ms against 0.5 ms for the same matmul, and each of the track head's four 3×3 convs took 53 ms. The `cuda` feature now names `burn/autotune`, `burn/fusion`, and `burn/persistence`. On top of that, the adapter calls Burn's fused `deform_conv2d` on CUDA (the CPU keeps `grid_sample` and a matmul, because Flex runs `deform_conv2d` on one thread), and RoIAlign runs on the device as two matmuls per box, `Wy · F · Wxᵀ`, since mmcv's bilinear weights factor by axis. Boxes are pooled in chunks of 64, padded, so the matmul shapes do not change from frame to frame. A short chunk made new shapes appear mid-video, each autotuned and compiled, and frames took up to 6.9 s.

    | Block (fp16, ms) | Python | Before | After |
    | --- | --- | --- | --- |
    | Swin-B | 175 | 358 | 204 |
    | Neck | 2 | 82 | 3 |
    | Encoder | 125 | 386 | 176 |
    | Decoder | 20 | 41 | 28 |
    | MASA adapter | 41 | 349 | 44 |
    | Track head | 10 | 288 | 19 |
    | Frame | 437 | 1,580 | 532 |

- **Fixed: first GPU frame.** Burn's `persistence` keeps autotune results in `target/environment`, and `cubecl.toml` turns on the compiled-kernel cache next to them. The first frame is about 1 s on later runs of the same binary and about 20 s after a rebuild (kernels recompile; autotune results survive). Tuning now exists, so a new machine, frame size, or precision pays 2 to 6 minutes once; `cubecl.toml` sets autotune to `minimal`, which halved that against `balanced` with the same frame time.
- **Corrected: driver version.** The build does not need a CUDA 12.9 driver. cubecl picks the PTX version from the driver at run time (down to CUDA 10), and cudarc loads each driver function on its first call. The functions cubecl calls date from CUDA 11.4 or earlier; the tensor-map ones, used only on Hopper and newer, date from 12.0. `CUDARC_CUDA_VERSION` only gates optional features cubecl may use. Drivers older than 620 are still untested.
- **Fixed: tokenizer.** It now does what `BertTokenizerFast` does: NFD and drop nonspacing marks before lowercasing, drop every control, format, private-use, and unassigned character (U+200B, the soft hyphen), and split only on punctuation, not on symbols like `©`. Nine prompts (accented, Vietnamese, `İ`, zero-width characters, symbols, CJK, Devanagari, ligatures) match `transformers` 4.38.2 in ids and character spans.
- **Fixed: `FrameRequest.fp16`.** Removed. Burn fixes a device's float type before its first tensor and the weights are stored in it, so a per-call flag could not be honored; precision is `set_precision` before the load.
- **Partly fixed: binary size.** Release builds strip symbols. The CUDA binary is 156 MB with autotune and fusion compiled in (198 MB unstripped). LLVM is about 77 MB of it, and `tracel-llvm` ships only static libraries.
- **Unchanged, by design: fixtures and LLVM outside git.** The fixtures are 285 MB and gitignored with the weights; tests that need them print why and skip; `tools/reference_frame.py` regenerates them. The LLVM bundle is downloaded by the build.
- **Unchanged: nothing is committed.** Waiting for the go-ahead.

Two more things showed up:

- With autotuning, f32 convolutions also run on TF32 tensor cores, like the matmuls already did, and Burn has no setting to turn that off. One frame-0 box then scores 0.268 against upstream's 0.279, so the CUDA f32 score tolerance in `frame0_boxes_match_upstream` is 0.02, the half-precision bound. Tracking is unchanged: 182 of 183 tracks in f32, and 182 of 183 in f16 (was 181).
- `cargo test` without `--features cuda` rebuilds the example binaries for the CPU. A demo run after that ran on Flex in f16 at 55 s a frame. Build the examples with the feature again before running them on the GPU.
