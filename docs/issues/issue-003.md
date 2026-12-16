# masa-burn: GPU speed, kernel caches, tokenizer

Date: 2026-12-16. Clip: `minions_rush_out.mp4` (1920×1080, 91 frames). Prompt: `yellow_minions`. GPU: RTX A2000 Laptop (4 GB), driver 620. Follows [issue-002](issue-002.md) and works through its open issues.

## Result

One frame on the GPU takes 0.53 s in fp16 (was 1.58 s; upstream PyTorch under autocast takes 0.44 s) and 0.9 s in f32 (was 2.2 s; PyTorch 0.86 s). The 91-frame clip runs in 47 s (was 153 s), with a peak of 2.0 GB. On the CPU a frame takes 22 s (was 26 s).

Accuracy holds. On Flex f32, frames 0 to 7 give the same ids as upstream, boxes within 0.05 px, scores within 0.001. On CUDA, frame 0 finds all 30 upstream boxes, and 182 of 183 upstream tracks keep a consistent id, in both f32 and f16 (f16 was 181).

```bash
source tools/cuda_env.sh
cargo build --release --features cuda -p masa-burn --examples
./target/release/examples/video_demo minions_rush_out.mp4 --fp16
```

| fp16 block (ms) | Python | Before | Now |
| --- | --- | --- | --- |
| Swin-B | 175 | 358 | 204 |
| Neck | 2 | 82 | 3 |
| Encoder | 125 | 386 | 176 |
| Decoder | 20 | 41 | 28 |
| MASA adapter | 41 | 349 | 44 |
| Track head | 10 | 288 | 19 |
| Frame | 437 | 1,580 | 532 |

| Precision | Frame | Peak GPU memory |
| --- | --- | --- |
| f32 | 0.9 s | 2.7 GB |
| f16 | 0.53 s | 2.0 GB |
| bf16 | 0.50 s | 1.5 GB; 29 of 30 boxes on frame 0 |

## What was done

| Change | File |
| --- | --- |
| The `cuda` feature turns on Burn's `autotune`, `fusion`, `persistence` | `crates/masa/Cargo.toml` |
| Compiled-kernel cache on, autotune level `minimal` | `cubecl.toml` |
| DyHead's modulated deformable conv uses Burn's fused `deform_conv2d` on CUDA; Flex keeps `grid_sample` and a matmul | `models/adapter.rs` |
| DyHead's bilinear upsample uses `interpolate` instead of a grid built on the host | `models/adapter.rs` |
| RoIAlign on the device as `Wy · F · Wxᵀ` per box, in padded chunks of 64 boxes | `models/track_head.rs` |
| Tokenizer normalizes as `BertTokenizerFast`: NFD and drop nonspacing marks, drop control, format, private-use, and unassigned characters, split only on punctuation | `tokenizer.rs` (adds `unicode-normalization`, `unicode-properties`) |
| `FrameRequest.fp16` removed; precision is `set_precision` before the load | `infer.rs`, examples, tests |
| Release builds strip symbols | `Cargo.toml` |
| README: CUDA caches, first-frame costs, driver versions, new timings | `README.md` |

New tests:

- `separable_roi_align_matches_the_mmcv_loop`: the device RoIAlign against mmcv's CPU loop, kept in the test, on interior, edge, partly outside, wide, and degenerate boxes, within 1e-5.
- `grid_sample_deform_conv_matches_deform_conv2d`: the Flex path against Burn's `deform_conv2d`, the CUDA path, at strides 1 and 2, with offsets past the border.
- `text_outside_ascii_tokenizes_like_bert_tokenizer_fast`: nine prompts with ids and character spans from `transformers` 4.38.2: accented, Vietnamese, `İ`, U+200B and the soft hyphen, `©` and `€`, CJK, Devanagari, a ligature.

All 30 unit tests and the 16 fixture tests pass on Flex f32, CUDA f32, and CUDA f16. Clippy is clean with and without `--features cuda`.

## What was found

- **Burn's CUDA backend had no autotuning.** `burn` is built with `default-features = false`, which also drops `burn-cuda`'s defaults, `autotune` and `fusion`. Every convolution then took one fallback kernel: a 1×1 conv on the neck's first level took 31 ms against 0.5 ms for the same matmul, a 3×3 conv at 256×96×168 took 63 ms, and each of the track head's four 3×3 convs on 300 boxes took 53 ms. With autotune they take 0.2 to 1.8 ms. This, not the host RoIAlign, was most of the track head's 288 ms and the neck's 82 ms.
- **`grid_sample` is slow on CUDA.** A 9-tap sample at the adapter's first level took 24 ms; `deform_conv2d`, which computes the same columns and the matmul, took 3.8 ms.
- **Flex's `deform_conv2d` runs on one thread** for a batch of one: it parallelizes over the batch and calls GEMM with `Parallelism::None`. Using it on the CPU took the adapter from 3 s to 9 s, so the CPU keeps `grid_sample`.
- **mmcv's RoIAlign factors by axis.** Each bilinear weight is a row weight times a column weight, and a sample outside the map drops out of either factor, so a box's pool is exactly `Wy · F · Wxᵀ`. Only the two small weight matrices come from the host.
- **Changing shapes are expensive.** Pooling each level's boxes in uneven chunks gave new matmul shapes on some frames, each autotuned and compiled mid-video (frames of 6.9 s and 1.5 s). Padding to whole chunks of 64 keeps every frame at 0.5 s.
- **Persistence and its costs.** Autotune results persist by default once `persistence` is on; compiled kernels persist only with `compilation.cache = true`. Both live in `target/environment`.

    | Situation | First frame |
    | --- | --- |
    | New machine, frame size, or precision | 2 to 6 min, once (bf16 took 4.4 min) |
    | After a rebuild: kernels recompile, autotune results kept | about 20 s |
    | Later runs of the same binary | about 1 s |

    `minimal` autotuning gave the same frame time as `balanced` and halved the cold start (190 s against 322 s). The autotune checksum covers the candidate list, so changing the level re-tunes everything once.
- **TF32 in f32.** Burn's matmul switches f32 to TF32 whenever tensor cores are present (`adjust_dtypes` in `cubek-matmul`), and the autotuned implicit-GEMM convolutions do the same. Burn has no setting to turn it off. One frame-0 box then scores 0.268 against upstream's 0.279, so `frame0_boxes_match_upstream` allows 0.02 on CUDA f32, the half-precision bound.
- **The driver floor in issue-002 was wrong.** cubecl picks the PTX version from the driver at run time (`PtxVersion::for_driver`, back to CUDA 10), and cudarc loads each driver function on its first call. The functions cubecl calls date from CUDA 11.4 or earlier; the tensor-map ones, used only on Hopper and newer, from 12.0. `CUDARC_CUDA_VERSION=12090` gates only optional features (fast `tanh`, vector f32 atomics on sm_90, TMA modes).
- **Binary size.** Unstripped, the CUDA binary grew to 198 MB with autotune and fusion; stripped it is 156 MB. LLVM is about 77 MB of it, and `tracel-llvm` ships only static libraries, so it can't be linked dynamically.
- **Tokenizer details from `BertTokenizerFast`.** Control characters are dropped before whitespace is looked at, so U+0085 joins words instead of splitting them. Only Mn marks are stripped: Devanagari's spacing vowel signs (Mc) stay. Symbols such as `©` and `€` stay inside the word; the en dash splits off. The ligature `ﬁ` is kept, since NFD does not decompose it.
- **`cargo test` without `--features cuda` rebuilds the example binaries for the CPU.** A demo run after one ran on Flex in f16 at 55 s a frame.
- **`CUBECL_ENVIRONMENT` selects a separate cache database.** Measuring the autotune level with it set left a second 356 MB database until it was renamed back to `default.db`.

## Future work

1. **Encoder and decoder deformable attention.** `models/msda.rs` samples with `grid_sample`, the op that measured six times slower than `deform_conv2d` on the adapter. The encoder is 176 ms against PyTorch's 125. Profile `grid_sample` inside the encoder first; if it dominates, a fused multi-scale deformable attention kernel in CubeCL, like mmcv's, is the next speedup.
2. **Swin-B: 204 ms against 175.** Check what fusion leaves unfused in window attention (the shift, the mask, the relative position bias), and whether Burn's attention op can take the window batch.
3. **Cold start on a new machine or frame size.** 2 to 6 minutes of autotuning. `cubecl-environment` can export and import a cache bundle; ship one tuned for 1344×768 on common GPUs, or warm up on the first frame before a video starts.
4. **Kernel cache growth.** Kernels are cached per binary build and old builds are never pruned (356 MB after a day of rebuilds). Prune by build id, or clear `target/environment` from a cleanup script.
5. **Separate CUDA target directory.** Set `CARGO_TARGET_DIR=target/cuda` in `tools/cuda_env.sh` so CPU and CUDA builds stop overwriting each other's example binaries. The autotune and kernel caches would then need a fixed `environment.path` in `cubecl.toml`.
6. **Older drivers.** The analysis says a driver from CUDA 11.4 should load the default build on Ampere or Ada; only driver 620 has been run.
7. **f32 without TF32.** If bit-closeness on CUDA matters, Burn needs an option to keep f32 matmuls and convolutions out of TF32; upstream issue.
8. **Flex `deform_conv2d` threading.** Parallelize over output positions or let GEMM use threads, then drop the `grid_sample` path; upstream issue to Burn.
9. **Binary size.** Build LLVM with only the NVPTX target as a shared library, or try cubecl's CUDA C++ backend, which compiles through NVRTC instead of LLVM but needs NVRTC at run time.
10. **Free-form prompts.** Upstream picks phrases from a plain-string prompt with an NLTK noun-phrase chunker; the port splits on `.`. Class names match, but a sentence like `a man in a red shirt` will not. Port the chunker's grammar or document the limit at the API.
11. **bf16.** 29 of 30 boxes on frame 0, and earlier 763 of 900 decoder queries. Find which blocks lose the most, and keep those in f16 or f32.
12. **Half-precision sampling positions.** `deform_conv2d` computes sampling positions in the tensor's float type, so in f16 a position near pixel 168 rounds to 0.125 px. mmcv's half kernel does the same, so it matches upstream, but casting offsets to f32 might be worth its cost.
13. **Fixtures.** The 285 MB reference tensors are outside git; publish them as a Hugging Face dataset so the parity tests run on another machine without the Python environment.
14. **Commit.** Nothing in the crate is committed yet.
