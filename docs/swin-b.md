Yes. There are several useful research papers, official benchmarks, and implementation-level measurements for **Swin-B inference latency and CUDA kernel optimization**.

I found some actual numbers, including a particularly useful benchmark comparing PyTorch, ONNX Runtime, and TensorRT.

The important distinction: most academic papers report end-to-end latency or throughput, while relatively few publish latency for every individual CUDA kernel.

## **1. Actual benchmark numbers**

### **A. Swin-B on Jetson Orin Nano**



Direct Swin-B benchmark

[image](https://www.google.com/s2/favicons?domain=https://www.researchgate.net\&sz=32)

ResearchGate



A comparative study reports the following measurements:

- Model: Swin-Base
- Input: 224 × 224
- Batch size: 1
- Metric: inference latency

| Framework    | Latency  |
| ------------ | -------- |
| PyTorch      | 83.81 ms |
| ONNX Runtime | 65.98 ms |
| TensorRT     | 60.11 ms |

This gives:

- ONNX Runtime: approximately 21% faster than PyTorch.
- TensorRT: approximately 28% faster than PyTorch.

This is useful evidence that execution backend and operator fusion have a substantial impact on Swin-B latency.

### **B. Swin-B on NVIDIA B200**



Official NVIDIA benchmark

[image](https://www.google.com/s2/favicons?domain=https://developer.nvidia.com\&sz=32)

NVIDIA Developer



| Parameter        | Value          |
| ---------------- | -------------- |
| GPU              | NVIDIA B200    |
| Framework        | TensorRT       |
| Precision        | FP8            |
| Batch size       | 64             |
| Throughput       | 4,886 images/s |
| Reported latency | 13.10 ms       |

This is a large-batch data-center result, not comparable directly to batch-1 latency.

### **C. Original Swin Transformer paper — kernel/attention-level measurements**

This is especially relevant to your question.

The original paper, [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://wiki.papiers.ai/arxiv/2103.14030?utm_source=chatgpt.com), includes a comparison of different window-attention implementations on NVIDIA V100.

Published research baseline

| Attention implementation | Stage 1  | Stage 2 | Stage 3 | Stage 4 | Swin-B FPS |
| ------------------------ | -------- | ------- | ------- | ------- | ---------- |
| Naive sliding window     | 122.5 ms | 38.3 ms | 12.1 ms | 7.6 ms  | 77         |
| Optimized sliding window | 7.6 ms   | 4.7 ms  | 2.7 ms  | 1.8 ms  | 187        |
| Window, no shift         | 2.8 ms   | 1.7 ms  | 1.2 ms  | 0.9 ms  | 280        |
| Shifted window, padding  | 3.3 ms   | 2.3 ms  | 1.9 ms  | 2.2 ms  | 236        |
| Shifted window, cyclic   | 3.0 ms   | 1.9 ms  | 1.3 ms  | 1.0 ms  | 278        |

These are attention-module measurements per stage, not individual CUDA kernel timings.

The important finding: cyclic shifting is substantially more efficient than padding, and the paper reports 18% higher Swin-B throughput than its padding implementation.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://wiki.papiers.ai\&sz=32)

Papiers+1



### **D. Faster Swin-B through fused operations**

Another interesting research direction is *Faster Inference of Integer SWIN Transformer by Removing the GELU Activation*.



Kernel-level measurements

[image](https://www.google.com/s2/favicons?domain=https://eiw2024.github.io\&sz=32)

eiw2024.github.io



Reported Swin-Base latency:

| Implementation          | Precision | Latency   |
| ----------------------- | --------- | --------- |
| Baseline                | FP32      | 157.31 ms |
| Half precision          | FP16      | 58.39 ms  |
| FasterTransformer       | INT8      | 35.55 ms  |
| Proposed implementation | INT8      | 31.66 ms  |

The paper also reports individual fused-operation timings:

| Fused operation | Latency |
| --------------- | ------- |
| Operation 1     | 0.57 ms |
| Operation 2     | 2.53 ms |
| Operation 3     | 5.44 ms |
| Operation 4     | 1.57 ms |
| Operation 5     | 3.89 ms |
| Operation 6     | 2.69 ms |

These are fused-operation measurements, not necessarily single CUDA kernel launch times. The hardware and measurement configuration should be checked before comparing these numbers with your own GPU.

## **2. Newer implementation worth studying**

[Flash Attention. Forward and Backward pass derivation… | by joydeep bhattacharjee | Medium](https://images.openai.com/static-rsc-4/g1WotWrlm-DixqHLHosot6uR-SqN7rQZBK9EMkbgdk6EP39O-4rOfeq8mrErU21qGaH6CtY79dmw_VJyNDie8Od9wC9osiiOcSGGDQSlYK4K2G9ISwcdbVGwYJ9zrMFP7XXTiPe46FCHenFl_H7knG2j8qojYu7fFv-3RUVJEk4?purpose=inline)

**Flash Window Attention (2025)**

[Read paper on arXiv](https://arxiv.org/abs/2501.06480?utm_source=chatgpt.com)

- Up to 3× faster attention computation.
- Up to 30% faster end-to-end execution.
- Designed specifically for Swin's many short attention windows.

One important caveat: the reported attention-level speedup is not the same as a 3× improvement in the whole model. The paper's methodology has also attracted questions about matching the actual Swin window size and reproducibility.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arXiv+1



## **3. Another useful implementation benchmark: optimized Swin kernels**

I also found an implementation called [FastForks Swin benchmarks](https://fastforks.dev/models/swin?utm_source=chatgpt.com).

It compares multiple implementations on RTX 5060 Ti 16GB:

| Implementation           | Precision | Latency  |
| ------------------------ | --------- | -------- |
| Original                 | FP32      | 15.00 ms |
| Original + autocast      | FP16      | 19.10 ms |
| Portable optimized       | FP16      | 10.80 ms |
| Custom kernels           | FP16      | 2.15 ms  |
| Portable + torch.compile | —         | 4.19 ms  |
| TensorRT                 | FP16      | 1.48 ms  |

This is an interesting engineering benchmark, not a peer-reviewed result. Its custom kernels achieve roughly 7× the original FP32 speed. The FP16 autocast result is actually slower, illustrating why precision alone doesn't guarantee faster execution.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://fastforks.dev\&sz=32)

fastforks+1



## **4. What I recommend benchmarking on your RTX A2000**

Your RTX A2000 Laptop GPU has 4GB VRAM, so I would focus on batch-1 inference and kernel launch overhead, rather than large-batch throughput.

I would build a benchmark with four levels:

| Level | What to measure                  |
| ----- | -------------------------------- |
| L1    | Individual CUDA operators        |
| L2    | Attention block (W-MSA / SW-MSA) |
| L3    | Transformer stage (1–4)          |
| L4    | Complete Swin-B inference        |

**Kernel-level breakdown:**

- Patch embedding / Conv2D
- Window partition / reverse
- Cyclic shift / roll
- QKV linear projection
- Attention QKᵀ
- Relative position bias
- Softmax
- Attention × V
- Output projection
- LayerNorm
- MLP / GELU
- Patch merging

Record latency in microseconds for individual kernels and milliseconds for complete blocks.

## **5. Recommended research and code**

| Resource                                                                                                                 | Why it matters                         |
| ------------------------------------------------------------------------------------------------------------------------ | -------------------------------------- |
| [Microsoft Swin Transformer](https://github.com/microsoft/swin-transformer?utm_source=chatgpt.com)                       | Official implementation and baseline   |
| [Flash Window Attention](https://arxiv.org/abs/2501.06480?utm_source=chatgpt.com)                                        | Specialized attention optimization     |
| [Faster Integer Swin](https://eiw2024.github.io/assets/posters/19.pdf?utm_source=chatgpt.com#page=1)                     | Fused operations and quantization      |
| [FastForks](https://fastforks.dev/models/swin?utm_source=chatgpt.com)                                                    | Practical optimized kernel comparisons |
| [NVIDIA AI Benchmarks](https://developer.nvidia.com/ai-hardware-benchmarks?ncid=ref-inpa-611229\&utm_source=chatgpt.com) | Official GPU performance measurements  |

**My recommendation:** Don't use the 278 FPS from the original Swin-B paper as an RTX A2000 target. That is a V100 result. I haven't found a sufficiently controlled published Swin-B kernel-by-kernel benchmark on the RTX A2000 Laptop 4GB.

Instead, use the V100 paper as an architectural reference and establish your own A2000 baseline.

The most interesting optimization experiment would be:

1. Original PyTorch implementation.
2. PyTorch FP16.
3. `torch.compile`.
4. Triton fused window-attention kernels.
5. TensorRT FP16.

Compare not only total latency but also the number of kernel launches, GPU occupancy, memory bandwidth, and time spent in each operator.

That would give you a meaningful performance study rather than just a model inference FPS comparison.