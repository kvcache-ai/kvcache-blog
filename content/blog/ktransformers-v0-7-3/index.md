---
title: "KTransformers v0.7.3 Speeds Up GLM-4.5-Air Full Fine-Tuning by 4.37×"
summary: "On eight RTX 5090s, loading busy experts on demand raised BF16 training throughput from 328 to 1,432 tokens/s. On a single RTX 5090, Qwen4-35B-A3B reached 37.57 output tokens/s with CUDA Graphs."
date: 2026-12-22
authors:
  - KTransformers Team
tags:
  - KTransformers
  - Fine-Tuning
  - MoE
  - SGLang
  - FP8
draft: false
showathome: true
commentable: false
home_weight: 202612220
image:
  preview_only: true
  alt_text: "An orange crane lifts the busiest robot and its stack of work onto a conveyor belt. AI-generated illustration."
---

![An orange crane lifts the busiest robot and its stack of work onto a conveyor belt. AI-generated illustration.](featured.png)

When we fine-tuned GLM-4.5-Air, all eight RTX 5090s would finish their work and sit idle while the CPU processed the last few busy experts.

We let the GPUs take over those experts. On the same server, BF16 full fine-tuning throughput rose from **328 to 1,432 tokens/s, a 4.37× speedup**.

[KTransformers v0.7.3](https://github.com/kvcache-ai/ktransformers/releases/tag/v0.7.3) brings on-demand expert loading to BF16 full fine-tuning. This release also adds single-GPU text inference for Qwen4-35B-A3B.

## Which experts should move to the GPU?

When we built KTransformers-FineTune, we found that some experts received only a few tokens at a time. The CPU could often finish the computation in less time than it took to copy the expert’s weights to the GPU. Running the forward and backward passes for those experts on the CPU also let us fine-tune large mixture-of-experts (MoE) models with limited GPU memory.

Longer sequences changed the trade-off. At each MoE layer, the router picks a few experts for each token. Across a batch, one expert might receive hundreds of tokens while another gets fewer than ten. In the next batch, a different expert might be the busiest.

![Four batches at the same MoE layer. Experts A and C run on the GPU in the first batch, B and D in the second, none in the third, and only C in the fourth.](expert-routing.svg)

**What if we waited until after routing to decide where to run each expert?**

At each MoE layer, KTransformers now counts the tokens routed to each expert across all GPUs and ranks the experts by load. The scheduler estimates how long the work would take on the CPU and GPUs, including the time to load weights and write gradients back. It then decides how many of the busiest experts to move. For a light batch, the CPU can handle every routed expert.

![The CPU handles 24 experts with 1,024 token assignments. Eight experts with 3,072 assignments run on the GPUs, one expert per GPU in this example.](on-demand-experts.svg "Warmer colors indicate more tokens. Solid arrows show weight transfers and dashed arrows show gradients returning to host memory. [View full-size diagram](on-demand-experts.svg)")

In this example, expert E₂ receives 8 tokens and E₁₇ receives 512. Their weights are the same size, so moving either expert costs about the same. **E₁₇ spreads that cost over 64 times as many tokens.** The scheduler leaves E₂ on the CPU and assigns E₁₇ to GPU 0.

Even when tokens arrive from all eight GPUs, GPU 0 processes all 512 tokens for E₁₇. That means **we only transfer E₁₇’s weights once per forward pass**. During backpropagation, GPU 0 writes the weight gradients directly to host memory. The CPU still manages the master weights, gradients and optimizer state.

## Full fine-tuning on two eight-GPU servers

We [benchmarked GLM-4.5-Air](https://github.com/kvcache-ai/ktransformers/pull/2297) on each server with on-demand loading off and on. All runs used BF16 full fine-tuning, a sequence length of 4,096 and a global batch size of 8. We measured a **4.37× speedup on the RTX 5090 server** and a **2.31× speedup on the RTX 4090 server**.

![Training throughput rose from 328 to 1,432 tokens/s on eight RTX 5090s and from 384 to 886 tokens/s on eight RTX 4090s.](full-finetuning.svg)

<details>
<summary>View training throughput in tokens/s</summary>

| Server | Off | On | Speedup |
| --- | ---: | ---: | ---: |
| 8 × RTX 5090, AMD EPYC 9355 | 328 | **1,432** | **4.37×** |
| 8 × RTX 4090, Intel Xeon 8488C | 384 | **886** | **2.31×** |

The speedup depends on hardware, sequence length and how the router distributes tokens.

</details>

We also ran two independent 32-step comparisons using the same random seed and data split. Mean validation loss was **1.33594 with on-demand loading and 1.32947 without it**. The losses were close over these short runs. Longer runs are needed to evaluate convergence.

In v0.7.3, on-demand loading is **enabled by default** for eligible single-node, multi-GPU BF16 full fine-tuning jobs. It requires legacy weight storage and non-reentrant gradient checkpointing. LoRA fine-tuning keeps its existing behavior.

To reproduce the GLM-4.5-Air runs, allow about **400 GB of shared memory** for expert weights and gradients, plus space for buffers and activations. See the [training configuration](https://github.com/kvcache-ai/ktransformers/blob/v0.7.3/doc/en/SFT/GPU-Experts-Full-FT.md#step-3-configure-training). Set `KT_GPU_EXPERTS=0` to measure your own baseline.

## Qwen4 on one RTX 5090

KTransformers now supports the official **BF16 and FP8** checkpoints for Qwen4-35B-A3B. With SGLang, you can run a local text inference service for a code editor or knowledge base.

The BF16 routed experts alone take up about 60 GiB, well over the 32 GB of memory on an RTX 5090. Keeping those weights in host memory makes it possible to serve the model on one card.

For models that support mixed expert placement, KTransformers can keep frequently used experts on the GPU. In our Qwen4 tests, the CPU ran all routed experts while the GPU handled attention and the shared expert.

During decoding, the GPU repeats a sequence of operations for every token. **CUDA Graphs** capture those operations and their dependencies so the CPU can launch the whole sequence at once. At batch size 1, BF16 throughput went from **15.73 to 37.57 output tokens/s**. FP8 went from **15.03 to 36.69 output tokens/s**.

![CUDA Graphs increased output throughput by 2.39× for BF16 with 22 CPU threads and 2.44× for FP8 with 18 CPU threads.](qwen4-inference.svg)

In the [SGLang-KT benchmark](https://github.com/kvcache-ai/sglang/pull/108), each request generated 36 tokens. We timed the entire request, including prefill and HTTP overhead, and took the median of three runs after one warmup. The two checkpoints used different CPU thread counts, so compare eager execution and CUDA Graphs **within each row**.

<details>
<summary>View output throughput in tokens/s</summary>

| Checkpoint | Eager | CUDA Graphs | Speedup |
| --- | ---: | ---: | ---: |
| BF16, 22 threads | 15.73 | **37.57** | **2.39×** |
| FP8, 18 threads | 15.03 | **36.69** | **2.44×** |

Both runs used one RTX 5090 and an AMD EPYC 9355 at batch size 1.

</details>

## Installation

Start with a fresh Python 3.11 or 3.12 environment on Linux x86-64 with glibc 2.35 or later. Choose the [v0.7.3 package](https://pypi.org/project/ktransformers/0.7.3/) for your workload.

**BF16 full fine-tuning** requires a CPU with AVX-512 BF16 or AMX BF16 support.

```bash
python -m pip install 'ktransformers[sft]==0.7.3'
```

**Qwen4 text inference** uses the SGLang integration.

```bash
python -m pip install 'ktransformers[sglang]==0.7.3'
```

Follow the [Qwen4 launch guide](https://github.com/kvcache-ai/ktransformers/blob/v0.7.3/doc/en/Qwen4-35B-A3B.md) for the settings that match your checkpoint. Keep prefix caching disabled with `--disable-radix-cache`.

## Acknowledgments

[@callmegaga](https://github.com/callmegaga) added an optional XMX backend for running experts on Intel Panther Lake integrated GPUs and enabled Intel NPUs to share the prefill work. [@leedongkun30-arch](https://github.com/leedongkun30-arch) added MXFP4 and BF16 expert training on Arm and extended on-demand expert scheduling to Ascend NPUs. These platform-specific features require a source build.

Thanks to [@JimmyPeilinLi](https://github.com/JimmyPeilinLi) for updating the KTransformers-FineTune paper and citation. Since v0.7.2, **16 contributors** have authored or co-authored **35 merged pull requests** in [KTransformers](https://github.com/kvcache-ai/ktransformers). Thanks to everyone who reviewed the changes and tested them on their own hardware.

### KTransformers-FineTune paper

[KTransformers-FineTune (KT-FT)](https://github.com/kvcache-ai/ktransformers/tree/v0.7.3/papers/kt-ft) · [arXiv:2612.13730](https://arxiv.org/abs/2612.13730) · [Full BibTeX](https://github.com/kvcache-ai/ktransformers/blob/v0.7.3/papers/kt-ft/CITATION.bib)

<details>
<summary>Show BibTeX citation</summary>

```bibtex
@misc{li2026ktft,
  title={KTransformers-FineTune: Beyond Offload with Layout-Aware and
         Schedule-Optimized Heterogeneous MoE Fine-Tuning},
  author={Peilin Li and Xingxing Hao and Hongbo Kang and
          Hongtao Chen and Weiyu Xie and Yujie Yang and Bowen Wu and
          Yaowei Zheng and Huanming Shen and Qingliang Ou and
          Boxin Zhang and Jingqi Tang and Ziwei Yuan and
          Jianwei Dong and Jiaheng Dai and Dongdong Kuang and
          Zhangchi Feng and Qianrui Yang and Shaoyuan Chen and
          Jiahao Wang and Yaochen Han and Yuening Zhu and
          Jiaqi Liao and Xianglin Chen and Zhiyuan Ai and
          Yongwei Wu and Mingxing Zhang},
  year={2026},
  eprint={2612.13730v2},
  archivePrefix={arXiv},
  primaryClass={cs.DC},
  url={https://arxiv.org/abs/2612.13730v2},
}
```

</details>
