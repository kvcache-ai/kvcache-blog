---
title: "Mooncake on AWS EFA: Moving KV Cache over a Connectionless Fabric"
summary: "AWS EFA moves data over SRD, a reliable transport that is connectionless by design, while Mooncake's RDMA transport is built on connections. We built a native EFA transport on libfabric that embraces SRD's connectionless model instead of emulating connections. It reaches 97.5% of line rate GPU-to-GPU, registers memory up to 6.7× faster at bring-up, brings up TB-scale Mooncake Store pools in under a minute with huge pages, ships in the default Mooncake wheel, and works with SGLang and vLLM by setting one parameter."
date: 2026-12-16
authors:
  - Mooncake community
tags:
  - Mooncake
  - AWS EFA
  - Transfer Engine
  - SGLang
  - vLLM
  - PD Disaggregation

draft: false
showathome: true
commentable: false
home_weight: 202612160
image:
  preview_only: true
  alt_text: "Mooncake on AWS EFA"
---

## Why EFA Needed Its Own Transport

Prefill/decode (PD) disaggregation puts a cross-node KV cache transfer in front of every first token. In Mooncake, that transfer goes through the **Transfer Engine**, as do the KV pool in Mooncake Store, peer-to-peer weight updates, and SSD tiering. vLLM and SGLang integrate against this one interface.

On AWS, GPU instances talk to each other over the **Elastic Fabric Adapter (EFA)**, which takes a different approach from InfiniBand and RoCE. Its transport, **SRD (Scalable Reliable Datagram)**, is reliable and **connectionless**: the NIC spreads each flow's packets across many network paths, retransmits in hardware, and does not require delivery in order. That is what lets it route around congestion and link failures in a large, shared cloud network without relying on a lossless fabric, and a new peer is just a new address rather than a new connection.

Mooncake's RDMA transport is built around RC (Reliable Connection) queue pairs, the connection model of InfiniBand and RoCE. SRD does not use that model, so rather than porting the RDMA transport, we gave Mooncake a transport designed for SRD from the start.

The new transport runs on libfabric's `FI_EP_RDM` endpoint over SRD. Since the first PR ([#1509](https://github.com/kvcache-ai/Mooncake/pull/1509)) in February 2026, more than 40 EFA PRs have been merged, many of them from contributors outside AWS. Today the transport:

- ships in the **default** Mooncake wheels (x86_64 and aarch64, since 0.3.14), so one package covers EFA, InfiniBand and RoCE;
- moves **CUDA GPU memory, host memory, and AWS Trainium (Neuron) HBM** directly over EFA.

This post covers what had to change, how fast the result is, and how to turn it on.

## How We Adapted Mooncake to SRD

### 1. A peer is an address, not a connection

Our first version carried over the connection habit from ibverbs and opened a set of endpoints per peer. Every endpoint takes a hardware queue pair (QP), and a NIC has a fixed number of them (`max_qp`), so with *q* QPs per peer on a local NIC, a NIC serves at most ⌊Q/q⌋ peers. On `p6-b300` (Q = 768, a peer spanning 16 NICs) that design tops out at 48 peers.

SRD needs no connection per peer, only an address. The transport now opens **one shared endpoint per local NIC**, and a peer is a row (`fi_addr_t`) in that endpoint's address vector ([#1944](https://github.com/kvcache-ai/Mooncake/pull/1944)).

<center><img src="peer-addressing.png" alt="Per-peer endpoints vs. one shared endpoint per NIC" style="width:100%; max-width:1100px"/></center>

<center><p>Figure 1. Left: the first design, where each peer uses QPs on every NIC. Right: the shipped design, where QP usage stays at one per NIC however many peers there are.</p></center>

QP usage no longer grows with the number of peers, so the ceiling is gone, not just raised. On `p5`, where one NIC has 256 QPs, a NIC now admits peers well past 256 at a flat ~15.5 ms each. Connecting to a new peer is also much cheaper, because there is no endpoint to create and enable per NIC pair: on `p5en`, a new peer's first batch across all 16 × 16 NIC pairs takes **33.6 ms instead of 8.95 s (266×)**.

### 2. Mooncake Store: terabytes of host memory

A Store node pools hundreds of gigabytes to terabytes of host DRAM, and every byte must be registered with EFA before a peer can read it. Two properties of NIC memory registration matter at this size:

- **`max_mr_size`** caps a single registration (192 GB on `p5en`).
- **The NIC's page table** holds about 22 million entries. With 4 KB pages that maps **about 88 GiB per NIC**; with 2 MB pages, about 44 TB.

So TB-scale Store pools are backed by **huge pages**, and Mooncake takes care of most of it:

- **Huge pages by default.** The Store allocates its segment as transparent huge pages (THP) and interleaves it across NUMA nodes ([#4393](https://github.com/kvcache-ai/Mooncake/pull/4393)). The EFA transport recognizes THP-backed memory and maps it as 2 MB pages on every NIC ([#4564](https://github.com/kvcache-ai/Mooncake/pull/4564)). No host configuration is needed, and even on a busy, fragmented `p5en` host, 8 ranks × 190 GiB set up in 40 s.
- **Pools of any size.** A pool larger than `max_mr_size` is split into chunks automatically, each planned against the page-table budget ([#1912](https://github.com/kvcache-ai/Mooncake/pull/1912)).
- **Fast hugetlb setup.** If you reserve hugetlb pages, the Store faults them in in parallel ([#5457](https://github.com/kvcache-ai/Mooncake/pull/5457)).
- **Scale out while running.** A Store node added to a running cluster is usable by existing clients without restarting them ([#4970](https://github.com/kvcache-ai/Mooncake/pull/4970)).

| Store node | Pool | Pages | Setup | Bandwidth to one client |
|---|---|---|---|---|
| `p6-b200.48xlarge` (8 EFA) | 1 TiB | THP (default) | 26.9 s | — |
| `p5en.48xlarge` (16 EFA) | 1.5 TB | 2 MB | 30.5 s | ~108 GB/s |
| `r8i.48xlarge` (1 EFA, no GPU) | 1 TB | THP (default) | ~1 min | 8.5 GiB/s put/get (NIC line rate) |

Store nodes need no GPU: a CPU-only instance with one EFA serves at that NIC's line rate. Which kind of huge page to use depends on what you control:

- **In a container, or when you cannot change the host:** do nothing. The Store asks for THP on its own segment, which works with the common `enabled=madvise` default. `AnonHugePages` in `/proc/meminfo` should grow by the segment size.
- **When you control the host:** reserve hugetlb pages (`vm.nr_hugepages`) and set `MC_STORE_USE_HUGEPAGE`. Pages are guaranteed once reserved.
- **`memfd` buffers**, such as the SGLang HiCache host pool, cannot use THP, so they need hugetlb.

### 3. Packaging

Two choices make the wheel easy to deploy next to other EFA software:

- **libfabric is loaded at runtime (`dlopen`), never bundled** ([#4354](https://github.com/kvcache-ai/Mooncake/pull/4354), [#2271](https://github.com/kvcache-ai/Mooncake/pull/2271)). Mooncake uses the libfabric installed with the EFA driver, the same one NCCL's `aws-ofi-nccl` plugin uses, so the two share the EFA devices in one process. The wheel still imports on hosts without libfabric.
- **EFA devices are discovered through libfabric** ([#4968](https://github.com/kvcache-ai/Mooncake/pull/4968)), and auto-discovery installs the EFA transport when `protocol=efa` ([#4608](https://github.com/kvcache-ai/Mooncake/pull/4608)). Mooncake Store needs no device list.

## Performance

**Raw bandwidth.** `transfer_engine_bench`, two hosts in one placement group, 1 MB blocks unless noted. Accelerator runs spread buffers over every accelerator on the host (`--gpu_id=-1`); CPU runs use host DRAM only.

| Instance | EFA (line rate) | Accelerator-to-accelerator write | CPU-to-CPU write |
|---|---|---|---|
| `p6-b300.48xlarge` (8 × B300) | 16 × 400 Gbps (800 GB/s) | **780 GB/s** (97.5%) | 283 GB/s |
| `p6-b200.48xlarge` (8 × B200) | 8 × 400 Gbps (400 GB/s) | **337 GB/s** (84%, 8 MB blocks) | 225 GB/s |
| `p5en.48xlarge` (8 × H200) | 16 × 200 Gbps (400 GB/s) | **365 GB/s** (91%) | 214 GB/s |
| `p5.48xlarge` (8 × H100) | 32 × 100 Gbps (400 GB/s) | **389 GB/s** (97%) | 64 GB/s |
| `trn2.48xlarge` (16 × Trainium2) | 16 × 200 Gbps (400 GB/s) | **266–271 GB/s** (67%) | 113 GB/s |

The two columns are limited by different things. GPUDirect RDMA moves data straight between GPU memory and the NIC without touching host DRAM, so the GPU path is limited by the fabric. Host memory traffic is limited by the host instead: by how fast the host accepts PCIe writes on `p6-b300` (about 143 GB/s per socket), by the PCIe switch uplinks that NICs share on `p6-b200` and `p5en`, and by DRAM bandwidth on `p5` (DDR4). No transport setting moves these numbers, and more NICs do not help once they are reached. For PD KV transfer the GPU column is the one that matters; the CPU column bounds Mooncake Store pools and other host-memory paths.

In practice, `block_size` is the main knob: 1 MB instead of the 64 KB default takes `p5en` from 97 GB/s to 365 GB/s.

**Startup.** Registering a GPU buffer on every NIC buys no bandwidth, because its transfers are routed to the NICs under its own PCIe switch anyway. Mooncake therefore registers GPU memory only on those topology-local NICs by default ([#5102](https://github.com/kvcache-ai/Mooncake/pull/5102)). This cuts registration for an 8-rank KV pool of a 2.8T-parameter model from 35.0 s to 5.2 s (**6.7×**) on `p5`, and the time until both sides of a vLLM 1P1D deployment are ready from 822 s to 308 s on `p6-b300`, with unchanged bandwidth.

**Cost per request.** With a 1T-parameter reasoning model (Kimi K2.6, INT4, TP=8) on two `p5en` hosts at concurrency 1, PD over EFA adds only **95 ms over an aggregated baseline at 256K input**. That request moves 8.8 GB of KV and has a 28.6 s TTFT, so the overhead is 0.33%. KV is sent chunk by chunk as prefill runs, so most of the transfer hides behind compute. NIXL's libfabric backend, an independent implementation, agrees with Mooncake to within 0.7% at every input length. Both are 45–211 ms faster than TCP: at this point the transport is not the bottleneck.

**Agentic workloads: Mooncake Store keeps context reusable.** An agent sends the same long conversation back every turn with a little more at the end. In the [InferenceX AgentX](https://github.com/SemiAnalysisAI/agentx-harness) traces we replay, input outweighs output about 143 to 1. Almost all of each prompt was already computed in an earlier turn, but the next turn often lands on a different instance, whose GPU memory and local host memory do not hold it. Mooncake Store turns the DRAM of many hosts into one KV pool shared over EFA, so any instance can reuse a prefix that another instance computed.

We ran DeepSeek-V4.1-Flash on SGLang across two `p6-b200` hosts, with Mooncake Store as the HiCache L3 tier (`write_through`) and the same AgentX traffic on every arm:

| Setup (same GPUs, same traffic) | Throughput | TTFT |
|---|---|---|
| Aggregated serving, with Store L3 vs. without | **1.40–1.63×** | p90 1.9 s vs. 16.1 s |
| PD 2P2D, with Store L3 vs. without | about the same | p50 0.36 s vs. 1.51 s; p90 0.85 s vs. 3.17 s |
| PD 1P1D vs. aggregated, no L3 | **1.40×** | p90 2.7 s vs. 15.0 s |

The pool works across instances: a prompt seen first by one prefill instance and then sent to another needed only 162 of its 27,042 tokens computed again. The L3 gain comes from conversations moving between instances, so it is largest with round-robin routing. With `cache_aware` routing a conversation stays on one instance, local host memory is enough, and the gain drops to about 1.04×. Placing the Store on dedicated CPU-only `r8i` hosts or in the GPU hosts' own DRAM gives the same gain. The 1P1D row also includes some cache locality, since one prefill instance sees every prefix.

## How to Use It

### Install

EFA instances (`p5`/`p5en`/`p6-b200`/`p6-b300`/`trn1`/`trn2`, …) come with the EFA driver and libfabric preinstalled. Mooncake needs libfabric 1.18 or newer and rejects older distro packages with an explicit error. Install the default wheel:

```bash
pip install mooncake-transfer-engine            # CUDA 12
pip install mooncake-transfer-engine-cuda13     # CUDA 13
pip install mooncake-transfer-engine-non-cuda   # host memory or Neuron HBM

export LD_LIBRARY_PATH=/opt/amazon/efa/lib:$LD_LIBRARY_PATH
python -c "from mooncake import engine; print(engine.SUPPORT_EFA)"   # True
```

The separate `mooncake-transfer-engine-efa*` packages are no longer needed.

### SGLang (PD disaggregation)

Set one environment variable ([sglang#25083](https://github.com/sgl-project/sglang/pull/25083)):

```bash
# prefill (decode: same, with --port 8020 --disaggregation-mode decode)
MOONCAKE_PROTOCOL=efa sglang serve <model> --tp 8 \
  --host 0.0.0.0 --port 8010 \
  --disaggregation-mode prefill \
  --disaggregation-transfer-backend mooncake \
  --disaggregation-bootstrap-port 8998

# router: use private IPs, not 127.0.0.1; the trailing 8998 is the prefill's bootstrap port
python3 -m sglang_router.launch_router --pd-disaggregation \
  --prefill "http://<prefill_private_ip>:8010" 8998 \
  --decode  "http://<decode_private_ip>:8020" \
  --host 0.0.0.0 --port 8000
```

The same `MOONCAKE_PROTOCOL=efa` also applies when Mooncake Store is the HiCache storage backend (`--hicache-storage-backend mooncake`). If you use a storage backend, also set `--hicache-write-policy write_through`.

### vLLM (PD disaggregation)

No code change is needed. Set the protocol in the connector config:

```bash
# prefill (decode: same without VLLM_MOONCAKE_BOOTSTRAP_PORT, with --port 8020 and "kv_role":"kv_consumer")
VLLM_MOONCAKE_BOOTSTRAP_PORT=8998 vllm serve <model> -tp 8 --port 8010 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer",
    "kv_connector_extra_config":{"mooncake_protocol":"efa"}}'

# router: use private IPs, not 127.0.0.1
vllm-router --policy round_robin --vllm-pd-disaggregation \
  --prefill http://<prefill_private_ip>:8010 \
  --decode  http://<decode_private_ip>:8020 \
  --kv-connector mooncake --host 0.0.0.0 --port 30000
```

For per-instance results, environment variables and troubleshooting, see the [EFA transport documentation](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/transport/efa_transport.html).

## What's Next

With the data plane at line rate, the remaining costs are outside the byte path. Our TTFT breakdowns put PD's fixed overhead in the control plane, where prefill waits for decode to pre-allocate KV, rather than in the transfer. That is where we will look next. The same transport already carries Mooncake Store pools and RL weight updates on EFA, and topology-local registration has since been brought to the RDMA transport ([#5504](https://github.com/kvcache-ai/Mooncake/pull/5504)).

Thanks to the reviewers who shaped this transport, especially @alogfans, @staryxchen, @stmatengss, @Aionw and @ykwd, and to everyone who contributed EFA code, including @whn09, @Aionw, @he-yufeng, @tensorcopy, @snadampal, @Chelseatr, @jfeng18, @firatoncu, @peilii, @rpsilva-aws and @yejun-yun. Issues and PRs are welcome at [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake).
