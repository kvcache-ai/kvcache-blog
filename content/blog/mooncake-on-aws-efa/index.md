---
title: "Mooncake on AWS EFA: Moving KV Cache over a Connectionless Fabric"
summary: "AWS EFA has no reliable-connection queue pairs, so Mooncake's RDMA transport cannot run on it. We built a native EFA transport on libfabric SRD, redesigned around connectionless addressing. It reaches 97.5% of line rate GPU-to-GPU, registers memory up to 6.7× faster at bring-up, brings up TB-scale Mooncake Store pools in under a minute with huge pages, ships in the default Mooncake wheel, and works with SGLang and vLLM by setting one parameter."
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

On AWS, GPU instances talk to each other over the **Elastic Fabric Adapter (EFA)**, and EFA is not InfiniBand or RoCE. Its transport, **SRD (Scalable Reliable Datagram)**, is reliable but **connectionless**, and it sprays packets over many network paths, so ordering is not guaranteed. EFA has no RC queue pairs at all: `ibv_create_qp(IBV_QPT_RC)` returns `EOPNOTSUPP` on every EFA device we probed. Mooncake's RDMA transport is built on RC, so it cannot be tuned to run on EFA. It has to be replaced.

So we wrote a new transport for the Transfer Engine on top of libfabric's `FI_EP_RDM` endpoint over SRD. Since the first PR ([#1509](https://github.com/kvcache-ai/Mooncake/pull/1509)) in February 2026, more than 40 EFA PRs have been merged, many of them from contributors outside AWS. Today the transport:

- ships in the **default** Mooncake wheels (x86_64 and aarch64, since 0.3.14), so one package covers EFA, InfiniBand and RoCE;
- moves **CUDA GPU memory, host memory, and AWS Trainium (Neuron) HBM** directly over EFA;
- carries PD KV transfer in production on a customer's **256 `p6-b300` nodes (2,048 B300 GPUs)**.

This post covers what had to change, how fast the result is, and how to turn it on.

## How We Adapted Mooncake to SRD

### 1. A peer is an address, not a connection

Our first version followed the ibverbs habit and opened a set of endpoints per peer. On EFA every endpoint uses a hardware queue pair (QP), and a NIC has a fixed number of them (`max_qp`). If each peer uses *q* QPs on a local NIC, the NIC can serve at most ⌊Q/q⌋ peers. On `p6-b300` (Q = 768, a peer spanning 16 NICs) that is 48 peers, and that is exactly where the first version failed in production: `fi_enable` returned `-FI_ENOMEM` on the 48th peer.

The fix follows from SRD itself. A connectionless fabric does not need a connection per peer, only an address. The transport now opens **one shared endpoint per local NIC**, and a peer is a row (`fi_addr_t`) in that endpoint's address vector ([#1944](https://github.com/kvcache-ai/Mooncake/pull/1944)).

<center><img src="peer-addressing.png" alt="Per-peer endpoints vs. one shared endpoint per NIC" style="width:100%; max-width:1100px"/></center>

<center><p>Figure 1. Left: the first design, where each peer uses QPs on every NIC. Right: the shipped design, where QP usage stays at one per NIC however many peers there are.</p></center>

QP usage no longer grows with the number of peers, so the ceiling is gone, not just raised. In a controlled test on `p5` with both ends pinned to one NIC, the old design fails at peer 256 (that NIC's `max_qp`). The new one keeps admitting peers well past 256 at a flat ~15.5 ms each. Past a configurable cap it evicts the oldest peer instead of refusing new ones.

Bringing up a fresh peer also got much cheaper, because there is no longer an `fi_endpoint`/`fi_enable` per NIC pair. On `p5en` (16 × 16 NIC pairs), the first cold `submitTransfer`, which is what vLLM and SGLang hit, is **4× faster (99 ms to 26 ms)** with no caller change. In a production-shaped test where a new peer's first batch touches all 256 NIC pairs at once, that **first batch dropped from 8.95 s to 33.6 ms (266×)**. Callers that need the first request faster still can pre-open every pair with `warmup_efa_segment()` (1.1 s, down from 17 s).

### 2. Register device memory on topology-local NICs only

Before a NIC can read or write a buffer remotely, the buffer must be registered with that NIC. The cost is paid per libfabric domain (per NIC), so registering every buffer on every NIC multiplies it. On `p5.48xlarge`, registering 48 GPU buffers of 391 MB serially takes 17.6 s on 4 NICs and 123.7 s on all 32. A frontier model presents hundreds of KV buffers per rank, so bring-up time grew with the number of NICs rather than with the size of the cache.

These extra registrations buy no bandwidth, because a GPU buffer's transfers are already routed to the NICs under its own PCIe switch. So the transport now registers each **GPU buffer only on its topology-local NICs**, and limits how many registrations run at once ([#3219](https://github.com/kvcache-ai/Mooncake/pull/3219), [#3210](https://github.com/kvcache-ai/Mooncake/pull/3210)). This has been the default since [#5102](https://github.com/kvcache-ai/Mooncake/pull/5102) (`MC_EFA_NIC_SELECTION=local`):

| Measured | All NICs | Topology-local |
|---|---|---|
| 8-rank KV pool of a 2.8T-parameter model, `p5` | 35.0 s | 5.2 s (**6.7×**) |
| vLLM TP8 KV cache registration, slowest rank, `p6-b300` | 274 s | 9 s |
| vLLM 1P1D, both sides ready, `p6-b300` | 822 s | 308 s |
| GPU-to-GPU bandwidth, `p6-b300`, 8 GPUs | 762 GB/s | 762 GB/s |

Host memory is the exception. A NUMA node's NICs are half the machine, and restricting host buffers makes them *slower* (1.85× on `p5`), so host buffers are still registered on all NICs.

### 3. The price of sharing: three bugs under load

With per-peer endpoints, traffic to different peers went through different endpoints and never met. With one endpoint per NIC, every thread sending to any peer now shares the same endpoint, the same send queue and the same address table. Three bugs came from that. Each appeared only under production load, and none of them produced an error message:

- **Transfers hung with no completion.** Two threads calling `fi_write` on the same endpoint at once corrupt the provider's internal state, and some completions are never delivered. Requesting `FI_THREAD_SAFE` on the domain does not prevent this. Each NIC's endpoint now has its own lock, so posts to it are serialized.
- **Transfers failed instead of slowing down.** When more requests are in flight than the NIC's send queue can hold, EFA does not push back: the requests time out and fail. Mooncake used to assume a fixed queue depth. It now reads the real depth from the provider for each device and never posts more than that ([#3296](https://github.com/kvcache-ai/Mooncake/pull/3296)).
- **One peer's restart broke transfers to others.** libfabric hands out address-table slots by index and reuses a freed index right away. When a peer reconnected, removing its old entry could free a slot that newer handles were still sending to. Slots are now reference-counted, so a slot is freed only after its last user is gone ([#2063](https://github.com/kvcache-ai/Mooncake/pull/2063)).

A bandwidth benchmark catches none of these, because it runs one peer at steady state.

### 4. Mooncake Store: registering terabytes of host memory

A Store node pools hundreds of gigabytes to terabytes of host DRAM, and every byte must be registered with EFA before a peer can read it. This runs into two device limits that GPU KV caches rarely hit:

- **`max_mr_size`** caps a single registration (192 GB on `p5en`).
- **The NIC's page table** holds about 22 million entries. With 4 KB pages that covers only **about 88 GiB per NIC**. With 2 MB pages the same entries cover about 44 TB.

So for a Store pool, **huge pages are a requirement, not a tuning option**. Getting a TB-scale pool registered fast, on every NIC, took a series of fixes:

| Problem | Fix | Result |
|---|---|---|
| A pool larger than `max_mr_size` could not be registered | Split it into chunks, and plan each chunk against the page-table budget ([#1912](https://github.com/kvcache-ai/Mooncake/pull/1912)) | 1.5 TB on 2 MB pages registers in 30.5 s on all 16 NICs; transfers reach ~108 GB/s at any pool size, vs. 26 GB/s when chunks were spread over disjoint NIC subsets |
| Whether a segment got huge pages depended on host THP settings, and one NUMA node filled first, so THP faults stalled in compaction | Allocate the segment as THP explicitly and interleave it across NUMA nodes ([#4393](https://github.com/kvcache-ai/Mooncake/pull/4393)) | 8 ranks × 190 GiB on a fragmented `p5en`: **22 min → 40 s** |
| THP memory reports a 4 KB `KernelPageSize`, so it was still budgeted as 4 KB pages and scattered across disjoint NIC subsets (a client saw traffic on 2 of 8 NICs) | Detect THP backing, budget at 2 MB, register each piece on every NIC, and fall back step by step if a NIC runs out ([#4564](https://github.com/kvcache-ai/Mooncake/pull/4564)) | One client reading from one `p6-b200` Store node: 72–74 GB/s with 4 MB objects |
| With hugetlb, one thread faulted in and zeroed every page | Populate hugetlb segments in parallel ([#5457](https://github.com/kvcache-ai/Mooncake/pull/5457)) | 1 TiB on 1 GB pages: **117 s → 19.3 s**; 256 GiB on GB200: 25.2 s → 1.8 s |
| A Store node that joins a running cluster mounts its segment piece by piece, and clients that contacted it early never saw the later pieces | Refetch a stale peer descriptor once and retry ([#4970](https://github.com/kvcache-ai/Mooncake/pull/4970)) | Scale-out test: 24,432 failed puts → 0 |

Which kind of huge page to use depends on what you control:

- **In a container, or when you cannot change the host:** do nothing. The Store asks for THP on its own segment, which works with the common `enabled=madvise` default. `AnonHugePages` in `/proc/meminfo` should grow by the segment size.
- **When you control the host:** reserve hugetlb pages (`vm.nr_hugepages`) and set `MC_STORE_USE_HUGEPAGE`. Pages are guaranteed once reserved, and setup is the fastest.
- **`memfd` buffers**, such as the SGLang HiCache host pool, cannot use THP, so they need hugetlb.

Store nodes need no GPU. A CPU-only `r8i.48xlarge` with one EFA brings up a 1 TB THP segment in about a minute, and Store put/get reaches about 8.5 GiB/s, the line rate of its single NIC.

### 5. Packaging

Two packaging decisions removed most of the support questions we got:

- **libfabric is loaded at runtime (`dlopen`), never bundled** ([#4354](https://github.com/kvcache-ai/Mooncake/pull/4354), [#2271](https://github.com/kvcache-ai/Mooncake/pull/2271)). NCCL's `aws-ofi-nccl` plugin uses the system libfabric. A second copy in the same process takes the EFA device, NCCL sees an empty provider list and quietly falls back to TCP. So the wheel uses the libfabric installed with the EFA driver, and it still imports on hosts without libfabric.
- **EFA devices are discovered through libfabric** ([#4968](https://github.com/kvcache-ai/Mooncake/pull/4968)), and auto-discovery installs the EFA transport when `protocol=efa` ([#4608](https://github.com/kvcache-ai/Mooncake/pull/4608)). Mooncake Store needs no device list.

## Performance

**Raw bandwidth.** `transfer_engine_bench`, two hosts in one placement group, buffers spread over every accelerator on the host (`--gpu_id=-1`), 1 MB blocks unless noted:

| Instance | EFA | Accelerator-to-accelerator write | % of line rate |
|---|---|---|---|
| `p6-b300.48xlarge` (8 × B300) | 16 × 400 Gbps | **780 GB/s** | 97.5% |
| `p5.48xlarge` (8 × H100) | 32 × 100 Gbps | **389 GB/s** | 97% |
| `p5en.48xlarge` (8 × H200) | 16 × 200 Gbps | **365 GB/s** | 91% |
| `p6-b200.48xlarge` (8 × B200) | 8 × 400 Gbps | **337 GB/s** (8 MB blocks) | 84% |
| `trn2.48xlarge` (16 × Trainium2 HBM) | 16 × 200 Gbps | **266–271 GB/s** | 67% |

GPUDirect RDMA bypasses host DRAM, so the GPU path is limited by the fabric. CPU-to-CPU numbers (64–283 GB/s depending on the instance) are limited by host memory or PCIe uplinks, and no transport setting changes that. In practice, `block_size` is the main knob: 1 MB instead of the 64 KB default takes `p5en` from 97 GB/s to 365 GB/s.

**Cost per request.** With a 1T-parameter reasoning model (Kimi K2.6, INT4, TP=8) on two `p5en` hosts at concurrency 1, PD over EFA adds only **95 ms over an aggregated baseline at 256K input**. That request moves 8.8 GB of KV and has a 28.6 s TTFT, so the overhead is 0.33%. KV is sent chunk by chunk as prefill runs, so most of the transfer hides behind compute. NIXL's libfabric backend, an independent implementation, agrees with Mooncake to within 0.7% at every input length. Both are 45–211 ms faster than TCP. We claim no advantage over NIXL, only that the transport is not the bottleneck.

**Agentic workloads.** On two `p6-b200` hosts running SGLang and DeepSeek-V4.1-Flash on [InferenceX AgentX](https://github.com/SemiAnalysisAI/agentx-harness) traces:

| Setup (same GPUs, same traffic) | Throughput | TTFT p90 |
|---|---|---|
| PD 1P1D over Mooncake/EFA vs. aggregated | **1.40×** | 2.7 s vs. 15.0 s |
| HiCache + Mooncake Store L3 (`write_through`) vs. no L3, round-robin routing | **1.40–1.63×** | 1.9 s vs. 16.1 s |

There were zero Mooncake transfer errors across these runs. Two caveats: a single prefill instance concentrates prefixes, so the PD row also includes a cache-locality effect; and with `cache_aware` routing, conversations stay on one instance, L2 is enough, and the L3 gain drops to about 1.04×. Placing the Store on dedicated CPU-only `r8i` hosts or in the GPU hosts' own DRAM gave the same gain.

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

# router; the trailing 8998 must match the prefill's bootstrap port
python3 -m sglang_router.launch_router --pd-disaggregation \
  --prefill "http://<prefill_private_ip>:8010" 8998 \
  --decode  "http://<decode_private_ip>:8020" \
  --host 0.0.0.0 --port 8000
```

Older SGLang releases hardcode `rdma`. For those, apply the [patch script](https://github.com/whn09/kimi-k2-sglang/blob/main/patch_sglang_efa.sh) linked from the Mooncake docs.

The same `MOONCAKE_PROTOCOL=efa` also applies when Mooncake Store is the HiCache storage backend (`--hicache-storage-backend mooncake`). If you use a storage backend, also set `--hicache-write-policy write_through`.

### vLLM (PD disaggregation)

No code change is needed. Set the protocol in the connector config:

```bash
# prefill (decode: same without VLLM_MOONCAKE_BOOTSTRAP_PORT, with --port 8020 and "kv_role":"kv_consumer")
VLLM_MOONCAKE_BOOTSTRAP_PORT=8998 vllm serve <model> -tp 8 --port 8010 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer",
    "kv_connector_extra_config":{"mooncake_protocol":"efa"}}'

vllm-router --policy round_robin --vllm-pd-disaggregation \
  --prefill http://<prefill_private_ip>:8010 \
  --decode  http://<decode_private_ip>:8020 \
  --kv-connector mooncake --host 0.0.0.0 --port 30000
```

### Things worth knowing

- **Use private IPs** in the router. It forwards these addresses for the KV handshake, so `127.0.0.1` stalls traffic.
- **Keep the defaults.** Every number above was measured without any `MC_*` overrides. If your launch scripts still set tuning variables from an older release, remove them when you upgrade.
- **Back large host buffers with huge pages** (see [Mooncake Store](#4-mooncake-store-registering-terabytes-of-host-memory) above). With 4 KB pages, one EFA NIC can map only about 88 GiB.
- **Benchmark with `--block_size=1048576 --gpu_id=-1`** on both sides.
- When something fails, **check the Mooncake version first**. Most field issues we saw, such as CQ-drain timeouts, an empty `fi_getinfo` list, or stale peer descriptors after a Store scale-out, were already fixed in a newer release.

The full guide, with per-instance tables, environment variables and troubleshooting, is the [EFA transport documentation](https://kvcache-ai.github.io/Mooncake/design/transfer-engine/transport/efa_transport.html).

## What's Next

With the data plane at line rate, the remaining costs are outside the byte path. Our TTFT breakdowns put PD's fixed overhead in the control plane, where prefill waits for decode to pre-allocate KV, rather than in the transfer. That is where we will look next. The same transport already carries Mooncake Store pools and RL weight updates on EFA, and topology-local registration has since been brought to the RDMA transport ([#5504](https://github.com/kvcache-ai/Mooncake/pull/5504)).

Thanks to the reviewers who shaped this transport, especially @alogfans, @staryxchen, @stmatengss, @Aionw and @ykwd, and to everyone who contributed EFA code, including @whn09, @Aionw, @he-yufeng, @tensorcopy, @snadampal, @Chelseatr, @jfeng18, @firatoncu, @peilii, @rpsilva-aws and @yejun-yun. Issues and PRs are welcome at [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake).
