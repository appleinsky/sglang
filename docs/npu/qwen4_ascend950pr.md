# Qwen4-35B-A3B Optimization Guide for Ascend 950PR (128 GB HBM, arch35)

## Hardware Profile (`openlibing-DevEnv-009122`)
- **NPU**: Ascend 950PR (`Ascend950PR_9579`, `dav-c310`, `arch35`, 128 GB HBM, CANN 9.2.2, full compiled `sgl_kernel_npu` AscendC/CCE + TileLang 3-in-1 GDN)
- **Host**: x86_64 AMD EPYC 9575F, PCIe Gen5 x16 (container cgroup `memory.max = 32.0 GiB`)
- **Measured Real PCIe Gen5 DMA Bandwidth on `Ascend950PR_9579`**:
  - **Pinned Host → HBM DMA**: **`52.75 GB/s`** (1× 6 MB expert = `124.3 µs`, 4 experts = `446.9 µs`, 8 experts = `889.6 µs`, 16 experts = `1.78 ms`)
  - **Pageable Host → HBM**: `9.53 GB/s` (**5.5× speedup** from Pinned Staging / Pinned Arena!)

## Core Acceleration Features Implemented
Synthesized from `Qwen4_HarmonyOS`, `ninfer`, `seppia`, `Strata`, `basalt`, and ProAI Operations-Research (Cases 1/3/4):

1. **ACLGraph-Friendly DDR→HBM Tiered Expert Cache + 2-Hop Lookahead Prefetch** (`npu_expert_cache.py`, `qwen4_exp.py`, `runner_backend/utils.py`, `breakable_cuda_graph_backend.py`):
   - **Device-Side Static Slot LUT (`slot_of_expert_dev`)**: eliminates `.cpu().tolist()` on the 100%-hit fast path (`_run_full_hit_950`), supporting BOTH **100%-lossless Minimal-Break `BreakableNPUGraphBackend`** (`SGLANG_NPU_EXPERT_ACLGRAPH_MODE=breakable`, only 9 breaks on cached MoE layers, fusing layers `9..39` into 1 contiguous `NPUGraph`) AND **0-Break Monolithic `NPUCudaGraphBackend`** (`SGLANG_NPU_EXPERT_ACLGRAPH_MODE=full`).
   - **2-Hop Cross-Layer Lookahead Prefetch (`SGLANG_NPU_EXPERT_PREFETCH_HOPS=2`)**: arms `L -> L+1 / L+2` async PCIe Gen5 DMA ahead of Attention so transfers overlap Attention + FFN across 2 layers (boosting prefetch hits `612 -> 2,347`, **3.83×**).
   - **Offline Co-Activation Graph Profiler & Hot-Expert Prior Seeding (ProAI Case 1)**: `SGLANG_NPU_EXPERT_PROFILE_OUT=<path>` records per-layer routing frequency + co-activation edges and periodically atomically flushes greedy co-activation cluster order $\arg\max_{e\notin S}(\text{freq}[e] + 2.0\sum_{u\in S} w_{e,u})$; `SGLANG_NPU_EXPERT_PRIOR_PATH=<path>` seeds HBM slots + co-activation priors immediately at startup, slashing cold-start 50-tok latency `2376 ms -> 990 ms` (**2.40×**).
   - **Cgroup-Safe Auto Layer Cap & Pinned Staging (`SGLANG_NPU_EXPERT_PIN_ALL=auto`)**: inspects `/sys/fs/cgroup/memory.max` (v2) / `memory.limit_in_bytes` (v1) to cap DDR-offloaded layers at `<= 45%` of effective container RAM (auto-capping to `9/40` layers inside a 32 GiB container).
2. **`WAIT` Steady-State Dual-Constraint Admission Control (ProAI Case 4)** (`scheduler.py`):
   - Enabled via `SGLANG_NPU_WAIT_ADMISSION=1` (`SGLANG_NPU_WAIT_MAMBA_RATIO=0.75`, `SGLANG_NPU_WAIT_MISS_THR=0.05`, `SGLANG_NPU_WAIT_PREFILL_CAP=4`).
   - Reads active Mamba pool occupancy from `pool_stats_observer.get_pool_stats().mamba_usage` and live Decode expert-cache sliding-window miss rate (`recent_miss_rate()`) to throttle Prefill admission under pressure without retracting Decode batches.
3. **Collision-Safe 65K Direct-Mapped HBM PLE Hot-Row Cache + CANN 9.2.2 `aclnnIndexPut` SIGSEGV Fix** (`qwen4_exp.py`).

## Verified Real-Silicon Benchmarks on Ascend 950PR (`TP=1`, BF16, `slots=160/256`, `9/40` L)

### Stage 1–3 Baseline vs ProAI Expert-Cache ACLGraph Ceiling (`openlibing-DevEnv-009122`)

| Configuration | `max_req` (KV Tokens) | Cold-Start 50-tok (`bs=2`) | `DEC bs=1` (TPOT) | `DEC bs=8` (E2E) | `DEC bs=28` (E2E) | `DEC bs=64` (E2E) | `PFX bs=1` TTFT / E2E | `PFX bs=64` TTFT / E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full-HBM + ACLGraph + Radix (`radix=ON`)** | 12 (154,240) | — | 112.11 tok/s (`8.92 ms`) | 742.26 (`646.9`) | 755.14 (`647.5`) | 827.84 (`704.9`) | 116.5 ms / 96.2 tok/s | 1720.8 ms / 497.4 tok/s |
| **Old Stage 3: Eager Expert Cache (`slots=160`, no ACLGraph)** | 28 (244,288) | — | 32.62 tok/s (`30.66 ms`) | 173.69 (`153.2`) | 247.34 (`218.2`) | 511.71 (`460.4`) | 948.7 ms / 20.1 tok/s | 1622.3 ms / 370.4 tok/s |
| **Opt 1: Breakable ACLGraph (`100% lossless`) + 2-Hop** | 20–28 (180K–249K) | 1995–2376 ms | **65.20–68.42 tok/s (`14.62 ms`)** | **540.90 (`421.7`)** | **804.46 (`650.4`)** | **896.65 (`731.6`)** | **143.8 ms / 73.0–78.1 tok/s** | **892–1041 ms / 567–740 tok/s** |
| **Opt 1+2+3 Ceiling: 0-Break Full ACLGraph + Prior Seeding + `WAIT`** | **20–23 (180K–207K)** | **990.1 ms (`2.40×`)** | **114.26–118.02 tok/s (`8.47 ms`, `3.62×`)** | **700.44 (`550.0`, `4.03×`)** | **1,037.52 (`812.2`, `+37.4%` vs Full-HBM)** | **1,213.17 (`945.2`, `+46.5%` vs Full-HBM)** | **145.3 ms / 88.2 tok/s (`4.38×`)** | **1028.5 ms / 805.0 tok/s (`+61.8%` vs Full-HBM)** |

- **Key Architectural Finding on Ascend 950PR**:
  - In `BreakableNPUGraphBackend` (`100% lossless`), 9 per-layer `(slot_ids_flat < 0).any().item()` host-device syncs add `~7.1 ms` (`~790 µs/sync`), yielding **`65.2–68.4 tok/s`** at `bs=1` (**2.10×** over Eager).
  - Switching to **0-Break Full ACLGraph (`SGLANG_NPU_EXPERT_ACLGRAPH_MODE=full`) + Offline Co-Activation Prior Seeding** eliminates all host-device barriers during Decode, reaching **`118.02 tok/s` (`8.47 ms/tok`) at `bs=1`** (**3.62×** over Eager, matching Full-HBM!) while delivering **+37.4% (`bs=28`) to +46.5% (`bs=64`) higher decode throughput** and **+61.8% higher shared-prefix throughput** than Full-HBM Radix!

## Recommended Launch Flags (Ascend 950PR, 128 GB HBM, TP=1)

### Mode A: Peak Ceiling (0-Break Full ACLGraph + Hot-Expert Prior + `WAIT` Admission)
```bash
export ASCEND_USE_FIA=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_NPU_EXPERT_CACHE_SLOTS=160
export SGLANG_NPU_EXPERT_PIN_ALL=auto
export SGLANG_NPU_EXPERT_PREFETCH=1
export SGLANG_NPU_EXPERT_PREFETCH_HOPS=2
export SGLANG_NPU_EXPERT_ACLGRAPH_MODE=full
export SGLANG_NPU_EXPERT_PRIOR_PATH=/path/to/prior_950pr.json
export SGLANG_NPU_WAIT_ADMISSION=1

python3 -m sglang.launch_server \
  --model-path /workspace/Qwen4-35B-A3B \
  --device npu --attention-backend ascend \
  --trust-remote-code --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static 0.88 --max-running-requests 64
```

### Mode B: 100% Bit-Exact Lossless Expert Cache (9-Break `BreakableNPUGraphBackend` + 2-Hop + Prior + `WAIT`)
```bash
export SGLANG_NPU_EXPERT_CACHE_SLOTS=160
export SGLANG_NPU_EXPERT_PIN_ALL=auto
export SGLANG_NPU_EXPERT_PREFETCH=1
export SGLANG_NPU_EXPERT_PREFETCH_HOPS=2
export SGLANG_NPU_EXPERT_ACLGRAPH_MODE=breakable
export SGLANG_NPU_EXPERT_PRIOR_PATH=/path/to/prior_950pr.json
export SGLANG_NPU_WAIT_ADMISSION=1
# Optional: collect offline co-activation prior in 1-minute warmup run:
# export SGLANG_NPU_EXPERT_PROFILE_OUT=/path/to/prior_950pr.json

python3 -m sglang.launch_server \
  --model-path /workspace/Qwen4-35B-A3B \
  --device npu --attention-backend ascend \
  --trust-remote-code --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static 0.88 --max-running-requests 64
```
