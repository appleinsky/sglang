# Qwen4-35B-A3B Optimization Guide for Ascend 950PR (128 GB HBM, arch35)

## Hardware Profile (`openlibing-DevEnv-009122`)
- **NPU**: Ascend 950PR (`Ascend950PR_9579`, `dav-c310`, `arch35`, 128 GB HBM, CANN 9.2.2, full compiled `sgl_kernel_npu` AscendC/CCE + TileLang 3-in-1 GDN)
- **Host**: x86_64 AMD EPYC 9575F, PCIe Gen5 x16 (container cgroup `memory.max = 32.0 GiB`)
- **Measured Real PCIe Gen5 DMA Bandwidth on `Ascend950PR_9579`**:
  - **Pinned Host → HBM DMA**: **`52.75 GB/s`** (1× 6 MB expert = `124.3 µs`, 4 experts = `446.9 µs`, 8 experts = `889.6 µs`, 16 experts = `1.78 ms`)
  - **Pageable Host → HBM**: `9.53 GB/s` (**5.5× speedup** from Pinned Staging / Pinned Arena!)

## Core Acceleration Features Implemented
Synthesized from `Qwen4_HarmonyOS`, `ninfer`, `seppia`, `Strata`, `basalt`, and ProAI Operations-Research insights:

1. **Universal NPU DDR→HBM Tiered Expert Cache & Async Lookahead Prefetch** (`npu_expert_cache.py`):
   - Native Ascend 950 (`arch35`) BF16/FP16 path via `npu_moe_init_routing` + `npu_grouped_matmul` + `npu_swiglu` + `npu_moe_finalize_routing` with zero-overhead 100%-hit fast path (`_run_full_hit_950`).
   - **Decode-Cost-Weighted Dual-EMA + TinyLFU LRU** (inspired by ProAI 0-1 Knapsack `p_j * c_j / s_j` eviction: decode demand carries `2.0×` weight vs `0.5×` prefill demand).
   - **Online Co-Activation Bundle Lookahead** (inspired by ProAI co-activation graph placement: boosts strongly co-activated cold partner experts during cross-layer router lookahead prefetch).
   - **Cgroup-Safe Auto Layer Cap & Pinned Staging (`SGLANG_NPU_EXPERT_PIN_ALL=auto`)**: inspects `/sys/fs/cgroup/memory.max` (v2) / `memory.limit_in_bytes` (v1) to cap DDR-offloaded layers at `<= 45%` of effective container RAM (auto-capping to `9/40` layers inside a 32 GiB container) and uses a reusable `~96 MB` Pinned Staging Buffer instead of pinning 62 GB.
2. **Collision-Safe 65K Direct-Mapped HBM PLE Hot-Row Cache + Pinned Staging Buffer** (`qwen4_exp.py`):
   - Two-phase collision-safe key/value update + single-sync 100%-hit fast path (`SGLANG_NPU_PLE_HBM_CACHE=1`).
3. **Hybrid Radix Prefix Cache (GDN Mamba State + QSA KV Reuse)** + **CANN 9.2.2 `aclnnIndexPut` SIGSEGV Fix** (`qwen4_exp.py`):
   - Replaced non-contiguous 3D slice `conv_state[idx] = next_state` writes with `conv_state.index_copy_(0, idx.to(torch.int64), next_state.contiguous())`.

## Verified Real-Silicon Benchmarks on Ascend 950PR (`TP=1`, BF16, Full AscendC/CCE + TileLang GDN)

| Mode | Model HBM | Free HBM | KV Cache Tokens | Mamba Slots (`max_req`) | Steady Decode (`bs=1` / peak) | `PFX bs=8` TTFT / E2E (512-tok shared) | `PFX bs=32` (or `64`) TTFT / E2E |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1: Full-HBM + ACLGraph Baseline (`radix=OFF`)** | 103.55 GB | 18.75 GB | 105,472 | 64 (`64`) | **112.23 tok/s** / **1,793.33 tok/s (`bs=32`)** | 1812.6 ms / 299.17 tok/s (`cached=0`) | 5414.9 ms / 411.13 tok/s (`cached=0`) |
| **Stage 2: Full-HBM + ACLGraph + Hybrid Radix (`radix=ON`)** | 103.55 GB | 18.75 GB | 110,208 | 61 (**capped `12`**) | **127.94 tok/s (`7.82 ms`)** / **952.48 tok/s (`bs=12`)** | **898.6 ms (2.02×) / 483.86 tok/s (+61.7%)** (`cached=512`) | **1269.2 ms (4.27×)** / 337.36 tok/s (`cached=512`) |
| **Stage 3: DDR→HBM Expert Cache (`slots=160`, auto `9/40` L) + Radix** | **98.48 GB (-5.07 GB)** | **23.81 GB** | **244,288 (2.22×)** | **140 (`2.30×`, `max_req=28`)** | 32.62 tok/s (`eager`) / **805.10 tok/s (`bs=28` eager)** | **988.3 ms (1.83×)** / 136.13 tok/s (`cached=512`) | `bs=64`: **887.4 ms (6.10× vs base `bs=32`)** / **370.40 tok/s** (`cached=512`) |

- **Expert Cache Telemetry on 950PR (`slots=160/256`, 9/40 layers offloaded inside 32 GiB cgroup)**: `3,769,408` routed experts, **`99.68%` HBM hit rate** (`612` lookahead prefetch hits), zero container OOM!

## Recommended Launch Flags (Ascend 950PR, 128 GB HBM, TP=1)

### Mode A: Peak Low-Latency Decode + Hybrid Radix + ACLGraph (Tight 32 GiB Container RAM)
```bash
export ASCEND_USE_FIA=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_ENABLE_METADATA_GLUE_GRAPH=1

python3 -m sglang.launch_server \
  --model-path /workspace/Qwen4-35B-A3B \
  --device npu --attention-backend ascend \
  --trust-remote-code --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static 0.88 --max-running-requests 64
```

### Mode B: High Concurrency & 2.2×–2.6× KV/Mamba Expansion via DDR→HBM Expert Cache
```bash
export ASCEND_USE_FIA=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_NPU_EXPERT_CACHE_SLOTS=160
export SGLANG_NPU_EXPERT_PIN_ALL=auto
export SGLANG_NPU_EXPERT_PREFETCH=1

python3 -m sglang.launch_server \
  --model-path /workspace/Qwen4-35B-A3B \
  --device npu --attention-backend ascend \
  --trust-remote-code --mamba-ssm-dtype bfloat16 \
  --disable-cuda-graph --mem-fraction-static 0.88 --max-running-requests 64
```
