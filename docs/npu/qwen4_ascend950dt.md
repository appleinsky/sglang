# Qwen4-35B-A3B Optimization Guide for Ascend 950DT (96 GB HBM, arch35)

## Hardware Profile (`openlibing-DevEnv-056811`)
- **NPU**: Ascend 950DT (`dav-c310`, `arch35`, 96 GB HBM, CANN 9.2.2)
- **Host**: aarch64 Kunpeng 950, 1.5 TiB Host RAM (ample RAM for zero-copy Pinned Host DDR expert arena)
- **Model**: `Qwen4-35B-A3B` BF16 (~106 GB total: ~62 GB MoE + ~10 GB Dense + ~35 GB PLE n-gram table)

## Core Five-Framework Acceleration Features Implemented
Synthesized from `Qwen4_HarmonyOS`, `ninfer`, `seppia`, `Strata`, and `basalt`:

1. **Universal NPU DDR→HBM Tiered Expert Cache & Async Lookahead Prefetch** (`npu_expert_cache.py`):
   - Native Ascend 950 (`arch35`) BF16/FP16 path via `npu_moe_init_routing` + `npu_grouped_matmul` + `npu_swiglu` + `npu_moe_finalize_routing` with zero-overhead 100%-hit fast path (`_run_full_hit_950`).
   - Dual-EMA (`0.9786` / `0.999965`) + TinyLFU Frequency-Protected LRU + Two-Pass Eviction Protection.
   - Split Hit/Miss overlapped async `copy_stream` DMA + Parity-Indexed 2-Slot Prefill Scratch Bank + Top-K Prefill-to-Decode Promotion.
   - Adaptive precision-gated (`>= 90%` hit-rate) cross-layer router lookahead prefetch (`arm_npu_lookahead_prefetch`).
   - Auto-Safe Pinned Staging mode (`SGLANG_NPU_EXPERT_PIN_ALL=auto`): uses direct Pinned Host DDR when host `MemAvailable >= 160 GiB` (950DT 1.5 TiB RAM) and automatically falls back to a small reusable ~96 MB Pinned Staging Buffer on memory-constrained containers.
2. **Collision-Safe 65K Direct-Mapped HBM PLE Hot-Row Cache + Pinned Staging Buffer** (`qwen4_exp.py`):
   - Enabled by default (`SGLANG_NPU_PLE_HBM_CACHE=1`). Single-sync 100%-hit fast path with zero PCIe traffic; missed rows are deduplicated (`torch.unique`) and DMA'd via reusable Pinned Host Staging Buffer with collision-safe two-phase key/value commit.
3. **Hybrid Radix Prefix Cache (GDN Mamba State + QSA KV Reuse)** + **CANN 9.2.2 `aclnnIndexPut` SIGSEGV Fix** (`qwen4_exp.py`):
   - Replaced non-contiguous 3D slice `conv_state[idx] = next_state` writes (which segfault in CANN 9.2.2 `torch_npu` at `bs=1` with `extra_buffer` tracking) with `conv_state.index_copy_(0, idx.to(torch.int64), next_state.contiguous())`.

## Verified Real-Silicon Benchmarks on Ascend 950DT (`TP=1`, BF16, `--ple-offload-embedding`)

| Mode | Model HBM | Free HBM | KV Cache Tokens | Mamba Slots (Max Req) | `DEC bs=1` TPOT / E2E | `DEC bs=32` Prefill | `PFX bs=32` TTFT / E2E (512-tok shared) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (`radix=OFF, ple_cache=OFF`)** | 65.42 GB | 25.28 GB | 630,272 | 64 (64) | 201.01 ms / 4.40 tok/s | 4404.3 ms | 10349.2 ms / 62.38 tok/s |
| **Radix + 65K PLE HBM Cache** | 65.42 GB | 25.28 GB | 385,472 | 221 (capped 44) | **140.02 ms / 7.07 tok/s (+60.7%)** | **1058.7 ms (4.16×)** | **3110.7 ms (3.33×) / 80.30 tok/s (+28.7%)** |
| **Full Stack (`exp_slots=160/256` + Radix + PLE)** | **42.91 GB (-22.51 GB)** | **47.78 GB (+89%)** | **988,288 (2.56×)** | **568 (64+ unlocked!)** | **147.81 ms / 6.56 tok/s** | **1689.6 ms (2.61×)** | **1880.4 ms (5.50×)**; `bs=64`: **4484.5 ms / 60.34 tok/s** |

- **Expert Cache Telemetry (`slots=160/256`)**: `16,691,712` routed experts, **99.24% HBM hit rate** (`37,886` lookahead prefetch hits).

## Recommended Launch Flags (Ascend 950DT, 96 GB HBM, TP=1)
```bash
export ASCEND_USE_FIA=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_NPU_PLE_HBM_CACHE=1
# High-concurrency / long-context mode (frees 22.5 GB HBM, unlocks bs=64+):
export SGLANG_NPU_EXPERT_CACHE_SLOTS=160
export SGLANG_NPU_EXPERT_PREFETCH=1
export SGLANG_NPU_EXPERT_PREFETCH_HOPS=2
# ACLGraph-friendly expert cache ('full' for 0-break peak ceiling, 'breakable' for 100% lossless):
export SGLANG_NPU_EXPERT_ACLGRAPH_MODE=full
# Optional offline co-activation prior seeding (ProAI Case 1) & WAIT admission control (ProAI Case 4):
# export SGLANG_NPU_EXPERT_PROFILE_OUT=/path/to/prior_950dt.json
# export SGLANG_NPU_EXPERT_PRIOR_PATH=/path/to/prior_950dt.json
export SGLANG_NPU_WAIT_ADMISSION=1

python3 -m sglang.launch_server \
  --model-path /path/to/Qwen4-35B-A3B \
  --device npu --attention-backend ascend \
  --trust-remote-code --mamba-ssm-dtype bfloat16 \
  --ple-offload-embedding \
  --mem-fraction-static 0.88 --max-running-requests 64
```
