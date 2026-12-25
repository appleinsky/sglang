# Qwen4-35B-A3B Optimization Guide for Ascend 950PR (128 GB HBM, arch35)

## Hardware Profile (`openlibing-DevEnv-009122`)
- **NPU**: Ascend 950PR (`Ascend950PR_9579`, `dav-c310`, `arch35`, 128 GB HBM, CANN 9.2)
- **Host**: x86_64 AMD EPYC 9575F, PCIe Gen5 x16
- **Measured Real PCIe Gen5 DMA Bandwidth on `Ascend950PR_9579`**:
  - **Pinned Host → HBM DMA**: **`52.75 GB/s`** (1× 6 MB expert = `124.3 µs`, 4 experts = `446.9 µs`, 8 experts = `889.6 µs`, 16 experts = `1.78 ms`)
  - **Pageable Host → HBM**: `9.53 GB/s` (**5.5× speedup** from Pinned Staging / Pinned Arena!)

## Core Five-Framework Acceleration Features Implemented
Synthesized from `Qwen4_HarmonyOS`, `ninfer`, `seppia`, `Strata`, and `basalt`:

1. **Universal NPU DDR→HBM Tiered Expert Cache & Async Lookahead Prefetch** (`npu_expert_cache.py`):
   - Native Ascend 950 (`arch35`) BF16/FP16 execution via `npu_moe_init_routing` + `npu_grouped_matmul` + `npu_swiglu` + `npu_moe_finalize_routing` with zero-overhead 100%-hit fast path (`_run_full_hit_950`).
   - Dual-EMA (`0.9786` / `0.999965`) + TinyLFU Frequency-Protected LRU + Two-Pass Eviction Protection.
   - Split Hit/Miss overlapped async `copy_stream` DMA + Parity-Indexed 2-Slot Prefill Scratch Bank + Top-K Prefill-to-Decode Promotion + Adaptive precision-gated (`>= 90%` hit rate) cross-layer router lookahead prefetch.
   - **Container-Safe Pinned Staging Mode (`SGLANG_NPU_EXPERT_PIN_ALL=auto`)**: on tight-RAM containers (`MemAvailable < 160 GiB`), automatically keeps cold experts in pageable DDR and transfers via a reusable ~96 MB Pinned Host Staging Buffer to hit PCIe Gen5 DMA speed without triggering cgroup `mlock`/OOM hangs.
2. **Collision-Safe 65K Direct-Mapped HBM PLE Hot-Row Cache + Pinned Staging Buffer** (`qwen4_exp.py`):
   - Enabled by default (`SGLANG_NPU_PLE_HBM_CACHE=1`), turning pageable PLE host syncs (`9.53 GB/s`) into 0-PCIe HBM hits + `52.75 GB/s` pinned staged DMA for unique misses.
3. **Hybrid Radix Prefix Cache (GDN Mamba State + QSA KV Reuse)** + **CANN 9.2 `aclnnIndexPut` SIGSEGV Fix** (`qwen4_exp.py`):
   - Replaced non-contiguous 3D slice `conv_state[idx] = next_state` writes with `conv_state.index_copy_(0, idx.to(torch.int64), next_state.contiguous())`.

## Recommended Launch Flags (Ascend 950PR, 128 GB HBM, TP=1)
On 128 GB HBM Ascend 950PR, choose between two optimal operating points depending on container Host RAM:

### Mode A: Full-HBM Peak Decode + Hybrid Radix + ACLGraph (Tight Container RAM)
```bash
export ASCEND_USE_FIA=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export SGLANG_SET_CPU_AFFINITY=1

python3 -m sglang.launch_server \
  --model-path /workspace/Qwen4-35B-A3B \
  --device npu --attention-backend ascend \
  --trust-remote-code --mamba-ssm-dtype bfloat16 \
  --mem-fraction-static 0.90 --max-running-requests 64
```

### Mode B: Maximum KV/Mamba Concurrency via DDR→HBM Expert Cache + 65K PLE HBM Cache
```bash
export ASCEND_USE_FIA=1
export TASK_QUEUE_ENABLE=1
export CPU_AFFINITY_CONF=1
export SGLANG_SET_CPU_AFFINITY=1
export SGLANG_NPU_PLE_HBM_CACHE=1
export SGLANG_NPU_EXPERT_CACHE_SLOTS=192
export SGLANG_NPU_EXPERT_PIN_ALL=auto
export SGLANG_NPU_EXPERT_PREFETCH=1

python3 -m sglang.launch_server \
  --model-path /workspace/Qwen4-35B-A3B \
  --device npu --attention-backend ascend \
  --trust-remote-code --mamba-ssm-dtype bfloat16 \
  --ple-offload-embedding --disable-cuda-graph \
  --mem-fraction-static 0.88 --max-running-requests 128
```
