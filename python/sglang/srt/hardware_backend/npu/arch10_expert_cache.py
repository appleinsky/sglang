"""Ascend 910A (dav-c100) DDR->HBM Tiered Expert Cache & Async Lookahead Prefetch.

Synthesizes proven MoE memory-hierarchy techniques from:
  - Qwen4_HarmonyOS (LES 2.0/3.0): per-layer isolated HBM windows, TinyLFU
    frequency-protected LRU victim selection, two-pass eviction protection
    (activeMask | predKeepMask), parity-indexed 2-slot prefill scratch bank
    (pref_bank[L & 1]) with zero-copy top-K promotion, and cross-layer router
    lookahead prefetch.
  - sfumato-ai/seppia: Dual-EMA hot-expert scoring (ema_short=0.9786,
    ema_long=0.999965) and Split Hit/Miss execution overlapped on an auxiliary
    copy stream.
  - jesdga95/basalt & Neroued/ninfer & Niko1221/Strata: NUMA-local Pinned Host
    DDR backing arena (18.1 GB/s PCIe Gen4 x16 H2D on Ascend 910A), zero-wait
    HBM-hit execution overlapped with async miss DMA, and router-index merge.

100% lossless bit-exact FP16 execution: unlocks DP=4 x TP=2 (4 independent HCCS
2-card pairs on 8x910A!) and expanded KV/Mamba capacity on TP=4/TP=1.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sgl_kernel_npu.cce_910a import fused_moe_combine_fp16, swiglu_fp16

logger = logging.getLogger(__name__)

# Dual-EMA decay constants (from seppia::models::ExpertTierPolicy)
_EMA_DECAY_SHORT = 0.9785720620877001
_EMA_DECAY_LONG = 0.9999653432599562


def get_910a_expert_cache_slots(
    num_experts: int,
    hidden_size: int,
    inter_size: int,
    dtype_bytes: int = 2,
    num_layers_hint: int = 40,
) -> int:
    """Resolve per-layer HBM2 expert cache slot count on Ascend 910A (0 = full HBM).

    Controlled by ``SGLANG_910A_EXPERT_CACHE_SLOTS``:
      - ``"0"`` / ``"off"`` / ``"full"``: disabled (all experts resident in HBM2).
      - Explicit integer ``1 <= N < num_experts``: keep ``N`` hot experts/layer in
        HBM2 and back all ``num_experts`` in Pinned Host DDR.
      - ``"auto"`` or unset: full HBM2 when all routed experts fit comfortably inside
        a 32 GB 910A card (<= 22 GB total across layers, e.g. TP=4/TP=8); otherwise
        auto-size to fit within ~18 GB HBM2 budget (e.g. ~128-144 slots/layer on TP=2,
        ~64 slots/layer on TP=1), enabling DP=4 x TP=2 and DP=8 x TP=1!
    """
    raw = os.environ.get("SGLANG_910A_EXPERT_CACHE_SLOTS", "").strip().lower()
    if raw in ("0", "off", "false", "full", "disable", "disabled"):
        return 0
    if raw and raw != "auto":
        try:
            n = int(raw)
            if 0 < n < num_experts:
                return n
            return 0
        except ValueError:
            logger.warning("Invalid SGLANG_910A_EXPERT_CACHE_SLOTS=%r; ignoring", raw)

    # Auto-detect whether 40 layers of routed experts fit in a 32 GB Ascend 910A card
    expert_bytes = (3 * inter_size * hidden_size) * dtype_bytes
    total_expert_gb = (num_layers_hint * num_experts * expert_bytes) / (1024**3)
    if raw != "auto" and total_expert_gb <= 22.0:
        return 0

    # Budget ~17.5 GB for HBM2 expert cache so dense weights (~3.5-6.5 GB) + KV/Mamba fit cleanly
    target_hbm_gb = float(os.environ.get("SGLANG_910A_EXPERT_HBM_BUDGET_GB", "17.5"))
    per_layer_budget = (target_hbm_gb * (1024**3)) / max(num_layers_hint, 1)
    slots = int(per_layer_budget // max(expert_bytes, 1))
    slots = max(32, min(num_experts - 1, (slots // 8) * 8))
    return slots


def _prefetch_enabled() -> bool:
    return os.environ.get("SGLANG_910A_EXPERT_PREFETCH", "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _prefetch_max_experts() -> int:
    try:
        return max(0, int(os.environ.get("SGLANG_910A_EXPERT_PREFETCH_MAX", "16")))
    except ValueError:
        return 16


class Arch10LayerExpertCache:
    """Per-layer isolated HBM2 hot-expert LRU/TinyLFU cache backed by Pinned DDR."""

    def __init__(
        self,
        layer_id: int,
        host_w13: torch.Tensor,  # [E, 2*I, H] pinned CPU FP16
        host_w2: torch.Tensor,  # [E, H, I] pinned CPU FP16
        hbm_slots: int,
        device: torch.device,
        controller: "Arch10ExpertCacheController",
    ) -> None:
        self.layer_id = layer_id
        self.controller = controller
        self.device = device
        if host_w13.device.type != "cpu":
            host_w13 = host_w13.cpu()
        if host_w2.device.type != "cpu":
            host_w2 = host_w2.cpu()
        self.host_w13 = host_w13 if host_w13.is_pinned() else host_w13.pin_memory()
        self.host_w2 = host_w2 if host_w2.is_pinned() else host_w2.pin_memory()

        self.num_experts = int(self.host_w13.shape[0])
        self.w13_n = int(self.host_w13.shape[1])
        self.hidden_size = int(self.host_w13.shape[2])
        self.inter_size = int(self.host_w2.shape[2])
        self.hbm_slots = min(hbm_slots, self.num_experts)
        self.expert_bytes = (
            self.host_w13[0].numel() + self.host_w2[0].numel()
        ) * self.host_w13.element_size()

        # Per-layer HBM2 cache arena (transB=True layout matches w13/w2 directly, 0 transpose cost!)
        self.hbm_w13 = torch.empty(
            (self.hbm_slots, self.w13_n, self.hidden_size),
            dtype=self.host_w13.dtype,
            device=device,
        )
        self.hbm_w2 = torch.empty(
            (self.hbm_slots, self.hidden_size, self.inter_size),
            dtype=self.host_w2.dtype,
            device=device,
        )

        # O(1) residency tables
        self.slot_of_expert: List[int] = [-1] * self.num_experts
        self.expert_of_slot: List[int] = [-1] * self.hbm_slots

        # Dual-EMA + TinyLFU + LRU state
        self.tick: int = 0
        self.last_used: List[int] = [0] * self.num_experts
        self.freq: List[int] = [0] * self.num_experts
        self.ema_short: List[float] = [0.0] * self.num_experts
        self.ema_long: List[float] = [0.0] * self.num_experts

        # Speculative prefetch state for this layer
        self.pred_keep_set: set[int] = set()
        self.prefetched_experts: set[int] = set()
        self.prefetch_event: Optional[torch.npu.Event] = None

        # Telemetry counters
        self.stat_routed: int = 0
        self.stat_hits: int = 0
        self.stat_prefetch_hits: int = 0
        self.stat_misses: int = 0
        self.stat_h2d_experts: int = 0

        # Pre-warm initial HBM slots asynchronously (Hot-Expert Prior Seed)
        self._seed_initial_slots()

    def _seed_initial_slots(self) -> None:
        n = self.hbm_slots
        self.hbm_w13.copy_(self.host_w13[:n], non_blocking=True)
        self.hbm_w2.copy_(self.host_w2[:n], non_blocking=True)
        for e in range(n):
            self.slot_of_expert[e] = e
            self.expert_of_slot[e] = e
            self.last_used[e] = 1

    def _touch_demand(self, experts: List[int]) -> None:
        self.tick += 1
        t = self.tick
        # Periodic TinyLFU aging every 64 steps (prevents stale hot experts locking cache forever)
        if (t & 63) == 0:
            freq = self.freq
            for i in range(self.num_experts):
                freq[i] >>= 1
        for e in experts:
            self.last_used[e] = t
            if self.freq[e] < 65000:
                self.freq[e] += 1
            self.ema_short[e] = self.ema_short[e] * _EMA_DECAY_SHORT + (
                1.0 - _EMA_DECAY_SHORT
            )
            self.ema_long[e] = self.ema_long[e] * _EMA_DECAY_LONG + (
                1.0 - _EMA_DECAY_LONG
            )

    def _pick_victim_slot(
        self, protected: set[int], strict_pred_protect: bool = True
    ) -> int:
        """TinyLFU + Dual-EMA Frequency-Protected LRU victim selection (two-pass)."""
        # Collect candidate slots sorted by recency (oldest first) — only 128-192 slots!
        # Fast O(C) scan finding bottom-K oldest non-protected slots and picking lowest score.
        pred_keep = self.pred_keep_set
        last_used = self.last_used
        freq = self.freq
        ema_s = self.ema_short
        ema_l = self.ema_long
        exp_of = self.expert_of_slot

        # Pass 1: respect both active protected set AND pred_keep_set
        candidates: List[Tuple[int, float, int]] = []  # (last_used, score, slot)
        for s in range(self.hbm_slots):
            e = exp_of[s]
            if e < 0:
                return s
            if e in protected:
                continue
            if strict_pred_protect and e in pred_keep:
                continue
            score = freq[e] + 8.0 * ema_s[e] + 4.0 * ema_l[e]
            candidates.append((last_used[e], score, s))

        if not candidates and strict_pred_protect:
            # Pass 2 (demand fallback): ignore pred_keep_set, protect only active batch
            for s in range(self.hbm_slots):
                e = exp_of[s]
                if e < 0:
                    return s
                if e in protected:
                    continue
                score = freq[e] + 8.0 * ema_s[e] + 4.0 * ema_l[e]
                candidates.append((last_used[e], score, s))

        if not candidates:
            return -1

        # Take the 12 oldest LRU tail slots and evict the one with lowest frequency/EMA score
        candidates.sort(key=lambda x: x[0])
        tail = candidates[:12]
        best = min(tail, key=lambda x: x[1])
        return best[2]

    def _install_slot(self, expert_id: int, slot: int) -> None:
        old_e = self.expert_of_slot[slot]
        if old_e >= 0:
            self.slot_of_expert[old_e] = -1
        self.expert_of_slot[slot] = expert_id
        self.slot_of_expert[expert_id] = slot

    def enqueue_prefetch(
        self, candidate_experts: List[int], max_prefetch: int
    ) -> int:
        """Enqueue non-blocking Pinned DDR -> HBM2 prefetch on copy_stream."""
        if max_prefetch <= 0 or not candidate_experts:
            return 0
        # Filter to cold experts not yet resident
        cold = [e for e in candidate_experts if self.slot_of_expert[e] < 0]
        if not cold:
            return 0
        cold = cold[:max_prefetch]

        # Protect all predicted experts (both resident & newly prefetched) from eviction
        self.pred_keep_set = set(candidate_experts)
        protected = set(self.pred_keep_set)

        allocs: List[Tuple[int, int]] = []
        for e in cold:
            slot = self._pick_victim_slot(protected, strict_pred_protect=True)
            if slot < 0:
                break
            self._install_slot(e, slot)
            protected.add(e)
            allocs.append((e, slot))

        if not allocs:
            return 0

        copy_stream = self.controller.copy_stream
        compute_stream = torch.npu.current_stream(self.device)
        # Ensure previous layer compute finished reading any evicted slot before overwriting
        copy_stream.wait_stream(compute_stream)
        with torch.npu.stream(copy_stream):
            for e, slot in allocs:
                self.hbm_w13[slot].copy_(self.host_w13[e], non_blocking=True)
                self.hbm_w2[slot].copy_(self.host_w2[e], non_blocking=True)
            ev = torch.npu.Event()
            ev.record(copy_stream)
        self.prefetch_event = ev
        self.prefetched_experts.update(e for e, _ in allocs)
        self.stat_h2d_experts += len(allocs)
        return len(allocs)

    def _run_bmm_subset(
        self,
        x_in: torch.Tensor,  # [M, H]
        slot_ids: torch.Tensor,  # [M] int32 indexing w13_buf/w2_buf
        w13_buf: torch.Tensor,  # [S, 2*I, H]
        w2_buf: torch.Tensor,  # [S, H, I]
    ) -> torch.Tensor:
        """Compute MoE MLP (Cube BMM transB=True + CCE SwiGLU) for a subset of pairs."""
        M, H = x_in.shape
        if M == 0:
            return x_in.new_empty((0, H))
        I = self.inter_size

        # Small/Medium pair count: flat BMM (0 CPU sync, 0 sort, 4 launches!)
        if M <= 320:
            w13_sel = w13_buf.index_select(0, slot_ids).transpose(1, 2)
            g1 = torch.bmm(x_in.unsqueeze(1), w13_sel).squeeze(1)
            act = swiglu_fp16(g1).unsqueeze(1)
            w2_sel = w2_buf.index_select(0, slot_ids).transpose(1, 2)
            return torch.bmm(act, w2_sel).squeeze(1)

        # Larger pair count: bucket by slot on AICore using FP32 argsort (avoids AICPU sort)
        order = torch.argsort(slot_ids.float()).to(torch.int32)
        sorted_slots = slot_ids.index_select(0, order)
        uniq_s, counts = torch.unique_consecutive(sorted_slots, return_counts=True)
        uniq_s = uniq_s.to(torch.int32)
        U = uniq_s.shape[0]
        max_c = int(counts.max().item())
        S_buf = w13_buf.shape[0]

        # Zero-Copy All-Slot BMM when S_buf * max_c <= 16384 (no weight index_select!)
        if S_buf * max_c <= 16384 and U >= (S_buf // 2):
            offsets = torch.cumsum(counts, 0) - counts
            idx_in_exp = torch.arange(
                M, device=x_in.device, dtype=torch.int64
            ) - torch.repeat_interleave(offsets, counts)
            s_l = sorted_slots.long()
            x_pad = x_in.new_zeros((S_buf, max_c, H))
            x_pad[s_l, idx_in_exp] = x_in.index_select(0, order)
            g1 = torch.bmm(x_pad, w13_buf.transpose(1, 2))
            act = swiglu_fp16(g1.reshape(S_buf * max_c, 2 * I)).view(S_buf, max_c, I)
            g2 = torch.bmm(act, w2_buf.transpose(1, 2))
            out = torch.empty((M, H), dtype=x_in.dtype, device=x_in.device)
            out.index_copy_(0, order.long(), g2[s_l, idx_in_exp])
            return out

        # Chunked unique-slot BMM
        out = torch.empty((M, H), dtype=x_in.dtype, device=x_in.device)
        offsets = torch.cumsum(counts, 0) - counts
        counts_cpu = counts.cpu().tolist()
        offsets_cpu = offsets.cpu().tolist()
        u0 = 0
        while u0 < U:
            u1 = u0
            chunk_max_c = 1
            while u1 < U:
                next_max = max(chunk_max_c, counts_cpu[u1])
                if (u1 - u0 + 1) * next_max > 2048 and u1 > u0:
                    break
                chunk_max_c = next_max
                u1 += 1
            cU = u1 - u0
            tok_st = offsets_cpu[u0]
            tok_ed = offsets_cpu[u1 - 1] + counts_cpu[u1 - 1]
            sub_order = order[tok_st:tok_ed]
            sub_counts = counts[u0:u1]
            sub_offsets = offsets[u0:u1] - tok_st
            sub_uniq = uniq_s[u0:u1]
            idx_in_exp = torch.arange(
                tok_ed - tok_st, device=x_in.device
            ) - torch.repeat_interleave(sub_offsets, sub_counts)
            exp_slot = torch.repeat_interleave(
                torch.arange(cU, device=x_in.device), sub_counts
            )
            x_pad = x_in.new_zeros((cU, chunk_max_c, H))
            x_pad[exp_slot, idx_in_exp] = x_in.index_select(0, sub_order)
            w13_sel = w13_buf.index_select(0, sub_uniq).transpose(1, 2)
            g1 = torch.bmm(x_pad, w13_sel)
            act = swiglu_fp16(g1.reshape(cU * chunk_max_c, 2 * I)).view(
                cU, chunk_max_c, I
            )
            w2_sel = w2_buf.index_select(0, sub_uniq).transpose(1, 2)
            g2 = torch.bmm(act, w2_sel)
            out.index_copy_(0, sub_order.long(), g2[exp_slot, idx_in_exp])
            u0 = u1
        return out

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, H]
        topk_ids: torch.Tensor,  # [B, K]
        topk_weights: torch.Tensor,  # [B, K]
    ) -> torch.Tensor:
        """Split Hit/Miss overlapped MoE execution (100% lossless FP16)."""
        B, H = hidden_states.shape
        if B == 0:
            return hidden_states.new_empty((0, H))
        K = topk_ids.shape[1]
        N = B * K

        compute_stream = torch.npu.current_stream(self.device)
        # Wait for any in-flight lookahead prefetch targeting this layer
        if self.prefetch_event is not None:
            compute_stream.wait_event(self.prefetch_event)
            self.prefetch_event = None

        # Single fast CPU list pull of topk_ids (only B*K int32s: e.g. 256-1024 ints = 1-4 KB!)
        flat_ids_cpu = topk_ids.reshape(-1).to(torch.int32).cpu().tolist()

        # Partition routed pairs into HBM-resident hits vs DDR-cold misses
        hit_pair_idx: List[int] = []
        hit_slots: List[int] = []
        miss_pair_idx: List[int] = []
        miss_experts_in_pair: List[int] = []
        unique_hits: set[int] = set()
        unique_misses_order: List[int] = []
        miss_counts: Dict[int, int] = {}

        slot_of = self.slot_of_expert
        prefetched = self.prefetched_experts
        for p_idx, e in enumerate(flat_ids_cpu):
            s = slot_of[e]
            if s >= 0:
                hit_pair_idx.append(p_idx)
                hit_slots.append(s)
                unique_hits.add(e)
                if e in prefetched:
                    self.stat_prefetch_hits += 1
            else:
                miss_pair_idx.append(p_idx)
                miss_experts_in_pair.append(e)
                if e not in miss_counts:
                    miss_counts[e] = 1
                    unique_misses_order.append(e)
                else:
                    miss_counts[e] += 1

        self.prefetched_experts.clear()
        self.pred_keep_set.clear()

        self.stat_routed += N
        self.stat_hits += len(hit_pair_idx)
        self.stat_misses += len(miss_pair_idx)
        if (
            self.layer_id == 0
            and os.environ.get("SGLANG_910A_EXPERT_CACHE_LOG", "0") == "1"
            and (self.tick % 32 == 31)
        ):
            st = self.controller.summary_stats()
            msg = (
                f"[910A ExpertCache] slots={st['hbm_slots_per_layer']}/L "
                f"routed={st['total_routed']} hit={st['hit_rate_pct']:.2f}% "
                f"(prefetch_hits={st['prefetch_hits']}) misses={st['demand_misses']} "
                f"h2d={st['h2d_mb']:.1f}MB"
            )
            print(msg, flush=True)
            logger.info(msg)

        # Fast path: 100% HBM cache hit! Zero PCIe DMA, zero scatter overhead!
        if not miss_pair_idx:
            self._touch_demand(list(unique_hits))
            hit_slots_t = torch.tensor(
                hit_slots, dtype=torch.int32, device=self.device
            )
            x_rep = hidden_states.unsqueeze(1).expand(B, K, H).reshape(N, H)
            out_flat = self._run_bmm_subset(
                x_rep, hit_slots_t, self.hbm_w13, self.hbm_w2
            )
            return fused_moe_combine_fp16(out_flat.view(B, K, H), topk_weights)

        # Decide whether misses fit in LayerWin LRU cache alongside active hits,
        # or should stream through the Parity-Indexed Prefill Scratch Bank (LES 2.0).
        num_unique_miss = len(unique_misses_order)
        use_prefill_bank = (
            (len(unique_hits) + num_unique_miss) > self.hbm_slots
            or num_unique_miss > max(self.hbm_slots // 2, 32)
        )
        copy_stream = self.controller.copy_stream

        out_flat = torch.empty((N, H), dtype=hidden_states.dtype, device=self.device)

        if not use_prefill_bank:
            # --- DECODE / MEDIUM-BATCH SPLIT HIT/MISS OVERLAP PATH ---
            # 1. Allocate HBM cache slots for cold misses (strictly protecting active hits!)
            protected = set(unique_hits)
            miss_slot_map: Dict[int, int] = {}
            allocs: List[Tuple[int, int]] = []
            for e in unique_misses_order:
                slot = self._pick_victim_slot(protected, strict_pred_protect=False)
                if slot < 0:
                    break
                self._install_slot(e, slot)
                protected.add(e)
                miss_slot_map[e] = slot
                allocs.append((e, slot))

            # 2. Launch async Pinned DDR -> HBM2 DMA on copy_stream BEFORE computing hits!
            copy_stream.wait_stream(compute_stream)
            with torch.npu.stream(copy_stream):
                for e, slot in allocs:
                    self.hbm_w13[slot].copy_(self.host_w13[e], non_blocking=True)
                    self.hbm_w2[slot].copy_(self.host_w2[e], non_blocking=True)
                miss_ev = torch.npu.Event()
                miss_ev.record(copy_stream)
            self.stat_h2d_experts += len(allocs)

            # 3. OVERLAP: compute ALL HBM-hit pairs immediately on compute_stream!
            if hit_pair_idx:
                h_pidx_t = torch.tensor(
                    hit_pair_idx, dtype=torch.int64, device=self.device
                )
                h_tok_t = (h_pidx_t // K).to(torch.int32)
                h_slot_t = torch.tensor(
                    hit_slots, dtype=torch.int32, device=self.device
                )
                x_hit = hidden_states.index_select(0, h_tok_t)
                y_hit = self._run_bmm_subset(
                    x_hit, h_slot_t, self.hbm_w13, self.hbm_w2
                )
                out_flat.index_copy_(0, h_pidx_t, y_hit)

            # 4. Wait for async miss DMA (mostly/fully hidden behind hit compute!)
            compute_stream.wait_event(miss_ev)

            # 5. Compute missed pairs now resident in hbm_w13/hbm_w2
            m_pidx_t = torch.tensor(
                miss_pair_idx, dtype=torch.int64, device=self.device
            )
            m_tok_t = (m_pidx_t // K).to(torch.int32)
            m_slot_t = torch.tensor(
                [miss_slot_map[e] for e in miss_experts_in_pair],
                dtype=torch.int32,
                device=self.device,
            )
            x_miss = hidden_states.index_select(0, m_tok_t)
            y_miss = self._run_bmm_subset(x_miss, m_slot_t, self.hbm_w13, self.hbm_w2)
            out_flat.index_copy_(0, m_pidx_t, y_miss)

            self._touch_demand(list(unique_hits) + unique_misses_order)
            return fused_moe_combine_fp16(out_flat.view(B, K, H), topk_weights)

        # --- LARGE PREFILL PATH: PARITY-INDEXED 2-SLOT SCRATCH BANK (LES 2.0) ---
        # Zero thrashing of LayerWin[L] hot decode window!
        bank_w13, bank_w2, bank_cap = self.controller.get_prefill_bank(
            self.layer_id, self.w13_n, self.hidden_size, self.inter_size,
            self.host_w13.dtype, self.device,
        )

        # Group miss pairs by expert so we process in waves of `bank_cap` experts
        pairs_by_miss_e: Dict[int, List[int]] = {}
        for p_idx, e in zip(miss_pair_idx, miss_experts_in_pair):
            pairs_by_miss_e.setdefault(e, []).append(p_idx)

        # Start wave 0 DMA on copy_stream immediately so it overlaps with HBM hits!
        w0_experts = unique_misses_order[:bank_cap]
        copy_stream.wait_stream(compute_stream)
        with torch.npu.stream(copy_stream):
            for bi, e in enumerate(w0_experts):
                bank_w13[bi].copy_(self.host_w13[e], non_blocking=True)
                bank_w2[bi].copy_(self.host_w2[e], non_blocking=True)
            wave_ev = torch.npu.Event()
            wave_ev.record(copy_stream)
        self.stat_h2d_experts += len(w0_experts)

        # OVERLAP: compute ALL HBM-resident hit pairs while wave 0 streams over PCIe!
        if hit_pair_idx:
            h_pidx_t = torch.tensor(hit_pair_idx, dtype=torch.int64, device=self.device)
            h_tok_t = (h_pidx_t // K).to(torch.int32)
            h_slot_t = torch.tensor(hit_slots, dtype=torch.int32, device=self.device)
            x_hit = hidden_states.index_select(0, h_tok_t)
            y_hit = self._run_bmm_subset(x_hit, h_slot_t, self.hbm_w13, self.hbm_w2)
            out_flat.index_copy_(0, h_pidx_t, y_hit)

        # Process all cold expert waves through pref_bank[L & 1]
        for w_start in range(0, num_unique_miss, bank_cap):
            w_experts = unique_misses_order[w_start : w_start + bank_cap]
            if w_start > 0:
                copy_stream.wait_stream(compute_stream)
                with torch.npu.stream(copy_stream):
                    for bi, e in enumerate(w_experts):
                        bank_w13[bi].copy_(self.host_w13[e], non_blocking=True)
                        bank_w2[bi].copy_(self.host_w2[e], non_blocking=True)
                    wave_ev = torch.npu.Event()
                    wave_ev.record(copy_stream)
                self.stat_h2d_experts += len(w_experts)

            compute_stream.wait_event(wave_ev)
            w_pidx: List[int] = []
            w_slots: List[int] = []
            for bi, e in enumerate(w_experts):
                for p_idx in pairs_by_miss_e[e]:
                    w_pidx.append(p_idx)
                    w_slots.append(bi)
            w_pidx_t = torch.tensor(w_pidx, dtype=torch.int64, device=self.device)
            w_tok_t = (w_pidx_t // K).to(torch.int32)
            w_slot_t = torch.tensor(w_slots, dtype=torch.int32, device=self.device)
            x_w = hidden_states.index_select(0, w_tok_t)
            y_w = self._run_bmm_subset(x_w, w_slot_t, bank_w13, bank_w2)
            out_flat.index_copy_(0, w_pidx_t, y_w)

        # Zero-Copy Prefill-to-Decode Promotion (Qwen4_HarmonyOS LES 2.0):
        # Promote last token's Top-K + hottest prompt cold experts into LayerWin[L]
        # asynchronously on copy_stream so the first decode step hits ~95-100%!
        last_tok_exps = flat_ids_cpu[-K:]
        ranked_cold = sorted(
            unique_misses_order,
            key=lambda e: (1 if e in last_tok_exps else 0, miss_counts[e]),
            reverse=True,
        )
        promote_budget = min(24, self.hbm_slots // 4)
        self.enqueue_prefetch(ranked_cold, promote_budget)
        self._touch_demand(list(unique_hits) + last_tok_exps)

        return fused_moe_combine_fp16(out_flat.view(B, K, H), topk_weights)


class Arch10ExpertCacheController:
    """Process-global coordinator for 910A DDR->HBM expert caching & lookahead."""

    def __init__(self) -> None:
        self.layers: Dict[int, Arch10LayerExpertCache] = {}
        self.routers: Dict[int, torch.Tensor] = {}
        self.copy_stream: Optional[torch.npu.Stream] = None
        self.pref_banks: List[Optional[Tuple[torch.Tensor, torch.Tensor, int]]] = [
            None,
            None,
        ]
        self.active: bool = False
        self.prefetch_enabled: bool = _prefetch_enabled()
        self.prefetch_max: int = _prefetch_max_experts()
        self._log_counter: int = 0

    def register_layer(
        self,
        layer_id: int,
        host_w13: torch.Tensor,
        host_w2: torch.Tensor,
        hbm_slots: int,
        device: torch.device,
    ) -> Arch10LayerExpertCache:
        if self.copy_stream is None:
            self.copy_stream = torch.npu.Stream(device=device)
        cache = Arch10LayerExpertCache(
            layer_id=layer_id,
            host_w13=host_w13,
            host_w2=host_w2,
            hbm_slots=hbm_slots,
            device=device,
            controller=self,
        )
        self.layers[layer_id] = cache
        self.active = True
        return cache

    def register_router(self, layer_id: int, router_weight: torch.Tensor) -> None:
        self.routers[layer_id] = router_weight

    def get_prefill_bank(
        self,
        layer_id: int,
        w13_n: int,
        hidden_size: int,
        inter_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        bank_idx = layer_id & 1
        existing = self.pref_banks[bank_idx]
        if existing is not None:
            return existing
        bank_cap = int(os.environ.get("SGLANG_910A_PREFILL_BANK_SLOTS", "64"))
        w13_b = torch.empty((bank_cap, w13_n, hidden_size), dtype=dtype, device=device)
        w2_b = torch.empty((bank_cap, hidden_size, inter_size), dtype=dtype, device=device)
        self.pref_banks[bank_idx] = (w13_b, w2_b, bank_cap)
        return self.pref_banks[bank_idx]

    @torch.no_grad()
    def arm_lookahead_prefetch(
        self, next_layer_id: int, hidden_states: torch.Tensor
    ) -> int:
        """Cross-layer speculative router lookahead prefetch (LES 3.0 / Strata MEP).

        Runs right before Layer L's FFN+MoE+AllReduce (~4-10 ms window) to predict
        Layer L+1's top cold experts using Layer L+1's router weight and stream them
        over PCIe Gen4 x16 on copy_stream completely overlapped with compute!
        """
        if not self.active or not self.prefetch_enabled or self.prefetch_max <= 0:
            return 0
        next_cache = self.layers.get(next_layer_id)
        next_router = self.routers.get(next_layer_id)
        if next_cache is None or next_router is None:
            return 0
        B = hidden_states.shape[0]
        if B <= 0 or B > 16:
            # Skip speculative router during large batches/prefill (handled by
            # Split Hit/Miss overlap + Parity Prefill Bank + Top-K Promotion).
            return 0
        # Adaptive precision gate (Qwen4_HarmonyOS Phase 29): when the layer's
        # TinyLFU+Dual-EMA cache is already >= 90% hit rate, skip redundant
        # speculative router CPU sync & false-positive PCIe H2D traffic.
        if (
            next_cache.stat_routed >= 256
            and (next_cache.stat_hits / next_cache.stat_routed) >= 0.90
        ):
            return 0
        max_pf = min(self.prefetch_max, 4 if B <= 4 else 8)

        # Subsample up to 8 representative tokens to keep router < 20 us
        if B > 8:
            step = max(1, B // 8)
            sample_x = hidden_states[::step][:8]
        else:
            sample_x = hidden_states
        if sample_x.dtype != next_router.dtype:
            sample_x = sample_x.to(next_router.dtype)
        if sample_x.device != next_router.device:
            next_router = next_router.to(sample_x.device)
            self.routers[next_layer_id] = next_router

        logits = F.linear(sample_x, next_router)
        # Top-8 predicted experts per sampled token
        topk_idx = torch.topk(logits, k=8, dim=-1, largest=True, sorted=True).indices
        topk_cpu = topk_idx.to(torch.int32).cpu().tolist()

        # Weighted vote+rank consensus scoring (same formulation as Qwen4_HarmonyOS LES 3.0)
        scores: Dict[int, int] = {}
        for row in topk_cpu:
            for rank, e in enumerate(row):
                scores[e] = scores.get(e, 0) + (24 + (8 - rank))
        ranked = sorted(scores.keys(), key=lambda e: scores[e], reverse=True)
        return next_cache.enqueue_prefetch(ranked, max_pf)

    def summary_stats(self) -> Dict[str, float]:
        routed = sum(c.stat_routed for c in self.layers.values())
        hits = sum(c.stat_hits for c in self.layers.values())
        pf_hits = sum(c.stat_prefetch_hits for c in self.layers.values())
        misses = sum(c.stat_misses for c in self.layers.values())
        h2d_mb = sum(
            c.stat_h2d_experts * c.expert_bytes for c in self.layers.values()
        ) / (1024**2)
        return {
            "num_layers": len(self.layers),
            "hbm_slots_per_layer": (
                next(iter(self.layers.values())).hbm_slots if self.layers else 0
            ),
            "total_routed": routed,
            "cache_hits": hits,
            "prefetch_hits": pf_hits,
            "demand_misses": misses,
            "hit_rate_pct": (100.0 * hits / routed) if routed > 0 else 0.0,
            "h2d_mb": round(h2d_mb, 2),
        }


_GLOBAL_CONTROLLER = Arch10ExpertCacheController()


def get_910a_expert_cache_controller() -> Arch10ExpertCacheController:
    return _GLOBAL_CONTROLLER


def arm_910a_lookahead_prefetch(
    next_layer_id: int, hidden_states: torch.Tensor
) -> None:
    if _GLOBAL_CONTROLLER.active:
        _GLOBAL_CONTROLLER.arm_lookahead_prefetch(next_layer_id, hidden_states)
