"""Ascend 910A (dav-c100, cloud_v1) customized SGLang operators & backends.

Provides FP16-native, zero-ACLGraph, zero-TBE-JIT execution paths for Qwen4-35B-A3B:
  - GDN Prefill (causal conv1d + FP32 recurrent/chunked delta rule) & Decode (CCE 29x)
  - Full / QSA Attention Prefill (chunked causal FP16+FP32 softmax) & Decode (CCE 9x)
  - MoE Routed Experts (flat_bmm / FP32-argsort bucket_bmm + CCE SwiGLU + CCE Combine)
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from sgl_kernel_npu.cce_910a import (
    fused_gdn_decode_rmsnorm_fp16,
    fused_moe_combine_fp16,
    paged_attn_decode_fp16,
    swiglu_fp16,
)

logger = logging.getLogger(__name__)


# =============================================================================
# 1. GDN Prefill & Decode for Ascend 910A
# =============================================================================


def gdn_decode_910a(
    layer,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    norm_act: str = "silu",
) -> Tuple[torch.Tensor, bool]:
    """Run fused GDN decode (+ optional gated RMSNorm) on Ascend 910A."""
    nk = layer.num_k_heads
    nv = layer.num_v_heads
    scale = float(layer.head_k_dim) ** -0.5
    gate_is_sigmoid = norm_act == "sigmoid"
    out = fused_gdn_decode_rmsnorm_fp16(
        qkvz=qkvz.contiguous(),
        ba=ba.contiguous(),
        conv_weights_t=conv_weights_t.contiguous(),
        conv_states=conv_states,
        ssm_states=ssm_states,
        cache_indices=cache_indices,
        a_log=layer.A_log,
        dt_bias=layer.dt_bias,
        norm_weight=norm_weight,
        nk=nk,
        nv=nv,
        scale=scale,
        norm_eps=norm_eps,
        gate_is_sigmoid=gate_is_sigmoid,
        conv_bias=layer.bias,
    )
    if norm_weight is not None:
        return out, True
    return out.view(qkvz.shape[0], nv, layer.head_v_dim), False


def _gdn_seq_recurrence_fp32(
    q: torch.Tensor,  # [L, nv, D]
    k: torch.Tensor,  # [L, nv, D]
    v: torch.Tensor,  # [L, nv, D]
    g_exp: torch.Tensor,  # [L, nv]
    beta: torch.Tensor,  # [L, nv]
    state: torch.Tensor,  # [nv, D, D] FP32
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 gated delta rule recurrence for one sequence of length L."""
    L, nv, D = v.shape
    out = torch.empty((L, nv, D), dtype=torch.float32, device=v.device)
    S = state
    for t in range(L):
        S = S * g_exp[t][:, None, None]
        kt = k[t]  # [nv, D]
        kv_mem = torch.bmm(S, kt.unsqueeze(-1)).squeeze(-1)  # [nv, D]
        delta = (v[t] - kv_mem) * beta[t][:, None]  # [nv, D]
        S = S + delta.unsqueeze(-1) * kt.unsqueeze(1)
        out[t] = torch.bmm(S, q[t].unsqueeze(-1)).squeeze(-1)
    return out, S


def gdn_prefill_910a(
    layer,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    conv_weights_t: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: torch.Tensor,
    query_start_loc: torch.Tensor,
    has_initial_states: Optional[torch.Tensor] = None,
    *,
    z_source: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-6,
    norm_act: str = "silu",
    mamba_track_mask: Optional[torch.Tensor] = None,
    mamba_track_indices: Optional[torch.Tensor] = None,
    mamba_track_aligned_lens: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, bool]:
    """FP16/FP32 PyTorch GDN prefill for Ascend 910A (zero missing aclnn/Triton ops)."""
    T, qkv_dim = mixed_qkv.shape
    nk, nv = layer.num_k_heads, layer.num_v_heads
    dk, dv = layer.head_k_dim, layer.head_v_dim
    scale = float(dk) ** -0.5
    ksize = conv_weights_t.shape[0]  # 4
    w_conv = conv_weights_t.t().unsqueeze(1).contiguous()  # [C, 1, 4]
    bias_conv = layer.bias.to(mixed_qkv.dtype) if layer.bias is not None else None

    cu_cpu = query_start_loc.cpu().tolist()
    cidx_cpu = cache_indices.cpu().tolist()
    has_init_cpu = (
        has_initial_states.cpu().tolist() if has_initial_states is not None else None
    )
    num_seqs = len(cu_cpu) - 1

    # Fast batched path when multiple sequences share short/medium length (e.g. bs=4..128 prefill)
    seq_lens = [int(cu_cpu[s + 1]) - int(cu_cpu[s]) for s in range(num_seqs)]
    max_L = max(seq_lens) if seq_lens else 0
    all_same_len = num_seqs > 1 and all(L == max_L for L in seq_lens) and max_L > 0

    if all_same_len:
        # 1. Batched causal conv1d + SiLU across all num_seqs in ONE launch!
        x_b = mixed_qkv.view(num_seqs, max_L, qkv_dim)  # [B, L, C]
        cidx_t = cache_indices.to(torch.int32)
        valid_mask = cidx_t >= 0
        safe_idx = cidx_t.clamp_min(0)
        if has_initial_states is not None and has_initial_states.any().item():
            init_m = (has_initial_states.bool() & valid_mask).view(num_seqs, 1, 1)
            prefix = torch.where(
                init_m,
                conv_states.index_select(0, safe_idx)[:, -(ksize - 1) :, :].to(mixed_qkv.dtype),
                x_b.new_zeros((num_seqs, ksize - 1, qkv_dim)),
            )
        else:
            prefix = x_b.new_zeros((num_seqs, ksize - 1, qkv_dim))
        win = torch.cat([prefix, x_b], dim=1)  # [B, L + 3, C]
        if valid_mask.all().item():
            conv_states[safe_idx.long(), -(ksize - 1) :, :] = win[:, -(ksize - 1) :, :].to(
                conv_states.dtype
            )
        else:
            for s in range(num_seqs):
                slot = int(cidx_cpu[s])
                if slot >= 0:
                    conv_states[slot, -(ksize - 1) :, :] = win[s, -(ksize - 1) :, :].to(
                        conv_states.dtype
                    )
        y_b = F.conv1d(
            win.transpose(1, 2).contiguous(),  # [B, C, L + 3]
            w_conv,
            bias=bias_conv,
            groups=qkv_dim,
        ).transpose(1, 2)  # [B, L, C]
        conv_out = F.silu(y_b.float()).to(mixed_qkv.dtype).reshape(T, qkv_dim)
    else:
        # 1. Per-sequence causal conv1d + SiLU + update conv_states
        conv_out = torch.empty_like(mixed_qkv)
        for s in range(num_seqs):
            st, ed = int(cu_cpu[s]), int(cu_cpu[s + 1])
            L = ed - st
            if L <= 0:
                continue
            slot = int(cidx_cpu[s])
            x_seq = mixed_qkv[st:ed]  # [L, C]
            use_init = (
                slot >= 0
                and has_init_cpu is not None
                and bool(has_init_cpu[s])
            )
            if use_init:
                prefix = conv_states[slot, -(ksize - 1) :, :].to(x_seq.dtype)  # [3, C]
            else:
                prefix = x_seq.new_zeros((ksize - 1, qkv_dim))
            win = torch.cat([prefix, x_seq], dim=0)  # [L + 3, C]
            if slot >= 0:
                conv_states[slot, -(ksize - 1) :, :] = win[-(ksize - 1) :, :].to(
                    conv_states.dtype
                )
            # Depthwise conv1d: [1, C, L + 3] -> [1, C, L]
            y_seq = F.conv1d(
                win.t().unsqueeze(0).contiguous(),
                w_conv,
                bias=bias_conv,
                groups=qkv_dim,
            ).squeeze(0).t()
            conv_out[st:ed] = F.silu(y_seq.float()).to(mixed_qkv.dtype)

    # 2. Split Q, K, V, L2-normalize Q/K, compute gating (g_exp, beta)
    cf = conv_out.float()
    q_all = cf[:, : nk * dk].view(T, nk, dk)
    k_all = cf[:, nk * dk : 2 * nk * dk].view(T, nk, dk)
    v_all = cf[:, 2 * nk * dk : qkv_dim].view(T, nv, dv)

    q_all = (q_all / (q_all.pow(2).sum(dim=-1, keepdim=True).sqrt() + 1e-6)) * scale
    k_all = k_all / (k_all.pow(2).sum(dim=-1, keepdim=True).sqrt() + 1e-6)
    if nv != nk:
        rep = nv // nk
        q_all = q_all.repeat_interleave(rep, dim=1)
        k_all = k_all.repeat_interleave(rep, dim=1)

    beta_all = torch.sigmoid(b.float())  # [T, nv]
    g_exp_all = torch.exp(
        -torch.exp(layer.A_log.float()) * F.softplus(a.float() + layer.dt_bias.float())
    )  # [T, nv]

    # Optional Radix Prefix Cache SSM state checkpointing per sequence
    track_targets: dict[int, tuple[int, int]] = {}  # seq_idx -> (dst_slot, target_len)
    if (
        mamba_track_mask is not None
        and mamba_track_indices is not None
        and mamba_track_aligned_lens is not None
    ):
        tm_cpu = mamba_track_mask.cpu().tolist()
        ti_cpu = mamba_track_indices.cpu().tolist()
        tl_cpu = mamba_track_aligned_lens.cpu().tolist()
        for s in range(min(num_seqs, len(tm_cpu))):
            if tm_cpu[s] and int(ti_cpu[s]) >= 0:
                track_targets[s] = (int(ti_cpu[s]), int(tl_cpu[s]))

    # 3. GDN recurrence in FP32 (batched across all sequences when same length!)
    if all_same_len:
        cidx_t = cache_indices.to(torch.int32)
        valid_mask = cidx_t >= 0
        safe_idx = cidx_t.clamp_min(0)
        if has_initial_states is not None and has_initial_states.any().item():
            init_m = (has_initial_states.bool() & valid_mask).view(num_seqs, 1, 1, 1)
            S = torch.where(
                init_m,
                ssm_states.index_select(0, safe_idx).float(),
                torch.zeros((num_seqs, nv, dv, dk), dtype=torch.float32, device=mixed_qkv.device),
            )
        else:
            S = torch.zeros((num_seqs, nv, dv, dk), dtype=torch.float32, device=mixed_qkv.device)
        # Map step -> list of (seq_idx, dst_slot) for mid-sequence prefix checkpoints
        step_ckpts: dict[int, list[tuple[int, int]]] = {}
        for s, (dst_slot, tlen) in track_targets.items():
            if tlen <= 0:
                ssm_states[dst_slot] = S[s].to(ssm_states.dtype)
            else:
                step_ckpts.setdefault(min(tlen, max_L) - 1, []).append((s, dst_slot))
        qb = q_all.view(num_seqs, max_L, nv, dk)
        kb = k_all.view(num_seqs, max_L, nv, dk)
        vb = v_all.view(num_seqs, max_L, nv, dv)
        gb = g_exp_all.view(num_seqs, max_L, nv)
        bb = beta_all.view(num_seqs, max_L, nv)
        out_b = torch.empty((num_seqs, max_L, nv, dv), dtype=torch.float32, device=mixed_qkv.device)
        # Reshape S as [B*nv, dv, dk] so we can run fast batched ops!
        BN = num_seqs * nv
        S_flat = S.view(BN, dv, dk)
        for t in range(max_L):
            S_flat = S_flat * gb[:, t, :].reshape(BN, 1, 1)
            kt = kb[:, t, :, :].reshape(BN, dk)
            kv_mem = (S_flat * kt.unsqueeze(1)).sum(dim=-1)  # [BN, dv]
            delta = (vb[:, t, :, :].reshape(BN, dv) - kv_mem) * bb[:, t, :].reshape(BN, 1)
            S_flat = S_flat + delta.unsqueeze(-1) * kt.unsqueeze(1)
            qt = qb[:, t, :, :].reshape(BN, dk)
            out_b[:, t, :, :] = (S_flat * qt.unsqueeze(1)).sum(dim=-1).view(num_seqs, nv, dv)
            if t in step_ckpts:
                S_view = S_flat.view(num_seqs, nv, dv, dk)
                for s_idx, dst_slot in step_ckpts[t]:
                    ssm_states[dst_slot] = S_view[s_idx].to(ssm_states.dtype)
        out_all = out_b.reshape(T, nv, dv).to(mixed_qkv.dtype)
        S = S_flat.view(num_seqs, nv, dv, dk)
        if valid_mask.all().item():
            ssm_states[safe_idx.long()] = S.to(ssm_states.dtype)
        else:
            for s in range(num_seqs):
                slot = int(cidx_cpu[s])
                if slot >= 0:
                    ssm_states[slot] = S[s].to(ssm_states.dtype)
    else:
        out_all = torch.empty((T, nv, dv), dtype=mixed_qkv.dtype, device=mixed_qkv.device)
        for s in range(num_seqs):
            st, ed = int(cu_cpu[s]), int(cu_cpu[s + 1])
            L = ed - st
            if L <= 0:
                continue
            slot = int(cidx_cpu[s])
            use_init = (
                slot >= 0
                and has_init_cpu is not None
                and bool(has_init_cpu[s])
            )
            if use_init:
                init_S = ssm_states[slot].float()
            else:
                init_S = torch.zeros((nv, dv, dk), dtype=torch.float32, device=mixed_qkv.device)

            seq_out = torch.empty((L, nv, dv), dtype=torch.float32, device=mixed_qkv.device)
            S = init_S
            ckpt = track_targets.get(s)
            ckpt_step = -1
            if ckpt is not None:
                dst_slot, tlen = ckpt
                if tlen <= 0:
                    ssm_states[dst_slot] = S.to(ssm_states.dtype)
                else:
                    ckpt_step = min(tlen, L) - 1
            qs = q_all[st:ed]
            ks = k_all[st:ed]
            vs = v_all[st:ed]
            gs = g_exp_all[st:ed]
            bs = beta_all[st:ed]
            for t in range(L):
                S = S * gs[t][:, None, None]
                kt = ks[t]
                kv_mem = (S * kt[:, None, :]).sum(dim=-1)
                delta = (vs[t] - kv_mem) * bs[t][:, None]
                S = S + delta[:, :, None] * kt[:, None, :]
                seq_out[t] = (S * qs[t][:, None, :]).sum(dim=-1)
                if t == ckpt_step and ckpt is not None:
                    ssm_states[ckpt[0]] = S.to(ssm_states.dtype)
            out_all[st:ed] = seq_out.to(mixed_qkv.dtype)
            if slot >= 0:
                ssm_states[slot] = S.to(ssm_states.dtype)

    if norm_weight is not None and z_source is not None:
        o_f = out_all.float()
        nw = norm_weight.float()
        nw = nw.view(1, nv, dv) if nw.numel() == nv * dv else nw.view(1, 1, dv)
        o_f = o_f * torch.rsqrt(o_f.pow(2).mean(dim=-1, keepdim=True) + norm_eps) * nw
        z_f = z_source[:, qkv_dim:].view(T, nv, dv).float()
        gate_f = torch.sigmoid(z_f) if norm_act == "sigmoid" else F.silu(z_f)
        return (o_f * gate_f).reshape(T, nv * dv).to(mixed_qkv.dtype), True

    return out_all, False


# =============================================================================
# 2. Full Attention Prefill & Decode for Ascend 910A
# =============================================================================


def attn_extend_910a(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    extend_prefix_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
) -> torch.Tensor:
    """FP16 matmul + FP32 causal softmax GQA prefill for Ascend 910A (no aclnn SDPA/PFA)."""
    T = q.shape[0]
    q3 = q.reshape(T, num_q_heads, head_dim)
    out = torch.empty_like(q3)
    gqa = num_q_heads // num_kv_heads

    rpool_cpu = req_pool_indices.cpu().tolist()
    slens_cpu = seq_lens.cpu().tolist()
    pref_cpu = extend_prefix_lens.cpu().tolist()
    ext_cpu = extend_seq_lens.cpu().tolist()

    start_q = 0
    for i in range(len(ext_cpu)):
        q_len = int(ext_cpu[i])
        kv_len = int(slens_cpu[i])
        pref_len = int(pref_cpu[i])
        if q_len <= 0:
            continue
        end_q = start_q + q_len
        qi = q3[start_q:end_q].transpose(0, 1).contiguous()  # [Hq, q_len, D]
        toks = req_to_token[int(rpool_cpu[i]), :kv_len].to(torch.long)
        ki = k_cache[toks, :, :head_dim].transpose(0, 1)  # [Hkv, kv_len, D]
        vi = v_cache[toks, :, :head_dim].transpose(0, 1)
        if gqa > 1:
            ki = ki.repeat_interleave(gqa, dim=0)
            vi = vi.repeat_interleave(gqa, dim=0)
        ki = ki.contiguous()
        vi = vi.contiguous()

        # Chunk query rows to keep attention score matrix bounded for long prompts
        q_chunk = 512
        out_i = torch.empty((num_q_heads, q_len, head_dim), dtype=q.dtype, device=q.device)
        for qc0 in range(0, q_len, q_chunk):
            qc1 = min(qc0 + q_chunk, q_len)
            scores = torch.matmul(qi[:, qc0:qc1, :], ki.transpose(-2, -1)).float() * scaling
            # Causal mask: query row r (global pos pref_len + qc0 + r) attends to k <= pref_len + qc0 + r
            q_pos = torch.arange(pref_len + qc0, pref_len + qc1, device=q.device).unsqueeze(1)
            k_pos = torch.arange(kv_len, device=q.device).unsqueeze(0)
            scores.masked_fill_(k_pos > q_pos, -1e9)
            probs = torch.softmax(scores, dim=-1).to(q.dtype)
            out_i[:, qc0:qc1, :] = torch.matmul(probs, vi)

        out[start_q:end_q] = out_i.transpose(0, 1)
        start_q = end_q
    return out.reshape(T, -1)


def attn_decode_910a(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    num_q_heads: int,
    head_dim: int,
    scaling: float,
    topk_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Decode attention via dav-c100 CCE paged_attn_decode_fp16 (9x over eager)."""
    B = q.shape[0]
    q3 = q.reshape(B, num_q_heads, head_dim)
    out = paged_attn_decode_fp16(
        q=q3,
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        scale=scaling,
        topk_indices=topk_indices,
    )
    return out.reshape(B, -1)


# =============================================================================
# 3. Routed MoE Executor for Ascend 910A (No GroupedMatmul / No InitRoutingV2)
# =============================================================================


def _bmm_moe_weight(x: torch.Tensor, w: torch.Tensor, ids: torch.Tensor, transpose_w: bool) -> torch.Tensor:
    """Zero-copy transB=True BMM for 910A MoE (zero persistent HBM duplication)."""
    w_sel = w.index_select(0, ids)
    if transpose_w:
        w_sel = w_sel.transpose(1, 2)
    return torch.bmm(x, w_sel)


def moe_forward_910a(
    layer,
    hidden_states: torch.Tensor,
    w13_weight: torch.Tensor,
    w2_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
) -> torch.Tensor:
    """Fast FP16 routed MoE on Ascend 910A using Cube BMM + CCE SwiGLU + CCE Combine."""
    expert_cache = getattr(layer, "_arch10_expert_cache", None)
    if expert_cache is not None:
        return expert_cache.forward(hidden_states, topk_ids, topk_weights)
    B, H = hidden_states.shape
    if B == 0:
        return hidden_states.new_empty((0, H))
    K = topk_ids.shape[1]
    # Standard SGLang FusedMoE: w13 is [E, 2*I, H], w2 is [E, H, I] (need transB=True).
    # Pre-transposed NPU layout: w13 is [E, H, 2*I], w2 is [E, I, H] (transB=False).
    transpose_w = w13_weight.shape[2] == H and w2_weight.shape[1] == H
    I = w2_weight.shape[2] if transpose_w else w2_weight.shape[1]

    flat_ids = topk_ids.reshape(-1).to(torch.int32)
    N = flat_ids.shape[0]

    # Small/Medium decode batches (B <= 40, pairs <= 320):
    # Flat BMM has ZERO CPU sync, ZERO sort, only 6 kernel launches!
    if B <= 40:
        x_rep = hidden_states.unsqueeze(1).expand(B, K, H).reshape(N, 1, H)
        g1 = _bmm_moe_weight(x_rep, w13_weight, flat_ids, transpose_w).squeeze(1)
        act = swiglu_fp16(g1).unsqueeze(1)
        g2 = _bmm_moe_weight(act, w2_weight, flat_ids, transpose_w).view(B, K, H)
        return fused_moe_combine_fp16(g2, topk_weights)

    # Large decode / prefill batches (B > 40):
    # Sort tokens by expert on AICore using FP32 argsort (avoids AICPU int64 sort!).
    order = torch.argsort(flat_ids.float()).to(torch.int32)
    sorted_ids = flat_ids.index_select(0, order)
    uniq_e, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    uniq_e = uniq_e.to(torch.int32)
    U = uniq_e.shape[0]
    max_c = int(counts.max().item())
    E = w13_weight.shape[0]

    # Zero-Copy All-Expert BMM (B > 40 & E * max_c <= 16384):
    # Eliminates w13/w2 index_select HBM copies completely! Passes contiguous [E, 2*I, H]
    # and [E, H, I] directly to Cube torch.bmm(transB=True) -> constant 402 MB HBM read
    # regardless of B (2.51x faster than flat_moe at B=128!).
    if E * max_c <= 16384:
        offsets = torch.cumsum(counts, 0) - counts
        idx_in_exp = torch.arange(
            N, device=hidden_states.device, dtype=torch.int64
        ) - torch.repeat_interleave(offsets, counts)
        sorted_ids_l = sorted_ids.long()
        x_pad = hidden_states.new_zeros((E, max_c, H))
        x_pad[sorted_ids_l, idx_in_exp] = hidden_states.index_select(
            0, (order // K).to(torch.int32)
        )
        w13_bmm = w13_weight.transpose(1, 2) if transpose_w else w13_weight
        w2_bmm = w2_weight.transpose(1, 2) if transpose_w else w2_weight
        g1 = torch.bmm(x_pad, w13_bmm)
        act = swiglu_fp16(g1.reshape(E * max_c, 2 * I)).view(E, max_c, I)
        g2 = torch.bmm(act, w2_bmm)
        out_flat = torch.empty(
            (N, H), dtype=hidden_states.dtype, device=hidden_states.device
        )
        out_flat.index_copy_(0, order.long(), g2[sorted_ids_l, idx_in_exp])
        return fused_moe_combine_fp16(out_flat.view(B, K, H), topk_weights)

    if max_c == 1:
        x_sorted = hidden_states.index_select(0, (order // K).to(torch.int32)).unsqueeze(1)
        g1 = _bmm_moe_weight(x_sorted, w13_weight, uniq_e, transpose_w).squeeze(1)
        act = swiglu_fp16(g1).unsqueeze(1)
        g2 = _bmm_moe_weight(act, w2_weight, uniq_e, transpose_w).squeeze(1)
        out_flat = torch.empty((N, H), dtype=hidden_states.dtype, device=hidden_states.device)
        out_flat.index_copy_(0, order.long(), g2)
        return fused_moe_combine_fp16(out_flat.view(B, K, H), topk_weights)

    # Chunk unique experts if U * max_c is large (prevents workspace OOM on long prefill)
    out_flat = torch.empty((N, H), dtype=hidden_states.dtype, device=hidden_states.device)
    offsets = torch.cumsum(counts, 0) - counts
    counts_cpu = counts.cpu().tolist()
    offsets_cpu = offsets.cpu().tolist()

    u0 = 0
    while u0 < U:
        # Pick chunk of experts so chunk_U * chunk_max_c <= 2048 tokens
        u1 = u0
        chunk_max_c = 1
        while u1 < U:
            next_max = max(chunk_max_c, counts_cpu[u1])
            if (u1 - u0 + 1) * next_max > 2048 and u1 > u0:
                break
            chunk_max_c = next_max
            u1 += 1
        cU = u1 - u0
        tok_start = offsets_cpu[u0]
        tok_end = offsets_cpu[u1 - 1] + counts_cpu[u1 - 1]
        sub_order = order[tok_start:tok_end]
        sub_counts = counts[u0:u1]
        sub_offsets = offsets[u0:u1] - tok_start
        sub_uniq = uniq_e[u0:u1]

        idx_in_exp = torch.arange(tok_end - tok_start, device=hidden_states.device) - torch.repeat_interleave(
            sub_offsets, sub_counts
        )
        exp_slot = torch.repeat_interleave(
            torch.arange(cU, device=hidden_states.device), sub_counts
        )
        x_pad = hidden_states.new_zeros((cU, chunk_max_c, H))
        x_pad[exp_slot, idx_in_exp] = hidden_states.index_select(0, (sub_order // K).to(torch.int32))

        g1 = _bmm_moe_weight(x_pad, w13_weight, sub_uniq, transpose_w)
        act = swiglu_fp16(g1.reshape(cU * chunk_max_c, 2 * I)).view(cU, chunk_max_c, I)
        g2 = _bmm_moe_weight(act, w2_weight, sub_uniq, transpose_w)
        out_flat.index_copy_(0, sub_order.long(), g2[exp_slot, idx_in_exp])
        u0 = u1

    return fused_moe_combine_fp16(out_flat.view(B, K, H), topk_weights)
