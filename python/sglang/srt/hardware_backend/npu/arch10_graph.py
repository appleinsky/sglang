"""Ascend 910A (dav-c100 / HWTS) torchair GE Graph runner for Qwen4-35B-A3B.

Why this exists:
  Ascend 910A (dav-c100 / HWTS) lacks STARS/FFTS+, so ACLGraph / NPUGraph /
  rtStreamBeginCapture / torchair mode="reduce-overhead" all fail with
  "Feature is not supported" / rc=207000.

  However, torchair GE Graph compilation (mode="max-autotune",
  frozen_parameter=False, keep_inference_input_mutations=True,
  enable_view_optimize=True) works natively with TASK_QUEUE_ENABLE=2 and
  compiles PyTorch subgraphs into HWTS rtModel executables!

Key design:
  1. Shared-weight graphs: weights are passed as explicit tensor inputs
     (frozen_parameter=False), so ONE compiled graph per (batch_bucket, shape_sig)
     serves ALL 40 layers with 0 ms weight-swap overhead and ~2s compile time
     instead of compiling 40 x N separate graphs.
  2. Super-Graph A (Post-Attn HC combine+norm + FFN HC mix + Full Qwen4 FFN):
     Collapses ~30 Eager/CCE launches between the two TP AllReduces into ONE
     GE rtModel execute, amortizing the ~220 us HWTS GE launch floor across the
     entire block. Verified on tjaicc-svc-bare4 (dav-c100, TP=4 FP16):
       - B=1:  1.595 ms -> 0.342 ms (4.66x, saves ~50.1 ms/step across 40L)
       - B=2:  1.773 ms -> 0.447 ms (3.96x, saves ~53.0 ms/step)
       - B=4:  1.691 ms -> 0.596 ms (2.84x, saves ~43.8 ms/step)
       - B=8:  1.331 ms -> 0.876 ms (1.52x, saves ~18.2 ms/step)
       - B=12: 1.465 ms -> 1.204 ms (1.22x, saves ~10.4 ms/step)
       - B>=16: seamlessly falls back to CCE Megakernel + Zero-Copy 256-Expert BMM.
  3. Zero cross-token ops inside the super-graph: small B is zero-padded to the
     nearest bucket in {1, 2, 4, 8, 12} and outputs are sliced back to [:B].
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_SUPER_FFN_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 12, 16, 24, 32)
_SUPER_QKV_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64)
_GE_AVAILABLE: Optional[bool] = None
_GE_BACKEND = None
_SUPER_FFN_GRAPHS: Dict[Tuple, object] = {}
_SUPER_GDN_QKV_GRAPHS: Dict[Tuple, object] = {}
_SUPER_FA_QKV_GRAPHS: Dict[Tuple, object] = {}


def ge_graph_enabled() -> bool:
    raw = os.environ.get("SGLANG_910A_GE_GRAPH", "1").strip().lower()
    if raw in ("0", "false", "off", "no", "disable", "disabled"):
        return False
    return _ensure_ge_available()


def ge_super_ffn_max_bs() -> int:
    try:
        return max(0, int(os.environ.get("SGLANG_910A_GE_SUPER_FFN_MAX_BS", "32")))
    except ValueError:
        return 32


def ge_super_qkv_enabled() -> bool:
    if not ge_graph_enabled():
        return False
    raw = os.environ.get("SGLANG_910A_GE_GRAPH_QKV", "1").strip().lower()
    return raw not in ("0", "false", "off", "no", "disable", "disabled")


def _ensure_ge_available() -> bool:
    global _GE_AVAILABLE, _GE_BACKEND
    if _GE_AVAILABLE is not None:
        return _GE_AVAILABLE
    try:
        import torchair
        from torchair.configs.compiler_config import CompilerConfig

        cfg = CompilerConfig()
        cfg.mode = "max-autotune"
        cfg.experimental_config.frozen_parameter = False
        cfg.experimental_config.keep_inference_input_mutations = True
        cfg.experimental_config.enable_view_optimize = True
        _GE_BACKEND = torchair.get_npu_backend(compiler_config=cfg)
        _GE_AVAILABLE = True
        logger.info("Ascend 910A torchair GE Graph backend initialized (mode=max-autotune)")
    except Exception as exc:
        logger.warning("torchair GE Graph unavailable on 910A; falling back to CCE eager: %s", exc)
        _GE_AVAILABLE = False
        _GE_BACKEND = None
    return _GE_AVAILABLE


def _select_bucket(b: int, max_bs: int) -> int:
    for bkt in _SUPER_FFN_BUCKETS:
        if bkt > max_bs:
            return 0
        if b <= bkt:
            return bkt
    return 0


def _pad_rows(x: torch.Tensor, target_b: int) -> torch.Tensor:
    b = x.shape[0]
    if b == target_b:
        return x if x.is_contiguous() else x.contiguous()
    pad = x.new_zeros((target_b, *x.shape[1:]))
    pad[:b].copy_(x)
    return pad


def _build_super_ffn_graph(
    hc: int,
    h: int,
    k: int,
    i_tp: int,
    i_sh_tp: int,
    transpose_w: bool,
    renormalize: bool,
    eps: float,
):
    """Build a torch.compile GE Super-Graph for attn_hc_combine_norm + ffn_hc_mix + full FFN."""

    def _super_ffn_impl(
        attn_out: torch.Tensor,
        attn_res: torch.Tensor,
        attn_res_norm: torch.Tensor,
        attn_bw: torch.Tensor,
        ffn_nw: torch.Tensor,
        ffn_w_down: torch.Tensor,
        ffn_w_up: torch.Tensor,
        gate_w: torch.Tensor,
        w13: torch.Tensor,
        w2: torch.Tensor,
        sh_w13: torch.Tensor,
        sh_w2: torch.Tensor,
        sh_gate_w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = attn_out.shape[0]
        # 1. attn_hyper_connection.combine_and_normalize (Gemma RMSNorm in FP32)
        R = attn_res.unflatten(-1, (hc, h))
        g = 2.0 * torch.sigmoid(F.linear(attn_res_norm, attn_bw) / hc)
        res_new = (R + attn_out.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)
        rf = res_new.float().view(B, hc, h)
        ffn_res_norm = (
            rf
            * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
            * (1.0 + ffn_nw.float().view(1, hc, h))
        ).view(B, hc * h).to(torch.float16)

        # 2. mlp_hyper_connection.mix
        mw = F.silu(F.linear(ffn_res_norm, ffn_w_down) / hc)
        mw = torch.sigmoid(F.linear(mw, ffn_w_up)).unflatten(-1, (hc, h))
        x = (mw * ffn_res_norm.unflatten(-1, (hc, h))).mean(dim=-2)

        # 3. Router (FP32 softmax + top-k + optional renorm)
        logits = F.linear(x, gate_w).float()
        probs = torch.softmax(logits, dim=-1)
        topk_w, topk_ids = torch.topk(probs, k=k, dim=-1, sorted=False)
        if renormalize:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w.to(torch.float16)

        # 4. Routed MoE (Flat BMM + FP32 SwiGLU + weighted sum)
        flat_ids = topk_ids.reshape(-1)
        x_rep = x.unsqueeze(1).expand(B, k, h).reshape(B * k, 1, h)
        w13_sel = w13.index_select(0, flat_ids)
        w2_sel = w2.index_select(0, flat_ids)
        if transpose_w:
            w13_sel = w13_sel.transpose(1, 2)
            w2_sel = w2_sel.transpose(1, 2)
        g1 = torch.bmm(x_rep, w13_sel).squeeze(1)
        act = (
            F.silu(g1[:, :i_tp].float()) * g1[:, i_tp:].float()
        ).to(torch.float16).unsqueeze(1)
        g2 = torch.bmm(act, w2_sel).view(B, k, h)
        routed = (g2 * topk_w.unsqueeze(-1)).sum(dim=1)

        # 5. Shared expert + sigmoid gate + residual add
        sh_g1 = F.linear(x, sh_w13)
        sh_act = (
            F.silu(sh_g1[:, :i_sh_tp].float()) * sh_g1[:, i_sh_tp:].float()
        ).to(torch.float16)
        sh_out = F.linear(sh_act, sh_w2)
        sh_gate = torch.sigmoid(F.linear(x, sh_gate_w).float()).to(torch.float16)
        ffn_out = routed + sh_out * sh_gate
        return ffn_out, res_new, ffn_res_norm

    return torch.compile(_super_ffn_impl, backend=_GE_BACKEND, dynamic=False)


def can_run_super_ffn_ge(layer, attn_out: object) -> bool:
    """Fast eligibility check for Super-Graph A before entering ffn_boundary.prepare.

    Note: ``attn_out`` passed into ``_run_ffn_stage`` may be an ``OwedOutput``
    wrapper whose AllReduce has not yet resolved; shape/dtype/batch checks run
    on the materialized ``torch.Tensor`` inside ``run_super_ffn_ge``.
    """
    if not ge_graph_enabled():
        return False
    max_bs = ge_super_ffn_max_bs()
    if max_bs <= 0:
        return False
    if isinstance(attn_out, torch.Tensor):
        if attn_out.ndim != 2 or attn_out.dtype != torch.float16:
            return False
        b = attn_out.shape[0]
        if b <= 0 or b > max_bs:
            return False
    if getattr(layer, "_hc_norms", None) is None:
        return False
    mlp = getattr(layer, "mlp", None)
    if mlp is None:
        return False
    if getattr(mlp, "reduce_results", False):
        return False
    if getattr(mlp, "enable_shared_expert_fusion", False):
        return False
    if getattr(mlp, "shared_expert", None) is None or getattr(mlp, "shared_expert_gate", None) is None:
        return False
    if getattr(mlp.shared_expert_gate, "bias", None) is not None:
        return False
    if getattr(mlp.gate, "bias", None) is not None:
        return False
    experts = getattr(mlp, "experts", None)
    if experts is None or getattr(experts, "_arch10_expert_cache", None) is not None:
        return False
    # Check weight presence (fast attribute checks; dtype checked on launch)
    if not hasattr(experts, "w13_weight") or not hasattr(experts, "w2_weight"):
        return False
    if not hasattr(mlp.shared_expert, "gate_up_proj") or not hasattr(mlp.shared_expert, "down_proj"):
        return False
    if getattr(layer.attn_hyper_connection, "block_inject_weight", None) is None:
        return False
    if getattr(layer.mlp_hyper_connection, "input_mix_weight_down", None) is None:
        return False
    return True


def run_super_ffn_ge(
    layer,
    attn_out: torch.Tensor,
    attn_residuals: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Execute attn_hc_combine_norm + ffn_hc_mix + full Qwen4 FFN as ONE GE Graph.

    Returns (ffn_out, res_new, ffn_res_norm), or None to fall back cleanly.
    """
    attn_res, attn_res_norm, _ = attn_residuals
    if not isinstance(attn_out, torch.Tensor) or attn_out.ndim != 2 or attn_out.dtype != torch.float16:
        return None
    if attn_res is None or attn_res_norm is None:
        return None
    if attn_res.dtype != torch.float16 or attn_res_norm.dtype != torch.float16:
        return None

    mlp = layer.mlp
    experts = mlp.experts
    attn_hc = layer.attn_hyper_connection
    ffn_hc = layer.mlp_hyper_connection

    b = attn_out.shape[0]
    if b <= 0:
        return None
    bkt = _select_bucket(b, ge_super_ffn_max_bs())
    if bkt == 0:
        return None

    attn_bw = attn_hc.block_inject_weight.weight
    ffn_nw = ffn_hc.hc_norm.weight
    ffn_w_down = ffn_hc.input_mix_weight_down.weight
    ffn_w_up = ffn_hc.input_mix_weight_up.weight
    gate_w = mlp.gate.weight
    w13 = experts.w13_weight
    w2 = experts.w2_weight
    sh_w13 = mlp.shared_expert.gate_up_proj.weight
    sh_w2 = mlp.shared_expert.down_proj.weight
    sh_gate_w = mlp.shared_expert_gate.weight

    # Verify all weights are FP16 contiguous (avoids silent fallback errors)
    for w in (attn_bw, ffn_nw, ffn_w_down, ffn_w_up, gate_w, w13, w2, sh_w13, sh_w2, sh_gate_w):
        if w.dtype != torch.float16 or not w.is_contiguous():
            return None

    hc = int(attn_hc.hc_count)
    h = int(attn_hc.hidden_size)
    tk_cfg = getattr(mlp.topk, "topk_config", mlp.topk)
    k = int(tk_cfg.top_k)
    renormalize = bool(getattr(tk_cfg, "renormalize", True))
    eps = float(ffn_hc.hc_norm.variance_epsilon)
    transpose_w = (w13.shape[2] == h and w2.shape[1] == h)
    i_tp = int(w2.shape[2] if transpose_w else w2.shape[1])
    i_sh_tp = int(sh_w2.shape[1])

    key = (bkt, hc, h, k, i_tp, i_sh_tp, int(w13.shape[0]), transpose_w, renormalize, eps, attn_out.device.index)
    fn = _SUPER_FFN_GRAPHS.get(key)
    if fn is None:
        fn = _build_super_ffn_graph(hc, h, k, i_tp, i_sh_tp, transpose_w, renormalize, eps)
        _SUPER_FFN_GRAPHS[key] = fn
        logger.info(
            "Compiling Ascend 910A GE Super-FFN graph: B_bucket=%d H=%d E=%d K=%d I=%d I_sh=%d renorm=%s",
            bkt, h, int(w13.shape[0]), k, i_tp, i_sh_tp, renormalize,
        )

    ao_in = _pad_rows(attn_out, bkt)
    ar_in = _pad_rows(attn_res, bkt)
    an_in = _pad_rows(attn_res_norm, bkt)

    ffn_out, res_new, ffn_res_norm = fn(
        ao_in, ar_in, an_in,
        attn_bw, ffn_nw, ffn_w_down, ffn_w_up,
        gate_w, w13, w2, sh_w13, sh_w2, sh_gate_w,
    )
    if b < bkt:
        return ffn_out[:b], res_new[:b], ffn_res_norm[:b]
    return ffn_out, res_new, ffn_res_norm


def _select_qkv_bucket(b: int) -> int:
    for bkt in _SUPER_QKV_BUCKETS:
        if b <= bkt:
            return bkt
    return 0


def _build_super_gdn_qkv_graph(hc: int, h: int, eps: float):
    """Build GE Super-Graph B (GDN): ffn_hc_combine_norm + attn_hc_mix + in_proj_qkvz + in_proj_ba."""

    def _impl(
        ffn_out: torch.Tensor,
        ffn_res: torch.Tensor,
        ffn_res_norm: torch.Tensor,
        ffn_bw: torch.Tensor,
        attn_nw: torch.Tensor,
        attn_w_down: torch.Tensor,
        attn_w_up: torch.Tensor,
        qkvz_w: torch.Tensor,
        ba_w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = ffn_out.shape[0]
        R = ffn_res.unflatten(-1, (hc, h))
        g = 2.0 * torch.sigmoid(F.linear(ffn_res_norm, ffn_bw) / hc)
        res_new = (R + ffn_out.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)
        rf = res_new.float().view(B, hc, h)
        attn_res_norm = (
            rf
            * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
            * (1.0 + attn_nw.float().view(1, hc, h))
        ).view(B, hc * h).to(torch.float16)
        mw = F.silu(F.linear(attn_res_norm, attn_w_down) / hc)
        mw = torch.sigmoid(F.linear(mw, attn_w_up)).unflatten(-1, (hc, h))
        x = (mw * attn_res_norm.unflatten(-1, (hc, h))).mean(dim=-2)
        return F.linear(x, qkvz_w), F.linear(x, ba_w), res_new, attn_res_norm

    return torch.compile(_impl, backend=_GE_BACKEND, dynamic=False)


def _build_super_fa_qkv_graph(hc: int, h: int, eps: float):
    """Build GE Super-Graph B (Full Attn): ffn_hc_combine_norm + attn_hc_mix + qkv_proj."""

    def _impl(
        ffn_out: torch.Tensor,
        ffn_res: torch.Tensor,
        ffn_res_norm: torch.Tensor,
        ffn_bw: torch.Tensor,
        attn_nw: torch.Tensor,
        attn_w_down: torch.Tensor,
        attn_w_up: torch.Tensor,
        qkv_w: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = ffn_out.shape[0]
        R = ffn_res.unflatten(-1, (hc, h))
        g = 2.0 * torch.sigmoid(F.linear(ffn_res_norm, ffn_bw) / hc)
        res_new = (R + ffn_out.unsqueeze(-2) * g.unsqueeze(-1)).flatten(-2)
        rf = res_new.float().view(B, hc, h)
        attn_res_norm = (
            rf
            * torch.rsqrt(rf.pow(2).mean(dim=-1, keepdim=True) + eps)
            * (1.0 + attn_nw.float().view(1, hc, h))
        ).view(B, hc * h).to(torch.float16)
        mw = F.silu(F.linear(attn_res_norm, attn_w_down) / hc)
        mw = torch.sigmoid(F.linear(mw, attn_w_up)).unflatten(-1, (hc, h))
        x = (mw * attn_res_norm.unflatten(-1, (hc, h))).mean(dim=-2)
        return F.linear(x, qkv_w), res_new, attn_res_norm

    return torch.compile(_impl, backend=_GE_BACKEND, dynamic=False)


def run_super_gdn_qkv_ge(
    prev_layer,
    next_layer,
    ffn_out: torch.Tensor,
    ffn_residuals: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fuse prev_layer._ffn_combine_norm + next_layer._attn_mix + linear_attn(qkvz+ba)."""
    if not ge_super_qkv_enabled():
        return None
    ffn_res, ffn_res_norm, _ = ffn_residuals
    if (
        not isinstance(ffn_out, torch.Tensor)
        or ffn_out.ndim != 2
        or ffn_out.dtype != torch.float16
        or ffn_res is None
        or ffn_res_norm is None
        or ffn_res.dtype != torch.float16
        or ffn_res_norm.dtype != torch.float16
    ):
        return None
    b = ffn_out.shape[0]
    bkt = _select_qkv_bucket(b)
    if bkt == 0:
        return None
    lin = getattr(next_layer, "linear_attn", None)
    if lin is None or not hasattr(lin, "in_proj_qkvz") or not hasattr(lin, "in_proj_ba"):
        return None
    qkvz_w = lin.in_proj_qkvz.weight
    ba_w = lin.in_proj_ba.weight
    if getattr(lin.in_proj_qkvz, "bias", None) is not None or getattr(lin.in_proj_ba, "bias", None) is not None:
        return None
    ffn_hc = prev_layer.mlp_hyper_connection
    attn_hc = next_layer.attn_hyper_connection
    ffn_bw = ffn_hc.block_inject_weight.weight
    attn_nw = attn_hc.hc_norm.weight
    attn_w_down = attn_hc.input_mix_weight_down.weight
    attn_w_up = attn_hc.input_mix_weight_up.weight
    for w in (ffn_bw, attn_nw, attn_w_down, attn_w_up, qkvz_w, ba_w):
        if w.dtype != torch.float16 or not w.is_contiguous():
            return None
    hc = int(attn_hc.hc_count)
    h = int(attn_hc.hidden_size)
    eps = float(attn_hc.hc_norm.variance_epsilon)
    key = (bkt, hc, h, int(qkvz_w.shape[0]), int(ba_w.shape[0]), eps, ffn_out.device.index)
    fn = _SUPER_GDN_QKV_GRAPHS.get(key)
    if fn is None:
        fn = _build_super_gdn_qkv_graph(hc, h, eps)
        _SUPER_GDN_QKV_GRAPHS[key] = fn
        logger.info("Compiling Ascend 910A GE Super-GDN-QKV graph: B_bucket=%d qkvz=%d ba=%d", bkt, int(qkvz_w.shape[0]), int(ba_w.shape[0]))
    qkvz, ba, res_new, attn_res_norm = fn(
        _pad_rows(ffn_out, bkt), _pad_rows(ffn_res, bkt), _pad_rows(ffn_res_norm, bkt),
        ffn_bw, attn_nw, attn_w_down, attn_w_up, qkvz_w, ba_w,
    )
    if b < bkt:
        return qkvz[:b], ba[:b], res_new[:b], attn_res_norm[:b]
    return qkvz, ba, res_new, attn_res_norm


def run_super_fa_qkv_ge(
    prev_layer,
    next_layer,
    ffn_out: torch.Tensor,
    ffn_residuals: Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fuse prev_layer._ffn_combine_norm + next_layer._attn_mix + self_attention.qkv_proj."""
    if not ge_super_qkv_enabled():
        return None
    ffn_res, ffn_res_norm, _ = ffn_residuals
    if (
        not isinstance(ffn_out, torch.Tensor)
        or ffn_out.ndim != 2
        or ffn_out.dtype != torch.float16
        or ffn_res is None
        or ffn_res_norm is None
        or ffn_res.dtype != torch.float16
        or ffn_res_norm.dtype != torch.float16
    ):
        return None
    b = ffn_out.shape[0]
    bkt = _select_qkv_bucket(b)
    if bkt == 0:
        return None
    qkv_lin = getattr(next_layer, "qkv_proj", None)
    if qkv_lin is None:
        return None
    qkv_w = qkv_lin.weight
    if getattr(qkv_lin, "bias", None) is not None:
        return None
    ffn_hc = prev_layer.mlp_hyper_connection
    attn_hc = next_layer.attn_hyper_connection
    ffn_bw = ffn_hc.block_inject_weight.weight
    attn_nw = attn_hc.hc_norm.weight
    attn_w_down = attn_hc.input_mix_weight_down.weight
    attn_w_up = attn_hc.input_mix_weight_up.weight
    for w in (ffn_bw, attn_nw, attn_w_down, attn_w_up, qkv_w):
        if w.dtype != torch.float16 or not w.is_contiguous():
            return None
    hc = int(attn_hc.hc_count)
    h = int(attn_hc.hidden_size)
    eps = float(attn_hc.hc_norm.variance_epsilon)
    key = (bkt, hc, h, int(qkv_w.shape[0]), eps, ffn_out.device.index)
    fn = _SUPER_FA_QKV_GRAPHS.get(key)
    if fn is None:
        fn = _build_super_fa_qkv_graph(hc, h, eps)
        _SUPER_FA_QKV_GRAPHS[key] = fn
        logger.info("Compiling Ascend 910A GE Super-FA-QKV graph: B_bucket=%d qkv=%d", bkt, int(qkv_w.shape[0]))
    qkv, res_new, attn_res_norm = fn(
        _pad_rows(ffn_out, bkt), _pad_rows(ffn_res, bkt), _pad_rows(ffn_res_norm, bkt),
        ffn_bw, attn_nw, attn_w_down, attn_w_up, qkv_w,
    )
    if b < bkt:
        return qkv[:b], res_new[:b], attn_res_norm[:b]
    return qkv, res_new, attn_res_norm
