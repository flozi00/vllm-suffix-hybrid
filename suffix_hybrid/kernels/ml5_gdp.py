# SPDX-License-Identifier: Apache-2.0
"""SM120 fused Gated DeltaProduct (GDP) decode kernel for MistralLarge5 (ML5).

Gate: ``SUFFIX_ML5_GDP=1`` (default OFF).

Target: ``nemochonk_vllm.model.gdp.MistralGDPAttention`` on SM120 (RTX PRO 6000
Blackwell / RTX 5090). On SM100, ML5 uses FlashInfer's Cake GDP kernel and the
fused ``gdn_decode_prep`` (conv1d + decay/beta GEMV/GEMM). On SM120, Cake is
unsupported, so stock ML5 falls back to FLA's 3x Householder-expanded recurrent
loop AND disables ``gdn_decode_prep`` (because ``_use_fused_decode_prep`` checks
``(1 + num_spec) in self.cake_windows``).

This module provides:
  1. ``_ml5_gdp_splitv_kernel``: splits ``V=64`` into ``BV=16`` (4 CTAs per
     ``(b, h)``, ``grid=(B, H, 4)``) for low-batch SM occupancy (``B * H <= 96``),
     keeping ``o_norm`` separate. Loads the FP32 ``[BV, 128]`` state tile ONCE,
     loops ``t = 0..W-1``, applies a single ``exp(g)`` decay, unrolls ``nh=3``
     Householder updates in registers (with L2-norm on ``q`` and ``k``), reads
     out ``o`` ONCE per token after ``j=2``, and stores the state snapshot ONCE
     per token ``t`` to ``state_indices[b, t]`` (cutting FP32 state HBM traffic
     2.60x vs FLA's 3x expanded loop at ``W=4``: 5 transfers vs 13).
  2. ``_ml5_gdp_fused_norm_kernel``: ``BV=64``, ``grid=(B, H)`` for
     ``B * H > 96``, holds the full ``[64, 128]`` state in registers and
     optionally fuses ``o_norm`` (``RMSNormGated(group_size=64,
     norm_before_gate=False, activation="silu")``: ``y = o * silu(z)``,
     ``y * rsqrt(mean(y^2) + eps) * norm_w[h]``) directly in registers.
  3. ``ml5_gdp_reference``: pure-PyTorch reference matching the exact math
     contract (CPU-runnable K3 oracle).
  4. ``install()``: env-gated post-import / module hook on
     ``nemochonk_vllm.model.gdp.MistralGDPAttention`` unlocking
     ``_use_fused_decode_prep()`` on SM120 and dispatching ``_decode()`` to
     our fused Triton kernels (failing closed loud on unsupported dims/dtypes,
     anchor drift, or non-SM120).

K1 Contract:
  - ``K = 128``, ``V = 64``, ``nh = 3``, ``H == HV`` (24 TP1 / 12 TP2).
  - ``ssm_state``: FP32 ``[num_slots, H, 64, 128]`` (arbitrary padded slot stride,
    contiguous innermost ``K`` dim).
  - ``q``: ``[T, H, 128]``, ``k``: ``[T, H, 3, 128]``, ``v``: ``[T, H, 3, 64]``,
    where ``T = B * W`` (``W = 1`` pure decode or ``W = 1 + num_spec``, e.g. 4).
  - ``decay``: ``[T, H]``, ``beta_logits``: ``[T, H, 3]`` (arbitrary strides —
    handles both ``gdn_decode_prep``'s update-major layout and head-major layout
    with zero copy).
  - ``a_log``, ``dt_bias``: ``[H]`` FP32; ``decay_lower_bound``: ``None`` or
    finite float.
  - ``state_indices``: ``[B, W]`` int32/int64; ``NULL_BLOCK_ID = 0`` (and ``< 0``)
    rows skip state IO and write zero output.
  - ``num_accepted_tokens``: ``None`` (read col 0) or ``[B]`` int32/int64
    (1-indexed; read col ``num_accepted_tokens[b] - 1``).
  - Optional fused ``o_norm``: ``gate`` ``[T, H, 64]`` (or ``[T, H*64]``),
    ``norm_w`` ``[H, 64]`` (or ``[H*64]``), ``norm_eps`` float.
"""
from __future__ import annotations

import importlib.util
import inspect
import math
import os
import sys
from typing import Any

import torch
import torch.nn.functional as F

try:
    from vllm.triton_utils import tl, triton

    _HAS_TRITON = True
except ImportError:
    try:
        import triton
        import triton.language as tl

        _HAS_TRITON = True
    except ImportError:
        triton = tl = None  # type: ignore[assignment]
        _HAS_TRITON = False

GATE_ENV = "SUFFIX_ML5_GDP"
FUSE_NORM_ENV = "SUFFIX_ML5_GDP_FUSE_NORM"
LORA_PREP_ENV = "SUFFIX_ML5_GDP_LORA_PREP"
FUSED_NORM_OP_NAME = "suffix_ml5_gdp_attention_fused_norm"
TAG = "[suffix ml5-gdp]"
TARGET_MODULE = "nemochonk_vllm.model.gdp"

NULL_BLOCK_ID = 0
EXPECTED_K = 128
EXPECTED_V = 64
EXPECTED_NH = 3
SPLITV_BV = 16
SPLITV_MAX_BH = 96
L2NORM_EPS = 1e-6

_STATE: dict[str, Any] = {
    "installed": False,
    "patched": False,
    "sm120_checked": False,
    "launch_logged": False,
}


def _triton_jit(fn=None, **kwargs):
    if _HAS_TRITON:
        return triton.jit(fn, **kwargs) if fn is not None else triton.jit(**kwargs)
    return fn if fn is not None else (lambda f: f)


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", file=sys.stderr, flush=True)


def gate_on() -> bool:
    return os.environ.get(GATE_ENV, "").strip() == "1"


def fuse_norm_on() -> bool:
    return os.environ.get(FUSE_NORM_ENV, "").strip() == "1"


def lora_prep_on() -> bool:
    return os.environ.get(LORA_PREP_ENV, "").strip() == "1"


def check_sm120() -> tuple[int, int]:
    """Fail closed unless running on an SM120 (family 12) CUDA device."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{TAG} {GATE_ENV}=1 requires an SM120 CUDA device (CUDA unavailable)"
        )
    cap = torch.cuda.get_device_capability()
    if cap[0] != 12:
        raise RuntimeError(
            f"{TAG} {GATE_ENV}=1 is SM120-only (device is sm_{cap[0]}{cap[1]}); "
            "refusing to run on a non-SM120 architecture"
        )
    _STATE["sm120_checked"] = True
    return cap


# ---------------------------------------------------------------------------
# Triton GPU kernels (CUDA-graph safe, zero host syncs, 64-bit state offsets)
# ---------------------------------------------------------------------------
@_triton_jit
def _ml5_gdp_splitv_kernel(
    q_ptr,
    sq_t,
    sq_h,
    k_ptr,
    sk_t,
    sk_h,
    sk_j,
    v_ptr,
    sv_t,
    sv_h,
    sv_j,
    decay_ptr,
    sd_t,
    sd_h,
    beta_ptr,
    sb_t,
    sb_h,
    sb_j,
    decay_delta_ptr,
    sdd_t,
    sdd_h,
    beta_delta_ptr,
    sbd_t,
    sbd_h,
    sbd_j,
    a_log_ptr,
    dt_bias_ptr,
    state_ptr,
    ss_slot,
    ss_h,
    ss_v,
    state_indices_ptr,
    ssi_b,
    ssi_w,
    num_accepted_ptr,
    out_ptr,
    so_t,
    so_h,
    scale,
    decay_lower_bound,
    null_block_id,
    W: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    NH: tl.constexpr,
    HAS_NUM_ACCEPTED: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    HAS_LORA_DELTA: tl.constexpr,
):
    """Split-V (BV=16, 4 CTAs per (b, h)) GDP decode/verify kernel for B*H <= 96.

    Loads FP32 state tile [BV, K] once, loops t = 0..W-1 applying one exp(g)
    decay and NH=3 unrolled Householder updates in registers, stores the state
    snapshot once per token t, and writes raw output o [BV] (o_norm separate).
    """
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    v_blk = tl.program_id(2).to(tl.int64)

    v_offs = v_blk * BV + tl.arange(0, BV).to(tl.int64)
    k_offs = tl.arange(0, K).to(tl.int64)

    si_row = state_indices_ptr + b * ssi_b
    if HAS_NUM_ACCEPTED:
        acc_idx = tl.load(num_accepted_ptr + b).to(tl.int64) - 1
        read_slot = tl.load(si_row + acc_idx * ssi_w).to(tl.int64)
    else:
        read_slot = tl.load(si_row).to(tl.int64)

    valid_read = (read_slot != null_block_id) & (read_slot >= 0)
    if valid_read:
        s_offs = h * ss_h + v_offs[:, None] * ss_v + k_offs[None, :]
        S = tl.load(state_ptr + read_slot * ss_slot + s_offs).to(tl.float32)
        neg_exp_a = -tl.exp(tl.load(a_log_ptr + h).to(tl.float32))
        dt_b = tl.load(dt_bias_ptr + h).to(tl.float32)

        for t in tl.static_range(W):
            tok = b * W + t

            # 1. Single log-decay per token (applied before Householder j=0)
            x_g = tl.load(decay_ptr + tok * sd_t + h * sd_h).to(tl.float32)
            if HAS_LORA_DELTA:
                x_g = x_g + tl.load(decay_delta_ptr + tok * sdd_t + h * sdd_h).to(
                    tl.float32
                )
            x_g = x_g + dt_b
            sp = tl.where(x_g <= 20.0, tl.log(1.0 + tl.exp(x_g)), x_g)
            g = neg_exp_a * sp
            if HAS_LOWER_BOUND:
                g = tl.maximum(g, decay_lower_bound)
            S = S * tl.exp(g)

            # 2. Unrolled NH=3 Householder updates in registers
            k_base = k_ptr + tok * sk_t + h * sk_h
            v_base = v_ptr + tok * sv_t + h * sv_h
            b_base = beta_ptr + tok * sb_t + h * sb_h
            bd_base = beta_delta_ptr + tok * sbd_t + h * sbd_h
            for j in tl.static_range(NH):
                k_j = tl.load(k_base + j * sk_j + k_offs).to(tl.float32)
                k_j = k_j * tl.rsqrt(tl.sum(k_j * k_j, axis=0) + 1e-6)
                v_j = tl.load(v_base + j * sv_j + v_offs).to(tl.float32)
                b_val = tl.load(b_base + j * sb_j).to(tl.float32)
                if HAS_LORA_DELTA:
                    b_val = b_val + tl.load(bd_base + j * sbd_j).to(tl.float32)
                beta_j = tl.sigmoid(b_val)
                s_k = tl.sum(S * k_j[None, :], axis=1)
                dv = (v_j - s_k) * beta_j
                S = S + dv[:, None] * k_j[None, :]

            # 3. Write state snapshot ONCE per token t
            dst_slot = tl.load(si_row + t * ssi_w).to(tl.int64)
            valid_dst = (dst_slot != null_block_id) & (dst_slot >= 0)
            if valid_dst:
                tl.store(state_ptr + dst_slot * ss_slot + s_offs, S)

            # 4. Read out o ONCE per token t after j = NH - 1
            q_t = tl.load(q_ptr + tok * sq_t + h * sq_h + k_offs).to(tl.float32)
            q_t = q_t * (scale * tl.rsqrt(tl.sum(q_t * q_t, axis=0) + 1e-6))
            o_t = tl.sum(S * q_t[None, :], axis=1)
            tl.store(
                out_ptr + tok * so_t + h * so_h + v_offs,
                o_t.to(out_ptr.dtype.element_ty),
            )
    else:
        zeros = tl.zeros((BV,), dtype=out_ptr.dtype.element_ty)
        for t in tl.static_range(W):
            tok = b * W + t
            tl.store(out_ptr + tok * so_t + h * so_h + v_offs, zeros)


@_triton_jit
def _ml5_gdp_fused_norm_kernel(
    q_ptr,
    sq_t,
    sq_h,
    k_ptr,
    sk_t,
    sk_h,
    sk_j,
    v_ptr,
    sv_t,
    sv_h,
    sv_j,
    decay_ptr,
    sd_t,
    sd_h,
    beta_ptr,
    sb_t,
    sb_h,
    sb_j,
    decay_delta_ptr,
    sdd_t,
    sdd_h,
    beta_delta_ptr,
    sbd_t,
    sbd_h,
    sbd_j,
    a_log_ptr,
    dt_bias_ptr,
    state_ptr,
    ss_slot,
    ss_h,
    ss_v,
    state_indices_ptr,
    ssi_b,
    ssi_w,
    num_accepted_ptr,
    gate_ptr,
    sg_t,
    sg_h,
    norm_w_ptr,
    snw_h,
    out_ptr,
    so_t,
    so_h,
    scale,
    decay_lower_bound,
    norm_eps,
    null_block_id,
    W: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    NH: tl.constexpr,
    HAS_NUM_ACCEPTED: tl.constexpr,
    HAS_LOWER_BOUND: tl.constexpr,
    FUSE_NORM: tl.constexpr,
    HAS_LORA_DELTA: tl.constexpr,
):
    """Full-head (BV=64, grid=(B, H)) GDP decode/verify kernel for B*H > 96.

    Holds the full [64, 128] FP32 state in registers and (when FUSE_NORM=True)
    fuses RMSNormGated(group_size=64, norm_before_gate=False, activation="silu"):
      y = o * silu(z),  out = y * rsqrt(mean(y^2) + eps) * norm_w[h]
    directly in registers with zero extra HBM round-trips.
    """
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)

    v_offs = tl.arange(0, BV).to(tl.int64)
    k_offs = tl.arange(0, K).to(tl.int64)

    si_row = state_indices_ptr + b * ssi_b
    if HAS_NUM_ACCEPTED:
        acc_idx = tl.load(num_accepted_ptr + b).to(tl.int64) - 1
        read_slot = tl.load(si_row + acc_idx * ssi_w).to(tl.int64)
    else:
        read_slot = tl.load(si_row).to(tl.int64)

    valid_read = (read_slot != null_block_id) & (read_slot >= 0)
    if valid_read:
        s_offs = h * ss_h + v_offs[:, None] * ss_v + k_offs[None, :]
        S = tl.load(state_ptr + read_slot * ss_slot + s_offs).to(tl.float32)
        neg_exp_a = -tl.exp(tl.load(a_log_ptr + h).to(tl.float32))
        dt_b = tl.load(dt_bias_ptr + h).to(tl.float32)
        if FUSE_NORM:
            nw = tl.load(norm_w_ptr + h * snw_h + v_offs).to(tl.float32)

        for t in tl.static_range(W):
            tok = b * W + t

            # 1. Single log-decay per token
            x_g = tl.load(decay_ptr + tok * sd_t + h * sd_h).to(tl.float32)
            if HAS_LORA_DELTA:
                x_g = x_g + tl.load(decay_delta_ptr + tok * sdd_t + h * sdd_h).to(
                    tl.float32
                )
            x_g = x_g + dt_b
            sp = tl.where(x_g <= 20.0, tl.log(1.0 + tl.exp(x_g)), x_g)
            g = neg_exp_a * sp
            if HAS_LOWER_BOUND:
                g = tl.maximum(g, decay_lower_bound)
            S = S * tl.exp(g)

            # 2. Unrolled NH=3 Householder updates in registers
            k_base = k_ptr + tok * sk_t + h * sk_h
            v_base = v_ptr + tok * sv_t + h * sv_h
            b_base = beta_ptr + tok * sb_t + h * sb_h
            bd_base = beta_delta_ptr + tok * sbd_t + h * sbd_h
            for j in tl.static_range(NH):
                k_j = tl.load(k_base + j * sk_j + k_offs).to(tl.float32)
                k_j = k_j * tl.rsqrt(tl.sum(k_j * k_j, axis=0) + 1e-6)
                v_j = tl.load(v_base + j * sv_j + v_offs).to(tl.float32)
                b_val = tl.load(b_base + j * sb_j).to(tl.float32)
                if HAS_LORA_DELTA:
                    b_val = b_val + tl.load(bd_base + j * sbd_j).to(tl.float32)
                beta_j = tl.sigmoid(b_val)
                s_k = tl.sum(S * k_j[None, :], axis=1)
                dv = (v_j - s_k) * beta_j
                S = S + dv[:, None] * k_j[None, :]

            # 3. Write state snapshot ONCE per token t
            dst_slot = tl.load(si_row + t * ssi_w).to(tl.int64)
            valid_dst = (dst_slot != null_block_id) & (dst_slot >= 0)
            if valid_dst:
                tl.store(state_ptr + dst_slot * ss_slot + s_offs, S)

            # 4. Read out o ONCE per token t after j = NH - 1
            q_t = tl.load(q_ptr + tok * sq_t + h * sq_h + k_offs).to(tl.float32)
            q_t = q_t * (scale * tl.rsqrt(tl.sum(q_t * q_t, axis=0) + 1e-6))
            o_t = tl.sum(S * q_t[None, :], axis=1)

            # 5. Optional fused RMSNormGated(norm_before_gate=False, silu)
            if FUSE_NORM:
                z_t = tl.load(gate_ptr + tok * sg_t + h * sg_h + v_offs).to(tl.float32)
                y_t = o_t * (z_t * tl.sigmoid(z_t))
                rstd = tl.rsqrt(tl.sum(y_t * y_t, axis=0) * (1.0 / BV) + norm_eps)
                out_val = y_t * rstd * nw
            else:
                out_val = o_t

            tl.store(
                out_ptr + tok * so_t + h * so_h + v_offs,
                out_val.to(out_ptr.dtype.element_ty),
            )
    else:
        zeros = tl.zeros((BV,), dtype=out_ptr.dtype.element_ty)
        for t in tl.static_range(W):
            tok = b * W + t
            tl.store(out_ptr + tok * so_t + h * so_h + v_offs, zeros)


# ---------------------------------------------------------------------------
# Pure-PyTorch reference (K3 oracle + exact math contract)
# ---------------------------------------------------------------------------
def ml5_gdp_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    decay_delta: torch.Tensor | None = None,
    beta_delta: torch.Tensor | None = None,
    null_block_id: int = NULL_BLOCK_ID,
    inplace_state: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference for MistralLarge5 GDP decode/verify.

    Computes the exact same recurrences and state snapshots as
    ``_ml5_gdp_splitv_kernel`` and ``_ml5_gdp_fused_norm_kernel`` on CPU or GPU.
    Returns ``(output [T, H, V], ssm_state [num_slots, H, V, K])``.
    """
    if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"{TAG} expected q[T,H,K], k[T,H,nh,K], v[T,H,nh,V]; got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    T, H, K = q.shape
    nh = k.shape[2]
    V = v.shape[3]
    B, W = state_indices.shape
    if T != B * W:
        raise ValueError(f"{TAG} expected full windows T={B * W}, got T={T}")
    if k.shape != (T, H, nh, K) or v.shape != (T, H, nh, V):
        raise ValueError(
            f"{TAG} mismatched q/k/v shapes: {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if decay.shape != (T, H) or beta_logits.shape != (T, H, nh):
        raise ValueError(
            f"{TAG} mismatched decay/beta shapes: {tuple(decay.shape)}, {tuple(beta_logits.shape)}"
        )
    if ssm_state.ndim != 4 or ssm_state.shape[1:] != (H, V, K):
        raise ValueError(
            f"{TAG} expected ssm_state [slots,{H},{V},{K}], got {tuple(ssm_state.shape)}"
        )
    if (gate is None) != (norm_w is None):
        raise ValueError(f"{TAG} gate and norm_w must both be set or both be None")
    if (decay_delta is None) != (beta_delta is None):
        raise ValueError(
            f"{TAG} decay_delta and beta_delta must both be set or both be None"
        )
    if decay_delta is not None and beta_delta is not None:
        if decay_delta.shape != (T, H) or beta_delta.shape != (T, H, nh):
            raise ValueError(
                f"{TAG} mismatched decay_delta/beta_delta shapes: "
                f"{tuple(decay_delta.shape)}, {tuple(beta_delta.shape)}"
            )

    state = ssm_state if inplace_state else ssm_state.clone()
    out = torch.zeros((T, H, V), dtype=q.dtype, device=q.device)
    if T == 0:
        return out, state

    scale = K ** -0.5
    qf = q.float()
    kf = k.float()
    vf = v.float()
    df = decay.float()
    bf = beta_logits.float()
    if decay_delta is not None and beta_delta is not None:
        df = df + decay_delta.float()
        bf = bf + beta_delta.float()
    neg_exp_a = -torch.exp(a_log.float())  # [H]
    dt_b = dt_bias.float()  # [H]

    if gate is not None and norm_w is not None:
        zf = gate.reshape(T, H, V).float()
        nw = norm_w.reshape(H, V).float()
    else:
        zf = None
        nw = None

    si_cpu = state_indices.detach().to("cpu", dtype=torch.int64)
    acc_cpu = (
        None
        if num_accepted_tokens is None
        else num_accepted_tokens.detach().to("cpu", dtype=torch.int64)
    )

    for b in range(B):
        acc_col = 0 if acc_cpu is None else int(acc_cpu[b].item()) - 1
        read_slot = int(si_cpu[b, acc_col].item())
        if read_slot == null_block_id or read_slot < 0:
            continue
        # Load [H, V, K] once for this sequence
        S = state[read_slot].float().clone()
        for t in range(W):
            tok = b * W + t
            # 1. Single log-decay
            x_g = df[tok] + dt_b  # [H]
            sp = torch.where(x_g <= 20.0, torch.log1p(torch.exp(x_g)), x_g)
            g = neg_exp_a * sp
            if decay_lower_bound is not None:
                g = torch.clamp_min(g, float(decay_lower_bound))
            S = S * torch.exp(g)[:, None, None]

            # 2. Sequential Householder updates j = 0..nh-1
            for j in range(nh):
                k_j = kf[tok, :, j, :]  # [H, K]
                k_j = k_j * torch.rsqrt((k_j * k_j).sum(dim=-1, keepdim=True) + L2NORM_EPS)
                v_j = vf[tok, :, j, :]  # [H, V]
                beta_j = torch.sigmoid(bf[tok, :, j])  # [H]
                s_k = (S * k_j[:, None, :]).sum(dim=-1)  # [H, V]
                dv = (v_j - s_k) * beta_j[:, None]  # [H, V]
                S = S + dv[:, :, None] * k_j[:, None, :]

            # 3. Write state snapshot ONCE per token t
            dst_slot = int(si_cpu[b, t].item())
            if dst_slot != null_block_id and dst_slot >= 0:
                state[dst_slot] = S.to(state.dtype)

            # 4. Read out o ONCE per token t after j = nh - 1
            q_t = qf[tok]  # [H, K]
            q_t = q_t * (scale * torch.rsqrt((q_t * q_t).sum(dim=-1, keepdim=True) + L2NORM_EPS))
            o_t = (S * q_t[:, None, :]).sum(dim=-1)  # [H, V]

            # 5. Optional fused RMSNormGated(norm_before_gate=False, silu)
            if zf is not None and nw is not None:
                y_t = o_t * F.silu(zf[tok])
                rstd = torch.rsqrt(y_t.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
                out[tok] = (y_t * rstd * nw).to(q.dtype)
            else:
                out[tok] = o_t.to(q.dtype)

    return out, state


# ---------------------------------------------------------------------------
# GPU launcher (selects split-V vs fused-norm; CUDA-graph safe)
# ---------------------------------------------------------------------------
def validate_gdp_contract(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    output: torch.Tensor,
) -> tuple[int, int, int]:
    """Validate the K1 contract (fail closed loud on any violation).

    Returns ``(B, W, H)``.
    """
    if q.ndim != 3 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(
            f"{TAG} invalid q/k/v ranks: {q.ndim}/{k.ndim}/{v.ndim}"
        )
    T, H, K = q.shape
    nh = k.shape[2]
    V = v.shape[3]
    if K != EXPECTED_K or V != EXPECTED_V or nh != EXPECTED_NH:
        raise ValueError(
            f"{TAG} unsupported GDP shape K={K}, V={V}, nh={nh} "
            f"(requires K={EXPECTED_K}, V={EXPECTED_V}, nh={EXPECTED_NH})"
        )
    if k.shape != (T, H, EXPECTED_NH, EXPECTED_K) or v.shape != (
        T,
        H,
        EXPECTED_NH,
        EXPECTED_V,
    ):
        raise ValueError(
            f"{TAG} requires H == HV and matching q/k/v shapes, got "
            f"q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if ssm_state.dtype != torch.float32:
        raise ValueError(
            f"{TAG} requires float32 ssm_state, got {ssm_state.dtype}"
        )
    if ssm_state.ndim != 4 or ssm_state.shape[1:] != (H, EXPECTED_V, EXPECTED_K):
        raise ValueError(
            f"{TAG} expected ssm_state [slots,{H},{EXPECTED_V},{EXPECTED_K}], "
            f"got {tuple(ssm_state.shape)}"
        )
    if state_indices.ndim != 2:
        raise ValueError(
            f"{TAG} expected 2D state_indices [B, W], got {tuple(state_indices.shape)}"
        )
    B, W = state_indices.shape
    if W < 1 or T != B * W:
        raise ValueError(
            f"{TAG} expected full windows T={B * W} (W>=1), got T={T}, B={B}, W={W}"
        )
    if decay.shape != (T, H) or beta_logits.shape != (T, H, EXPECTED_NH):
        raise ValueError(
            f"{TAG} unexpected decay/beta shapes: {tuple(decay.shape)}, {tuple(beta_logits.shape)}"
        )
    if a_log.shape != (H,) or dt_bias.shape != (H,):
        raise ValueError(
            f"{TAG} unexpected a_log/dt_bias shapes: {tuple(a_log.shape)}, {tuple(dt_bias.shape)}"
        )
    if output.shape != (T, H, EXPECTED_V):
        raise ValueError(
            f"{TAG} expected output shape {(T, H, EXPECTED_V)}, got {tuple(output.shape)}"
        )
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"{TAG} unsupported activation dtype {q.dtype}")
    if (
        q.stride(-1) != 1
        or k.stride(-1) != 1
        or v.stride(-1) != 1
        or ssm_state.stride(-1) != 1
        or output.stride(-1) != 1
        or a_log.stride(0) != 1
        or dt_bias.stride(0) != 1
    ):
        raise ValueError(f"{TAG} innermost dims of q/k/v/state/out/a_log/dt_bias must be contiguous")
    return B, W, H


def ml5_gdp_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None,
    output: torch.Tensor,
    *,
    gate: torch.Tensor | None = None,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    decay_delta: torch.Tensor | None = None,
    beta_delta: torch.Tensor | None = None,
    null_block_id: int = NULL_BLOCK_ID,
    force_kernel: str | None = None,
) -> None:
    """Launch the SM120 fused Triton GDP decode/verify kernel in place.

    Selects ``_ml5_gdp_splitv_kernel`` (``BV=16``, ``grid=(B, H, 4)``) when
    ``B * H <= 96`` (and ``gate is None``), or ``_ml5_gdp_fused_norm_kernel``
    (``BV=64``, ``grid=(B, H)``, fusing ``o_norm`` when ``gate`` & ``norm_w``
    are provided) when ``B * H > 96``.
    """
    if not _HAS_TRITON:
        raise RuntimeError(f"{TAG} Triton is unavailable; cannot launch GPU kernel")
    if not _STATE["sm120_checked"]:
        check_sm120()

    B, W, H = validate_gdp_contract(
        q, k, v, decay, beta_logits, a_log, dt_bias, ssm_state, state_indices, output
    )
    if (gate is None) != (norm_w is None):
        raise ValueError(f"{TAG} gate and norm_w must both be set or both be None")
    if (decay_delta is None) != (beta_delta is None):
        raise ValueError(
            f"{TAG} decay_delta and beta_delta must both be set or both be None"
        )
    has_lora_delta = decay_delta is not None and beta_delta is not None
    if has_lora_delta:
        assert decay_delta is not None and beta_delta is not None
        if decay_delta.shape != (B * W, H) or beta_delta.shape != (
            B * W,
            H,
            EXPECTED_NH,
        ):
            raise ValueError(
                f"{TAG} unexpected decay_delta/beta_delta shapes: "
                f"{tuple(decay_delta.shape)}, {tuple(beta_delta.shape)}"
            )
    if num_accepted_tokens is not None:
        if num_accepted_tokens.shape != (B,) or num_accepted_tokens.stride(0) != 1:
            raise ValueError(
                f"{TAG} expected contiguous num_accepted_tokens[{(B,)}], got "
                f"shape={tuple(num_accepted_tokens.shape)} stride={num_accepted_tokens.stride()}"
            )
    if B == 0:
        return

    fuse_norm = gate is not None and norm_w is not None
    has_num_accepted = num_accepted_tokens is not None
    has_lower_bound = decay_lower_bound is not None
    lb_val = float(decay_lower_bound) if has_lower_bound else 0.0
    scale = 1.0 / math.sqrt(EXPECTED_K)
    acc_ptr = num_accepted_tokens if has_num_accepted else state_indices

    if has_lora_delta:
        assert decay_delta is not None and beta_delta is not None
        dd_ptr, sdd_t, sdd_h = decay_delta, decay_delta.stride(0), decay_delta.stride(1)
        bd_ptr, sbd_t, sbd_h, sbd_j = (
            beta_delta,
            beta_delta.stride(0),
            beta_delta.stride(1),
            beta_delta.stride(2),
        )
    else:
        dd_ptr, sdd_t, sdd_h = decay, 0, 0
        bd_ptr, sbd_t, sbd_h, sbd_j = beta_logits, 0, 0, 0

    use_splitv = (
        (B * H <= SPLITV_MAX_BH and not fuse_norm)
        if force_kernel is None
        else (force_kernel == "splitv")
    )
    if use_splitv and fuse_norm:
        raise ValueError(
            f"{TAG} splitv kernel keeps o_norm separate; pass gate=None or force_kernel='fused_norm'"
        )

    if use_splitv:
        _ml5_gdp_splitv_kernel[(B, H, EXPECTED_V // SPLITV_BV)](
            q,
            q.stride(0),
            q.stride(1),
            k,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v,
            v.stride(0),
            v.stride(1),
            v.stride(2),
            decay,
            decay.stride(0),
            decay.stride(1),
            beta_logits,
            beta_logits.stride(0),
            beta_logits.stride(1),
            beta_logits.stride(2),
            dd_ptr,
            sdd_t,
            sdd_h,
            bd_ptr,
            sbd_t,
            sbd_h,
            sbd_j,
            a_log,
            dt_bias,
            ssm_state,
            ssm_state.stride(0),
            ssm_state.stride(1),
            ssm_state.stride(2),
            state_indices,
            state_indices.stride(0),
            state_indices.stride(1),
            acc_ptr,
            output,
            output.stride(0),
            output.stride(1),
            scale,
            lb_val,
            int(null_block_id),
            W=W,
            K=EXPECTED_K,
            BV=SPLITV_BV,
            NH=EXPECTED_NH,
            HAS_NUM_ACCEPTED=has_num_accepted,
            HAS_LOWER_BOUND=has_lower_bound,
            HAS_LORA_DELTA=has_lora_delta,
            num_warps=4,
        )
    else:
        if fuse_norm:
            assert gate is not None and norm_w is not None
            g3 = gate.unflatten(-1, (H, EXPECTED_V)) if gate.ndim == 2 else gate
            nw2 = norm_w.view(H, EXPECTED_V) if norm_w.ndim == 1 else norm_w
            if g3.shape != (B * W, H, EXPECTED_V) or nw2.shape != (H, EXPECTED_V):
                raise ValueError(
                    f"{TAG} unexpected gate/norm_w shapes: gate={tuple(g3.shape)}, "
                    f"norm_w={tuple(nw2.shape)} (expected {(B * W, H, EXPECTED_V)} / {(H, EXPECTED_V)})"
                )
            if g3.stride(-1) != 1 or nw2.stride(-1) != 1:
                raise ValueError(f"{TAG} gate and norm_w innermost dim must be contiguous")
            g_ptr, sg_t, sg_h = g3, g3.stride(0), g3.stride(1)
            nw_ptr, snw_h = nw2, nw2.stride(0)
        else:
            g_ptr, sg_t, sg_h = output, 0, 0
            nw_ptr, snw_h = a_log, 0

        _ml5_gdp_fused_norm_kernel[(B, H)](
            q,
            q.stride(0),
            q.stride(1),
            k,
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v,
            v.stride(0),
            v.stride(1),
            v.stride(2),
            decay,
            decay.stride(0),
            decay.stride(1),
            beta_logits,
            beta_logits.stride(0),
            beta_logits.stride(1),
            beta_logits.stride(2),
            dd_ptr,
            sdd_t,
            sdd_h,
            bd_ptr,
            sbd_t,
            sbd_h,
            sbd_j,
            a_log,
            dt_bias,
            ssm_state,
            ssm_state.stride(0),
            ssm_state.stride(1),
            ssm_state.stride(2),
            state_indices,
            state_indices.stride(0),
            state_indices.stride(1),
            acc_ptr,
            g_ptr,
            sg_t,
            sg_h,
            nw_ptr,
            snw_h,
            output,
            output.stride(0),
            output.stride(1),
            scale,
            lb_val,
            float(norm_eps),
            int(null_block_id),
            W=W,
            K=EXPECTED_K,
            BV=EXPECTED_V,
            NH=EXPECTED_NH,
            HAS_NUM_ACCEPTED=has_num_accepted,
            HAS_LOWER_BOUND=has_lower_bound,
            FUSE_NORM=fuse_norm,
            HAS_LORA_DELTA=has_lora_delta,
            num_warps=8,
        )


# ---------------------------------------------------------------------------
# Runtime hook on nemochonk_vllm.model.gdp.MistralGDPAttention
# ---------------------------------------------------------------------------
class _PostImportFinder:
    """One-shot front-of-meta_path finder that patches a target module right
    after its real loader executes it."""

    def __init__(self, target: str, callback):
        self.target = target
        self.callback = callback
        self.armed = True

    def find_spec(self, fullname, path=None, target=None):
        if not self.armed or fullname != self.target or fullname in sys.modules:
            return None
        self.armed = False
        try:
            spec = importlib.util.find_spec(fullname)
        except Exception:
            self.armed = True
            return None
        if spec is None or spec.loader is None:
            self.armed = True
            return None
        real_loader = spec.loader
        finder = self

        class _WrappingLoader:
            def create_module(inner, spec_):
                return real_loader.create_module(spec_)

            def exec_module(inner, module):
                try:
                    real_loader.exec_module(module)
                    self.callback(module)
                finally:
                    sys.meta_path[:] = [f for f in sys.meta_path if f is not finder]

            def __getattr__(inner, name):
                return getattr(real_loader, name)

        spec.loader = _WrappingLoader()
        return spec


def _layer_contract_errors(layer) -> list[str]:
    errs: list[str] = []
    if getattr(layer, "head_k_dim", None) != EXPECTED_K:
        errs.append(f"head_k_dim={getattr(layer, 'head_k_dim', None)} != {EXPECTED_K}")
    if getattr(layer, "head_v_dim", None) != EXPECTED_V:
        errs.append(f"head_v_dim={getattr(layer, 'head_v_dim', None)} != {EXPECTED_V}")
    if getattr(layer, "num_householder", None) != EXPECTED_NH:
        errs.append(
            f"num_householder={getattr(layer, 'num_householder', None)} != {EXPECTED_NH}"
        )
    if getattr(layer, "local_k_heads", None) != getattr(layer, "local_v_heads", None):
        errs.append(
            f"local_k_heads={getattr(layer, 'local_k_heads', None)} != "
            f"local_v_heads={getattr(layer, 'local_v_heads', None)}"
        )
    if hasattr(layer, "get_state_dtype"):
        _, ssm_dtype = layer.get_state_dtype()
        if ssm_dtype != torch.float32:
            errs.append(f"ssm_dtype={ssm_dtype} != torch.float32")
    return errs


def _extract_o_norm_params(layer) -> tuple[torch.Tensor, float]:
    """Validate ``layer.o_norm`` matches fused ``RMSNormGated(group_size=64,
    norm_before_gate=False, activation='silu', bias=None)`` and return
    ``(weight, eps)``. Fails closed loudly on any contract mismatch."""
    o_norm = getattr(layer, "o_norm", None)
    if o_norm is None:
        raise RuntimeError(
            f"{TAG} {FUSE_NORM_ENV}=1: layer {getattr(layer, 'prefix', '?')} has no o_norm"
        )
    if getattr(o_norm, "norm_before_gate", True) is not False:
        raise RuntimeError(
            f"{TAG} {FUSE_NORM_ENV}=1: o_norm.norm_before_gate="
            f"{getattr(o_norm, 'norm_before_gate', None)!r} != False"
        )
    if getattr(o_norm, "group_size", None) != EXPECTED_V:
        raise RuntimeError(
            f"{TAG} {FUSE_NORM_ENV}=1: o_norm.group_size="
            f"{getattr(o_norm, 'group_size', None)!r} != {EXPECTED_V}"
        )
    act = getattr(o_norm, "activation", None)
    if act not in ("silu", "swish"):
        raise RuntimeError(
            f"{TAG} {FUSE_NORM_ENV}=1: o_norm.activation={act!r} not in ('silu', 'swish')"
        )
    if getattr(o_norm, "bias", None) is not None:
        raise RuntimeError(f"{TAG} {FUSE_NORM_ENV}=1: o_norm.bias must be None")
    weight = getattr(o_norm, "weight", None)
    expected_w = (layer.local_v_heads * EXPECTED_V,)
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != expected_w:
        raise RuntimeError(
            f"{TAG} {FUSE_NORM_ENV}=1: o_norm.weight shape "
            f"{None if weight is None else tuple(weight.shape)} != {expected_w}"
        )
    eps = getattr(o_norm, "variance_epsilon", None)
    if eps is None:
        eps = getattr(o_norm, "eps", None)
    if eps is None:
        raise RuntimeError(
            f"{TAG} {FUSE_NORM_ENV}=1: o_norm missing variance_epsilon/eps"
        )
    return weight, float(eps)


def _lora_decay_beta_eligible(layer, module) -> bool:
    """True when ``layer.w_decay_beta`` is a standard unquantized BF16
    ``BaseLayerWithLoRA`` wrapper (e.g. ``MergedColumnParallelLinearWithLoRA``)
    whose base projection can run inside ``gdn_decode_prep`` while its LoRA
    delta is computed via ``punica_wrapper.add_lora_linear`` and fused into
    ``ml5_gdp_decode`` in registers."""
    wb = getattr(layer, "w_decay_beta", None)
    if wb is None or not isinstance(wb, module.BaseLayerWithLoRA):
        return False
    base = getattr(wb, "base_layer", None)
    if base is None:
        return False
    weight = getattr(base, "weight", None)
    num_rows = layer.local_v_heads * (1 + layer.num_householder)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.shape[0] != num_rows
        or weight.dtype != torch.bfloat16
        or weight.stride(1) != 1
    ):
        return False
    if getattr(base, "bias", None) is not None:
        return False
    if getattr(base, "gather_output", False):
        return False
    if getattr(wb, "punica_wrapper", None) is None:
        return False
    lora_a = getattr(wb, "lora_a_stacked", None)
    lora_b = getattr(wb, "lora_b_stacked", None)
    slices = getattr(wb, "output_slices", None)
    if not lora_a or not lora_b or not slices:
        return False
    if not (len(lora_a) == len(lora_b) == len(slices)):
        return False
    if not (
        all(isinstance(t, torch.Tensor) for t in lora_a)
        and all(isinstance(t, torch.Tensor) for t in lora_b)
    ):
        return False
    if sum(int(s) for s in slices) != num_rows:
        return False
    lora_bias = getattr(wb, "lora_bias_stacked", None)
    if lora_bias is not None and any(b is not None for b in lora_bias):
        return False
    return True


def _ensure_fused_norm_custom_op(module):
    """Register the Dynamo-opaque custom op ``suffix_ml5_gdp_attention_fused_norm``
    (idempotent per ``torch.ops.vllm`` namespace)."""
    vllm_ops = getattr(torch.ops, "vllm", None)
    existing = (
        getattr(vllm_ops, FUSED_NORM_OP_NAME, None) if vllm_ops is not None else None
    )
    if existing is not None:
        return existing

    direct_reg = getattr(module, "direct_register_custom_op", None)
    eager_break = getattr(module, "eager_break_during_capture", None)
    if direct_reg is None or eager_break is None:
        raise RuntimeError(
            f"{TAG} anchor drift: {module.__name__} missing "
            "direct_register_custom_op or eager_break_during_capture"
        )
    layer_name_type = getattr(module, "LayerNameType", str)

    def _op_impl(
        mixed_qkv,
        decay,
        beta,
        hidden_states,
        gate,
        output,
        layer_name,
    ):
        layer = module.get_forward_context().no_compile_layers[
            module._resolve_layer_name(layer_name)
        ]
        layer._suffix_forward_core_fused_norm(
            mixed_qkv, decay, beta, hidden_states, gate, output
        )

    _op_impl.__annotations__ = {
        "mixed_qkv": torch.Tensor,
        "decay": torch.Tensor,
        "beta": torch.Tensor,
        "hidden_states": torch.Tensor,
        "gate": torch.Tensor,
        "output": torch.Tensor,
        "layer_name": layer_name_type,
        "return": None,
    }
    wrapped = eager_break(_op_impl)
    if not getattr(wrapped, "__annotations__", None):
        wrapped.__annotations__ = dict(_op_impl.__annotations__)
    direct_reg(
        op_name=FUSED_NORM_OP_NAME,
        op_func=wrapped,
        mutates_args=["output"],
    )
    return getattr(torch.ops.vllm, FUSED_NORM_OP_NAME)


def apply_to_module(module) -> None:
    """Patch ``nemochonk_vllm.model.gdp.MistralGDPAttention`` in place.

    Fail closed loudly on anchor drift (missing class or changed method
    signatures).
    """
    cls = getattr(module, "MistralGDPAttention", None)
    if cls is None:
        raise RuntimeError(
            f"{TAG} anchor drift: {module.__name__} has no MistralGDPAttention"
        )
    orig_prep = getattr(cls, "_use_fused_decode_prep", None)
    orig_decode = getattr(cls, "_decode", None)
    if orig_prep is None or orig_decode is None:
        raise RuntimeError(
            f"{TAG} anchor drift: MistralGDPAttention missing _use_fused_decode_prep or _decode"
        )
    prep_params = list(inspect.signature(orig_prep).parameters)
    if prep_params != ["self", "metadata"]:
        raise RuntimeError(
            f"{TAG} anchor drift: _use_fused_decode_prep signature {prep_params} != ['self', 'metadata']"
        )
    decode_params = list(inspect.signature(orig_decode).parameters)
    expected_decode = [
        "self",
        "mixed_qkv",
        "decay",
        "beta_logits",
        "state_indices",
        "query_start_loc",
        "num_accepted_tokens",
        "output",
    ]
    if decode_params != expected_decode:
        raise RuntimeError(
            f"{TAG} anchor drift: _decode signature {decode_params} != {expected_decode}"
        )

    want_fuse_norm = fuse_norm_on()
    want_lora_prep = lora_prep_on()

    orig_forward_fused_decodes = None
    if want_lora_prep:
        orig_forward_fused_decodes = getattr(cls, "_forward_fused_decodes", None)
        if orig_forward_fused_decodes is None:
            raise RuntimeError(
                f"{TAG} anchor drift: MistralGDPAttention missing _forward_fused_decodes"
            )
        ffd_params = list(inspect.signature(orig_forward_fused_decodes).parameters)
        expected_ffd = ["self", "metadata", "mixed_qkv", "hidden_states", "output"]
        if ffd_params != expected_ffd:
            raise RuntimeError(
                f"{TAG} anchor drift: _forward_fused_decodes signature "
                f"{ffd_params} != {expected_ffd}"
            )
        if not hasattr(module, "gdn_decode_prep"):
            raise RuntimeError(
                f"{TAG} anchor drift: {module.__name__} missing gdn_decode_prep"
            )

    orig_forward = None
    orig_forward_core = None
    fused_norm_op = None
    if want_fuse_norm:
        orig_forward = getattr(cls, "forward", None)
        orig_forward_core = getattr(cls, "_forward_core", None)
        if orig_forward is None or orig_forward_core is None:
            raise RuntimeError(
                f"{TAG} anchor drift: MistralGDPAttention missing forward or _forward_core"
            )
        fwd_params = list(inspect.signature(orig_forward).parameters)
        if fwd_params != ["self", "positions", "hidden_states", "qkv_gate_input"]:
            raise RuntimeError(
                f"{TAG} anchor drift: forward signature {fwd_params} != "
                "['self', 'positions', 'hidden_states', 'qkv_gate_input']"
            )
        fc_params = list(inspect.signature(orig_forward_core).parameters)
        expected_fc = ["self", "mixed_qkv", "decay", "beta", "hidden_states", "output"]
        if fc_params != expected_fc:
            raise RuntimeError(
                f"{TAG} anchor drift: _forward_core signature {fc_params} != {expected_fc}"
            )
        for helper_name in ("_encode_layer_name", "_resolve_layer_name", "call_row_parallel"):
            if not hasattr(module, helper_name):
                raise RuntimeError(
                    f"{TAG} anchor drift: {module.__name__} missing {helper_name}"
                )
        fused_norm_op = _ensure_fused_norm_custom_op(module)

    if getattr(cls, "_suffix_ml5_gdp_patched", False):
        return

    def _ml5_use_fused_decode_prep(self, metadata=None) -> bool:
        """Unlock ``gdn_decode_prep`` on SM120 by decoupling it from ``cake_windows``."""
        if not _STATE["sm120_checked"]:
            check_sm120()
        if module.get_forward_context().cudagraph_runtime_mode == module.CUDAGraphMode.PIECEWISE:
            return False
        md = self._metadata() if metadata is None else metadata
        if (
            md is None
            or md.num_prefills
            or bool(md.num_spec_decodes) != bool(self.num_spec)
            or not (md.num_decodes or md.num_spec_decodes)
        ):
            return False
        errs = _layer_contract_errors(self)
        if errs:
            raise RuntimeError(
                f"{TAG} layer {getattr(self, 'prefix', '?')} violates SM120 GDP contract: "
                f"{'; '.join(errs)}"
            )
        wb_ok = (
            not isinstance(self.w_decay_beta, module.BaseLayerWithLoRA)
            or (want_lora_prep and _lora_decay_beta_eligible(self, module))
        )
        return (
            self.conv_kernel_size == 4
            and self.local_v_heads * (1 + self.num_householder) <= module.MAX_NUM_LOGITS
            and wb_ok
            and not module.envs.VLLM_BATCH_INVARIANT
        )

    def _ml5_decode(
        self,
        mixed_qkv: torch.Tensor,
        decay: torch.Tensor,
        beta_logits: torch.Tensor,
        state_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_accepted_tokens: torch.Tensor | None,
        output: torch.Tensor,
    ) -> None:
        if not _STATE["sm120_checked"]:
            check_sm120()
        errs = _layer_contract_errors(self)
        if errs:
            raise RuntimeError(
                f"{TAG} layer {getattr(self, 'prefix', '?')} violates SM120 GDP contract: "
                f"{'; '.join(errs)}"
            )
        lora_ctx = getattr(self, "_suffix_lora_delta_ctx", None)
        decay_delta = lora_ctx[0] if lora_ctx is not None else None
        beta_delta = lora_ctx[1] if lora_ctx is not None else None

        # Ragged speculative windows (fewer drafted tokens than B * W) route by
        # batch shape to stock FLA, matching gdp.py's own contract.
        if mixed_qkv.shape[0] != state_indices.numel():
            if decay_delta is not None and beta_delta is not None:
                decay = decay + decay_delta
                beta_logits = beta_logits + beta_delta
            orig_decode(
                self,
                mixed_qkv,
                decay,
                beta_logits,
                state_indices,
                query_start_loc,
                num_accepted_tokens,
                output,
            )
            return

        q, k, v = self._split_qkv(mixed_qkv)
        ssm_state = self.kv_cache[1]
        B, W = state_indices.shape
        H = self.local_v_heads

        norm_ctx = getattr(self, "_suffix_fused_norm_ctx", None)
        fuse_gate = None
        norm_w = None
        norm_eps = 1e-6
        if (
            want_fuse_norm
            and norm_ctx is not None
            and B * H > SPLITV_MAX_BH
            and norm_ctx["gate"].shape[0] == mixed_qkv.shape[0]
        ):
            norm_w, norm_eps = _extract_o_norm_params(self)
            fuse_gate = norm_ctx["gate"]

        ml5_gdp_decode(
            q,
            k,
            v,
            decay,
            beta_logits,
            self.A_log,
            self.dt_bias,
            self.decay_lower_bound,
            ssm_state,
            state_indices,
            num_accepted_tokens,
            output,
            gate=fuse_gate,
            norm_w=norm_w,
            norm_eps=norm_eps,
            decay_delta=decay_delta,
            beta_delta=beta_delta,
            null_block_id=getattr(module, "NULL_BLOCK_ID", NULL_BLOCK_ID),
        )
        if fuse_gate is not None:
            norm_ctx["applied"] = True
        if not _STATE["launch_logged"]:
            _STATE["launch_logged"] = True
            kern = "splitv" if (B * H <= SPLITV_MAX_BH and fuse_gate is None) else "fused_norm"
            _log(
                f"ACTIVE first decode launch ({getattr(self, 'prefix', '?')}): "
                f"B={B} W={W} H={H} K={EXPECTED_K} V={EXPECTED_V} nh={EXPECTED_NH} "
                f"kernel={kern} fuse_norm={fuse_gate is not None} "
                f"lora_delta={decay_delta is not None}"
            )

    cls._use_fused_decode_prep = _ml5_use_fused_decode_prep
    cls._decode = _ml5_decode

    if want_lora_prep:
        assert orig_forward_fused_decodes is not None

        def _ml5_forward_fused_decodes(
            self,
            metadata,
            mixed_qkv: torch.Tensor,
            hidden_states: torch.Tensor,
            output: torch.Tensor,
        ) -> None:
            if not isinstance(self.w_decay_beta, module.BaseLayerWithLoRA):
                orig_forward_fused_decodes(
                    self, metadata, mixed_qkv, hidden_states, output
                )
                return
            if metadata.num_spec_decodes:
                num_seqs = metadata.num_spec_decodes
                num_tokens = metadata.num_spec_decode_tokens
                state_indices = metadata.spec_state_indices_tensor
                query_start_loc = metadata.spec_query_start_loc
                num_accepted = metadata.num_accepted_tokens
                assert (
                    state_indices is not None
                    and query_start_loc is not None
                    and num_accepted is not None
                ), "Speculative windows need their slots, offsets and accepted counts"
                state_indices = state_indices[:num_seqs]
                conv_slots = state_indices[:, 0]
                query_start_loc = query_start_loc[: num_seqs + 1]
                num_accepted = num_accepted[:num_seqs]
                conv_qsl = query_start_loc
            else:
                num_seqs = num_tokens = metadata.num_decodes
                slots = metadata.non_spec_state_indices_tensor
                query_start_loc = metadata.non_spec_query_start_loc
                assert slots is not None and query_start_loc is not None, (
                    "Decodes need their slots and offsets"
                )
                conv_slots = slots[:num_seqs]
                state_indices = conv_slots[:, None]
                query_start_loc = query_start_loc[: num_seqs + 1]
                num_accepted = conv_qsl = None

            wb = self.w_decay_beta
            mixed_qkv = mixed_qkv[:num_tokens]
            conv_state, conv_weight = self._conv_state_and_weight()
            weight = wb.base_layer.weight
            if not isinstance(weight, torch.Tensor):
                raise RuntimeError(
                    f"{TAG} {LORA_PREP_ENV}=1: expected unquantized base_layer.weight Tensor, "
                    f"got {type(weight)}"
                )
            decay, beta_logits = module.gdn_decode_prep(
                mixed_qkv,
                conv_state,
                conv_weight,
                conv_slots,
                hidden_states,
                weight,
                self.local_v_heads,
                self.num_householder,
                getattr(module, "NULL_BLOCK_ID", NULL_BLOCK_ID),
                query_start_loc=conv_qsl,
                num_accepted_tokens=num_accepted,
            )
            num_rows = self.local_v_heads * (1 + self.num_householder)
            lora_delta = torch.zeros(
                (num_tokens, num_rows),
                dtype=decay.dtype,
                device=decay.device,
            )
            if num_tokens > 0:
                wb.punica_wrapper.add_lora_linear(
                    lora_delta,
                    hidden_states[:num_tokens],
                    wb.lora_a_stacked,
                    wb.lora_b_stacked,
                    1.0,
                    wb.output_slices,
                )
            decay_delta = lora_delta[:, : self.local_v_heads]
            beta_delta = lora_delta[:, self.local_v_heads :].unflatten(
                -1, (self.local_v_heads, self.num_householder)
            )
            prev_lora_ctx = getattr(self, "_suffix_lora_delta_ctx", None)
            self._suffix_lora_delta_ctx = (decay_delta, beta_delta)
            try:
                self._decode(
                    mixed_qkv,
                    decay,
                    beta_logits,
                    state_indices,
                    query_start_loc,
                    num_accepted,
                    output[:num_tokens],
                )
            finally:
                self._suffix_lora_delta_ctx = prev_lora_ctx

        cls._forward_fused_decodes = _ml5_forward_fused_decodes

    if want_fuse_norm:
        assert orig_forward_core is not None and fused_norm_op is not None

        def _suffix_forward_core_fused_norm(
            self,
            mixed_qkv: torch.Tensor,
            decay: torch.Tensor,
            beta: torch.Tensor,
            hidden_states: torch.Tensor,
            gate: torch.Tensor,
            output: torch.Tensor,
        ) -> None:
            if module.get_forward_context().attn_metadata is None:
                orig_forward_core(self, mixed_qkv, decay, beta, hidden_states, output)
                normed = self.o_norm(output, gate)
                if normed.data_ptr() != output.data_ptr():
                    output.copy_(normed)
                return

            metadata = self._metadata()
            if metadata is None:
                output.zero_()
                return

            num_written = (
                metadata.num_prefill_tokens
                + metadata.num_decode_tokens
                + metadata.num_spec_decode_tokens
            )
            pure_single_decode = (
                metadata.num_prefills == 0
                and num_written > 0
                and bool(metadata.num_spec_decodes) != bool(metadata.num_decodes)
            )
            ctx = (
                {"gate": gate[:num_written], "applied": False}
                if pure_single_decode
                else None
            )
            prev_ctx = getattr(self, "_suffix_fused_norm_ctx", None)
            self._suffix_fused_norm_ctx = ctx
            try:
                orig_forward_core(self, mixed_qkv, decay, beta, hidden_states, output)
            finally:
                self._suffix_fused_norm_ctx = prev_ctx

            if ctx is not None and ctx["applied"]:
                return
            if num_written > 0:
                out_slice = output[:num_written]
                normed = self.o_norm(out_slice, gate[:num_written])
                if normed.data_ptr() != out_slice.data_ptr():
                    out_slice.copy_(normed)

        def _ml5_forward_fused_norm(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            qkv_gate_input,
        ) -> torch.Tensor:
            del positions
            qkv_gate, _ = self.wqkv_gate(qkv_gate_input)
            mixed_qkv, gate = qkv_gate.split(
                [
                    (self.q_dim + self.k_dim + self.v_dim) // self.tp_size,
                    self.output_dim // self.tp_size,
                ],
                dim=-1,
            )
            layer_name = module._encode_layer_name(self.prefix)
            decay_beta = (
                torch.ops.vllm.mistral_large5_gdp_decay_beta(
                    hidden_states,
                    layer_name=layer_name,
                    num_outputs=self.local_v_heads * (1 + self.num_householder),
                )
                if torch.compiler.is_compiling()
                else self._decay_beta(hidden_states)
            )
            decay, beta = decay_beta.split(
                [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
            )
            output = hidden_states.new_empty(
                hidden_states.shape[0], self.output_dim // self.tp_size
            )
            fused_norm_op(
                mixed_qkv,
                decay,
                beta,
                hidden_states,
                gate,
                output,
                layer_name=layer_name,
            )
            output, _ = module.call_row_parallel(self.o_proj, output)
            return output

        cls._suffix_forward_core_fused_norm = _suffix_forward_core_fused_norm
        cls.forward = _ml5_forward_fused_norm

    cls._suffix_ml5_gdp_patched = True
    _STATE["patched"] = True


def install() -> bool:
    """Env-gated (``SUFFIX_ML5_GDP=1``) hook installer for ``MistralGDPAttention``.

    Returns ``True`` if armed/applied, ``False`` if gate is off.
    """
    if not gate_on():
        if fuse_norm_on() or lora_prep_on():
            raise RuntimeError(
                f"{TAG} {FUSE_NORM_ENV}=1 / {LORA_PREP_ENV}=1 requires {GATE_ENV}=1"
            )
        return False
    if TARGET_MODULE in sys.modules:
        apply_to_module(sys.modules[TARGET_MODULE])
    else:
        already = any(
            isinstance(f, _PostImportFinder) and f.target == TARGET_MODULE
            for f in sys.meta_path
        )
        if not already:
            sys.meta_path.insert(0, _PostImportFinder(TARGET_MODULE, apply_to_module))
    if not _STATE["installed"]:
        _STATE["installed"] = True
        extras = []
        if fuse_norm_on():
            extras.append("fuse_norm=1")
        if lora_prep_on():
            extras.append("lora_prep=1")
        suffix = f" ({', '.join(extras)})" if extras else ""
        _log(f"installed{suffix}")
    return True


install_post_import_hook = install
