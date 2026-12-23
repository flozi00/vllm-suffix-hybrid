# SPDX-License-Identifier: Apache-2.0
"""SM120 single-launch fused multi-slice multi-LoRA linear kernel.

Eliminates the per-layer multi-LoRA launch and HBM round-trip bottleneck on
SM120 (RTX PRO 6000 / RTX 5090): stock vLLM executes each LoRA linear layer as:
  1. ``torch.zeros((num_slices, M, max_rank), dtype=torch.float32)``
     (``FillFunctor<float>``)
  2. ``_lora_shrink_kernel`` (writes fp32 intermediate to HBM)
  3. ``_lora_expand_kernel`` (reads fp32 intermediate back from HBM, casts to
     bf16/fp16, computes ``h @ B.T``, accumulates into ``y``)

For decode and speculative-verify batches (``0 < M <= SUFFIX_SM120_LORA_MAX_M``,
default 64) with rank ``1 <= R <= SUFFIX_SM120_LORA_MAX_R`` (default 32), this
module fuses all three steps across ``num_slices in {1, 2, 3, 4}`` into ONE
Triton kernel launch ``_sm120_lora_fused_kernel``:
  - Covers 4-slice ``wqkv_gate``, 3-slice ``qkv_proj``, 2-slice
    ``w_decay_beta``, and 1-slice ``o_proj`` / ``w1`` / ``w2`` /
    ``routed_expert_*`` projections.
  - Consumes ``PunicaWrapperGPU``'s already-sorted per-step metadata
    (``active_lora_ids`` / ``lora_ids``, ``num_tokens_per_lora``,
    ``lora_token_start_loc``, ``token_indices_sorted_by_lora_ids``) with zero
    GPU->CPU ``.item()`` syncs and a static CUDA-graph-safe grid
    ``(N_CTAS, cdiv(M, BLOCK_M), num_lora_slots * NUM_SLICES)``.
  - Keeps the shrink accumulator ``acc_r`` ``[BLOCK_M, BLOCK_R]`` 100% in
    registers/smem (NO intermediate HBM buffer, NO ``FillFunctor<float>``),
    casts ``(acc_r * scale).to(b_dtype)``, and loops over N-subtiles per CTA.
  - Accumulates or writes ``y[tok_ids, slice_off + n_offs]`` in fp32 for both
    ``add_inputs=True`` and ``add_inputs=False`` (including zeroing
    ``lora_id == -1`` tokens when ``add_inputs=False``).

Env gates (default OFF):
  * ``SUFFIX_SM120_LORA_FUSED=1`` — arm the ``PunicaWrapperGPU.add_lora_linear``
    hook (inert with a single log line on non-SM120; fail-closed loud on anchor
    drift).
  * ``SUFFIX_SM120_LORA_MAX_M`` (default ``64``) — largest token count ``M``
    routed to the fused kernel; ``M > max_m`` delegates to the original
    ``add_lora_linear`` inside the Dynamo-opaque custom op
    ``torch.ops.vllm.suffix_sm120_lora_fused``.
  * ``SUFFIX_SM120_LORA_MAX_R`` (default ``32``) — largest LoRA rank ``R``
    handled by the fused kernel; higher ranks delegate cleanly.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import os
import sys
import weakref
from collections.abc import Sequence
from typing import Any

import torch

try:
    from vllm.triton_utils import tl, triton

    _HAS_TRITON = True
except ImportError:
    try:
        import triton
        import triton.language as tl

        _HAS_TRITON = True
    except ImportError:
        triton = None  # type: ignore[assignment]
        tl = None  # type: ignore[assignment]
        _HAS_TRITON = False

GATE_ENV = "SUFFIX_SM120_LORA_FUSED"
MAX_M_ENV = "SUFFIX_SM120_LORA_MAX_M"
MAX_R_ENV = "SUFFIX_SM120_LORA_MAX_R"

TAG = "[suffix sm120-lora-fused]"
TARGET_MODULE = "vllm.lora.punica_wrapper.punica_gpu"
TARGET_CLASS = "PunicaWrapperGPU"
OP_NAME = "suffix_sm120_lora_fused"

DEFAULT_MAX_M = 64
DEFAULT_MAX_R = 32
HARD_MAX_M = 1024
HARD_MAX_R = 64

BLOCK_M = 16
BLOCK_N = 128
BLOCK_K = 64
MAX_N_CTAS = 8
SUPPORTED_SLICES = (1, 2, 3, 4)
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)

EXPECTED_ADD_LORA_LINEAR_PARAMS = (
    "self",
    "y",
    "x",
    "lora_a_stacked",
    "lora_b_stacked",
    "scale",
    "output_slices",
)
_REQUIRED_META_ATTRS = (
    "num_tokens_per_lora",
    "lora_token_start_loc",
    "token_indices_sorted_by_lora_ids",
)
_LORA_ID_ATTRS = ("active_lora_ids", "lora_ids")

_FALSE_CPU_FLAG = torch.tensor([False], dtype=torch.bool, device="cpu")

_STATE: dict[str, Any] = {
    "installed": False,
    "patched": False,
    "op_registered": False,
    "non_sm120_logged": False,
    "launch_logged": False,
    "fallback_logged": False,
    "max_m": DEFAULT_MAX_M,
    "max_r": DEFAULT_MAX_R,
    "orig_add_lora_linear": None,
}

# Weak-ref registry mapping a small constant int handle -> (punica_instance, orig_fn)
# so the Dynamo-opaque custom op can delegate M > max_m (or unexpected fallback)
# cleanly to the original PunicaWrapperGPU.add_lora_linear without passing a
# Python object through torch.ops.
_PUNICA_REGISTRY: dict[int, tuple[weakref.ref[Any], Any]] = {}
_NEXT_PUNICA_HANDLE = 1


def _triton_jit(fn=None, **kwargs):
    """Wrap as ``@triton.jit`` when Triton is available; no-op on CPU hosts."""
    if _HAS_TRITON:
        return triton.jit(fn, **kwargs) if fn is not None else triton.jit(**kwargs)
    return fn if fn is not None else (lambda f: f)


def _log(msg: str) -> None:
    print(f"{TAG} {msg}", file=sys.stderr, flush=True)


def is_enabled() -> bool:
    """Return True iff ``SUFFIX_SM120_LORA_FUSED=1``."""
    return os.environ.get(GATE_ENV, "").strip() == "1"


gate_on = is_enabled


def _parse_pos_int_env(name: str, default: int, hard_max: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or not 1 <= int(raw) <= hard_max:
        raise ValueError(f"{TAG} {name}={raw!r}: need an integer in 1..{hard_max}")
    return int(raw)


def max_m_env() -> int:
    """``SUFFIX_SM120_LORA_MAX_M`` (default 64): max M routed to fused kernel."""
    return _parse_pos_int_env(MAX_M_ENV, DEFAULT_MAX_M, HARD_MAX_M)


def max_r_env() -> int:
    """``SUFFIX_SM120_LORA_MAX_R`` (default 32): max LoRA rank routed to fused kernel."""
    return _parse_pos_int_env(MAX_R_ENV, DEFAULT_MAX_R, HARD_MAX_R)


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def compute_block_r(max_rank: int) -> int:
    """Compute ``BLOCK_R = max(16, next_pow2(max_rank))`` (16 or 32 for r<=32)."""
    if max_rank < 1:
        raise ValueError(f"{TAG} max_rank must be >= 1, got {max_rank}")
    return max(16, next_pow2(max_rank))


def compute_grid(
    m: int,
    max_slice_n: int,
    num_lora_slots: int,
    num_slices: int,
    *,
    block_m: int = BLOCK_M,
    block_n: int = BLOCK_N,
    max_n_ctas: int = MAX_N_CTAS,
) -> tuple[int, int, int]:
    """Static CUDA-graph-safe grid ``(N_CTAS, cdiv(M, BLOCK_M), slots * NUM_SLICES)``."""
    n_ctas = min(cdiv(max_slice_n, block_n), max_n_ctas)
    m_ctas = cdiv(m, block_m)
    return (n_ctas, m_ctas, num_lora_slots * num_slices)


def _device_capability() -> tuple[int, int] | None:
    if not torch.cuda.is_available():
        return None
    try:
        return torch.cuda.get_device_capability()
    except Exception:
        return None


def _is_sm120() -> bool:
    cap = _device_capability()
    return cap is not None and cap[0] == 12


# ---------------------------------------------------------------------------
# Fused single-launch SM120 Triton kernel (1, 2, 3, or 4 slices)
# ---------------------------------------------------------------------------
@_triton_jit
def _sm120_lora_fused_kernel(
    x_ptr,
    x_sm,
    y_ptr,
    y_sm,
    a0_ptr,
    a0_s0,
    a0_sr,
    a1_ptr,
    a1_s0,
    a1_sr,
    a2_ptr,
    a2_s0,
    a2_sr,
    a3_ptr,
    a3_s0,
    a3_sr,
    b0_ptr,
    b0_s0,
    b0_sn,
    b1_ptr,
    b1_s0,
    b1_sn,
    b2_ptr,
    b2_s0,
    b2_sn,
    b3_ptr,
    b3_s0,
    b3_sn,
    n0,
    n1,
    n2,
    n3,
    off0,
    off1,
    off2,
    off3,
    lora_ids_ptr,
    num_tokens_per_lora_ptr,
    lora_token_start_loc_ptr,
    token_indices_ptr,
    M,
    K,
    R,
    scale,
    NUM_SLICES: tl.constexpr,
    N_CTAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
):
    """Fused multi-slice multi-LoRA shrink+expand kernel for SM120.

    Grid: ``(N_CTAS, cdiv(M, BLOCK_M), num_lora_slots * NUM_SLICES)``.

    Each CTA owns one ``(lora_slot, slice_id, m_tile, n_cta)``:
      1. Early-exits if ``pid_n * BLOCK_N >= cur_n`` or ``m_start >= num_toks``.
      2. For ``lora_id < 0`` (no-LoRA tokens): returns immediately when
         ``ADD_INPUTS=True``; zeroes ``y[tok_ids, cur_off + n_offs]`` across its
         N-subtiles when ``ADD_INPUTS=False``.
      3. Runs shrink ``acc_r += tl.dot(x_tile, tl.trans(a_tile), out_dtype=fp32)``
         entirely in registers (NO HBM scratch buffer, NO ``FillFunctor<float>``).
      4. Casts ``h = (acc_r * scale).to(b_dtype)`` in registers.
      5. Sweeps ``n_base = pid_n * BLOCK_N, ..., < cur_n`` by ``N_CTAS * BLOCK_N``,
         computing ``delta = tl.dot(h, tl.trans(b_tile), out_dtype=fp32)`` and
         accumulating/writing ``y[tok_ids, cur_off + n_offs]`` in fp32.
    """
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_ls = tl.program_id(2)

    slice_id = pid_ls % NUM_SLICES
    lora_slot = pid_ls // NUM_SLICES

    # Select active slice pointers, strides, output width, and column offset.
    # Outer NUM_SLICES branch is resolved at compile time (tl.constexpr);
    # inner slice_id branch is CTA-uniform (no warp divergence).
    if NUM_SLICES == 1:
        a_ptr = a0_ptr
        a_s0 = a0_s0
        a_sr = a0_sr
        b_ptr = b0_ptr
        b_s0 = b0_s0
        b_sn = b0_sn
        cur_n = n0
        cur_off = off0
    elif NUM_SLICES == 2:
        if slice_id == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        else:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
    elif NUM_SLICES == 3:
        if slice_id == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        elif slice_id == 1:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
        else:
            a_ptr = a2_ptr
            a_s0 = a2_s0
            a_sr = a2_sr
            b_ptr = b2_ptr
            b_s0 = b2_s0
            b_sn = b2_sn
            cur_n = n2
            cur_off = off2
    else:
        if slice_id == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        elif slice_id == 1:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
        elif slice_id == 2:
            a_ptr = a2_ptr
            a_s0 = a2_s0
            a_sr = a2_sr
            b_ptr = b2_ptr
            b_s0 = b2_s0
            b_sn = b2_sn
            cur_n = n2
            cur_off = off2
        else:
            a_ptr = a3_ptr
            a_s0 = a3_s0
            a_sr = a3_sr
            b_ptr = b3_ptr
            b_s0 = b3_s0
            b_sn = b3_sn
            cur_n = n3
            cur_off = off3

    # Skip excess N-CTAs for narrower slices BEFORE doing any shrink work.
    if pid_n * BLOCK_N >= cur_n:
        return

    num_toks = tl.load(num_tokens_per_lora_ptr + lora_slot)
    m_start = pid_m * BLOCK_M
    if m_start >= num_toks:
        return

    lora_id = tl.load(lora_ids_ptr + lora_slot)
    tok_start = tl.load(lora_token_start_loc_ptr + lora_slot)

    m_local = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_local < num_toks
    tok_ids = tl.load(
        token_indices_ptr + tok_start + m_local,
        mask=m_mask,
        other=0,
    ).to(tl.int64)
    tok_valid = m_mask & (tok_ids >= 0) & (tok_ids < M)

    n_step = N_CTAS * BLOCK_N

    if lora_id < 0:
        if ADD_INPUTS:
            return
        zeros = tl.zeros((BLOCK_M, BLOCK_N), dtype=y_ptr.dtype.element_ty)
        for n_base in range(pid_n * BLOCK_N, cur_n, n_step):
            n_offs = n_base + tl.arange(0, BLOCK_N)
            n_mask = n_offs < cur_n
            y_ptrs = (
                y_ptr
                + tok_ids[:, None] * y_sm
                + (cur_off + n_offs[None, :].to(tl.int64))
            )
            tl.store(y_ptrs, zeros, mask=tok_valid[:, None] & n_mask[None, :])
        return

    # Shrink stage: acc_r = x[tok_ids, :] @ A[lora_id, 0, :, :].T -> [BLOCK_M, BLOCK_R]
    lora_id_64 = lora_id.to(tl.int64)

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    r_offs_64 = r_offs.to(tl.int64)

    acc_r = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
    a_base = a_ptr + lora_id_64 * a_s0
    for k_base in range(0, K, BLOCK_K):
        k_offs = k_base + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        k_offs_64 = k_offs.to(tl.int64)

        x_ptrs = x_ptr + tok_ids[:, None] * x_sm + k_offs_64[None, :]
        x_tile = tl.load(
            x_ptrs,
            mask=tok_valid[:, None] & k_mask[None, :],
            other=0.0,
        )
        a_ptrs = a_base + r_offs_64[:, None] * a_sr + k_offs_64[None, :]
        a_tile = tl.load(
            a_ptrs,
            mask=r_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        acc_r += tl.dot(x_tile, tl.trans(a_tile), out_dtype=tl.float32)

    # Scale and cast to lora_b dtype in registers.
    h = (acc_r * scale).to(b_ptr.dtype.element_ty)

    # Expand stage: delta = h @ B[lora_id, 0, n_offs, :].T -> [BLOCK_M, BLOCK_N]
    b_base = b_ptr + lora_id_64 * b_s0

    for n_base in range(pid_n * BLOCK_N, cur_n, n_step):
        n_offs = n_base + tl.arange(0, BLOCK_N)
        n_mask = n_offs < cur_n
        n_offs_64 = n_offs.to(tl.int64)

        b_ptrs = b_base + n_offs_64[:, None] * b_sn + r_offs_64[None, :]
        b_tile = tl.load(
            b_ptrs,
            mask=n_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        delta = tl.dot(h, tl.trans(b_tile), out_dtype=tl.float32)

        y_ptrs = (
            y_ptr
            + tok_ids[:, None] * y_sm
            + (cur_off + n_offs_64[None, :])
        )
        out_mask = tok_valid[:, None] & n_mask[None, :]
        if ADD_INPUTS:
            y_prev = tl.load(y_ptrs, mask=out_mask, other=0.0).to(tl.float32)
            out = (y_prev + delta).to(y_ptr.dtype.element_ty)
        else:
            out = delta.to(y_ptr.dtype.element_ty)
        tl.store(y_ptrs, out, mask=out_mask)


# ---------------------------------------------------------------------------
# Pure-PyTorch exact K3 reference oracle (CPU & GPU)
# ---------------------------------------------------------------------------
def _lora_fused_reference(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: Sequence[torch.Tensor],
    lora_b_stacked: Sequence[torch.Tensor],
    scale: float,
    output_slices: Sequence[int],
    lora_ids: torch.Tensor,
    num_tokens_per_lora: torch.Tensor,
    lora_token_start_loc: torch.Tensor,
    token_indices_sorted_by_lora_ids: torch.Tensor,
    *,
    offset_start: int = 0,
    add_inputs: bool = True,
    cast_intermediate_to_b_dtype: bool = True,
) -> torch.Tensor:
    """Exact pure-PyTorch reference matching ``_sm120_lora_fused_kernel``.

    Mutates ``y`` in place and returns ``y``. Handles:
      * ``num_slices in {1, 2, 3, 4}`` (or any positive number of slices)
      * multi-LoRA batches with mixed active (``>= 0``) and inactive (``-1``)
        token groups via ``PunicaWrapperGPU``'s sorted metadata
      * ``add_inputs=True`` (fp32 accumulate into ``y``) and
        ``add_inputs=False`` (overwrite ``y``, zeroing ``lora_id == -1`` tokens)
      * non-multiple slice widths ``N_s`` (e.g. 20, 40) and arbitrary ``scale``.
    """
    m = int(x.shape[0])
    num_slices = len(lora_a_stacked)
    if len(lora_b_stacked) != num_slices or len(output_slices) != num_slices:
        raise ValueError(
            f"{TAG} reference slice mismatch: len(a)={num_slices}, "
            f"len(b)={len(lora_b_stacked)}, len(output_slices)={len(output_slices)}"
        )
    if m == 0 or num_slices == 0:
        return y

    num_slots = int(lora_ids.numel())
    scale_f = float(scale)

    for slot in range(num_slots):
        count = int(num_tokens_per_lora[slot].item())
        if count <= 0:
            continue
        start = int(lora_token_start_loc[slot].item())
        tok_ids = token_indices_sorted_by_lora_ids[start : start + count].to(torch.long)
        tok_ids = tok_ids[(tok_ids >= 0) & (tok_ids < m)]
        if tok_ids.numel() == 0:
            continue

        lid = int(lora_ids[slot].item())
        col_off = int(offset_start)

        for s in range(num_slices):
            n_s = int(output_slices[s])
            if lid < 0:
                if not add_inputs:
                    y[tok_ids, col_off : col_off + n_s] = 0
            else:
                a_w = lora_a_stacked[s][lid, 0]  # [R, K]
                b_w = lora_b_stacked[s][lid, 0, :n_s, :]  # [N_s, R]
                x_sel = x[tok_ids]  # [count, K]
                acc_r = x_sel.float() @ a_w.float().t()
                h = acc_r * scale_f
                if cast_intermediate_to_b_dtype:
                    h = h.to(b_w.dtype).float()
                delta = h @ b_w.float().t()
                if add_inputs:
                    prev = y[tok_ids, col_off : col_off + n_s].float()
                    y[tok_ids, col_off : col_off + n_s] = (prev + delta).to(y.dtype)
                else:
                    y[tok_ids, col_off : col_off + n_s] = delta.to(y.dtype)
            col_off += n_s

    return y


# ---------------------------------------------------------------------------
# Eligibility validation and Triton launcher
# ---------------------------------------------------------------------------
def _validate_fused_inputs(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: Sequence[torch.Tensor],
    lora_b_stacked: Sequence[torch.Tensor],
    output_slices: Sequence[int],
    offset_start: int,
    lora_ids: torch.Tensor,
    num_tokens_per_lora: torch.Tensor,
    lora_token_start_loc: torch.Tensor,
    token_indices_sorted_by_lora_ids: torch.Tensor,
    max_r: int,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for fused kernel eligibility (assuming ``0 < M <= max_m``)."""
    if x.ndim != 2 or y.ndim != 2:
        return False, f"expected 2D x/y, got x.ndim={x.ndim} y.ndim={y.ndim}"
    m, k = int(x.shape[0]), int(x.shape[1])
    if m <= 0 or k <= 0:
        return False, f"non-positive x shape {tuple(x.shape)}"
    if int(y.shape[0]) != m:
        return False, f"y rows {y.shape[0]} != x rows {m}"

    dtype = x.dtype
    if dtype not in SUPPORTED_DTYPES:
        return False, f"unsupported x dtype {dtype} (need bf16/fp16)"
    if y.dtype != dtype:
        return False, f"y dtype {y.dtype} != x dtype {dtype}"
    if y.device != x.device:
        return False, f"y device {y.device} != x device {x.device}"
    if y.stride(1) != 1:
        return False, f"y inner stride {y.stride(1)} != 1"

    num_slices = len(lora_a_stacked)
    if num_slices not in SUPPORTED_SLICES:
        return False, f"num_slices={num_slices} not in {SUPPORTED_SLICES}"
    if len(lora_b_stacked) != num_slices or len(output_slices) != num_slices:
        return False, (
            f"slice count mismatch: a={num_slices}, b={len(lora_b_stacked)}, "
            f"output_slices={len(output_slices)}"
        )

    if offset_start < 0:
        return False, f"negative offset_start={offset_start}"
    total_n = 0
    for s, n_s in enumerate(output_slices):
        if n_s <= 0:
            return False, f"output_slices[{s}]={n_s} <= 0"
        total_n += int(n_s)
    if offset_start + total_n > int(y.shape[1]):
        return False, (
            f"offset_start({offset_start}) + sum(output_slices)({total_n}) "
            f"> y.shape[1]({y.shape[1]})"
        )

    num_loras: int | None = None
    max_rank: int | None = None
    for s in range(num_slices):
        a = lora_a_stacked[s]
        b = lora_b_stacked[s]
        if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
            return False, f"slice {s} weight is not a Tensor"
        if a.device != x.device or b.device != x.device:
            return False, f"slice {s} device mismatch"
        if a.dtype != dtype or b.dtype != dtype:
            return False, f"slice {s} dtype mismatch (a={a.dtype}, b={b.dtype}, x={dtype})"
        if a.ndim != 4 or b.ndim != 4:
            return False, f"slice {s} expected 4D a/b, got a={tuple(a.shape)} b={tuple(b.shape)}"
        if int(a.shape[1]) != 1 or int(b.shape[1]) != 1:
            return False, f"slice {s} expected dim-1 == 1, got a={tuple(a.shape)} b={tuple(b.shape)}"
        nl_a, r_a, k_a = int(a.shape[0]), int(a.shape[2]), int(a.shape[3])
        nl_b, n_b, r_b = int(b.shape[0]), int(b.shape[2]), int(b.shape[3])
        if nl_a < 1 or nl_a != nl_b:
            return False, f"slice {s} num_loras mismatch (a={nl_a}, b={nl_b})"
        if k_a != k:
            return False, f"slice {s} K mismatch (a={k_a}, x={k})"
        if r_a != r_b or r_a < 1 or r_a > max_r:
            return False, f"slice {s} rank invalid (a={r_a}, b={r_b}, max_r={max_r})"
        if n_b < int(output_slices[s]):
            return False, f"slice {s} lora_b N={n_b} < output_slices[{s}]={output_slices[s]}"
        if a.stride(3) != 1 or b.stride(3) != 1:
            return False, f"slice {s} non-unit inner stride (a={a.stride(3)}, b={b.stride(3)})"
        if num_loras is None:
            num_loras = nl_a
            max_rank = r_a
        else:
            if nl_a != num_loras:
                return False, f"slice {s} num_loras={nl_a} != {num_loras}"
            if r_a != max_rank:
                return False, f"slice {s} rank={r_a} != {max_rank}"

    # Metadata tensor checks
    meta_tensors = (
        ("lora_ids", lora_ids),
        ("num_tokens_per_lora", num_tokens_per_lora),
        ("lora_token_start_loc", lora_token_start_loc),
        ("token_indices_sorted_by_lora_ids", token_indices_sorted_by_lora_ids),
    )
    for name, t in meta_tensors:
        if t.ndim != 1 or t.device != x.device or t.stride(0) != 1:
            return False, f"metadata {name} must be 1D contiguous on {x.device}"
    num_slots = int(lora_ids.numel())
    if num_slots < 1:
        return False, "empty lora_ids"
    if int(num_tokens_per_lora.numel()) < num_slots:
        return False, "num_tokens_per_lora shorter than lora_ids"
    if int(lora_token_start_loc.numel()) < num_slots:
        return False, "lora_token_start_loc shorter than lora_ids"
    if int(token_indices_sorted_by_lora_ids.numel()) < m:
        return False, (
            f"token_indices_sorted_by_lora_ids len "
            f"{token_indices_sorted_by_lora_ids.numel()} < M={m}"
        )

    return True, ""


def _launch_sm120_lora_fused_triton(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: Sequence[torch.Tensor],
    lora_b_stacked: Sequence[torch.Tensor],
    scale: float,
    output_slices: Sequence[int],
    offset_start: int,
    add_inputs: bool,
    lora_ids: torch.Tensor,
    num_tokens_per_lora: torch.Tensor,
    lora_token_start_loc: torch.Tensor,
    token_indices_sorted_by_lora_ids: torch.Tensor,
) -> None:
    """Launch ``_sm120_lora_fused_kernel`` on SM120 CUDA."""
    if not _HAS_TRITON:
        raise RuntimeError(f"{TAG} Triton is not installed on CUDA SM120")
    cap = torch.cuda.get_device_capability(x.device)
    if cap[0] != 12:
        raise RuntimeError(f"{TAG} requires SM120 GPU, got capability {cap}")

    if x.stride(1) != 1:
        x = x.contiguous()

    m, k = int(x.shape[0]), int(x.shape[1])
    num_slices = len(lora_a_stacked)
    max_rank = int(lora_a_stacked[0].shape[2])
    block_r = compute_block_r(max_rank)
    num_slots = int(lora_ids.numel())
    max_slice_n = max(int(n) for n in output_slices)
    grid = compute_grid(m, max_slice_n, num_slots, num_slices)
    n_ctas = grid[0]

    # Pad unused slice arguments up to 4 with slice-0 pointers (never dereferenced).
    a_list = [lora_a_stacked[i] if i < num_slices else lora_a_stacked[0] for i in range(4)]
    b_list = [lora_b_stacked[i] if i < num_slices else lora_b_stacked[0] for i in range(4)]
    n_list = [int(output_slices[i]) if i < num_slices else 0 for i in range(4)]
    off_list = [0, 0, 0, 0]
    running = int(offset_start)
    for i in range(num_slices):
        off_list[i] = running
        running += int(output_slices[i])

    _sm120_lora_fused_kernel[grid](
        x,
        x.stride(0),
        y,
        y.stride(0),
        a_list[0],
        a_list[0].stride(0),
        a_list[0].stride(2),
        a_list[1],
        a_list[1].stride(0),
        a_list[1].stride(2),
        a_list[2],
        a_list[2].stride(0),
        a_list[2].stride(2),
        a_list[3],
        a_list[3].stride(0),
        a_list[3].stride(2),
        b_list[0],
        b_list[0].stride(0),
        b_list[0].stride(2),
        b_list[1],
        b_list[1].stride(0),
        b_list[1].stride(2),
        b_list[2],
        b_list[2].stride(0),
        b_list[2].stride(2),
        b_list[3],
        b_list[3].stride(0),
        b_list[3].stride(2),
        n_list[0],
        n_list[1],
        n_list[2],
        n_list[3],
        off_list[0],
        off_list[1],
        off_list[2],
        off_list[3],
        lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        token_indices_sorted_by_lora_ids,
        m,
        k,
        max_rank,
        float(scale),
        NUM_SLICES=num_slices,
        N_CTAS=n_ctas,
        BLOCK_M=BLOCK_M,
        BLOCK_R=block_r,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        ADD_INPUTS=bool(add_inputs),
        num_warps=4,
        num_stages=3,
    )

    if not _STATE["launch_logged"] and not torch.cuda.is_current_stream_capturing():
        _STATE["launch_logged"] = True
        _log(
            f"ACTIVE first fused launch: M={m} K={k} R={max_rank} "
            f"slices={tuple(int(n) for n in output_slices)} "
            f"grid={grid} block_r={block_r} add_inputs={add_inputs}"
        )


# ---------------------------------------------------------------------------
# Dynamo-opaque custom op (torch.ops.vllm.suffix_sm120_lora_fused)
# ---------------------------------------------------------------------------
def _register_punica_instance(punica: Any, orig_fn: Any) -> int:
    global _NEXT_PUNICA_HANDLE
    existing = getattr(punica, "_suffix_sm120_lora_handle", None)
    if isinstance(existing, int) and existing in _PUNICA_REGISTRY:
        ref, _ = _PUNICA_REGISTRY[existing]
        if ref() is punica:
            return existing
    handle = _NEXT_PUNICA_HANDLE
    _NEXT_PUNICA_HANDLE += 1
    _PUNICA_REGISTRY[handle] = (weakref.ref(punica), orig_fn)
    try:
        setattr(punica, "_suffix_sm120_lora_handle", handle)
    except Exception:
        pass
    return handle


def _delegate_orig(
    punica_handle: int,
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: Sequence[torch.Tensor],
    lora_b_stacked: Sequence[torch.Tensor],
    scale: float,
    output_slices: Sequence[int],
    offset_start: int,
    add_inputs: bool,
) -> None:
    entry = _PUNICA_REGISTRY.get(punica_handle)
    if entry is None:
        raise RuntimeError(
            f"{TAG} cannot delegate fallback: unknown punica_handle={punica_handle}"
        )
    ref, orig_fn = entry
    punica = ref()
    if punica is None:
        raise RuntimeError(
            f"{TAG} cannot delegate fallback: PunicaWrapperGPU instance was garbage-collected"
        )
    call_kwargs: dict[str, Any] = {}
    if not add_inputs:
        call_kwargs["add_inputs"] = False
    if offset_start != 0:
        call_kwargs["offset_start"] = offset_start
    orig_fn(
        punica,
        y,
        x,
        tuple(lora_a_stacked),
        tuple(lora_b_stacked),
        scale,
        tuple(output_slices),
        **call_kwargs,
    )


def _sm120_lora_fused_op_impl(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: list[torch.Tensor],
    lora_b_stacked: list[torch.Tensor],
    scale: float,
    output_slices: list[int],
    offset_start: int,
    add_inputs: bool,
    lora_ids: torch.Tensor,
    num_tokens_per_lora: torch.Tensor,
    lora_token_start_loc: torch.Tensor,
    token_indices_sorted_by_lora_ids: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    max_m: int,
    max_r: int,
    punica_handle: int,
) -> None:
    """Dynamo-opaque SM120 fused LoRA op implementation.

    Branches on ``0 < M <= max_m`` at runtime (never frozen by Dynamo tracing):
      * ``M == 0`` -> no-op
      * ``M > max_m`` -> clean delegation to original ``add_lora_linear``
      * ``0 < M <= max_m`` with unsupported dtype/rank/layout -> log once and
        delegate cleanly to original ``add_lora_linear``
      * ``0 < M <= max_m`` and eligible -> single-launch SM120 Triton kernel
        (or exact CPU reference when running CPU unit tests).
    """
    if x.ndim == 2 and int(x.shape[0]) == 0:
        return

    m = int(x.shape[0]) if x.ndim >= 1 else 0
    if x.ndim != 2 or m > max_m:
        _delegate_orig(
            punica_handle,
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            offset_start,
            add_inputs,
        )
        return

    ok, reason = _validate_fused_inputs(
        y,
        x,
        lora_a_stacked,
        lora_b_stacked,
        output_slices,
        offset_start,
        lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        token_indices_sorted_by_lora_ids,
        max_r,
    )
    if not ok:
        if not _STATE["fallback_logged"]:
            _STATE["fallback_logged"] = True
            _log(f"fallback to original add_lora_linear at M={m}: {reason}")
        _delegate_orig(
            punica_handle,
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            offset_start,
            add_inputs,
        )
        return

    capturing = x.is_cuda and torch.cuda.is_current_stream_capturing()
    if not capturing and bool(no_lora_flag_cpu.item()):
        if not add_inputs:
            total_n = sum(int(n) for n in output_slices)
            y[:, offset_start : offset_start + total_n].zero_()
        return

    if x.is_cuda:
        _launch_sm120_lora_fused_triton(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            offset_start,
            add_inputs,
            lora_ids,
            num_tokens_per_lora,
            lora_token_start_loc,
            token_indices_sorted_by_lora_ids,
        )
    else:
        _lora_fused_reference(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            lora_ids,
            num_tokens_per_lora,
            lora_token_start_loc,
            token_indices_sorted_by_lora_ids,
            offset_start=offset_start,
            add_inputs=add_inputs,
        )


def _sm120_lora_fused_op_fake(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: list[torch.Tensor],
    lora_b_stacked: list[torch.Tensor],
    scale: float,
    output_slices: list[int],
    offset_start: int,
    add_inputs: bool,
    lora_ids: torch.Tensor,
    num_tokens_per_lora: torch.Tensor,
    lora_token_start_loc: torch.Tensor,
    token_indices_sorted_by_lora_ids: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    max_m: int,
    max_r: int,
    punica_handle: int,
) -> None:
    return None


def _ensure_custom_op():
    """Register ``torch.ops.vllm.suffix_sm120_lora_fused`` via vLLM's
    ``direct_register_custom_op`` (idempotent). Returns the op callable, or
    ``None`` when ``vllm.utils.torch_utils`` is unavailable (e.g. unit tests)."""
    if _STATE["op_registered"]:
        return getattr(getattr(torch.ops, "vllm", None), OP_NAME, None)
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception:
        return None

    # PEP 563 (`from __future__ import annotations`) stringifies annotations;
    # bind concrete type objects so torch.library.infer_schema resolves them.
    def _impl(
        y,
        x,
        lora_a_stacked,
        lora_b_stacked,
        scale,
        output_slices,
        offset_start,
        add_inputs,
        lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        token_indices_sorted_by_lora_ids,
        no_lora_flag_cpu,
        max_m,
        max_r,
        punica_handle,
    ):
        _sm120_lora_fused_op_impl(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            offset_start,
            add_inputs,
            lora_ids,
            num_tokens_per_lora,
            lora_token_start_loc,
            token_indices_sorted_by_lora_ids,
            no_lora_flag_cpu,
            max_m,
            max_r,
            punica_handle,
        )

    def _fake(
        y,
        x,
        lora_a_stacked,
        lora_b_stacked,
        scale,
        output_slices,
        offset_start,
        add_inputs,
        lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        token_indices_sorted_by_lora_ids,
        no_lora_flag_cpu,
        max_m,
        max_r,
        punica_handle,
    ):
        return _sm120_lora_fused_op_fake(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            offset_start,
            add_inputs,
            lora_ids,
            num_tokens_per_lora,
            lora_token_start_loc,
            token_indices_sorted_by_lora_ids,
            no_lora_flag_cpu,
            max_m,
            max_r,
            punica_handle,
        )

    sig = {
        "y": torch.Tensor,
        "x": torch.Tensor,
        "lora_a_stacked": list[torch.Tensor],
        "lora_b_stacked": list[torch.Tensor],
        "scale": float,
        "output_slices": list[int],
        "offset_start": int,
        "add_inputs": bool,
        "lora_ids": torch.Tensor,
        "num_tokens_per_lora": torch.Tensor,
        "lora_token_start_loc": torch.Tensor,
        "token_indices_sorted_by_lora_ids": torch.Tensor,
        "no_lora_flag_cpu": torch.Tensor,
        "max_m": int,
        "max_r": int,
        "punica_handle": int,
        "return": None,
    }
    _impl.__annotations__ = dict(sig)
    _fake.__annotations__ = dict(sig)

    direct_register_custom_op(
        op_name=OP_NAME,
        op_func=_impl,
        mutates_args=["y"],
        fake_impl=_fake,
    )
    _STATE["op_registered"] = True
    return getattr(torch.ops.vllm, OP_NAME)


# ---------------------------------------------------------------------------
# PunicaWrapperGPU anchor verification and metadata extraction (fail-closed)
# ---------------------------------------------------------------------------
def _collect_class_referenced_names(cls: type) -> set[str]:
    names: set[str] = set()
    for base in cls.__mro__:
        if base is object:
            continue
        names.update(base.__dict__.keys())
        ann = base.__dict__.get("__annotations__")
        if isinstance(ann, dict):
            names.update(ann.keys())
        for meth_name in ("__init__", "update_metadata", "update_base_metadata", "add_lora_linear"):
            fn = base.__dict__.get(meth_name)
            code = getattr(fn, "__code__", None)
            if code is not None:
                names.update(code.co_names)
                names.update(code.co_varnames)
    return names


def _validate_punica_anchor(punica_gpu_module: Any) -> tuple[type, Any]:
    """Fail-closed validation of ``PunicaWrapperGPU`` and ``add_lora_linear``."""
    cls = getattr(punica_gpu_module, TARGET_CLASS, None)
    if cls is None or not isinstance(cls, type):
        msg = (
            f"anchor drift: {getattr(punica_gpu_module, '__name__', punica_gpu_module)} "
            f"has no {TARGET_CLASS} class"
        )
        _log(f"FAIL: {msg}")
        raise RuntimeError(f"{TAG} {msg}")

    orig = getattr(cls, "add_lora_linear", None)
    if orig is None or not callable(orig):
        msg = f"anchor drift: {TARGET_CLASS} has no callable add_lora_linear"
        _log(f"FAIL: {msg}")
        raise RuntimeError(f"{TAG} {msg}")

    params = list(inspect.signature(orig).parameters.keys())
    if tuple(params[: len(EXPECTED_ADD_LORA_LINEAR_PARAMS)]) != EXPECTED_ADD_LORA_LINEAR_PARAMS:
        msg = (
            f"anchor drift: {TARGET_CLASS}.add_lora_linear parameters {params!r} "
            f"do not start with {list(EXPECTED_ADD_LORA_LINEAR_PARAMS)!r}"
        )
        _log(f"FAIL: {msg}")
        raise RuntimeError(f"{TAG} {msg}")

    ref_names = _collect_class_referenced_names(cls)
    has_token_meta = "token_mapping_meta" in ref_names
    has_direct_meta = (
        all(a in ref_names for a in _REQUIRED_META_ATTRS)
        and any(a in ref_names for a in _LORA_ID_ATTRS)
    )
    if not (has_token_meta or has_direct_meta):
        msg = (
            f"anchor drift: {TARGET_CLASS} exposes neither token_mapping_meta nor "
            f"direct metadata attrs ({_LORA_ID_ATTRS} + {_REQUIRED_META_ATTRS})"
        )
        _log(f"FAIL: {msg}")
        raise RuntimeError(f"{TAG} {msg}")

    return cls, orig


def _extract_lora_meta(
    punica: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract ``(lora_ids, num_tokens_per_lora, lora_token_start_loc,
    token_indices_sorted_by_lora_ids, no_lora_flag_cpu)`` from a
    ``PunicaWrapperGPU`` instance. Fails closed loudly on drift."""
    container = getattr(punica, "token_mapping_meta", None)
    src_name = "token_mapping_meta" if container is not None else TARGET_CLASS
    if container is None:
        container = punica

    lora_ids = None
    for attr in _LORA_ID_ATTRS:
        val = getattr(container, attr, None)
        if val is not None:
            lora_ids = val
            break

    num_tokens_per_lora = getattr(container, "num_tokens_per_lora", None)
    lora_token_start_loc = getattr(container, "lora_token_start_loc", None)
    token_indices = getattr(container, "token_indices_sorted_by_lora_ids", None)

    missing = []
    if not isinstance(lora_ids, torch.Tensor):
        missing.append("active_lora_ids|lora_ids")
    if not isinstance(num_tokens_per_lora, torch.Tensor):
        missing.append("num_tokens_per_lora")
    if not isinstance(lora_token_start_loc, torch.Tensor):
        missing.append("lora_token_start_loc")
    if not isinstance(token_indices, torch.Tensor):
        missing.append("token_indices_sorted_by_lora_ids")
    if missing:
        msg = (
            f"anchor drift: {src_name} missing required Tensor metadata "
            f"attributes: {', '.join(missing)}"
        )
        _log(f"FAIL: {msg}")
        raise RuntimeError(f"{TAG} {msg}")

    no_lora_flag = getattr(container, "no_lora_flag_cpu", None)
    if not isinstance(no_lora_flag, torch.Tensor):
        no_lora_flag = _FALSE_CPU_FLAG

    return (
        lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        token_indices,
        no_lora_flag,
    )


# ---------------------------------------------------------------------------
# Post-import finder and apply() / install_post_import_hook()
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


def apply(punica_gpu_module: Any = None) -> bool:
    """Wrap ``PunicaWrapperGPU.add_lora_linear`` when ``SUFFIX_SM120_LORA_FUSED=1``.

    Returns:
      * ``False`` if gate is OFF or device is not SM120 (inert with one log line).
      * ``True`` if armed/applied (idempotent across repeated calls).

    Raises:
      * ``ValueError`` on invalid ``SUFFIX_SM120_LORA_MAX_M`` / ``MAX_R``.
      * ``RuntimeError`` (fail-closed loud) on anchor drift or missing target module.
    """
    if not is_enabled():
        return False

    if not _is_sm120():
        if not _STATE["non_sm120_logged"]:
            _STATE["non_sm120_logged"] = True
            cap = _device_capability()
            _log(
                f"INERT: non-SM120 device (cuda_available={torch.cuda.is_available()}, "
                f"capability={cap}); leaving {TARGET_CLASS}.add_lora_linear untouched"
            )
        return False

    max_m = max_m_env()
    max_r = max_r_env()

    if punica_gpu_module is None:
        try:
            punica_gpu_module = importlib.import_module(TARGET_MODULE)
        except Exception as exc:
            msg = f"{GATE_ENV}=1 but {TARGET_MODULE} could not be imported: {exc}"
            _log(f"FAIL: {msg}")
            raise RuntimeError(f"{TAG} {msg}") from exc

    cls, orig_add_lora_linear = _validate_punica_anchor(punica_gpu_module)

    if getattr(cls, "_suffix_sm120_lora_fused_patched", False):
        return True

    custom_op = _ensure_custom_op()

    def _fused_add_lora_linear(
        self,
        y: torch.Tensor,
        x: torch.Tensor,
        lora_a_stacked: tuple[torch.Tensor, ...],
        lora_b_stacked: tuple[torch.Tensor, ...],
        scale: float,
        output_slices: tuple[int, ...],
        *,
        buffer: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> None:
        # Static (M-independent) checks that cannot be expressed inside the
        # custom op schema (e.g. caller-supplied buffer, None weight slices,
        # or unknown kwargs).
        unknown_keys = set(kwargs.keys()) - {"add_inputs", "offset_start"}
        if (
            buffer is not None
            or unknown_keys
            or len(lora_a_stacked) not in SUPPORTED_SLICES
            or len(lora_b_stacked) != len(lora_a_stacked)
            or len(output_slices) != len(lora_a_stacked)
            or any(a is None for a in lora_a_stacked)
            or any(b is None for b in lora_b_stacked)
        ):
            if buffer is not None:
                return orig_add_lora_linear(
                    self,
                    y,
                    x,
                    lora_a_stacked,
                    lora_b_stacked,
                    scale,
                    output_slices,
                    buffer=buffer,
                    **kwargs,
                )
            return orig_add_lora_linear(
                self,
                y,
                x,
                lora_a_stacked,
                lora_b_stacked,
                scale,
                output_slices,
                **kwargs,
            )

        add_inputs = bool(kwargs.get("add_inputs", True))
        offset_start = int(kwargs.get("offset_start", 0))

        (
            lora_ids,
            num_tokens_per_lora,
            lora_token_start_loc,
            token_indices,
            no_lora_flag_cpu,
        ) = _extract_lora_meta(self)

        handle = _register_punica_instance(self, orig_add_lora_linear)
        op = custom_op if custom_op is not None else _sm120_lora_fused_op_impl
        op(
            y,
            x,
            list(lora_a_stacked),
            list(lora_b_stacked),
            float(scale),
            [int(n) for n in output_slices],
            offset_start,
            add_inputs,
            lora_ids,
            num_tokens_per_lora,
            lora_token_start_loc,
            token_indices,
            no_lora_flag_cpu,
            max_m,
            max_r,
            handle,
        )

    cls.add_lora_linear = _fused_add_lora_linear
    cls._suffix_sm120_lora_fused_patched = True
    cls._suffix_sm120_lora_fused_orig = orig_add_lora_linear

    _STATE["patched"] = True
    _STATE["max_m"] = max_m
    _STATE["max_r"] = max_r
    _STATE["orig_add_lora_linear"] = orig_add_lora_linear
    _log(
        f"ACTIVE: wrapped {TARGET_CLASS}.add_lora_linear "
        f"(max_m={max_m}, max_r={max_r}, slices={SUPPORTED_SLICES}, "
        f"custom_op={'vllm.' + OP_NAME if custom_op is not None else 'direct'})"
    )
    return True


def install_post_import_hook() -> bool:
    """Env-gated (``SUFFIX_SM120_LORA_FUSED=1``) post-import hook installer.

    Returns ``False`` when the gate is off (completely inert). When the gate is
    on, applies immediately if ``vllm.lora.punica_wrapper.punica_gpu`` is
    already imported, or arms a one-shot ``_PostImportFinder`` at the front of
    ``sys.meta_path`` (idempotent).
    """
    if not is_enabled():
        return False

    if TARGET_MODULE in sys.modules:
        return apply(sys.modules[TARGET_MODULE])

    already = any(
        isinstance(f, _PostImportFinder) and f.target == TARGET_MODULE and f.armed
        for f in sys.meta_path
    )
    if not already:
        sys.meta_path.insert(0, _PostImportFinder(TARGET_MODULE, apply))

    if not _STATE["installed"]:
        _STATE["installed"] = True
        _log(f"post-import hook armed for {TARGET_MODULE}")
    return True


install = install_post_import_hook
