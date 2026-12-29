# SPDX-License-Identifier: Apache-2.0
"""SM120 2-stage zero-FillFunctor, zero-atomic, lock-free SPLIT_K multi-slice multi-LoRA kernel.

Eliminates the three measured bottlenecks of stock Punica LoRA on SM120
(RTX PRO 6000 / RTX 5090, 188 SMs, 99 KB SMEM):
  1. ``FillFunctor<float>`` (``torch.zeros((num_slices, M, R), fp32)``):
     eliminated completely by allocating uninitialized
     ``torch.empty((SPLIT_K, num_slices, M, R), fp32)``; Stage 1 overwrites
     every valid ``(sk, slice, m, r)`` entry deterministically (including
     ``0.0`` for inactive ``lora_id < 0`` rows and empty tail splits).
  2. ``_lora_shrink_kernel`` ``SPLIT_K`` atomic contention + ``max_loras`` grid
     bloat + SM underutilization: replaced by ``_sm120_lora_shrink_kernel`` on
     3D grid ``(cdiv(M, BLOCK_M), num_slices, SPLIT_K)`` with deterministic
     lock-free ``SPLIT_K in (1, 4, 8, 16)`` (saturating SM120 at ~128–256+
     CTAs), ``BLOCK_K=64`` (exact ``3072 / 16 = 192 = 3 * 64`` alignment,
     low SMEM/register footprint), zero ``atomic_add``, and zero ``max_loras``
     grid axis.
  3. ``_lora_expand_kernel`` ``max_loras`` grid bloat: replaced by
     ``_sm120_lora_expand_kernel`` on grid
     ``(cdiv(M, BLOCK_M), num_slices, cdiv(max_slice_n, BLOCK_N))`` that fuses
     the L2-resident ``SPLIT_K`` fp32 reduction + ``scale`` multiply in
     registers before the Tensor-Core expand, with immediate early-exit on
     excess N-CTAs and all-inactive (base-model) tiles.

Both stages read the per-token LoRA ID tensor (``token_lora_indices``) directly
with zero GPU->CPU ``.item()`` syncs, full CUDA-graph capturability, and three
per-tile execution paths:
  * **Fast path 1 (all rows inactive / ``max_id < 0``):** Stage 1 skips the
    K-loop and writes ``0.0`` to ``partial``; Stage 2 returns immediately when
    ``add_inputs=True`` (zero ``partial``/``B``/``y`` memory traffic) or writes
    ``0`` to ``y`` when ``add_inputs=False``.
  * **Fast path 2 (uniform active LoRA / ``min_id == max_id >= 0``):** loads
    ``A[min_id]`` / ``B[min_id]`` ONCE and executes SM120 Tensor-Core ``tl.dot``
    for the entire tile (~95%+ of decode & ES steps).
  * **Mixed-LoRA path (``min_id != max_id``):** iterates over unique active
    LoRA IDs in the tile via a vectorized ``while`` loop — exactly ONE
    Tensor-Core ``tl.dot`` per distinct active LoRA in the tile (walking only
    ``K / SPLIT_K`` per CTA in Stage 1), zero atomics, zero host syncs, zero
    ``max_loras`` grid bloat.

Supports ``x`` / ``A`` / ``B`` in ``bf16`` or ``fp16``, and ``y`` in ``x.dtype``
or ``torch.float32``, across ``num_slices in {1, 2, 3, 4}``.

Env gates (default OFF):
  * ``SUFFIX_SM120_LORA_FUSED=1`` — arm the ``PunicaWrapperGPU.add_lora_linear``
    hook (inert with a single log line on non-SM120; fail-closed loud on anchor
    drift).
  * ``SUFFIX_SM120_LORA_MAX_M`` / ``SUFFIX_SM120_LORA_FUSED_MAX_M``
    (default ``256``) — largest token count ``M`` routed to the 2-stage kernel;
    ``M > max_m`` delegates to the original ``add_lora_linear`` inside the
    Dynamo-opaque custom op ``torch.ops.vllm.suffix_sm120_lora_fused``.
  * ``SUFFIX_SM120_LORA_MAX_R`` (default ``32``) — largest LoRA rank ``R``
    handled by the 2-stage kernel; higher ranks delegate cleanly.
  * ``SUFFIX_SM120_LORA_SORTED=1`` (default OFF; requires
    ``SUFFIX_SM120_LORA_FUSED=1``) — consume vLLM's pre-computed
    ``token_indices_sorted_by_lora_ids`` (``LoRAKernelMeta``) so ``BLOCK_M=16``
    tiles are grouped by LoRA ID (zero extra sort kernel, zero host syncs,
    CUDA-graph safe). Converts ~95% of mixed multi-LoRA tiles into Fast Path 2
    (uniform single-``tl.dot``) and pure base-model tiles into Fast Path 1
    (instant skip), cutting redundant ``A``/``B`` weight reads and K-loops by
    2.2x–3.5x at ``M=64..256`` with 10 active LoRAs.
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
SORTED_ENV = "SUFFIX_SM120_LORA_SORTED"
MAX_M_ENV = "SUFFIX_SM120_LORA_MAX_M"
MAX_M_ALIAS_ENV = "SUFFIX_SM120_LORA_FUSED_MAX_M"
MAX_R_ENV = "SUFFIX_SM120_LORA_MAX_R"

TAG = "[suffix sm120-lora-fused]"
TARGET_MODULE = "vllm.lora.punica_wrapper.punica_gpu"
TARGET_CLASS = "PunicaWrapperGPU"
OP_NAME = "suffix_sm120_lora_fused"
OP_NAME_SORTED = "suffix_sm120_lora_fused_sorted"

DEFAULT_MAX_M = 256
DEFAULT_MAX_R = 32
HARD_MAX_M = 1024
HARD_MAX_R = 64

BLOCK_M = 16
BLOCK_N = 128
BLOCK_K = 64
SUPPORTED_SPLIT_K = (1, 4, 8, 16)
TARGET_SHRINK_CTAS = 256
SUPPORTED_SLICES = (1, 2, 3, 4)
SUPPORTED_DTYPES = (torch.bfloat16, torch.float16)
SUPPORTED_Y_EXTRA_DTYPES = (torch.float32,)
SUPPORTED_TOKEN_LORA_DTYPES = (torch.int32, torch.int64)

EXPECTED_ADD_LORA_LINEAR_PARAMS = (
    "self",
    "y",
    "x",
    "lora_a_stacked",
    "lora_b_stacked",
    "scale",
    "output_slices",
)
_DIRECT_TOKEN_LORA_ATTRS = ("token_lora_indices", "_token_lora_indices")
_META_TOKEN_LORA_ATTRS = ("token_lora_mapping", "token_lora_indices")
_DIRECT_SORTED_TOKEN_ATTRS = (
    "token_indices_sorted_by_lora_ids",
    "_token_indices_sorted_by_lora_ids",
)
_META_SORTED_TOKEN_ATTRS = ("token_indices_sorted_by_lora_ids",)

_FALSE_CPU_FLAG = torch.tensor([False], dtype=torch.bool, device="cpu")

_STATE: dict[str, Any] = {
    "installed": False,
    "patched": False,
    "op_registered": False,
    "sorted_op_registered": False,
    "sorted_enabled": False,
    "non_sm120_logged": False,
    "launch_logged": False,
    "fallback_logged": False,
    "fully_sharded_logged": False,
    "max_m": DEFAULT_MAX_M,
    "max_r": DEFAULT_MAX_R,
    "orig_add_lora_linear": None,
}
_SM120_VERIFIED_DEVICES: set[int] = set()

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


def is_sorted_enabled() -> bool:
    """Return True iff ``SUFFIX_SM120_LORA_SORTED=1`` (and ``SUFFIX_SM120_LORA_FUSED=1``)."""
    return is_enabled() and os.environ.get(SORTED_ENV, "").strip() == "1"


gate_on = is_enabled


def _parse_pos_int_env(name: str, default: int, hard_max: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    if not raw.isdigit() or not 1 <= int(raw) <= hard_max:
        raise ValueError(f"{TAG} {name}={raw!r}: need an integer in 1..{hard_max}")
    return int(raw)


def max_m_env() -> int:
    """``SUFFIX_SM120_LORA_MAX_M`` / ``SUFFIX_SM120_LORA_FUSED_MAX_M``
    (default 256): max M routed to 2-stage kernel."""
    if os.environ.get(MAX_M_ENV, "").strip():
        return _parse_pos_int_env(MAX_M_ENV, DEFAULT_MAX_M, HARD_MAX_M)
    if os.environ.get(MAX_M_ALIAS_ENV, "").strip():
        return _parse_pos_int_env(MAX_M_ALIAS_ENV, DEFAULT_MAX_M, HARD_MAX_M)
    return DEFAULT_MAX_M


def max_r_env() -> int:
    """``SUFFIX_SM120_LORA_MAX_R`` (default 32): max LoRA rank routed to 2-stage kernel."""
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


def compute_split_k(
    m: int,
    k: int,
    num_slices: int,
    *,
    block_m: int = BLOCK_M,
    block_k: int = BLOCK_K,
) -> int:
    """Choose deterministic ``SPLIT_K`` in ``(1, 4, 8, 16)`` to saturate SM120.

    Targets ~128–256+ total Stage 1 CTAs across the 188 SMs of RTX PRO 6000
    Blackwell while keeping each split aligned to ``BLOCK_K`` with useful work:
      * ``K < 512``: ``SPLIT_K = 1``
      * ``512 <= K < 1024``: up to ``SPLIT_K = 4``
      * ``1024 <= K < 2048``: up to ``SPLIT_K = 16`` (small grids) or ``8``
      * ``K >= 2048``: up to ``SPLIT_K = 16`` (e.g. ``K=3072, M<=64, 4 slices`` ->
        ``16 * 16 = 256`` CTAs, 3 K-tiles/CTA; ``M=160, 4 slices`` -> ``SPLIT_K=8``,
        320 CTAs, 6 K-tiles/CTA; ``M=256, 4 slices`` -> ``SPLIT_K=4``, 256 CTAs).
    """
    if m < 1 or k < 1 or num_slices < 1 or block_m < 1 or block_k < 1:
        raise ValueError(
            f"{TAG} m, k, num_slices, block_m, block_k must be >= 1, "
            f"got m={m}, k={k}, num_slices={num_slices}, block_m={block_m}, block_k={block_k}"
        )
    if k < 512:
        return 1
    base_ctas = cdiv(m, block_m) * num_slices
    if base_ctas >= TARGET_SHRINK_CTAS:
        return 1

    if k < 1024:
        max_sk = 4
    elif k < 2048:
        max_sk = 16 if base_ctas <= 8 else 8
    else:
        max_sk = 16

    for sk in (4, 8, 16):
        if sk > max_sk:
            break
        if base_ctas * sk >= TARGET_SHRINK_CTAS:
            return sk
    return max_sk


def compute_k_per_split(
    k: int,
    split_k: int,
    *,
    block_k: int = BLOCK_K,
) -> int:
    """Compute ``BLOCK_K``-aligned K span per split CTA covering ``[0, K)``."""
    if k < 1 or split_k < 1 or block_k < 1:
        raise ValueError(
            f"{TAG} k, split_k, block_k must be >= 1, got k={k}, split_k={split_k}, block_k={block_k}"
        )
    if split_k == 1:
        return k
    k_tiles = cdiv(k, block_k)
    return cdiv(k_tiles, split_k) * block_k


def compute_shrink_grid(
    m: int,
    num_slices: int,
    *,
    k: int | None = None,
    split_k: int | None = None,
    block_m: int = BLOCK_M,
    block_k: int = BLOCK_K,
) -> tuple[int, int, int]:
    """Static CUDA-graph-safe 3D Stage 1 grid ``(cdiv(M, BLOCK_M), num_slices, SPLIT_K)``."""
    if split_k is None:
        sk = (
            compute_split_k(m, k, num_slices, block_m=block_m, block_k=block_k)
            if k is not None
            else 1
        )
    else:
        if split_k not in SUPPORTED_SPLIT_K:
            raise ValueError(
                f"{TAG} split_k={split_k} not in supported {SUPPORTED_SPLIT_K}"
            )
        sk = split_k
    return (cdiv(m, block_m), num_slices, sk)


def compute_expand_grid(
    m: int,
    max_slice_n: int,
    num_slices: int,
    *,
    block_m: int = BLOCK_M,
    block_n: int = BLOCK_N,
) -> tuple[int, int, int]:
    """Static CUDA-graph-safe Stage 2 grid ``(cdiv(M, BLOCK_M), num_slices, cdiv(max_slice_n, BLOCK_N))``."""
    return (cdiv(m, block_m), num_slices, cdiv(max_slice_n, block_n))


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
# Stage 1: Zero-FillFunctor, zero-atomic, lock-free SPLIT_K SM120 shrink (1..4 slices)
# ---------------------------------------------------------------------------
@_triton_jit
def _sm120_lora_shrink_kernel(
    x_ptr,
    x_sm,
    partial_ptr,
    partial_sk,
    partial_ss,
    partial_sm,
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
    token_lora_ptr,
    token_lora_s0,
    M,
    K,
    R,
    num_loras,
    k_per_split,
    NUM_SLICES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Stage 1 multi-slice lock-free SPLIT_K LoRA shrink.

    Computes ``partial[sk, s, m, r] = sum_{k in [k_start, k_end)} x[m, k] @ A[s, lid, 0, r, k]``
    in ``fp32`` and deterministically writes ``0.0`` for inactive rows
    (``lid < 0``) and any empty tail splits (``k_start >= K``). The ``SPLIT_K``
    reduction and ``scale`` multiply are fused into Stage 2.

    Grid: ``(cdiv(M, BLOCK_M), num_slices, SPLIT_K)``.
    NO ``atomic_add``, NO ``max_loras`` grid axis, NO ``torch.zeros``.
    """
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)

    if NUM_SLICES == 1:
        a_ptr = a0_ptr
        a_s0 = a0_s0
        a_sr = a0_sr
    elif NUM_SLICES == 2:
        if pid_s == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
        else:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
    elif NUM_SLICES == 3:
        if pid_s == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
        elif pid_s == 1:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
        else:
            a_ptr = a2_ptr
            a_s0 = a2_s0
            a_sr = a2_sr
    else:
        if pid_s == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
        elif pid_s == 1:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
        elif pid_s == 2:
            a_ptr = a2_ptr
            a_s0 = a2_s0
            a_sr = a2_sr
        else:
            a_ptr = a3_ptr
            a_s0 = a3_s0
            a_sr = a3_sr

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m_64 = offs_m.to(tl.int64)

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    r_offs_64 = r_offs.to(tl.int64)

    if SPLIT_K == 1:
        partial_ptrs = (
            partial_ptr
            + pid_s.to(tl.int64) * partial_ss
            + offs_m_64[:, None] * partial_sm
            + r_offs_64[None, :]
        )
        k_start = 0
        k_end = K
    else:
        pid_k = tl.program_id(2)
        partial_ptrs = (
            partial_ptr
            + pid_k.to(tl.int64) * partial_sk
            + pid_s.to(tl.int64) * partial_ss
            + offs_m_64[:, None] * partial_sm
            + r_offs_64[None, :]
        )
        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K)

    partial_mask = m_mask[:, None] & r_mask[None, :]

    # Non-multiple K tail splits with k_start >= K write deterministic 0.0
    # so the uninitialized torch.empty partial buffer never holds garbage.
    if SPLIT_K > 1:
        if k_start >= K:
            tl.store(
                partial_ptrs,
                tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32),
                mask=partial_mask,
            )
            return

    raw_ids_64 = tl.load(
        token_lora_ptr + offs_m_64 * token_lora_s0,
        mask=m_mask,
        other=-1,
    ).to(tl.int64)
    in_bounds = m_mask & (raw_ids_64 >= 0) & (raw_ids_64 < num_loras)
    lora_ids = tl.where(in_bounds, raw_ids_64.to(tl.int32), -1)

    # Use +/- 2147483647 (both signed int32) to avoid int64 promotion on -2^31.
    min_id = tl.min(tl.where(m_mask, lora_ids, 2147483647), axis=0)
    max_id = tl.max(tl.where(m_mask, lora_ids, -2147483647), axis=0)

    k_len = k_end - k_start

    # Fast path 1: all valid rows inactive / base model -> skip K-loop completely.
    if max_id < 0:
        tl.store(
            partial_ptrs,
            tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32),
            mask=partial_mask,
        )
    elif (min_id == max_id) & (min_id >= 0):
        # Fast path 2: uniform active LoRA across all valid rows in the tile.
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        a_base = a_ptr + min_id.to(tl.int64) * a_s0
        for k_rel in range(0, k_len, BLOCK_K):
            k_offs = k_start + k_rel + tl.arange(0, BLOCK_K)
            k_mask = k_offs < k_end
            k_offs_64 = k_offs.to(tl.int64)

            x_ptrs = x_ptr + offs_m_64[:, None] * x_sm + k_offs_64[None, :]
            x_tile = tl.load(
                x_ptrs,
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            a_ptrs = a_base + r_offs_64[:, None] * a_sr + k_offs_64[None, :]
            a_tile = tl.load(
                a_ptrs,
                mask=r_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(
                x_tile,
                tl.trans(a_tile),
                acc=acc,
                out_dtype=tl.float32,
                allow_tf32=False,
            )
        tl.store(partial_ptrs, acc, mask=partial_mask)
    else:
        # Mixed-LoRA path: 1 Tensor-Core K-reduction per unique active LoRA in tile.
        # Each CTA walks only k_len = K / SPLIT_K (e.g. 3 K-tiles at K=3072, SPLIT_K=16).
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        rem = m_mask & (lora_ids >= 0)
        while tl.max(rem.to(tl.int32), axis=0) > 0:
            cur_id = tl.min(tl.where(rem, lora_ids, 2147483647), axis=0)
            row_match = rem & (lora_ids == cur_id)
            a_base = a_ptr + cur_id.to(tl.int64) * a_s0

            dot_acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            for k_rel in range(0, k_len, BLOCK_K):
                k_offs = k_start + k_rel + tl.arange(0, BLOCK_K)
                k_mask = k_offs < k_end
                k_offs_64 = k_offs.to(tl.int64)

                x_ptrs = x_ptr + offs_m_64[:, None] * x_sm + k_offs_64[None, :]
                x_tile = tl.load(
                    x_ptrs,
                    mask=row_match[:, None] & k_mask[None, :],
                    other=0.0,
                )
                a_ptrs = a_base + r_offs_64[:, None] * a_sr + k_offs_64[None, :]
                a_tile = tl.load(
                    a_ptrs,
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                dot_acc = tl.dot(
                    x_tile,
                    tl.trans(a_tile),
                    acc=dot_acc,
                    out_dtype=tl.float32,
                    allow_tf32=False,
                )
            acc = tl.where(row_match[:, None], dot_acc, acc)
            rem = rem & (lora_ids != cur_id)
        tl.store(partial_ptrs, acc, mask=partial_mask)


# ---------------------------------------------------------------------------
# Stage 2: Zero-atomic SM120 expand + fused SPLIT_K reduction (1..4 slices)
# ---------------------------------------------------------------------------
@_triton_jit
def _sm120_lora_expand_kernel(
    partial_ptr,
    partial_sk,
    partial_ss,
    partial_sm,
    y_ptr,
    y_sm,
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
    token_lora_ptr,
    token_lora_s0,
    M,
    R,
    num_loras,
    scale,
    NUM_SLICES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
):
    """Stage 2 multi-slice LoRA expand with fused ``SPLIT_K`` reduction and scaling.

    Reduces ``mid[s, m, r] = (sum_{sk} partial[sk, s, m, r]) * scale`` in
    ``fp32`` registers, casts to ``B.dtype``, and computes
    ``y[m, off_s + n] (+)= mid[s, m] @ B[s, lid, 0].T``.

    Grid: ``(cdiv(M, BLOCK_M), num_slices, cdiv(max_slice_n, BLOCK_N))``.
    NO ``max_loras`` grid axis, NO ``atomic_add``. Supports ``y`` in ``bf16``,
    ``fp16``, or ``fp32``.
    """
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_n = tl.program_id(2)

    if NUM_SLICES == 1:
        b_ptr = b0_ptr
        b_s0 = b0_s0
        b_sn = b0_sn
        cur_n = n0
        cur_off = off0
    elif NUM_SLICES == 2:
        if pid_s == 0:
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        else:
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
    elif NUM_SLICES == 3:
        if pid_s == 0:
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        elif pid_s == 1:
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
        else:
            b_ptr = b2_ptr
            b_s0 = b2_s0
            b_sn = b2_sn
            cur_n = n2
            cur_off = off2
    else:
        if pid_s == 0:
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        elif pid_s == 1:
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
        elif pid_s == 2:
            b_ptr = b2_ptr
            b_s0 = b2_s0
            b_sn = b2_sn
            cur_n = n2
            cur_off = off2
        else:
            b_ptr = b3_ptr
            b_s0 = b3_s0
            b_sn = b3_sn
            cur_n = n3
            cur_off = off3

    n_start = pid_n * BLOCK_N
    if n_start >= cur_n:
        return

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m_64 = offs_m.to(tl.int64)

    raw_ids_64 = tl.load(
        token_lora_ptr + offs_m_64 * token_lora_s0,
        mask=m_mask,
        other=-1,
    ).to(tl.int64)
    in_bounds = m_mask & (raw_ids_64 >= 0) & (raw_ids_64 < num_loras)
    lora_ids = tl.where(in_bounds, raw_ids_64.to(tl.int32), -1)

    min_id = tl.min(tl.where(m_mask, lora_ids, 2147483647), axis=0)
    max_id = tl.max(tl.where(m_mask, lora_ids, -2147483647), axis=0)

    n_offs = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < cur_n
    n_offs_64 = n_offs.to(tl.int64)

    y_ptrs = (
        y_ptr
        + offs_m_64[:, None] * y_sm
        + (cur_off + n_offs_64[None, :])
    )
    out_mask = m_mask[:, None] & n_mask[None, :]

    # Fast path 1: all rows inactive -> instant return on ADD_INPUTS (zero memory ops)
    # or single coalesced zero store when ADD_INPUTS=False.
    if max_id < 0:
        if ADD_INPUTS:
            return
        tl.store(
            y_ptrs,
            tl.zeros((BLOCK_M, BLOCK_N), dtype=y_ptr.dtype.element_ty),
            mask=out_mask,
        )
        return

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    r_offs_64 = r_offs.to(tl.int64)

    partial_base = (
        partial_ptr
        + pid_s.to(tl.int64) * partial_ss
        + offs_m_64[:, None] * partial_sm
        + r_offs_64[None, :]
    )
    mid_mask = (m_mask & (lora_ids >= 0))[:, None] & r_mask[None, :]

    if SPLIT_K == 1:
        mid_acc = tl.load(
            partial_base,
            mask=mid_mask,
            other=0.0,
        )
    else:
        mid_acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            mid_acc += tl.load(
                partial_base + sk * partial_sk,
                mask=mid_mask,
                other=0.0,
            )

    mid_tile = (mid_acc * scale).to(b_ptr.dtype.element_ty)

    if (min_id == max_id) & (min_id >= 0):
        # Fast path 2: uniform active LoRA across tile -> single B load + single tl.dot.
        b_base = b_ptr + min_id.to(tl.int64) * b_s0
        b_ptrs = b_base + n_offs_64[:, None] * b_sn + r_offs_64[None, :]
        b_tile = tl.load(
            b_ptrs,
            mask=n_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        delta = tl.dot(
            mid_tile,
            tl.trans(b_tile),
            out_dtype=tl.float32,
            allow_tf32=False,
        )
    else:
        # Mixed-LoRA path: 1 Tensor-Core tl.dot per unique active LoRA in tile.
        delta = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        rem = m_mask & (lora_ids >= 0)
        while tl.max(rem.to(tl.int32), axis=0) > 0:
            cur_id = tl.min(tl.where(rem, lora_ids, 2147483647), axis=0)
            row_match = rem & (lora_ids == cur_id)
            b_base = b_ptr + cur_id.to(tl.int64) * b_s0
            b_ptrs = b_base + n_offs_64[:, None] * b_sn + r_offs_64[None, :]
            b_tile = tl.load(
                b_ptrs,
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            cur_delta = tl.dot(
                mid_tile,
                tl.trans(b_tile),
                out_dtype=tl.float32,
                allow_tf32=False,
            )
            delta = tl.where(row_match[:, None], cur_delta, delta)
            rem = rem & (lora_ids != cur_id)

    if ADD_INPUTS:
        write_mask = (m_mask & (lora_ids >= 0))[:, None] & n_mask[None, :]
        y_prev = tl.load(y_ptrs, mask=write_mask, other=0.0).to(tl.float32)
        out = (y_prev + delta).to(y_ptr.dtype.element_ty)
        tl.store(y_ptrs, out, mask=write_mask)
    else:
        out = delta.to(y_ptr.dtype.element_ty)
        tl.store(y_ptrs, out, mask=out_mask)


# ---------------------------------------------------------------------------
# LoRA-sorted 2-stage kernels (SUFFIX_SM120_LORA_SORTED=1):
# Group BLOCK_M=16 tiles via vLLM's pre-computed token_indices_sorted_by_lora_ids
# so interior adapter tiles hit Fast Path 2 (1 A/B load + 1 tl.dot) and base
# tiles hit Fast Path 1 (instant exit), cutting mixed-LoRA weight reads 2.2-3.5x.
# ---------------------------------------------------------------------------
@_triton_jit
def _sm120_lora_shrink_sorted_kernel(
    x_ptr,
    x_sm,
    partial_ptr,
    partial_sk,
    partial_ss,
    partial_sm,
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
    token_lora_ptr,
    token_lora_s0,
    sorted_idx_ptr,
    sorted_idx_s0,
    M,
    K,
    R,
    num_loras,
    k_per_split,
    NUM_SLICES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Stage 1 LoRA-sorted lock-free SPLIT_K shrink.

    Reads rows ``tok_idx = sorted_idx[pos]`` from ``x`` (coalesced along ``K``)
    and stores ``partial[sk, s, pos, r]`` in contiguous sorted position order.
    Sentinel/out-of-range ``sorted_idx`` entries (``< 0`` or ``>= M``) are
    treated as inactive (``lora_id = -1``) and deterministically store ``0.0``.
    """
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)

    if NUM_SLICES == 1:
        a_ptr = a0_ptr
        a_s0 = a0_s0
        a_sr = a0_sr
    elif NUM_SLICES == 2:
        if pid_s == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
        else:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
    elif NUM_SLICES == 3:
        if pid_s == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
        elif pid_s == 1:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
        else:
            a_ptr = a2_ptr
            a_s0 = a2_s0
            a_sr = a2_sr
    else:
        if pid_s == 0:
            a_ptr = a0_ptr
            a_s0 = a0_s0
            a_sr = a0_sr
        elif pid_s == 1:
            a_ptr = a1_ptr
            a_s0 = a1_s0
            a_sr = a1_sr
        elif pid_s == 2:
            a_ptr = a2_ptr
            a_s0 = a2_s0
            a_sr = a2_sr
        else:
            a_ptr = a3_ptr
            a_s0 = a3_s0
            a_sr = a3_sr

    pos = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pos_mask = pos < M
    pos_64 = pos.to(tl.int64)

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    r_offs_64 = r_offs.to(tl.int64)

    if SPLIT_K == 1:
        partial_ptrs = (
            partial_ptr
            + pid_s.to(tl.int64) * partial_ss
            + pos_64[:, None] * partial_sm
            + r_offs_64[None, :]
        )
        k_start = 0
        k_end = K
    else:
        pid_k = tl.program_id(2)
        partial_ptrs = (
            partial_ptr
            + pid_k.to(tl.int64) * partial_sk
            + pid_s.to(tl.int64) * partial_ss
            + pos_64[:, None] * partial_sm
            + r_offs_64[None, :]
        )
        k_start = pid_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K)

    partial_mask = pos_mask[:, None] & r_mask[None, :]

    if SPLIT_K > 1:
        if k_start >= K:
            tl.store(
                partial_ptrs,
                tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32),
                mask=partial_mask,
            )
            return

    raw_tok_64 = tl.load(
        sorted_idx_ptr + pos_64 * sorted_idx_s0,
        mask=pos_mask,
        other=-1,
    ).to(tl.int64)
    tok_valid = pos_mask & (raw_tok_64 >= 0) & (raw_tok_64 < M)
    tok_64 = tl.where(tok_valid, raw_tok_64, 0)

    raw_ids_64 = tl.load(
        token_lora_ptr + tok_64 * token_lora_s0,
        mask=tok_valid,
        other=-1,
    ).to(tl.int64)
    in_bounds = tok_valid & (raw_ids_64 >= 0) & (raw_ids_64 < num_loras)
    lora_ids = tl.where(in_bounds, raw_ids_64.to(tl.int32), -1)

    min_id = tl.min(tl.where(pos_mask, lora_ids, 2147483647), axis=0)
    max_id = tl.max(tl.where(pos_mask, lora_ids, -2147483647), axis=0)

    k_len = k_end - k_start

    if max_id < 0:
        tl.store(
            partial_ptrs,
            tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32),
            mask=partial_mask,
        )
    elif (min_id == max_id) & (min_id >= 0):
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        a_base = a_ptr + min_id.to(tl.int64) * a_s0
        for k_rel in range(0, k_len, BLOCK_K):
            k_offs = k_start + k_rel + tl.arange(0, BLOCK_K)
            k_mask = k_offs < k_end
            k_offs_64 = k_offs.to(tl.int64)

            x_ptrs = x_ptr + tok_64[:, None] * x_sm + k_offs_64[None, :]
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
            acc = tl.dot(
                x_tile,
                tl.trans(a_tile),
                acc=acc,
                out_dtype=tl.float32,
                allow_tf32=False,
            )
        tl.store(partial_ptrs, acc, mask=partial_mask)
    else:
        acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        rem = tok_valid & (lora_ids >= 0)
        while tl.max(rem.to(tl.int32), axis=0) > 0:
            cur_id = tl.min(tl.where(rem, lora_ids, 2147483647), axis=0)
            row_match = rem & (lora_ids == cur_id)
            a_base = a_ptr + cur_id.to(tl.int64) * a_s0

            dot_acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            for k_rel in range(0, k_len, BLOCK_K):
                k_offs = k_start + k_rel + tl.arange(0, BLOCK_K)
                k_mask = k_offs < k_end
                k_offs_64 = k_offs.to(tl.int64)

                x_ptrs = x_ptr + tok_64[:, None] * x_sm + k_offs_64[None, :]
                x_tile = tl.load(
                    x_ptrs,
                    mask=row_match[:, None] & k_mask[None, :],
                    other=0.0,
                )
                a_ptrs = a_base + r_offs_64[:, None] * a_sr + k_offs_64[None, :]
                a_tile = tl.load(
                    a_ptrs,
                    mask=r_mask[:, None] & k_mask[None, :],
                    other=0.0,
                )
                dot_acc = tl.dot(
                    x_tile,
                    tl.trans(a_tile),
                    acc=dot_acc,
                    out_dtype=tl.float32,
                    allow_tf32=False,
                )
            acc = tl.where(row_match[:, None], dot_acc, acc)
            rem = rem & (lora_ids != cur_id)
        tl.store(partial_ptrs, acc, mask=partial_mask)


@_triton_jit
def _sm120_lora_expand_sorted_kernel(
    partial_ptr,
    partial_sk,
    partial_ss,
    partial_sm,
    y_ptr,
    y_sm,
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
    token_lora_ptr,
    token_lora_s0,
    sorted_idx_ptr,
    sorted_idx_s0,
    M,
    R,
    num_loras,
    scale,
    NUM_SLICES: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ADD_INPUTS: tl.constexpr,
):
    """Stage 2 LoRA-sorted expand with fused SPLIT_K reduction and scaling.

    Reads ``partial[sk, s, pos, r]`` in coalesced sorted order and adds/writes
    into ``y[tok_idx, off_s + n]`` where ``tok_idx = sorted_idx[pos]``.
    """
    pid_m = tl.program_id(0)
    pid_s = tl.program_id(1)
    pid_n = tl.program_id(2)

    if NUM_SLICES == 1:
        b_ptr = b0_ptr
        b_s0 = b0_s0
        b_sn = b0_sn
        cur_n = n0
        cur_off = off0
    elif NUM_SLICES == 2:
        if pid_s == 0:
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        else:
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
    elif NUM_SLICES == 3:
        if pid_s == 0:
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        elif pid_s == 1:
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
        else:
            b_ptr = b2_ptr
            b_s0 = b2_s0
            b_sn = b2_sn
            cur_n = n2
            cur_off = off2
    else:
        if pid_s == 0:
            b_ptr = b0_ptr
            b_s0 = b0_s0
            b_sn = b0_sn
            cur_n = n0
            cur_off = off0
        elif pid_s == 1:
            b_ptr = b1_ptr
            b_s0 = b1_s0
            b_sn = b1_sn
            cur_n = n1
            cur_off = off1
        elif pid_s == 2:
            b_ptr = b2_ptr
            b_s0 = b2_s0
            b_sn = b2_sn
            cur_n = n2
            cur_off = off2
        else:
            b_ptr = b3_ptr
            b_s0 = b3_s0
            b_sn = b3_sn
            cur_n = n3
            cur_off = off3

    n_start = pid_n * BLOCK_N
    if n_start >= cur_n:
        return

    pos = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    pos_mask = pos < M
    pos_64 = pos.to(tl.int64)

    raw_tok_64 = tl.load(
        sorted_idx_ptr + pos_64 * sorted_idx_s0,
        mask=pos_mask,
        other=-1,
    ).to(tl.int64)
    tok_valid = pos_mask & (raw_tok_64 >= 0) & (raw_tok_64 < M)
    tok_64 = tl.where(tok_valid, raw_tok_64, 0)

    raw_ids_64 = tl.load(
        token_lora_ptr + tok_64 * token_lora_s0,
        mask=tok_valid,
        other=-1,
    ).to(tl.int64)
    in_bounds = tok_valid & (raw_ids_64 >= 0) & (raw_ids_64 < num_loras)
    lora_ids = tl.where(in_bounds, raw_ids_64.to(tl.int32), -1)

    min_id = tl.min(tl.where(pos_mask, lora_ids, 2147483647), axis=0)
    max_id = tl.max(tl.where(pos_mask, lora_ids, -2147483647), axis=0)

    n_offs = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offs < cur_n
    n_offs_64 = n_offs.to(tl.int64)

    y_ptrs = (
        y_ptr
        + tok_64[:, None] * y_sm
        + (cur_off + n_offs_64[None, :])
    )
    out_mask = tok_valid[:, None] & n_mask[None, :]

    if max_id < 0:
        if ADD_INPUTS:
            return
        tl.store(
            y_ptrs,
            tl.zeros((BLOCK_M, BLOCK_N), dtype=y_ptr.dtype.element_ty),
            mask=out_mask,
        )
        return

    r_offs = tl.arange(0, BLOCK_R)
    r_mask = r_offs < R
    r_offs_64 = r_offs.to(tl.int64)

    partial_base = (
        partial_ptr
        + pid_s.to(tl.int64) * partial_ss
        + pos_64[:, None] * partial_sm
        + r_offs_64[None, :]
    )
    mid_mask = (tok_valid & (lora_ids >= 0))[:, None] & r_mask[None, :]

    if SPLIT_K == 1:
        mid_acc = tl.load(
            partial_base,
            mask=mid_mask,
            other=0.0,
        )
    else:
        mid_acc = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            mid_acc += tl.load(
                partial_base + sk * partial_sk,
                mask=mid_mask,
                other=0.0,
            )

    mid_tile = (mid_acc * scale).to(b_ptr.dtype.element_ty)

    if (min_id == max_id) & (min_id >= 0):
        b_base = b_ptr + min_id.to(tl.int64) * b_s0
        b_ptrs = b_base + n_offs_64[:, None] * b_sn + r_offs_64[None, :]
        b_tile = tl.load(
            b_ptrs,
            mask=n_mask[:, None] & r_mask[None, :],
            other=0.0,
        )
        delta = tl.dot(
            mid_tile,
            tl.trans(b_tile),
            out_dtype=tl.float32,
            allow_tf32=False,
        )
    else:
        delta = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        rem = tok_valid & (lora_ids >= 0)
        while tl.max(rem.to(tl.int32), axis=0) > 0:
            cur_id = tl.min(tl.where(rem, lora_ids, 2147483647), axis=0)
            row_match = rem & (lora_ids == cur_id)
            b_base = b_ptr + cur_id.to(tl.int64) * b_s0
            b_ptrs = b_base + n_offs_64[:, None] * b_sn + r_offs_64[None, :]
            b_tile = tl.load(
                b_ptrs,
                mask=n_mask[:, None] & r_mask[None, :],
                other=0.0,
            )
            cur_delta = tl.dot(
                mid_tile,
                tl.trans(b_tile),
                out_dtype=tl.float32,
                allow_tf32=False,
            )
            delta = tl.where(row_match[:, None], cur_delta, delta)
            rem = rem & (lora_ids != cur_id)

    if ADD_INPUTS:
        write_mask = (tok_valid & (lora_ids >= 0))[:, None] & n_mask[None, :]
        y_prev = tl.load(y_ptrs, mask=write_mask, other=0.0).to(tl.float32)
        out = (y_prev + delta).to(y_ptr.dtype.element_ty)
        tl.store(y_ptrs, out, mask=write_mask)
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
    token_lora_indices: torch.Tensor,
    *,
    offset_start: int = 0,
    add_inputs: bool = True,
    cast_intermediate_to_b_dtype: bool = True,
) -> torch.Tensor:
    """Exact pure-PyTorch reference matching the 2-stage SM120 LoRA kernels.

    Mutates ``y`` in place and returns ``y``. Handles:
      * ``num_slices in {1, 2, 3, 4}`` (or any positive number of slices)
      * uniform, all-inactive (``-1``), and mixed multi-LoRA batches via
        per-token ``token_lora_indices`` (clamping ``lora_id >= num_loras`` to
        ``-1``)
      * ``add_inputs=True`` (fp32 accumulate into ``y``, leaving inactive rows
        bitwise untouched) and ``add_inputs=False`` (overwrite ``y``, zeroing
        inactive rows)
      * ``y.dtype`` in ``{bf16, fp16, fp32}``, non-multiple slice widths
        ``N_s``, non-contiguous/zero-stride tensors, and arbitrary ``scale``.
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

    num_loras = int(lora_a_stacked[0].shape[0])
    max_rank = int(lora_a_stacked[0].shape[2])
    scale_f = float(scale)

    raw_ids = token_lora_indices[:m].to(torch.long)
    valid_mask = (raw_ids >= 0) & (raw_ids < num_loras)
    clamped_ids = torch.where(valid_mask, raw_ids, torch.full_like(raw_ids, -1))

    # Stage 1: mid[s, m, r] = (x[m] @ A[s, lid, 0].T) * scale (0 for inactive)
    mid = torch.zeros((num_slices, m, max_rank), dtype=torch.float32, device=x.device)
    unique_lids = torch.unique(clamped_ids).tolist()
    for lid in unique_lids:
        if lid < 0:
            continue
        rows = torch.nonzero(clamped_ids == lid, as_tuple=False).squeeze(-1)
        x_sel = x[rows].float()
        for s in range(num_slices):
            a_w = lora_a_stacked[s][lid, 0].float()  # [R, K]
            mid[s, rows] = (x_sel @ a_w.t()) * scale_f

    # Stage 2: expand into y
    col_off = int(offset_start)
    inactive_rows = torch.nonzero(clamped_ids < 0, as_tuple=False).squeeze(-1)
    for s in range(num_slices):
        n_s = int(output_slices[s])
        b_dtype = lora_b_stacked[s].dtype
        if not add_inputs and inactive_rows.numel() > 0:
            y[inactive_rows, col_off : col_off + n_s] = 0
        for lid in unique_lids:
            if lid < 0:
                continue
            rows = torch.nonzero(clamped_ids == lid, as_tuple=False).squeeze(-1)
            h = mid[s, rows]
            if cast_intermediate_to_b_dtype:
                h = h.to(b_dtype).float()
            b_w = lora_b_stacked[s][lid, 0, :n_s, :].float()  # [N_s, R]
            delta = h @ b_w.t()
            if add_inputs:
                prev = y[rows, col_off : col_off + n_s].float()
                y[rows, col_off : col_off + n_s] = (prev + delta).to(y.dtype)
            else:
                y[rows, col_off : col_off + n_s] = delta.to(y.dtype)
        col_off += n_s

    return y


# ---------------------------------------------------------------------------
# Eligibility validation and 2-stage Triton launcher
# ---------------------------------------------------------------------------
def _validate_fused_inputs(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: Sequence[torch.Tensor],
    lora_b_stacked: Sequence[torch.Tensor],
    output_slices: Sequence[int],
    offset_start: int,
    token_lora_indices: torch.Tensor,
    max_r: int,
) -> tuple[bool, str]:
    """Return ``(ok, reason)`` for 2-stage kernel eligibility (assuming ``0 < M <= max_m``)."""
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
    if y.dtype != dtype and y.dtype not in SUPPORTED_Y_EXTRA_DTYPES:
        return False, f"unsupported y dtype {y.dtype} for x dtype {dtype}"
    if y.device != x.device:
        return False, f"y device {y.device} != x device {x.device}"
    if y.stride(1) != 1 and int(y.shape[1]) > 1:
        return False, f"y inner stride {y.stride(1)} != 1"
    if m > 1 and y.stride(0) == 0:
        return False, "y has zero row stride with M > 1"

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
        if (k_a > 1 and a.stride(3) != 1) or (r_b > 1 and b.stride(3) != 1):
            return False, f"slice {s} non-unit inner stride (a={a.stride(3)}, b={b.stride(3)})"
        if num_loras is None:
            num_loras = nl_a
            max_rank = r_a
        else:
            if nl_a != num_loras:
                return False, f"slice {s} num_loras={nl_a} != {num_loras}"
            if r_a != max_rank:
                return False, f"slice {s} rank={r_a} != {max_rank}"

    if not isinstance(token_lora_indices, torch.Tensor):
        return False, "token_lora_indices is not a Tensor"
    if token_lora_indices.ndim != 1 or token_lora_indices.device != x.device:
        return False, f"token_lora_indices must be 1D on {x.device}"
    if token_lora_indices.dtype not in SUPPORTED_TOKEN_LORA_DTYPES:
        return False, f"token_lora_indices dtype {token_lora_indices.dtype} not in {SUPPORTED_TOKEN_LORA_DTYPES}"
    if int(token_lora_indices.numel()) < m:
        return False, f"token_lora_indices len {token_lora_indices.numel()} < M={m}"

    return True, ""


def _validate_sorted_indices(
    sorted_token_indices: torch.Tensor,
    m: int,
    device: torch.device,
) -> tuple[bool, str]:
    if not isinstance(sorted_token_indices, torch.Tensor):
        return False, "sorted_token_indices is not a Tensor"
    if sorted_token_indices.ndim != 1 or sorted_token_indices.device != device:
        return False, f"sorted_token_indices must be 1D on {device}"
    if sorted_token_indices.dtype not in SUPPORTED_TOKEN_LORA_DTYPES:
        return False, (
            f"sorted_token_indices dtype {sorted_token_indices.dtype} "
            f"not in {SUPPORTED_TOKEN_LORA_DTYPES}"
        )
    if int(sorted_token_indices.numel()) < m:
        return False, f"sorted_token_indices len {sorted_token_indices.numel()} < M={m}"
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
    token_lora_indices: torch.Tensor,
    sorted_token_indices: torch.Tensor | None = None,
) -> None:
    """Launch 2-stage SM120 shrink + expand Triton kernels (zero FillFunctor, zero atomics)."""
    if not _HAS_TRITON:
        raise RuntimeError(f"{TAG} Triton is not installed on CUDA SM120")
    dev_idx = x.device.index if x.device.type == "cuda" else None
    if dev_idx is None or dev_idx not in _SM120_VERIFIED_DEVICES:
        cap = torch.cuda.get_device_capability(x.device)
        if cap[0] != 12:
            raise RuntimeError(f"{TAG} requires SM120 GPU, got capability {cap}")
        if dev_idx is not None:
            _SM120_VERIFIED_DEVICES.add(dev_idx)

    if x.stride(1) != 1:
        x = x.contiguous()

    m, k = int(x.shape[0]), int(x.shape[1])
    num_slices = len(lora_a_stacked)
    num_loras = int(lora_a_stacked[0].shape[0])
    max_rank = int(lora_a_stacked[0].shape[2])
    block_r = compute_block_r(max_rank)
    max_slice_n = max(int(n) for n in output_slices)

    split_k = compute_split_k(m, k, num_slices, block_m=BLOCK_M, block_k=BLOCK_K)
    k_per_split = compute_k_per_split(k, split_k, block_k=BLOCK_K)
    shrink_grid = compute_shrink_grid(m, num_slices, split_k=split_k)
    expand_grid = compute_expand_grid(m, max_slice_n, num_slices)

    # Uninitialized partial buffer: NO torch.zeros -> ZERO FillFunctor<float>!
    # Stage 1 deterministically writes every valid (sk, slice, m, r) entry.
    partial = torch.empty(
        (split_k, num_slices, m, max_rank),
        dtype=torch.float32,
        device=x.device,
    )

    # Pad unused slice arguments up to 4 with slice-0 pointers (never dereferenced).
    a_list = [lora_a_stacked[i] if i < num_slices else lora_a_stacked[0] for i in range(4)]
    b_list = [lora_b_stacked[i] if i < num_slices else lora_b_stacked[0] for i in range(4)]
    n_list = [int(output_slices[i]) if i < num_slices else 0 for i in range(4)]
    off_list = [0, 0, 0, 0]
    running = int(offset_start)
    for i in range(num_slices):
        off_list[i] = running
        running += int(output_slices[i])

    tok_s0 = int(token_lora_indices.stride(0))
    use_sorted = sorted_token_indices is not None and bool(add_inputs)

    if use_sorted:
        assert sorted_token_indices is not None
        sort_s0 = int(sorted_token_indices.stride(0))
        _sm120_lora_shrink_sorted_kernel[shrink_grid](
            x,
            x.stride(0),
            partial,
            partial.stride(0),
            partial.stride(1),
            partial.stride(2),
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
            token_lora_indices,
            tok_s0,
            sorted_token_indices,
            sort_s0,
            m,
            k,
            max_rank,
            num_loras,
            k_per_split,
            NUM_SLICES=num_slices,
            SPLIT_K=split_k,
            BLOCK_M=BLOCK_M,
            BLOCK_R=block_r,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2,
        )

        _sm120_lora_expand_sorted_kernel[expand_grid](
            partial,
            partial.stride(0),
            partial.stride(1),
            partial.stride(2),
            y,
            y.stride(0),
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
            token_lora_indices,
            tok_s0,
            sorted_token_indices,
            sort_s0,
            m,
            max_rank,
            num_loras,
            float(scale),
            NUM_SLICES=num_slices,
            SPLIT_K=split_k,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_R=block_r,
            ADD_INPUTS=True,
            num_warps=4,
            num_stages=2,
        )
    else:
        _sm120_lora_shrink_kernel[shrink_grid](
            x,
            x.stride(0),
            partial,
            partial.stride(0),
            partial.stride(1),
            partial.stride(2),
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
            token_lora_indices,
            tok_s0,
            m,
            k,
            max_rank,
            num_loras,
            k_per_split,
            NUM_SLICES=num_slices,
            SPLIT_K=split_k,
            BLOCK_M=BLOCK_M,
            BLOCK_R=block_r,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2,
        )

        _sm120_lora_expand_kernel[expand_grid](
            partial,
            partial.stride(0),
            partial.stride(1),
            partial.stride(2),
            y,
            y.stride(0),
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
            token_lora_indices,
            tok_s0,
            m,
            max_rank,
            num_loras,
            float(scale),
            NUM_SLICES=num_slices,
            SPLIT_K=split_k,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_R=block_r,
            ADD_INPUTS=bool(add_inputs),
            num_warps=4,
            num_stages=2,
        )

    if not _STATE["launch_logged"] and not torch.cuda.is_current_stream_capturing():
        _STATE["launch_logged"] = True
        _log(
            f"ACTIVE first 2-stage launch: M={m} K={k} R={max_rank} "
            f"num_loras={num_loras} y_dtype={y.dtype} "
            f"slices={tuple(int(n) for n in output_slices)} "
            f"split_k={split_k} k_per_split={k_per_split} "
            f"shrink_grid={shrink_grid} expand_grid={expand_grid} "
            f"block_r={block_r} add_inputs={add_inputs} sorted={use_sorted}"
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
    token_lora_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    max_m: int,
    max_r: int,
    punica_handle: int,
) -> None:
    """Dynamo-opaque SM120 2-stage LoRA op implementation.

    Branches on ``0 < M <= max_m`` at runtime (never frozen by Dynamo tracing):
      * ``M == 0`` -> no-op
      * ``M > max_m`` -> clean delegation to original ``add_lora_linear``
      * ``0 < M <= max_m`` with unsupported dtype/rank/layout -> log once and
        delegate cleanly to original ``add_lora_linear``
      * ``0 < M <= max_m`` and eligible -> 2-stage SM120 Triton kernels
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
        token_lora_indices,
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
            token_lora_indices,
        )
    else:
        _lora_fused_reference(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            token_lora_indices,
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
    token_lora_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    max_m: int,
    max_r: int,
    punica_handle: int,
) -> None:
    return None


def _sm120_lora_fused_sorted_op_impl(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: list[torch.Tensor],
    lora_b_stacked: list[torch.Tensor],
    scale: float,
    output_slices: list[int],
    offset_start: int,
    add_inputs: bool,
    token_lora_indices: torch.Tensor,
    sorted_token_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    max_m: int,
    max_r: int,
    punica_handle: int,
) -> None:
    """Dynamo-opaque SM120 LoRA-sorted 2-stage op implementation."""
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
        token_lora_indices,
        max_r,
    )
    if ok and add_inputs:
        ok, reason = _validate_sorted_indices(sorted_token_indices, m, x.device)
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
            token_lora_indices,
            sorted_token_indices=sorted_token_indices if add_inputs else None,
        )
    else:
        _lora_fused_reference(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            token_lora_indices,
            offset_start=offset_start,
            add_inputs=add_inputs,
        )


def _sm120_lora_fused_sorted_op_fake(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: list[torch.Tensor],
    lora_b_stacked: list[torch.Tensor],
    scale: float,
    output_slices: list[int],
    offset_start: int,
    add_inputs: bool,
    token_lora_indices: torch.Tensor,
    sorted_token_indices: torch.Tensor,
    no_lora_flag_cpu: torch.Tensor,
    max_m: int,
    max_r: int,
    punica_handle: int,
) -> None:
    return None


def _ensure_sorted_custom_op():
    """Register ``torch.ops.vllm.suffix_sm120_lora_fused_sorted`` (idempotent)."""
    if _STATE["sorted_op_registered"]:
        return getattr(getattr(torch.ops, "vllm", None), OP_NAME_SORTED, None)
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except Exception:
        return None

    def _impl(
        y,
        x,
        lora_a_stacked,
        lora_b_stacked,
        scale,
        output_slices,
        offset_start,
        add_inputs,
        token_lora_indices,
        sorted_token_indices,
        no_lora_flag_cpu,
        max_m,
        max_r,
        punica_handle,
    ):
        _sm120_lora_fused_sorted_op_impl(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            offset_start,
            add_inputs,
            token_lora_indices,
            sorted_token_indices,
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
        token_lora_indices,
        sorted_token_indices,
        no_lora_flag_cpu,
        max_m,
        max_r,
        punica_handle,
    ):
        return _sm120_lora_fused_sorted_op_fake(
            y,
            x,
            lora_a_stacked,
            lora_b_stacked,
            scale,
            output_slices,
            offset_start,
            add_inputs,
            token_lora_indices,
            sorted_token_indices,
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
        "token_lora_indices": torch.Tensor,
        "sorted_token_indices": torch.Tensor,
        "no_lora_flag_cpu": torch.Tensor,
        "max_m": int,
        "max_r": int,
        "punica_handle": int,
        "return": None,
    }
    _impl.__annotations__ = dict(sig)
    _fake.__annotations__ = dict(sig)

    direct_register_custom_op(
        op_name=OP_NAME_SORTED,
        op_func=_impl,
        mutates_args=["y"],
        fake_impl=_fake,
    )
    _STATE["sorted_op_registered"] = True
    return getattr(torch.ops.vllm, OP_NAME_SORTED)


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
        token_lora_indices,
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
            token_lora_indices,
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
        token_lora_indices,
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
            token_lora_indices,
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
        "token_lora_indices": torch.Tensor,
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
        for meth_name in (
            "__init__",
            "update_metadata",
            "update_base_metadata",
            "_update_base_metadata",
            "add_lora_linear",
        ):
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
    has_token_lora = any(
        a in ref_names for a in (*_DIRECT_TOKEN_LORA_ATTRS, *_META_TOKEN_LORA_ATTRS)
    )
    if not (has_token_meta or has_token_lora):
        msg = (
            f"anchor drift: {TARGET_CLASS} exposes neither token_mapping_meta nor "
            f"per-token LoRA indices ({_DIRECT_TOKEN_LORA_ATTRS + _META_TOKEN_LORA_ATTRS})"
        )
        _log(f"FAIL: {msg}")
        raise RuntimeError(f"{TAG} {msg}")

    return cls, orig


def _extract_sorted_token_indices(punica: Any) -> torch.Tensor:
    """Extract ``token_indices_sorted_by_lora_ids`` from ``PunicaWrapperGPU``.

    Fails closed loudly on anchor drift when ``SUFFIX_SM120_LORA_SORTED=1``.
    """
    meta = getattr(punica, "token_mapping_meta", None)
    if meta is not None:
        for attr in _META_SORTED_TOKEN_ATTRS:
            val = getattr(meta, attr, None)
            if isinstance(val, torch.Tensor):
                return val
    for attr in _DIRECT_SORTED_TOKEN_ATTRS:
        val = getattr(punica, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    msg = (
        f"anchor drift: {SORTED_ENV}=1 requires token_indices_sorted_by_lora_ids "
        f"(checked token_mapping_meta.{_META_SORTED_TOKEN_ATTRS} and "
        f"{TARGET_CLASS}.{_DIRECT_SORTED_TOKEN_ATTRS})"
    )
    _log(f"FAIL: {msg}")
    raise RuntimeError(f"{TAG} {msg}")


def _extract_lora_meta(punica: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract ``(token_lora_indices, no_lora_flag_cpu)`` from a
    ``PunicaWrapperGPU`` instance. Fails closed loudly on drift."""
    token_lora: torch.Tensor | None = None
    for attr in _DIRECT_TOKEN_LORA_ATTRS:
        val = getattr(punica, attr, None)
        if isinstance(val, torch.Tensor):
            token_lora = val
            break

    meta = getattr(punica, "token_mapping_meta", None)
    if token_lora is None and meta is not None:
        for attr in _META_TOKEN_LORA_ATTRS:
            val = getattr(meta, attr, None)
            if isinstance(val, torch.Tensor):
                token_lora = val
                break

    if token_lora is None:
        msg = (
            f"anchor drift: {TARGET_CLASS} missing required per-token LoRA Tensor "
            f"(checked {TARGET_CLASS}.{_DIRECT_TOKEN_LORA_ATTRS} and "
            f"token_mapping_meta.{_META_TOKEN_LORA_ATTRS})"
        )
        _log(f"FAIL: {msg}")
        raise RuntimeError(f"{TAG} {msg}")

    no_lora_flag = None
    if meta is not None:
        cand = getattr(meta, "no_lora_flag_cpu", None)
        if isinstance(cand, torch.Tensor):
            no_lora_flag = cand
    if no_lora_flag is None:
        cand = getattr(punica, "no_lora_flag_cpu", None)
        if isinstance(cand, torch.Tensor):
            no_lora_flag = cand
    if no_lora_flag is None:
        no_lora_flag = _FALSE_CPU_FLAG

    return token_lora, no_lora_flag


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
    use_sorted = is_sorted_enabled()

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
    sorted_custom_op = _ensure_sorted_custom_op() if use_sorted else None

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

        lora_config = getattr(self, "lora_config", None)
        if getattr(lora_config, "fully_sharded_loras", False):
            if not _STATE["fully_sharded_logged"]:
                _STATE["fully_sharded_logged"] = True
                _log(
                    "WARNING: sm120_lora_fused: INERT under "
                    "lora_fully_sharded=true because vLLM bypasses "
                    "add_lora_linear (sharded LoRA layers call "
                    "add_shrink/add_expand directly); delegating to original "
                    "add_lora_linear"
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

        token_lora_indices, no_lora_flag_cpu = _extract_lora_meta(self)

        handle = _register_punica_instance(self, orig_add_lora_linear)
        if use_sorted and add_inputs:
            sorted_token_indices = _extract_sorted_token_indices(self)
            op = (
                sorted_custom_op
                if sorted_custom_op is not None
                else _sm120_lora_fused_sorted_op_impl
            )
            op(
                y,
                x,
                list(lora_a_stacked),
                list(lora_b_stacked),
                float(scale),
                [int(n) for n in output_slices],
                offset_start,
                add_inputs,
                token_lora_indices,
                sorted_token_indices,
                no_lora_flag_cpu,
                max_m,
                max_r,
                handle,
            )
            return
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
            token_lora_indices,
            no_lora_flag_cpu,
            max_m,
            max_r,
            handle,
        )

    cls.add_lora_linear = _fused_add_lora_linear
    cls._suffix_sm120_lora_fused_patched = True
    cls._suffix_sm120_lora_fused_orig = orig_add_lora_linear

    _STATE["patched"] = True
    _STATE["sorted_enabled"] = use_sorted
    _STATE["max_m"] = max_m
    _STATE["max_r"] = max_r
    _STATE["orig_add_lora_linear"] = orig_add_lora_linear
    _log(
        f"ACTIVE: wrapped {TARGET_CLASS}.add_lora_linear "
        f"(2-stage, max_m={max_m}, max_r={max_r}, slices={SUPPORTED_SLICES}, "
        f"sorted={'on' if use_sorted else 'off'}, "
        f"custom_op={'vllm.' + (OP_NAME_SORTED if use_sorted else OP_NAME) if custom_op is not None else 'direct'})"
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
