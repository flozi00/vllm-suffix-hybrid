# SPDX-License-Identifier: Apache-2.0
"""Native H=4, D=128 DSA lightning indexer logits for Mistral Large 5 (nemochonk-v8) on SM120.

MistralLarge5 has ``index_n_heads=4``, ``index_head_dim=128``. Stock vLLM pads
H=4 -> H=32 inside ``nemochonk_vllm.model.indexer._padded_indexer_num_heads``
because DeepGEMM's MQA-logits kernels only instantiate H in {32, 64} — an 8x
zero-padding tax on Q quantization, weight scaling, and tensor-core MMA.

With MTP-3 (G=4 decode rows per request), packing G x H = 4 x 4 = 16 rows into
one [16, 128] FP8 tile fills SM120's native ``m16n8k32`` FP8 MMA tile with ZERO
padding waste while sharing a single K-cache HBM read across all 4 MTP rows of
the request. For non-spec decode (G=1) and contiguous prefill, we provide
matching H=4 native Triton paths with zero global Q/W padding.

Gate: ``SUFFIX_ML5_INDEXER=1`` (default OFF).
Contract (K1):
  * ``H == 4``, ``D == 128`` (fail-closed loud on any other head count or dim).
  * Paged K-cache: ``uint8 [num_blocks, P, (1,) 132]`` split-page layout where
    each page of ``P`` tokens (default 64) stores ``P * 128`` ``float8_e4m3fn``
    bytes followed by ``P`` ``float32`` scales at arbitrary page stride
    ``S = stride(0)`` with ``S % 128 == 0`` (exact match to
    ``nemochonk_vllm.model.indexer._fp8_quant_and_cache_write``).
  * Logit math:
        logits[r, n] = sum_{h=0..3} relu(dot(q[r, h], k[n])) * w[r, h] * k_scale[n]
    written on ``0 <= n < min(context_lens[r], n_cols)`` (decode) or
    ``ks[r] <= n < ke[r]`` (prefill, compressed to ``n - ks[r]`` when requested).
"""
from __future__ import annotations

import os
import sys
from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only host (unit tests, AST inspection)
    triton = None
    tl = None


GATE = "SUFFIX_ML5_INDEXER"
MARKER = "[suffix ml5-indexer]"
N_HEADS = 4
HEAD_DIM = 128
GROUP_G = 4
GROUP_G5 = 5
GROUP_G2 = 2
SUPPORTED_GROUP_GS = (1, GROUP_G2, GROUP_G, GROUP_G5)
DEFAULT_PAGE_SIZE = 64
CACHE_ROW_BYTES = HEAD_DIM + 4  # 128 e4m3 bytes + 4 fp32 scale bytes = 132

_INSTALLED: dict[str, Any] = {"done": False, "orig_padded": None, "orig_init": None}


def is_active() -> bool:
    """True once ``install()`` has hooked MistralLarge5Indexer in this process."""
    return bool(_INSTALLED.get("done", False))


def _jit(fn=None, **kwargs):
    """Wrap as ``@triton.jit`` when Triton is installed; no-op on CPU test hosts."""
    if triton is not None:
        return triton.jit(fn, **kwargs) if fn is not None else triton.jit(**kwargs)
    if fn is not None:
        return fn
    return lambda f: f


def _log(msg: str) -> None:
    print(f"{MARKER} {msg}", file=sys.stderr, flush=True)


def gate_on() -> bool:
    return os.environ.get(GATE, "").strip() == "1"


def validate_contract(n_heads: int, head_dim: int, where: str = "ml5_dsa_indexer") -> None:
    """Fail closed loud on any head count != 4 or head dim != 128."""
    if n_heads != N_HEADS or head_dim != HEAD_DIM:
        raise ValueError(
            f"{MARKER} {where}: unsupported indexer shape H={n_heads}, D={head_dim} "
            f"(requires native H={N_HEADS}, D={HEAD_DIM}; refusing silent fallback)"
        )


def validate_paged_cache(kv_cache: torch.Tensor) -> tuple[torch.Tensor, int, int]:
    """Validate split-page ``[blocks, P, (1,) 132]`` uint8 K-cache.

    Returns ``(cache_3d, page_size, block_stride_bytes)``.
    """
    if kv_cache.dtype != torch.uint8:
        raise ValueError(
            f"{MARKER} paged kv_cache must be uint8, got {kv_cache.dtype}"
        )
    c = kv_cache.squeeze(2) if kv_cache.dim() == 4 else kv_cache
    if c.dim() != 3 or c.shape[2] != CACHE_ROW_BYTES:
        raise ValueError(
            f"{MARKER} paged kv_cache shape {tuple(kv_cache.shape)}: "
            f"expected [blocks, P, (1,) {CACHE_ROW_BYTES}]"
        )
    if c.stride(2) != 1 or c.stride(1) != CACHE_ROW_BYTES:
        raise ValueError(
            f"{MARKER} paged kv_cache inner strides {tuple(c.stride())} must be "
            f"contiguous within each page (stride1={CACHE_ROW_BYTES}, stride2=1)"
        )
    nb, page_size = int(c.shape[0]), int(c.shape[1])
    stride_bytes = int(c.stride(0))
    if nb < 1 or page_size < 1:
        raise ValueError(f"{MARKER} empty paged kv_cache {tuple(c.shape)}")
    if stride_bytes < page_size * CACHE_ROW_BYTES or stride_bytes % HEAD_DIM != 0:
        raise ValueError(
            f"{MARKER} paged kv_cache block stride {stride_bytes} must be >= "
            f"{page_size * CACHE_ROW_BYTES} and a multiple of {HEAD_DIM}"
        )
    return c, page_size, stride_bytes


def cache_views(
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    """Return ``(kv_fp8 [*, 128], ks_f32 [*], page_size, prow, sp)`` sharing storage.

    Token ``slot`` in physical page ``pg`` resides at:
      * FP8 key vector: ``kv_fp8[pg * prow + slot, :]``
      * FP32 key scale: ``ks_f32[pg * sp + page_size * 32 + slot]``
    """
    c, page_size, stride_bytes = validate_paged_cache(kv_cache)
    nb = int(c.shape[0])
    total_bytes = (nb - 1) * stride_bytes + page_size * CACHE_ROW_BYTES
    # Pad total_bytes to a multiple of 128 only if stride_bytes already covers it,
    # otherwise construct exact byte-span views matching the storage.
    flat_u8 = c.as_strided((total_bytes,), (1,))
    # Number of complete 128-byte rows covered by flat_u8 (all key rows lie in
    # [0, (nb-1)*stride_bytes + page_size*128) <= total_bytes).
    n_key_rows = total_bytes // HEAD_DIM
    kv_fp8 = flat_u8[: n_key_rows * HEAD_DIM].view(torch.float8_e4m3fn).view(-1, HEAD_DIM)
    ks_f32 = flat_u8[: (total_bytes // 4) * 4].view(torch.float32)
    return kv_fp8, ks_f32, page_size, stride_bytes // HEAD_DIM, stride_bytes // 4


# ---------------------------------------------------------------------------
# Triton FP8 kernels (native H=4, D=128)
# ---------------------------------------------------------------------------
@_jit
def _ml5_dsa_paged_g4_kernel(
    q_ptr,
    q_s0,
    q_s1,
    w_ptr,
    w_s0,
    w_s1,
    kv_ptr,
    ks_ptr,
    bt_ptr,
    bt_s0,
    bt_s1,
    cl_ptr,
    out_ptr,
    out_s0,
    out_s1,
    total_rows,
    n_cols,
    prow,
    sp,
    splits,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_TILES: tl.constexpr,
):
    """MTP-3 row-grouped paged decode kernel (G=4, H=4 -> 16 rows = m16n8k32).

    Each program (grp, split_id) packs 4 consecutive rows x 4 heads into one
    [16, 128] FP8 Q tile, sweeps its split of the group's union context window
    using ONE shared block-table row ``bt[grp, :]``, executes one native
    ``m16n8k32`` FP8 ``tl.dot`` per ``BLOCK_N`` KV tile, applies
    ``relu(dot) * w``, sums the 4 heads per row, multiplies by ``k_scale``,
    and stores only ``n < cl[r]``.
    """
    grp = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    r0 = grp * 4
    g_offs = tl.arange(0, 4).to(tl.int64)
    rr = r0 + g_offs
    row_valid = rr < total_rows

    cl_g = tl.load(cl_ptr + rr, mask=row_valid, other=0).to(tl.int64)
    cl_g = tl.minimum(tl.maximum(cl_g, 0), n_cols)
    hi = tl.max(cl_g, axis=0)

    tiles = (hi + PAGE - 1) // PAGE
    per = tl.maximum((tiles + splits - 1) // splits, MIN_TILES) * PAGE
    k0 = split_id * per
    k1 = tl.minimum(k0 + per, hi)
    if k0 >= k1:
        return

    # Pack G=4 rows x H=4 heads into M=16 for one native m16n8k32 FP8 MMA tile.
    m_offs = tl.arange(0, 16).to(tl.int64)
    d_offs = tl.arange(0, 128).to(tl.int64)
    m_row = r0 + (m_offs // 4)
    m_head = m_offs % 4
    m_valid = m_row < total_rows

    q_tile = tl.load(
        q_ptr + m_row[:, None] * q_s0 + m_head[:, None] * q_s1 + d_offs[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    w_tile = tl.load(
        w_ptr + m_row * w_s0 + m_head * w_s1,
        mask=m_valid,
        other=0.0,
    ).to(tl.float32)

    n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
    scale_base = PAGE * 32

    for n_base in range(k0, k1, BLOCK_N):
        n = n_base + n_offs
        n_live = n < k1
        pg = tl.load(
            bt_ptr + grp * bt_s0 + (n // PAGE) * bt_s1,
            mask=n_live,
            other=0,
        ).to(tl.int64)
        slot = n % PAGE

        k_tile = tl.load(
            kv_ptr + (pg * prow + slot)[:, None] * 128 + d_offs[None, :],
            mask=n_live[:, None],
            other=0.0,
        )
        ks_tile = tl.load(
            ks_ptr + pg * sp + scale_base + slot,
            mask=n_live,
            other=0.0,
        ).to(tl.float32)

        acc = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)  # [16, BLOCK_N]
        weighted = tl.maximum(acc, 0.0) * w_tile[:, None]
        row_logits = (
            tl.sum(tl.reshape(weighted, (4, 4, BLOCK_N)), axis=1) * ks_tile[None, :]
        )

        store_mask = row_valid[:, None] & (n[None, :] < cl_g[:, None])
        tl.store(
            out_ptr + rr[:, None] * out_s0 + n[None, :] * out_s1,
            row_logits,
            mask=store_mask,
        )


@_jit
def _ml5_dsa_paged_g5_kernel(
    q_ptr,
    q_s0,
    q_s1,
    w_ptr,
    w_s0,
    w_s1,
    kv_ptr,
    ks_ptr,
    bt_ptr,
    bt_s0,
    bt_s1,
    cl_ptr,
    out_ptr,
    out_s0,
    out_s1,
    total_rows,
    n_cols,
    prow,
    sp,
    splits,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_TILES: tl.constexpr,
):
    """MTP-4 row-grouped paged decode kernel (G=5, H=4 -> 20 active rows in M=32).

    Packs 5 consecutive MTP verify rows x 4 heads into the first 20 rows of one
    [32, 128] FP8 Q tile (2x native ``m16n8k32`` tiles, 12 zero-masked rows in
    registers, zero global padding), sharing ONE K-cache HBM sweep and ONE
    block-table row ``bt[grp, :]`` across all 5 rows of the request.
    """
    grp = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    r0 = grp * 5
    g_offs = tl.arange(0, 8).to(tl.int64)
    rr = r0 + g_offs
    row_valid = (g_offs < 5) & (rr < total_rows)

    cl_g = tl.load(cl_ptr + rr, mask=row_valid, other=0).to(tl.int64)
    cl_g = tl.minimum(tl.maximum(cl_g, 0), n_cols)
    hi = tl.max(cl_g, axis=0)

    tiles = (hi + PAGE - 1) // PAGE
    per = tl.maximum((tiles + splits - 1) // splits, MIN_TILES) * PAGE
    k0 = split_id * per
    k1 = tl.minimum(k0 + per, hi)
    if k0 >= k1:
        return

    # Pack G=5 rows x H=4 heads = 20 active rows into M=32 (8 virtual rows x 4 heads).
    m_offs = tl.arange(0, 32).to(tl.int64)
    d_offs = tl.arange(0, 128).to(tl.int64)
    m_g = m_offs // 4
    m_row = r0 + m_g
    m_head = m_offs % 4
    m_valid = (m_g < 5) & (m_row < total_rows)

    q_tile = tl.load(
        q_ptr + m_row[:, None] * q_s0 + m_head[:, None] * q_s1 + d_offs[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    w_tile = tl.load(
        w_ptr + m_row * w_s0 + m_head * w_s1,
        mask=m_valid,
        other=0.0,
    ).to(tl.float32)

    n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
    scale_base = PAGE * 32

    for n_base in range(k0, k1, BLOCK_N):
        n = n_base + n_offs
        n_live = n < k1
        pg = tl.load(
            bt_ptr + grp * bt_s0 + (n // PAGE) * bt_s1,
            mask=n_live,
            other=0,
        ).to(tl.int64)
        slot = n % PAGE

        k_tile = tl.load(
            kv_ptr + (pg * prow + slot)[:, None] * 128 + d_offs[None, :],
            mask=n_live[:, None],
            other=0.0,
        )
        ks_tile = tl.load(
            ks_ptr + pg * sp + scale_base + slot,
            mask=n_live,
            other=0.0,
        ).to(tl.float32)

        acc = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)  # [32, BLOCK_N]
        weighted = tl.maximum(acc, 0.0) * w_tile[:, None]
        row_logits = (
            tl.sum(tl.reshape(weighted, (8, 4, BLOCK_N)), axis=1) * ks_tile[None, :]
        )

        store_mask = row_valid[:, None] & (n[None, :] < cl_g[:, None])
        tl.store(
            out_ptr + rr[:, None] * out_s0 + n[None, :] * out_s1,
            row_logits,
            mask=store_mask,
        )


@_jit
def _ml5_dsa_paged_g2_kernel(
    q_ptr,
    q_s0,
    q_s1,
    w_ptr,
    w_s0,
    w_s1,
    kv_ptr,
    ks_ptr,
    bt_ptr,
    bt_s0,
    bt_s1,
    cl_ptr,
    out_ptr,
    out_s0,
    out_s1,
    total_rows,
    n_cols,
    prow,
    sp,
    splits,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_TILES: tl.constexpr,
):
    """MTP-1 row-grouped paged decode kernel (G=2, H=4 -> 8 active rows in M=16).

    Packs 2 consecutive rows x 4 heads into the first 8 rows of one [16, 128]
    FP8 Q tile, sharing ONE K-cache HBM read and ONE block-table row per request.
    """
    grp = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    r0 = grp * 2
    g_offs = tl.arange(0, 4).to(tl.int64)
    rr = r0 + g_offs
    row_valid = (g_offs < 2) & (rr < total_rows)

    cl_g = tl.load(cl_ptr + rr, mask=row_valid, other=0).to(tl.int64)
    cl_g = tl.minimum(tl.maximum(cl_g, 0), n_cols)
    hi = tl.max(cl_g, axis=0)

    tiles = (hi + PAGE - 1) // PAGE
    per = tl.maximum((tiles + splits - 1) // splits, MIN_TILES) * PAGE
    k0 = split_id * per
    k1 = tl.minimum(k0 + per, hi)
    if k0 >= k1:
        return

    m_offs = tl.arange(0, 16).to(tl.int64)
    d_offs = tl.arange(0, 128).to(tl.int64)
    m_g = m_offs // 4
    m_row = r0 + m_g
    m_head = m_offs % 4
    m_valid = (m_g < 2) & (m_row < total_rows)

    q_tile = tl.load(
        q_ptr + m_row[:, None] * q_s0 + m_head[:, None] * q_s1 + d_offs[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    w_tile = tl.load(
        w_ptr + m_row * w_s0 + m_head * w_s1,
        mask=m_valid,
        other=0.0,
    ).to(tl.float32)

    n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
    scale_base = PAGE * 32

    for n_base in range(k0, k1, BLOCK_N):
        n = n_base + n_offs
        n_live = n < k1
        pg = tl.load(
            bt_ptr + grp * bt_s0 + (n // PAGE) * bt_s1,
            mask=n_live,
            other=0,
        ).to(tl.int64)
        slot = n % PAGE

        k_tile = tl.load(
            kv_ptr + (pg * prow + slot)[:, None] * 128 + d_offs[None, :],
            mask=n_live[:, None],
            other=0.0,
        )
        ks_tile = tl.load(
            ks_ptr + pg * sp + scale_base + slot,
            mask=n_live,
            other=0.0,
        ).to(tl.float32)

        acc = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)  # [16, BLOCK_N]
        weighted = tl.maximum(acc, 0.0) * w_tile[:, None]
        row_logits = (
            tl.sum(tl.reshape(weighted, (4, 4, BLOCK_N)), axis=1) * ks_tile[None, :]
        )

        store_mask = row_valid[:, None] & (n[None, :] < cl_g[:, None])
        tl.store(
            out_ptr + rr[:, None] * out_s0 + n[None, :] * out_s1,
            row_logits,
            mask=store_mask,
        )


@_jit
def _ml5_dsa_paged_g1_kernel(
    q_ptr,
    q_s0,
    q_s1,
    w_ptr,
    w_s0,
    w_s1,
    kv_ptr,
    ks_ptr,
    bt_ptr,
    bt_s0,
    bt_s1,
    cl_ptr,
    out_ptr,
    out_s0,
    out_s1,
    n_cols,
    prow,
    sp,
    splits,
    PAGE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_TILES: tl.constexpr,
):
    """Single-row G=1 paged decode kernel for H=4, D=128.

    Loads only 4 heads from HBM (zero global padding) and zero-pads to 16 rows
    in registers to execute native ``m16n8k32`` FP8 tensor-core MMA.
    """
    row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    hi = tl.load(cl_ptr + row).to(tl.int64)
    hi = tl.minimum(tl.maximum(hi, 0), n_cols)

    tiles = (hi + PAGE - 1) // PAGE
    per = tl.maximum((tiles + splits - 1) // splits, MIN_TILES) * PAGE
    k0 = split_id * per
    k1 = tl.minimum(k0 + per, hi)
    if k0 >= k1:
        return

    m_offs = tl.arange(0, 16).to(tl.int64)
    d_offs = tl.arange(0, 128).to(tl.int64)
    h_valid = m_offs < 4

    q_tile = tl.load(
        q_ptr + row * q_s0 + m_offs[:, None] * q_s1 + d_offs[None, :],
        mask=h_valid[:, None],
        other=0.0,
    )
    w_tile = tl.load(
        w_ptr + row * w_s0 + m_offs * w_s1,
        mask=h_valid,
        other=0.0,
    ).to(tl.float32)

    n_offs = tl.arange(0, BLOCK_N).to(tl.int64)
    scale_base = PAGE * 32

    for n_base in range(k0, k1, BLOCK_N):
        n = n_base + n_offs
        n_live = n < k1
        pg = tl.load(
            bt_ptr + row * bt_s0 + (n // PAGE) * bt_s1,
            mask=n_live,
            other=0,
        ).to(tl.int64)
        slot = n % PAGE

        k_tile = tl.load(
            kv_ptr + (pg * prow + slot)[:, None] * 128 + d_offs[None, :],
            mask=n_live[:, None],
            other=0.0,
        )
        ks_tile = tl.load(
            ks_ptr + pg * sp + scale_base + slot,
            mask=n_live,
            other=0.0,
        ).to(tl.float32)

        acc = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)  # [16, BLOCK_N]
        lg = tl.sum(tl.maximum(acc, 0.0) * w_tile[:, None], axis=0) * ks_tile
        tl.store(out_ptr + row * out_s0 + n * out_s1, lg, mask=n_live)


@_jit
def _ml5_dsa_prefill_kernel(
    q_ptr,
    q_s0,
    q_s1,
    w_ptr,
    w_s0,
    w_s1,
    k_ptr,
    k_s0,
    ks_ptr,
    lo_ptr,
    hi_ptr,
    out_ptr,
    out_s0,
    out_s1,
    total_rows,
    num_k,
    out_width,
    splits,
    BLOCK_N: tl.constexpr,
    MIN_TILES: tl.constexpr,
    COMPRESSED: tl.constexpr,
):
    """Contiguous-K prefill kernel packing 4 query rows x 4 heads = 16 rows.

    Handles both multi-token prefill and single-row (M=1) prefill cleanly via
    ``r0 + g < total_rows`` masking.
    """
    grp = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    r0 = grp * 4
    g_offs = tl.arange(0, 4).to(tl.int64)
    rr = r0 + g_offs
    row_valid = rr < total_rows

    lo_g = tl.load(lo_ptr + rr, mask=row_valid, other=0).to(tl.int64)
    hi_g = tl.load(hi_ptr + rr, mask=row_valid, other=0).to(tl.int64)
    lo_g = tl.maximum(lo_g, 0)
    hi_g = tl.minimum(tl.maximum(hi_g, 0), num_k)

    empty = (~row_valid) | (hi_g <= lo_g)
    glo = tl.min(tl.where(empty, num_k, lo_g), axis=0)
    ghi = tl.max(tl.where(empty, 0, hi_g), axis=0)
    if glo >= ghi:
        return

    tiles = (ghi - glo + 63) // 64
    per = tl.maximum((tiles + splits - 1) // splits, MIN_TILES) * 64
    k0 = glo + split_id * per
    k1 = tl.minimum(k0 + per, ghi)
    if k0 >= k1:
        return

    m_offs = tl.arange(0, 16).to(tl.int64)
    d_offs = tl.arange(0, 128).to(tl.int64)
    m_row = r0 + (m_offs // 4)
    m_head = m_offs % 4
    m_valid = m_row < total_rows

    q_tile = tl.load(
        q_ptr + m_row[:, None] * q_s0 + m_head[:, None] * q_s1 + d_offs[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    w_tile = tl.load(
        w_ptr + m_row * w_s0 + m_head * w_s1,
        mask=m_valid,
        other=0.0,
    ).to(tl.float32)

    off_g = lo_g if COMPRESSED else tl.zeros((4,), dtype=tl.int64)
    n_offs = tl.arange(0, BLOCK_N).to(tl.int64)

    for n_base in range(k0, k1, BLOCK_N):
        n = n_base + n_offs
        n_live = n < k1
        k_tile = tl.load(
            k_ptr + n[:, None] * k_s0 + d_offs[None, :],
            mask=n_live[:, None],
            other=0.0,
        )
        ks_tile = tl.load(ks_ptr + n, mask=n_live, other=0.0).to(tl.float32)

        acc = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
        weighted = tl.maximum(acc, 0.0) * w_tile[:, None]
        row_logits = (
            tl.sum(tl.reshape(weighted, (4, 4, BLOCK_N)), axis=1) * ks_tile[None, :]
        )

        col = n[None, :] - off_g[:, None]
        store_mask = (
            row_valid[:, None]
            & (n[None, :] >= lo_g[:, None])
            & (n[None, :] < hi_g[:, None])
            & (col >= 0)
            & (col < out_width)
        )
        tl.store(
            out_ptr + rr[:, None] * out_s0 + col * out_s1,
            row_logits,
            mask=store_mask,
        )


# ---------------------------------------------------------------------------
# Host launchers (SM120 CUDA)
# ---------------------------------------------------------------------------
def _splits_for(units: int, cols: int, dev: torch.device, page_size: int = 64) -> int:
    n_sms = (
        torch.cuda.get_device_properties(dev).multi_processor_count
        if dev.type == "cuda"
        else 4
    )
    max_tiles = max(1, (cols + page_size - 1) // page_size)
    return max(1, min(max_tiles, max(1, (4 * n_sms) // max(1, units))))


def _require_triton_cuda(tensor: torch.Tensor, where: str) -> None:
    if triton is None:
        raise RuntimeError(f"{MARKER} {where}: Triton is not installed")
    if not tensor.is_cuda:
        raise RuntimeError(f"{MARKER} {where}: requires CUDA tensors, got {tensor.device}")
    cap = torch.cuda.get_device_capability(tensor.device)
    if cap[0] != 12:
        raise RuntimeError(
            f"{MARKER} {where}: requires SM120 GPU, got capability {cap}"
        )


def _select_paged_group_size(
    q_dim: int, q_shape: tuple[int, ...], bt_rows: int
) -> tuple[int, int]:
    """Return ``(active_group_g, next_n)`` for paged decode dispatch.

    ``active_group_g`` is one of ``{4, 5, 2, 1}`` (matching the native grouped
    Triton kernel to launch; ``1`` runs the single-row kernel). ``G=4`` takes
    priority on exact ``4``-row groups to keep the MTP-3 path untouched.
    """
    if q_dim == 4:
        bsz, next_n = int(q_shape[0]), int(q_shape[1])
        if bt_rows == bsz and next_n in (GROUP_G, GROUP_G5, GROUP_G2):
            return next_n, next_n
        return 1, next_n
    if q_dim == 3:
        rows = int(q_shape[0])
        if rows > 0 and bt_rows > 0:
            for g in (GROUP_G, GROUP_G5, GROUP_G2):
                if rows % g == 0 and bt_rows == rows // g:
                    return g, g
        return 1, 1
    raise ValueError(f"{MARKER} q must be 3D or 4D, got shape {q_shape}")


def ml5_dsa_paged_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int | None = None,
    *,
    out: torch.Tensor | None = None,
    clean_logits: bool = False,
    block_n: int = 64,
    min_tiles: int = 2,
) -> torch.Tensor:
    """Launch native H=4, D=128 paged indexer logits on SM120.

    Accepts either:
      * 4D MTP-grouped ``q`` ``[B, G, 4, 128]`` (with ``G in {2, 4, 5}`` using
        the fused row-grouped kernels sharing K-cache loads and ``G == 1`` using
        the single-row kernel), ``block_tables [B, max_blocks]``,
        ``context_lens [B, G]``; or
      * 3D flat ``q`` ``[rows, 4, 128]``, ``block_tables [rows, max_blocks]``
        (or ``[rows // G, max_blocks]`` for ``G in {2, 4, 5}``),
        ``context_lens [rows]``.
    """
    _require_triton_cuda(q, "ml5_dsa_paged_logits")
    if q.dim() == 4:
        bsz, next_n, n_heads, head_dim = q.shape
        validate_contract(n_heads, head_dim, "ml5_dsa_paged_logits")
        rows = bsz * next_n
        q3 = q.contiguous().view(rows, n_heads, head_dim)
    elif q.dim() == 3:
        rows, n_heads, head_dim = q.shape
        validate_contract(n_heads, head_dim, "ml5_dsa_paged_logits")
        q3 = q.contiguous()
    else:
        raise ValueError(f"{MARKER} q must be 3D or 4D, got shape {tuple(q.shape)}")

    active_g, next_n = _select_paged_group_size(
        q.dim(), tuple(q.shape), int(block_tables.shape[0])
    )

    if q3.dtype != torch.float8_e4m3fn:
        raise ValueError(f"{MARKER} q must be float8_e4m3fn, got {q3.dtype}")

    w2 = weights.reshape(-1, N_HEADS)[:rows].contiguous()
    if w2.shape != (rows, N_HEADS):
        raise ValueError(
            f"{MARKER} weights shape {tuple(weights.shape)} incompatible with rows={rows}, H={N_HEADS}"
        )
    cl = context_lens.reshape(-1)[:rows].to(torch.int32).contiguous()
    bt = block_tables.to(torch.int32).contiguous()
    kv_fp8, ks_f32, page_size, prow, sp = cache_views(kv_cache)

    n_cols = int(max_model_len) if max_model_len is not None else int(bt.shape[1] * page_size)
    if out is None:
        if clean_logits:
            out = torch.full((rows, n_cols), float("-inf"), dtype=torch.float32, device=q.device)
        else:
            out = torch.empty((rows, n_cols), dtype=torch.float32, device=q.device)
    else:
        if out.shape[0] < rows or out.shape[1] < n_cols:
            raise ValueError(
                f"{MARKER} out shape {tuple(out.shape)} smaller than ({rows}, {n_cols})"
            )
        if clean_logits:
            out[:rows, :n_cols].fill_(float("-inf"))

    if rows == 0 or n_cols == 0:
        return out[:rows, :n_cols]

    if active_g == GROUP_G:
        num_groups = (rows + GROUP_G - 1) // GROUP_G
        splits = _splits_for(num_groups, n_cols, q.device, page_size)
        _ml5_dsa_paged_g4_kernel[(num_groups, splits)](
            q3,
            q3.stride(0),
            q3.stride(1),
            w2,
            w2.stride(0),
            w2.stride(1),
            kv_fp8,
            ks_f32,
            bt,
            bt.stride(0),
            bt.stride(1),
            cl,
            out,
            out.stride(0),
            out.stride(1),
            rows,
            n_cols,
            prow,
            sp,
            splits,
            PAGE=page_size,
            BLOCK_N=block_n,
            MIN_TILES=min_tiles,
            num_warps=4,
        )
    elif active_g == GROUP_G5:
        num_groups = (rows + GROUP_G5 - 1) // GROUP_G5
        splits = _splits_for(num_groups, n_cols, q.device, page_size)
        _ml5_dsa_paged_g5_kernel[(num_groups, splits)](
            q3,
            q3.stride(0),
            q3.stride(1),
            w2,
            w2.stride(0),
            w2.stride(1),
            kv_fp8,
            ks_f32,
            bt,
            bt.stride(0),
            bt.stride(1),
            cl,
            out,
            out.stride(0),
            out.stride(1),
            rows,
            n_cols,
            prow,
            sp,
            splits,
            PAGE=page_size,
            BLOCK_N=block_n,
            MIN_TILES=min_tiles,
            num_warps=4,
        )
    elif active_g == GROUP_G2:
        num_groups = (rows + GROUP_G2 - 1) // GROUP_G2
        splits = _splits_for(num_groups, n_cols, q.device, page_size)
        _ml5_dsa_paged_g2_kernel[(num_groups, splits)](
            q3,
            q3.stride(0),
            q3.stride(1),
            w2,
            w2.stride(0),
            w2.stride(1),
            kv_fp8,
            ks_f32,
            bt,
            bt.stride(0),
            bt.stride(1),
            cl,
            out,
            out.stride(0),
            out.stride(1),
            rows,
            n_cols,
            prow,
            sp,
            splits,
            PAGE=page_size,
            BLOCK_N=block_n,
            MIN_TILES=min_tiles,
            num_warps=4,
        )
    else:
        if bt.shape[0] != rows:
            if q.dim() == 4 and bt.shape[0] == q.shape[0]:
                bt = bt.repeat_interleave(next_n, dim=0).contiguous()
            else:
                raise ValueError(
                    f"{MARKER} block_tables rows {bt.shape[0]} != {rows}"
                )
        splits = _splits_for(rows, n_cols, q.device, page_size)
        _ml5_dsa_paged_g1_kernel[(rows, splits)](
            q3,
            q3.stride(0),
            q3.stride(1),
            w2,
            w2.stride(0),
            w2.stride(1),
            kv_fp8,
            ks_f32,
            bt,
            bt.stride(0),
            bt.stride(1),
            cl,
            out,
            out.stride(0),
            out.stride(1),
            n_cols,
            prow,
            sp,
            splits,
            PAGE=page_size,
            BLOCK_N=block_n,
            MIN_TILES=min_tiles,
            num_warps=4,
        )
    return out[:rows, :n_cols]


def ml5_dsa_prefill_logits(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    max_seqlen_k: int | None = None,
    *,
    compressed: bool = True,
    out: torch.Tensor | None = None,
    clean_logits: bool = False,
    block_n: int = 64,
    min_tiles: int = 2,
) -> torch.Tensor:
    """Launch native H=4, D=128 contiguous-K prefill indexer logits on SM120."""
    _require_triton_cuda(q, "ml5_dsa_prefill_logits")
    if q.dim() != 3:
        raise ValueError(f"{MARKER} prefill q must be 3D [M, 4, 128], got {tuple(q.shape)}")
    rows, n_heads, head_dim = q.shape
    validate_contract(n_heads, head_dim, "ml5_dsa_prefill_logits")
    if k_fp8.dim() != 2 or k_fp8.shape[1] != HEAD_DIM:
        raise ValueError(f"{MARKER} k_fp8 must be [N, 128], got {tuple(k_fp8.shape)}")

    num_k = int(k_fp8.shape[0])
    out_width = int(max_seqlen_k) if (compressed and max_seqlen_k is not None) else num_k
    if out is None:
        if clean_logits:
            out = torch.full((rows, out_width), float("-inf"), dtype=torch.float32, device=q.device)
        else:
            out = torch.empty((rows, out_width), dtype=torch.float32, device=q.device)
    elif clean_logits:
        out[:rows, :out_width].fill_(float("-inf"))

    if rows == 0 or num_k == 0 or out_width == 0:
        return out[:rows, :out_width]

    q3 = q.contiguous()
    w2 = weights[:rows].contiguous()
    k2 = k_fp8.view(torch.float8_e4m3fn).contiguous()
    ks_flat = k_scale.reshape(-1).to(torch.float32).contiguous()
    lo = ks.reshape(-1).to(torch.int32).contiguous()
    hi = ke.reshape(-1).to(torch.int32).contiguous()

    num_groups = (rows + GROUP_G - 1) // GROUP_G
    splits = _splits_for(num_groups, num_k, q.device, 64)
    _ml5_dsa_prefill_kernel[(num_groups, splits)](
        q3,
        q3.stride(0),
        q3.stride(1),
        w2,
        w2.stride(0),
        w2.stride(1),
        k2,
        k2.stride(0),
        ks_flat,
        lo,
        hi,
        out,
        out.stride(0),
        out.stride(1),
        rows,
        num_k,
        out_width,
        splits,
        BLOCK_N=block_n,
        MIN_TILES=min_tiles,
        COMPRESSED=compressed,
        num_warps=4,
    )
    return out[:rows, :out_width]


# ---------------------------------------------------------------------------
# Pure-PyTorch exact K3 reference (CPU & GPU)
# ---------------------------------------------------------------------------
def ml5_dsa_indexer_reference(
    q: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int | None = None,
    *,
    fill_value: float = float("-inf"),
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for native H=4, D=128 paged DSA indexer logits.

    Supports:
      * 4D MTP-grouped ``q`` ``[B, G, 4, 128]`` (G in {1, 4} or any G >= 1) with
        ``block_tables [B, max_blocks]`` and ``context_lens [B, G]`` (or ``[B*G]``).
      * 3D flat ``q`` ``[rows, 4, 128]`` with ``block_tables [rows, max_blocks]``
        or shared ``[B, max_blocks]`` when ``rows % B == 0``.
      * Split-page ``kv_cache`` ``uint8 [blocks, P, (1,) 132]`` at any valid page
        stride ``S % 128 == 0``.

    Returns ``float32 [rows, n_cols]`` with ``fill_value`` outside ``[0, cl[r])``.
    """
    if q.dim() == 4:
        bsz, next_n, n_heads, head_dim = q.shape
        validate_contract(n_heads, head_dim, "ml5_dsa_indexer_reference")
        rows = bsz * next_n
        q3 = q.reshape(rows, n_heads, head_dim)
        if block_tables.shape[0] == bsz:
            bt = block_tables.repeat_interleave(next_n, dim=0)
        elif block_tables.shape[0] == rows:
            bt = block_tables
        else:
            raise ValueError(
                f"{MARKER} block_tables rows {block_tables.shape[0]} != B={bsz} or rows={rows}"
            )
    elif q.dim() == 3:
        rows, n_heads, head_dim = q.shape
        validate_contract(n_heads, head_dim, "ml5_dsa_indexer_reference")
        q3 = q
        if block_tables.shape[0] == rows:
            bt = block_tables
        elif block_tables.shape[0] > 0 and rows % block_tables.shape[0] == 0:
            bt = block_tables.repeat_interleave(rows // block_tables.shape[0], dim=0)
        else:
            raise ValueError(
                f"{MARKER} block_tables rows {block_tables.shape[0]} incompatible with rows={rows}"
            )
    else:
        raise ValueError(f"{MARKER} q must be 3D or 4D, got {tuple(q.shape)}")

    w2 = weights.reshape(-1, n_heads)[:rows].to(compute_dtype)
    if w2.shape != (rows, n_heads):
        raise ValueError(
            f"{MARKER} weights shape {tuple(weights.shape)} incompatible with ({rows}, {n_heads})"
        )
    cl = context_lens.reshape(-1)[:rows].to(torch.int64)
    kv_fp8, ks_f32, page_size, prow, sp = cache_views(kv_cache)
    n_cols = int(max_model_len) if max_model_len is not None else int(bt.shape[1] * page_size)

    out = torch.full((rows, n_cols), fill_value, dtype=torch.float32, device=q.device)
    scale_base = page_size * 32
    for r in range(rows):
        hi = int(min(max(int(cl[r].item()), 0), n_cols))
        if hi == 0:
            continue
        pos = torch.arange(hi, device=q.device, dtype=torch.int64)
        pg = bt[r, pos // page_size].to(torch.int64)
        slot = pos % page_size
        k_tok = kv_fp8[pg * prow + slot].to(compute_dtype)  # [hi, 128]
        ks_tok = ks_f32[pg * sp + scale_base + slot].to(compute_dtype)  # [hi]
        qr = q3[r].to(compute_dtype)  # [4, 128]
        dots = qr @ k_tok.t()  # [4, hi]
        lg = (torch.relu(dots) * w2[r].unsqueeze(1)).sum(dim=0) * ks_tok
        out[r, :hi] = lg.to(torch.float32)
    return out


def ml5_dsa_indexer_prefill_reference(
    q: torch.Tensor,
    weights: torch.Tensor,
    k_fp8: torch.Tensor,
    k_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    max_seqlen_k: int | None = None,
    *,
    compressed: bool = True,
    fill_value: float = float("-inf"),
    compute_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for H=4, D=128 contiguous-K prefill logits."""
    if q.dim() != 3:
        raise ValueError(f"{MARKER} prefill q must be 3D [M, 4, 128], got {tuple(q.shape)}")
    rows, n_heads, head_dim = q.shape
    validate_contract(n_heads, head_dim, "ml5_dsa_indexer_prefill_reference")
    if k_fp8.dim() != 2 or k_fp8.shape[1] != HEAD_DIM:
        raise ValueError(f"{MARKER} k_fp8 must be [N, 128], got {tuple(k_fp8.shape)}")

    num_k = int(k_fp8.shape[0])
    out_width = int(max_seqlen_k) if (compressed and max_seqlen_k is not None) else num_k
    out = torch.full((rows, out_width), fill_value, dtype=torch.float32, device=q.device)
    k_val = k_fp8.view(torch.float8_e4m3fn).to(compute_dtype)
    ks_val = k_scale.reshape(-1).to(compute_dtype)
    w2 = weights[:rows].to(compute_dtype)
    lo_all = ks.reshape(-1).to(torch.int64)
    hi_all = ke.reshape(-1).to(torch.int64)

    for r in range(rows):
        lo = max(0, int(lo_all[r].item()))
        hi = min(num_k, max(0, int(hi_all[r].item())))
        if hi <= lo:
            continue
        span = hi - lo
        off = lo if compressed else 0
        c0 = lo - off
        c1 = min(c0 + span, out_width)
        if c1 <= c0:
            continue
        k_end = lo + (c1 - c0)
        dots = q[r].to(compute_dtype) @ k_val[lo:k_end].t()
        lg = (torch.relu(dots) * w2[r].unsqueeze(1)).sum(dim=0) * ks_val[lo:k_end]
        out[r, c0:c1] = lg.to(torch.float32)
    return out


# ---------------------------------------------------------------------------
# install() hook for nemochonk_vllm.model.indexer.MistralLarge5Indexer
# ---------------------------------------------------------------------------
def _unwrap_q_arg(q_arg):
    """DeepGEMM accepts either ``q`` or ``(q, q_scale)`` tuples."""
    if isinstance(q_arg, tuple):
        return q_arg[0], q_arg[1]
    return q_arg, None


def _route_mqa_logits_module(mod) -> bool:
    """Wrap fp8_fp4_paged_mqa_logits / fp8_fp4_mqa_logits on ``mod`` (idempotent)."""
    if mod is None or getattr(mod, "__suffix_ml5_indexer_routed__", False):
        return False
    orig_paged = getattr(mod, "fp8_fp4_paged_mqa_logits", None)
    orig_prefill = getattr(mod, "fp8_fp4_mqa_logits", None)
    if orig_paged is None and orig_prefill is None:
        return False

    if orig_paged is not None:
        def _paged_wrapper(
            q_arg,
            kv_cache,
            weights,
            context_lens,
            block_tables,
            schedule_metadata,
            max_model_len,
            clean_logits=False,
            logits_dtype=torch.float32,
            indices=None,
            _orig=orig_paged,
        ):
            q_t, q_sc = _unwrap_q_arg(q_arg)
            if q_t.shape[-2] == N_HEADS:
                if q_sc is not None:
                    raise RuntimeError(
                        f"{MARKER} FP4 Q cache not supported in H=4 FP8 indexer"
                    )
                if indices is not None:
                    raise RuntimeError(
                        f"{MARKER} varlen SM100 indices not supported on SM120 H=4 path"
                    )
                validate_contract(q_t.shape[-2], q_t.shape[-1], "fp8_fp4_paged_mqa_logits")
                return ml5_dsa_paged_logits(
                    q_t,
                    weights,
                    kv_cache,
                    block_tables,
                    context_lens,
                    max_model_len=max_model_len,
                    clean_logits=clean_logits,
                )
            return _orig(
                q_arg,
                kv_cache,
                weights,
                context_lens,
                block_tables,
                schedule_metadata,
                max_model_len,
                clean_logits=clean_logits,
                logits_dtype=logits_dtype,
                indices=indices,
            )

        mod.fp8_fp4_paged_mqa_logits = _paged_wrapper

    if orig_prefill is not None:
        def _prefill_wrapper(
            q_arg,
            kv_arg,
            weights,
            cu_seqlen_ks,
            cu_seqlen_ke,
            max_seqlen_k=None,
            clean_logits=False,
            logits_dtype=torch.float32,
            _orig=orig_prefill,
        ):
            q_t, q_sc = _unwrap_q_arg(q_arg)
            if q_t.shape[-2] == N_HEADS:
                if q_sc is not None:
                    raise RuntimeError(
                        f"{MARKER} FP4 Q cache not supported in H=4 FP8 prefill indexer"
                    )
                validate_contract(q_t.shape[-2], q_t.shape[-1], "fp8_fp4_mqa_logits")
                k_t, ks_t = kv_arg
                compressed = isinstance(max_seqlen_k, int) and not isinstance(max_seqlen_k, bool)
                return ml5_dsa_prefill_logits(
                    q_t,
                    weights,
                    k_t,
                    ks_t,
                    cu_seqlen_ks,
                    cu_seqlen_ke,
                    max_seqlen_k=max_seqlen_k if compressed else None,
                    compressed=compressed,
                    clean_logits=bool(clean_logits),
                )
            return _orig(
                q_arg,
                kv_arg,
                weights,
                cu_seqlen_ks,
                cu_seqlen_ke,
                max_seqlen_k,
                clean_logits=clean_logits,
                logits_dtype=logits_dtype,
            )

        mod.fp8_fp4_mqa_logits = _prefill_wrapper

    mod.__suffix_ml5_indexer_routed__ = True
    return True


def install_on_module(mod) -> bool:
    """Post-import callback entrypoint safe against circular/nested imports.

    When ``nemochonk_vllm.model.indexer`` imports ``vllm.utils.deep_gemm``
    mid-file (line 42, before ``_padded_indexer_num_heads`` /
    ``MistralLarge5Indexer`` are defined), this routes ``deep_gemm`` without
    prematurely touching the half-initialized ``nemochonk_vllm.model.indexer``
    module. Once ``nemochonk_vllm.model.indexer`` finishes executing, its own
    post-import callback runs ``install(indexer_mod=mod)`` with full
    fail-closed anchor checking.
    """
    if not gate_on():
        return False
    name = getattr(mod, "__name__", "")
    if name == "nemochonk_vllm.model.indexer":
        return install(indexer_mod=mod)
    if name in (
        "vllm.model_executor.layers.sparse_attn_indexer",
        "vllm.utils.deep_gemm",
    ):
        _route_mqa_logits_module(mod)
        return True
    return install()


def install(
    indexer_mod=None,
    sparse_mod=None,
    deep_gemm_mod=None,
) -> bool:
    """Install the H=4 native ML5 indexer hook when ``SUFFIX_ML5_INDEXER=1``.

    1. Bypasses ``nemochonk_vllm.model.indexer._padded_indexer_num_heads``'s
       ``4 -> 32`` DeepGEMM zero-padding for ``num_heads == 4``.
    2. Wraps ``MistralLarge5Indexer.__init__`` to fail closed loud if
       ``n_heads != 4`` or ``head_dim != 128``, and verifies
       ``n_heads_padded == 4``.
    3. Routes ``fp8_fp4_paged_mqa_logits`` and ``fp8_fp4_mqa_logits`` (when
       ``H == 4, D == 128``) to ``ml5_dsa_paged_logits`` and
       ``ml5_dsa_prefill_logits``.
    """
    if not gate_on():
        return False

    if indexer_mod is None:
        try:
            import nemochonk_vllm.model.indexer as indexer_mod
        except ImportError as exc:
            raise RuntimeError(
                f"{MARKER} {GATE}=1 but nemochonk_vllm.model.indexer could not be imported: {exc}"
            ) from exc

    if not hasattr(indexer_mod, "_padded_indexer_num_heads") or not hasattr(
        indexer_mod, "MistralLarge5Indexer"
    ):
        raise RuntimeError(
            f"{MARKER} anchor drift in {getattr(indexer_mod, '__name__', indexer_mod)}: "
            "missing _padded_indexer_num_heads or MistralLarge5Indexer"
        )

    newly_installed = False
    if not getattr(indexer_mod, "__suffix_ml5_indexer_installed__", False):
        orig_padded = indexer_mod._padded_indexer_num_heads
        orig_init = indexer_mod.MistralLarge5Indexer.__init__

        def _ml5_padded_num_heads(num_heads: int) -> int:
            if num_heads == N_HEADS:
                return N_HEADS
            raise RuntimeError(
                f"{MARKER} {GATE}=1 requires index_n_heads={N_HEADS}, got {num_heads} "
                "(fail closed; refusing DeepGEMM pad fallback)"
            )

        def _ml5_indexer_init(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            validate_contract(self.n_heads, self.head_dim, "MistralLarge5Indexer.__init__")
            if self.n_heads_padded != N_HEADS:
                raise RuntimeError(
                    f"{MARKER} MistralLarge5Indexer.n_heads_padded={self.n_heads_padded}, "
                    f"expected {N_HEADS} (4->32 pad bypass did not take effect)"
                )

        indexer_mod._padded_indexer_num_heads = _ml5_padded_num_heads
        indexer_mod.MistralLarge5Indexer.__init__ = _ml5_indexer_init
        indexer_mod.__suffix_ml5_indexer_installed__ = True
        _INSTALLED.update(done=True, orig_padded=orig_padded, orig_init=orig_init)
        newly_installed = True

    # Wire fp8_fp4_paged_mqa_logits / fp8_fp4_mqa_logits into sparse_attn_indexer
    # and deep_gemm when present — ALWAYS checked even on subsequent calls so
    # late-imported routing modules are never skipped!
    targets = []
    if sparse_mod is not None:
        targets.append(sparse_mod)
    elif "vllm.model_executor.layers.sparse_attn_indexer" in sys.modules:
        targets.append(sys.modules["vllm.model_executor.layers.sparse_attn_indexer"])
    if deep_gemm_mod is not None:
        targets.append(deep_gemm_mod)
    elif "vllm.utils.deep_gemm" in sys.modules:
        targets.append(sys.modules["vllm.utils.deep_gemm"])

    routed_any = False
    for mod in targets:
        if _route_mqa_logits_module(mod):
            routed_any = True

    if newly_installed or routed_any:
        _log(
            f"ACTIVE: native H={N_HEADS}, D={HEAD_DIM} ML5 DSA indexer armed "
            f"(G={GROUP_G}/{GROUP_G5} MTP row-grouped m16n8k32 + G=1/{GROUP_G2}/prefill; "
            "4->32 pad bypassed)."
        )
    return True
