# SPDX-License-Identifier: Apache-2.0
"""Single-weight-layout SM120 MXFP4 non-gated Latent MoE for Mistral Large 5 (nemochonk-v8).

MistralLarge5's routed experts are a non-gated Latent MoE:
  * ``E_local in {512, 256}`` (global ``E = 512``, EP1 or EP2)
  * ``top_k = 10``
  * ``H_lat = 768`` (latent hidden dim), ``I = 4096`` (intermediate dim)
  * Activation: ``clamped_relu2_no_mul(x, limit=16.0) = relu(16 * tanh(x / 16)) ** 2``
  * Weights: ONE resident OCP MXFP4 tensor pair per layer (NEVER duplicated;
    duplicating would cost +49.6 GB VRAM):
      - ``w1``       ``uint8 [E_local, I, H_lat // 2]``  packed e2m1 (even = low nibble)
      - ``w1_scale`` ``uint8 [E_local, I, H_lat // 32]`` e8m0 biased exponents (bias 127)
      - ``w2``       ``uint8 [E_local, H_lat, I // 2]``  packed e2m1
      - ``w2_scale`` ``uint8 [E_local, H_lat, I // 32]`` e8m0 biased exponents

Both regimes read the EXACT SAME resident MXFP4 weight tensors:
  1. ``M >= M_CROSSOVER`` (default 256, env ``SUFFIX_ML5_MOE_MXFP4_MIN_M``):
     Expert-grouped Triton ``tl.dot_scaled`` MMA:
       - FC1 (``w1`` only, ``e4m3 x e2m1`` default matching QAT, or ``e2m1 x e2m1``
         when ``SUFFIX_ML5_MOE_MXFP4_ACT=fp4``) + fused in-register
         ``clamped_relu2_no_mul(limit)`` + fused in-register block-32 MXFP8/MXFP4
         requantization.
       - FC2 ``tl.dot_scaled`` + ``topk_weights * routed_scale`` deterministic
         combine (zeroing tokens with all off-rank EP experts).
  2. ``M < M_CROSSOVER``:
     Token-major W4A16 MXFP4 GEMV with fused in-register
     ``clamped_relu2_no_mul(limit)`` reading the exact same ``w1/w1_scale`` and
     ``w2/w2_scale`` tensors in place.

Gate: ``SUFFIX_ML5_MOE_MXFP4=1`` (default OFF). Fail closed loud on non-SM120,
non-matching activation, or non-single-shard weights.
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


GATE = "SUFFIX_ML5_MOE_MXFP4"
MIN_M_ENV = "SUFFIX_ML5_MOE_MXFP4_MIN_M"
ACT_ENV = "SUFFIX_ML5_MOE_MXFP4_ACT"
MARKER = "[suffix ml5-moe-mxfp4]"

M_CROSSOVER = 256
DEFAULT_CLAMP_LIMIT = 16.0
MXFP_BLOCK = 32
FP8_MAX = 448.0
FP4_MAX = 6.0
ML5_H_LAT = 768
ML5_INTER = 4096
ML5_TOPK = 10
ML5_LOCAL_EXPERTS = (512, 256)
VALID_ACT_MODES = ("fp8", "fp4")

# Exact OCP E2M1 lookup table (sign bit 3, magnitude bits 2..0).
E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_INSTALLED: dict[str, Any] = {
    "done": False,
    "orig_apply": None,
    "orig_process_weights_after_loading": None,
    "native_backend": None,
    "native_logged": False,
}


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


def m_crossover() -> int:
    raw = os.environ.get(MIN_M_ENV, "").strip()
    if not raw:
        return M_CROSSOVER
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{MARKER} {MIN_M_ENV}={raw!r}: want a positive integer")
    return int(raw)


def act_mode_env() -> str:
    raw = os.environ.get(ACT_ENV, "").strip().lower() or "fp8"
    if raw not in VALID_ACT_MODES:
        raise ValueError(f"{MARKER} {ACT_ENV}={raw!r}: want one of {VALID_ACT_MODES}")
    return raw


def validate_shapes(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
) -> tuple[int, int, int, int, int]:
    """Validate single-layout non-gated MXFP4 MoE shapes -> ``(M, H, I, E_local, top_k)``."""
    if x.dim() != 2:
        raise ValueError(f"{MARKER} x must be 2D [M, H], got {tuple(x.shape)}")
    m, h = int(x.shape[0]), int(x.shape[1])
    if w1.dim() != 3 or w2.dim() != 3:
        raise ValueError(f"{MARKER} w1/w2 must be 3D, got {tuple(w1.shape)} / {tuple(w2.shape)}")
    e_local, inter, h_half = (int(v) for v in w1.shape)
    if h % 64 != 0 or inter % 64 != 0:
        raise ValueError(
            f"{MARKER} H={h} and I={inter} must be multiples of 64 "
            "(two 32-element MXFP blocks)"
        )
    if h_half != h // 2:
        raise ValueError(f"{MARKER} w1 shape {tuple(w1.shape)} != [E, I, H//2={h // 2}]")
    if w1.dtype != torch.uint8 or w2.dtype != torch.uint8:
        raise ValueError(f"{MARKER} w1/w2 must be uint8 packed MXFP4, got {w1.dtype}/{w2.dtype}")
    if tuple(w1_scale.shape) != (e_local, inter, h // MXFP_BLOCK) or w1_scale.dtype != torch.uint8:
        raise ValueError(
            f"{MARKER} w1_scale {tuple(w1_scale.shape)}:{w1_scale.dtype} != "
            f"({e_local}, {inter}, {h // MXFP_BLOCK}):uint8"
        )
    if tuple(w2.shape) != (e_local, h, inter // 2):
        raise ValueError(
            f"{MARKER} w2 shape {tuple(w2.shape)} != ({e_local}, {h}, {inter // 2})"
        )
    if tuple(w2_scale.shape) != (e_local, h, inter // MXFP_BLOCK) or w2_scale.dtype != torch.uint8:
        raise ValueError(
            f"{MARKER} w2_scale {tuple(w2_scale.shape)}:{w2_scale.dtype} != "
            f"({e_local}, {h}, {inter // MXFP_BLOCK}):uint8"
        )
    if topk_ids.dim() != 2 or topk_weights.shape != topk_ids.shape or topk_ids.shape[0] != m:
        raise ValueError(
            f"{MARKER} routing shapes topk_ids={tuple(topk_ids.shape)}, "
            f"topk_weights={tuple(topk_weights.shape)} incompatible with M={m}"
        )
    return m, h, inter, e_local, int(topk_ids.shape[1])


# ---------------------------------------------------------------------------
# Pure-PyTorch OCP MXFP4 / MXFP8 & activation primitives (K3 oracle)
# ---------------------------------------------------------------------------
def _e8m0_to_float(scale: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Exact OCP E8M0 ``uint8`` -> ``2 ** (byte - 127)``; refuses 0xFF NaN scales."""
    raw = scale.view(torch.uint8)
    if raw.numel() > 0 and int(raw.max().item()) == 0xFF:
        raise ValueError(f"{MARKER} MXFP scale contains NaN (0xFF) E8M0 byte")
    exp = raw.to(torch.int32) - 127
    return torch.ldexp(torch.ones_like(exp, dtype=dtype), exp)


def dequantize_mxfp4(
    weight: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact MXFP4 dequant matching ``vllm.model_executor.layers.quantization.utils.mxfp4_utils.dequantize_mxfp4_e8m0``.

    ``weight``: ``uint8 [..., K // 2]`` (low nibble = even element, high = odd).
    ``scale``: ``uint8 [..., K // 32]`` (OCP E8M0 biased exponent, bias 127).
    """
    raw = weight.view(torch.uint8)
    lut = torch.tensor(E2M1_VALUES, dtype=dtype, device=raw.device)
    lo = lut[(raw & 0xF).to(torch.int64)]
    hi = lut[(raw >> 4).to(torch.int64)]
    vals = torch.stack((lo, hi), dim=-1).reshape(*scale.shape, MXFP_BLOCK)
    sf = _e8m0_to_float(scale, dtype=dtype)
    return (vals * sf.unsqueeze(-1)).reshape(*raw.shape[:-1], -1)


def quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., K]`` along the last dim into OCP MXFP4 (group-32 E8M0 + E2M1 RNE).

    Matches vLLM's ``_compute_quant_and_scale`` round-to-nearest-even E8M0 block
    scale selection and ties-to-even E2M1 packing (low nibble = even element).
    """
    k = x.shape[-1]
    if k % MXFP_BLOCK != 0:
        raise ValueError(f"{MARKER} quantize_mxfp4 requires K % 32 == 0, got K={k}")
    x32 = x.float().reshape(*x.shape[:-1], k // MXFP_BLOCK, MXFP_BLOCK)
    amax = x32.abs().amax(dim=-1)

    # OCP MXFP4 E8M0 rounding matching vLLM mxfp4_utils._compute_quant_and_scale:
    # round mantissa at +0x200000, take exponent - 2 (largest e2m1 power-of-2 = 4).
    bits = amax.view(torch.int32)
    rounded = ((bits + 0x200000) & 0x7F800000).view(torch.float32)
    eps = torch.where(rounded == 0.0, torch.full_like(rounded, 2.0**-126), torch.zeros_like(rounded))
    unbiased = torch.floor(torch.log2(rounded + eps)) - 2.0
    unbiased = unbiased.clamp(-127.0, 127.0)
    scale_u8 = torch.where(
        amax == 0.0,
        torch.zeros_like(unbiased, dtype=torch.uint8),
        (unbiased.to(torch.int32) + 127).clamp(0, 254).to(torch.uint8),
    )
    sf = _e8m0_to_float(scale_u8, dtype=torch.float32)
    inv_sf = torch.where(amax == 0.0, torch.zeros_like(sf), 1.0 / sf)
    scaled = x32 * inv_sf.unsqueeze(-1)

    # Round-to-nearest-even onto E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}, sign in bit 3.
    a = scaled.abs()
    code = (
        (a > 0.25).to(torch.int32)
        + (a >= 0.75).to(torch.int32)
        + (a > 1.25).to(torch.int32)
        + (a >= 1.75).to(torch.int32)
        + (a > 2.5).to(torch.int32)
        + (a >= 3.5).to(torch.int32)
        + (a > 5.0).to(torch.int32)
    )
    sign = (scaled < 0.0).to(torch.int32) << 3
    nib = (code | sign).reshape(*x.shape[:-1], k // 2, 2)
    packed = (nib[..., 0] | (nib[..., 1] << 4)).to(torch.uint8)
    return packed.contiguous(), scale_u8.contiguous()


def quantize_mxfp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[..., K]`` along the last dim into OCP MXFP8 (group-32 E8M0 + float8_e4m3fn).

    Uses upward power-of-two E8M0 scaling (``ceil_pow2(amax / 448)``) so values
    never clip in ``float8_e4m3fn``.
    """
    k = x.shape[-1]
    if k % MXFP_BLOCK != 0:
        raise ValueError(f"{MARKER} quantize_mxfp8 requires K % 32 == 0, got K={k}")
    x32 = x.float().reshape(*x.shape[:-1], k // MXFP_BLOCK, MXFP_BLOCK)
    amax = x32.abs().amax(dim=-1)
    scale_raw = amax / FP8_MAX
    bits = scale_raw.view(torch.int32)
    ceil_bits = (bits + 0x007FFFFF) & 0x7F800000
    exp_u8 = ((ceil_bits >> 23) & 0xFF).clamp(0, 254).to(torch.uint8)
    scale_u8 = torch.where(amax == 0.0, torch.zeros_like(exp_u8), exp_u8)
    sf = _e8m0_to_float(scale_u8, dtype=torch.float32)
    inv_sf = torch.where(amax == 0.0, torch.zeros_like(sf), 1.0 / sf)
    q = (x32 * inv_sf.unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q.reshape(*x.shape).contiguous(), scale_u8.contiguous()


def dequantize_mxfp8(
    q: torch.Tensor,
    scale: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Exact dequant of OCP MXFP8 ``(q float8_e4m3fn [..., K], scale uint8 [..., K//32])``."""
    vals = q.to(dtype).reshape(*scale.shape, MXFP_BLOCK)
    sf = _e8m0_to_float(scale, dtype=dtype)
    return (vals * sf.unsqueeze(-1)).reshape(*q.shape)


def clamped_relu2_no_mul_ref(
    x: torch.Tensor,
    limit: float = DEFAULT_CLAMP_LIMIT,
) -> torch.Tensor:
    """Exact ``relu(limit * tanh(x / limit)) ** 2`` matching ``nemochonk_vllm.activation``."""
    clamped = limit * torch.tanh(x / limit)
    return torch.relu(clamped).square()


def map_local_experts(
    topk_ids: torch.Tensor,
    e_local: int,
    expert_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map global expert ids to local ``[0, e_local)`` or ``-1`` (off-rank / padding)."""
    ids = topk_ids.to(torch.int64)
    if expert_map is not None:
        valid_g = (ids >= 0) & (ids < expert_map.shape[0])
        safe_g = ids.clamp(0, max(0, expert_map.shape[0] - 1))
        mapped = expert_map[safe_g].to(torch.int64)
        local = torch.where(valid_g, mapped, torch.full_like(ids, -1))
    else:
        local = ids
    in_range = (local >= 0) & (local < e_local)
    return torch.where(in_range, local, torch.full_like(local, -1)).to(torch.int32)


def ml5_moe_mxfp4_reference(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    clamp_limit: float = DEFAULT_CLAMP_LIMIT,
    routed_scale: float = 1.0,
    expert_map: torch.Tensor | None = None,
    act_mode: str = "bf16",
    compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """Pure-PyTorch exact K3 reference for MistralLarge5 non-gated MXFP4 Latent MoE.

    ``act_mode``:
      * ``"bf16"``: exact W4A16 (or FP64 oracle when ``compute_dtype=torch.float64``)
      * ``"fp8"``:  W4A8 OCP MXFP8 activations x MXFP4 weights (matches QAT)
      * ``"fp4"``:  W4A4 OCP MXFP4 activations x MXFP4 weights
    """
    if act_mode not in ("bf16", "fp8", "fp4"):
        raise ValueError(f"{MARKER} act_mode={act_mode!r}: want 'bf16', 'fp8', or 'fp4'")
    m, h, _inter, e_local, top_k = validate_shapes(
        x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids
    )
    out = torch.zeros((m, h), dtype=compute_dtype, device=x.device)
    if m == 0:
        return out

    local_ids = map_local_experts(topk_ids, e_local, expert_map)
    w1_dq = dequantize_mxfp4(w1, w1_scale, dtype=compute_dtype)
    w2_dq = dequantize_mxfp4(w2, w2_scale, dtype=compute_dtype)

    if act_mode == "fp8":
        xq, xs = quantize_mxfp8(x)
        x_eff = dequantize_mxfp8(xq, xs, dtype=compute_dtype)
    elif act_mode == "fp4":
        xq, xs = quantize_mxfp4(x)
        x_eff = dequantize_mxfp4(xq, xs, dtype=compute_dtype)
    else:
        x_eff = x.to(compute_dtype)

    tw = topk_weights.to(compute_dtype) * float(routed_scale)

    # Group active pairs per local expert for fast, exact reference execution.
    flat_ids = local_ids.reshape(-1)
    active_experts = torch.unique(flat_ids[flat_ids >= 0])
    for e_t in active_experts:
        e = int(e_t.item())
        tok_idx, slot_idx = torch.where(local_ids == e)
        u = x_eff[tok_idx] @ w1_dq[e].t()  # [P_e, I]
        h_act = clamped_relu2_no_mul_ref(u, clamp_limit)
        if act_mode == "fp8":
            hq, hs = quantize_mxfp8(h_act)
            h_eff = dequantize_mxfp8(hq, hs, dtype=compute_dtype)
        elif act_mode == "fp4":
            hq, hs = quantize_mxfp4(h_act)
            h_eff = dequantize_mxfp4(hq, hs, dtype=compute_dtype)
        else:
            h_eff = h_act
        y = h_eff @ w2_dq[e].t()  # [P_e, H]
        w_e = tw[tok_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, y * w_e)
    return out


# ---------------------------------------------------------------------------
# Triton device helpers (shared by MMA and GEMV kernels)
# ---------------------------------------------------------------------------
@_jit
def _triton_clamped_relu2(x, clamp_limit, inv_clamp_limit):
    """Exact branch-free ``relu(limit * tanh(x / limit)) ** 2`` in FP32.

    Uses ``z - z^3/3`` for ``0 < z < 1e-2`` and ``(1 - exp(-2z)) / (1 + exp(-2z))``
    above: zero overflow for arbitrarily large ``z``, <1 ULP vs ``tanh`` everywhere,
    and no libdevice import portability issues.
    """
    z = x * inv_clamp_limit
    z_pos = tl.maximum(z, 0.0)
    t_small = z_pos * (1.0 - z_pos * z_pos * (1.0 / 3.0))
    e_neg = tl.exp(-2.0 * z_pos)
    t_large = (1.0 - e_neg) / (1.0 + e_neg)
    t = tl.where(z_pos < 1e-2, t_small, t_large)
    clamped = clamp_limit * tl.where(x > 0.0, t, 0.0)
    return tl.where(x != x, x, clamped * clamped)


@_jit
def _triton_e8m0_to_f32(sc_u8):
    """Bit-exact OCP E8M0 ``uint8`` -> FP32 (handles 0 -> 2^-127 subnormal)."""
    sc_i32 = sc_u8.to(tl.int32)
    bits = tl.where(sc_i32 == 0, 0x00400000, sc_i32 << 23)
    return bits.to(tl.float32, bitcast=True)


@_jit
def _triton_decode_e2m1_nibble(nib):
    """Bit-exact 4-bit E2M1 nibble ``[0..15]`` -> FP32."""
    n = nib.to(tl.int32)
    sign = (n & 8) << 28
    mag = n & 7
    exp = mag >> 1
    mant = mag & 1
    bits = tl.where(
        mag == 0,
        0,
        tl.where(mag == 1, 126 << 23, ((exp + 126) << 23) | (mant << 22)),
    ) | sign
    return bits.to(tl.float32, bitcast=True)


@_jit
def _triton_quant_mxfp8_tile(vals_f32, ROWS: tl.constexpr, N_BLKS: tl.constexpr):
    """In-register block-32 OCP MXFP8 quant: ``[ROWS, N_BLKS*32] -> (e4m3, u8)``."""
    v = tl.reshape(vals_f32, (ROWS, N_BLKS, 32))
    amax = tl.max(tl.abs(v), axis=2)  # [ROWS, N_BLKS]
    scale_raw = amax * (1.0 / 448.0)
    ceil_bits = (scale_raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000
    exp_i32 = tl.minimum(tl.maximum((ceil_bits >> 23) & 0xFF, 0), 254)
    sc_u8 = tl.where(amax == 0.0, 0, exp_i32).to(tl.uint8)
    sf = _triton_e8m0_to_f32(sc_u8)
    inv_sf = tl.where(amax == 0.0, 0.0, 1.0 / sf)
    q = tl.clamp(v * inv_sf[:, :, None], -448.0, 448.0).to(tl.float8e4nv)
    return tl.reshape(q, (ROWS, N_BLKS * 32)), sc_u8


@_jit
def _triton_quant_mxfp4_tile(vals_f32, ROWS: tl.constexpr, N_BLKS: tl.constexpr):
    """In-register block-32 OCP MXFP4 quant: ``[ROWS, N_BLKS*32] -> (packed u8, u8)``."""
    v = tl.reshape(vals_f32, (ROWS, N_BLKS, 32))
    amax = tl.max(tl.abs(v), axis=2)
    bits = amax.to(tl.int32, bitcast=True)
    rounded = ((bits + 0x200000) & 0x7F800000).to(tl.float32, bitcast=True)
    eps = tl.where(rounded == 0.0, 2.0**-126, 0.0)
    unbiased = tl.clamp(tl.floor(tl.log2(rounded + eps)) - 2.0, -127.0, 127.0)
    sc_u8 = tl.where(amax == 0.0, 0, unbiased.to(tl.int32) + 127).to(tl.uint8)
    sf = _triton_e8m0_to_f32(sc_u8)
    inv_sf = tl.where(amax == 0.0, 0.0, 1.0 / sf)
    sv = v * inv_sf[:, :, None]
    a = tl.abs(sv)
    code = (
        (a > 0.25).to(tl.int32)
        + (a >= 0.75).to(tl.int32)
        + (a > 1.25).to(tl.int32)
        + (a >= 1.75).to(tl.int32)
        + (a > 2.5).to(tl.int32)
        + (a >= 3.5).to(tl.int32)
        + (a > 5.0).to(tl.int32)
    ) | ((sv < 0.0).to(tl.int32) << 3)
    lo, hi = tl.split(tl.reshape(code, (ROWS, N_BLKS * 16, 2)))
    packed = (lo | (hi << 4)).to(tl.uint8)
    return packed, sc_u8


# ---------------------------------------------------------------------------
# Regime 1 (M >= M_CROSSOVER): Expert-grouped Triton tl.dot_scaled MMA
# ---------------------------------------------------------------------------
@_jit
def _ml5_moe_quant_x_kernel(
    x_ptr,
    x_s0,
    xq_ptr,
    xq_s0,
    xs_ptr,
    xs_s0,
    num_tokens,
    H: tl.constexpr,
    BLOCK_M: tl.constexpr,
    USE_FP4: tl.constexpr,
):
    """Quantize input activations ``[M, H]`` into block-32 MXFP8 or MXFP4."""
    pid = tl.program_id(0).to(tl.int64)
    m_offs = pid * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
    m_mask = m_offs < num_tokens
    k_offs = tl.arange(0, H).to(tl.int64)
    vals = tl.load(
        x_ptr + m_offs[:, None] * x_s0 + k_offs[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    N_BLKS: tl.constexpr = H // 32
    s_offs = tl.arange(0, N_BLKS).to(tl.int64)
    if USE_FP4:
        q, sc = _triton_quant_mxfp4_tile(vals, BLOCK_M, N_BLKS)
        p_offs = tl.arange(0, H // 2).to(tl.int64)
        tl.store(xq_ptr + m_offs[:, None] * xq_s0 + p_offs[None, :], q, mask=m_mask[:, None])
    else:
        q, sc = _triton_quant_mxfp8_tile(vals, BLOCK_M, N_BLKS)
        tl.store(xq_ptr + m_offs[:, None] * xq_s0 + k_offs[None, :], q, mask=m_mask[:, None])
    tl.store(xs_ptr + m_offs[:, None] * xs_s0 + s_offs[None, :], sc, mask=m_mask[:, None])


@_jit
def _ml5_moe_fc1_dot_scaled_kernel(
    xq_ptr,
    xq_s0,
    xs_ptr,
    xs_s0,
    pair_sorted_ptr,
    counts_ptr,
    starts_ptr,
    w1_ptr,
    w1_se,
    w1_sn,
    w1s_ptr,
    w1s_se,
    w1s_sn,
    hq_ptr,
    hq_s0,
    hs_ptr,
    hs_s0,
    clamp_limit,
    inv_clamp_limit,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ACT_FMT: tl.constexpr,
):
    """Non-gated FC1 ``tl.dot_scaled`` + in-register ``clamped_relu2_no_mul`` + block-32 requant.

    Reads the single resident ``w1 [E, I, H//2]`` + ``w1_scale [E, I, H//32]``.
    ``ACT_FMT`` is ``"e4m3"`` (W4A8 default) or ``"e2m1"`` (W4A4).
    """
    e = tl.program_id(0).to(tl.int64)
    nb = tl.program_id(1).to(tl.int64)

    cnt = tl.load(counts_ptr + e).to(tl.int64)
    if cnt == 0:
        return
    s0 = tl.load(starts_ptr + e).to(tl.int64)

    n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = n_offs < INTER
    w1_base = w1_ptr + e * w1_se + n_offs[:, None] * w1_sn
    w1s_base = w1s_ptr + e * w1s_se + n_offs[:, None] * w1s_sn

    N_SCALE_BLKS: tl.constexpr = BLOCK_N // 32
    K_PACKED: tl.constexpr = BLOCK_K // 2
    K_SCALES: tl.constexpr = BLOCK_K // 32
    USE_FP4: tl.constexpr = ACT_FMT == "e2m1"

    m_tile = tl.arange(0, BLOCK_M).to(tl.int64)
    kp_offs = tl.arange(0, K_PACKED).to(tl.int64)
    ks_offs = tl.arange(0, K_SCALES).to(tl.int64)
    ka_offs = tl.arange(0, K_PACKED if USE_FP4 else BLOCK_K).to(tl.int64)

    for r_start in range(0, cnt, BLOCK_M):
        r_idx = r_start + m_tile
        r_live = r_idx < cnt
        pair = tl.load(pair_sorted_ptr + s0 + r_idx, mask=r_live, other=0).to(tl.int64)
        tok = pair // TOPK

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_base in range(0, H, BLOCK_K):
            a_col = (k_base // 2 if USE_FP4 else k_base) + ka_offs
            a_tile = tl.load(
                xq_ptr + tok[:, None] * xq_s0 + a_col[None, :],
                mask=r_live[:, None],
                other=0,
            )
            sa_tile = tl.load(
                xs_ptr + tok[:, None] * xs_s0 + (k_base // 32 + ks_offs)[None, :],
                mask=r_live[:, None],
                other=0,
            )
            b_tile = tl.load(
                w1_base + (k_base // 2 + kp_offs)[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            sb_tile = tl.load(
                w1s_base + (k_base // 32 + ks_offs)[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            acc = tl.dot_scaled(a_tile, sa_tile, ACT_FMT, tl.trans(b_tile), sb_tile, "e2m1", acc=acc)

        h_act = _triton_clamped_relu2(acc, clamp_limit, inv_clamp_limit)
        hs_cols = nb * N_SCALE_BLKS + tl.arange(0, N_SCALE_BLKS).to(tl.int64)
        hs_mask = r_live[:, None] & (hs_cols[None, :] < (INTER // 32))
        if USE_FP4:
            hq_tile, hs_tile = _triton_quant_mxfp4_tile(h_act, BLOCK_M, N_SCALE_BLKS)
            hq_cols = nb * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2).to(tl.int64)
            tl.store(
                hq_ptr + pair[:, None] * hq_s0 + hq_cols[None, :],
                hq_tile,
                mask=r_live[:, None] & (hq_cols[None, :] < (INTER // 2)),
            )
        else:
            hq_tile, hs_tile = _triton_quant_mxfp8_tile(h_act, BLOCK_M, N_SCALE_BLKS)
            tl.store(
                hq_ptr + pair[:, None] * hq_s0 + n_offs[None, :],
                hq_tile,
                mask=r_live[:, None] & n_mask[None, :],
            )
        tl.store(hs_ptr + pair[:, None] * hs_s0 + hs_cols[None, :], hs_tile, mask=hs_mask)


@_jit
def _ml5_moe_fc2_dot_scaled_kernel(
    hq_ptr,
    hq_s0,
    hs_ptr,
    hs_s0,
    pair_sorted_ptr,
    counts_ptr,
    starts_ptr,
    topk_w_ptr,
    w2_ptr,
    w2_se,
    w2_sn,
    w2s_ptr,
    w2s_se,
    w2s_sn,
    y_ptr,
    y_s0,
    routed_scale,
    H: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ACT_FMT: tl.constexpr,
):
    """FC2 ``tl.dot_scaled`` + ``topk_w * routed_scale`` per routed pair."""
    e = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)

    cnt = tl.load(counts_ptr + e).to(tl.int64)
    if cnt == 0:
        return
    s0 = tl.load(starts_ptr + e).to(tl.int64)

    n_offs = hb * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = n_offs < H
    w2_base = w2_ptr + e * w2_se + n_offs[:, None] * w2_sn
    w2s_base = w2s_ptr + e * w2s_se + n_offs[:, None] * w2s_sn

    K_PACKED: tl.constexpr = BLOCK_K // 2
    K_SCALES: tl.constexpr = BLOCK_K // 32
    USE_FP4: tl.constexpr = ACT_FMT == "e2m1"

    m_tile = tl.arange(0, BLOCK_M).to(tl.int64)
    kp_offs = tl.arange(0, K_PACKED).to(tl.int64)
    ks_offs = tl.arange(0, K_SCALES).to(tl.int64)
    ka_offs = tl.arange(0, K_PACKED if USE_FP4 else BLOCK_K).to(tl.int64)

    for r_start in range(0, cnt, BLOCK_M):
        r_idx = r_start + m_tile
        r_live = r_idx < cnt
        pair = tl.load(pair_sorted_ptr + s0 + r_idx, mask=r_live, other=0).to(tl.int64)
        tw = tl.load(topk_w_ptr + pair, mask=r_live, other=0.0).to(tl.float32) * routed_scale

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_base in range(0, INTER, BLOCK_K):
            a_col = (k_base // 2 if USE_FP4 else k_base) + ka_offs
            a_tile = tl.load(
                hq_ptr + pair[:, None] * hq_s0 + a_col[None, :],
                mask=r_live[:, None],
                other=0,
            )
            sa_tile = tl.load(
                hs_ptr + pair[:, None] * hs_s0 + (k_base // 32 + ks_offs)[None, :],
                mask=r_live[:, None],
                other=0,
            )
            b_tile = tl.load(
                w2_base + (k_base // 2 + kp_offs)[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            sb_tile = tl.load(
                w2s_base + (k_base // 32 + ks_offs)[None, :],
                mask=n_mask[:, None],
                other=0,
            )
            acc = tl.dot_scaled(a_tile, sa_tile, ACT_FMT, tl.trans(b_tile), sb_tile, "e2m1", acc=acc)

        tl.store(
            y_ptr + pair[:, None] * y_s0 + n_offs[None, :],
            acc * tw[:, None],
            mask=r_live[:, None] & n_mask[None, :],
        )


@_jit
def _ml5_moe_combine_kernel(
    y_ptr,
    y_s0,
    local_ids_ptr,
    out_ptr,
    out_s0,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Deterministic per-token reduction over active local ``top_k`` pairs."""
    tok = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)
    h_offs = hb * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = h_offs < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_pair = tok * TOPK
    for s in tl.static_range(TOPK):
        e = tl.load(local_ids_ptr + base_pair + s)
        if e >= 0:
            acc += tl.load(y_ptr + (base_pair + s) * y_s0 + h_offs, mask=h_mask, other=0.0)
    tl.store(out_ptr + tok * out_s0 + h_offs, acc.to(out_ptr.dtype.element_ty), mask=h_mask)


# ---------------------------------------------------------------------------
# Regime 2 (M < M_CROSSOVER): Token-major W4A16 MXFP4 GEMV (same weights!)
# ---------------------------------------------------------------------------
@_jit
def _ml5_moe_w4a16_fc1_gemv_kernel(
    x_ptr,
    x_s0,
    local_ids_ptr,
    w1_ptr,
    w1_se,
    w1_sn,
    w1s_ptr,
    w1s_se,
    w1s_sn,
    h_ptr,
    h_s0,
    clamp_limit,
    inv_clamp_limit,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Token-major W4A16 MXFP4 FC1 GEMV with fused ``clamped_relu2_no_mul``.

    Operates directly on the EXACT SAME resident ``w1 [E, I, H//2]`` and
    ``w1_scale [E, I, H//32]`` tensors used by the ``M >= M_CROSSOVER`` MMA path.
    """
    pair = tl.program_id(0).to(tl.int64)
    nb = tl.program_id(1).to(tl.int64)

    e = tl.load(local_ids_ptr + pair).to(tl.int64)
    if e < 0:
        return

    tok = pair // TOPK
    n_offs = nb * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = n_offs < INTER
    w1_base = w1_ptr + e * w1_se + n_offs[:, None] * w1_sn
    w1s_base = w1s_ptr + e * w1s_se + n_offs[:, None] * w1s_sn

    K_PACKED: tl.constexpr = BLOCK_K // 2
    kp_offs = tl.arange(0, K_PACKED).to(tl.int64)
    k_even = kp_offs * 2
    k_odd = k_even + 1
    blk_of_pair = kp_offs // 16  # 16 packed bytes = 32 elements = 1 MX block

    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_base in range(0, H, BLOCK_K):
        x_even = tl.load(x_ptr + tok * x_s0 + k_base + k_even).to(tl.float32)
        x_odd = tl.load(x_ptr + tok * x_s0 + k_base + k_odd).to(tl.float32)
        packed = tl.load(w1_base + (k_base // 2 + kp_offs)[None, :], mask=n_mask[:, None], other=0)
        sc_u8 = tl.load(
            w1s_base + (k_base // 32 + blk_of_pair)[None, :],
            mask=n_mask[:, None],
            other=0,
        )
        sf = _triton_e8m0_to_f32(sc_u8)
        w_even = _triton_decode_e2m1_nibble(packed & 0xF) * sf
        w_odd = _triton_decode_e2m1_nibble((packed >> 4) & 0xF) * sf
        acc += tl.sum(w_even * x_even[None, :] + w_odd * x_odd[None, :], axis=1)

    h_act = _triton_clamped_relu2(acc, clamp_limit, inv_clamp_limit)
    tl.store(h_ptr + pair * h_s0 + n_offs, h_act.to(h_ptr.dtype.element_ty), mask=n_mask)


@_jit
def _ml5_moe_w4a16_fc2_combine_kernel(
    h_ptr,
    h_s0,
    local_ids_ptr,
    topk_w_ptr,
    w2_ptr,
    w2_se,
    w2_sn,
    w2s_ptr,
    w2s_se,
    w2s_sn,
    out_ptr,
    out_s0,
    routed_scale,
    TOPK: tl.constexpr,
    H: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Token-major W4A16 MXFP4 FC2 GEMV + ``topk_w * routed_scale`` combine."""
    tok = tl.program_id(0).to(tl.int64)
    hb = tl.program_id(1).to(tl.int64)

    n_offs = hb * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
    n_mask = n_offs < H

    K_PACKED: tl.constexpr = BLOCK_K // 2
    kp_offs = tl.arange(0, K_PACKED).to(tl.int64)
    k_even = kp_offs * 2
    k_odd = k_even + 1
    blk_of_pair = kp_offs // 16

    out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    base_pair = tok * TOPK
    for s in tl.static_range(TOPK):
        pair = base_pair + s
        e = tl.load(local_ids_ptr + pair).to(tl.int64)
        if e >= 0:
            tw = tl.load(topk_w_ptr + pair).to(tl.float32) * routed_scale
            w2_base = w2_ptr + e * w2_se + n_offs[:, None] * w2_sn
            w2s_base = w2s_ptr + e * w2s_se + n_offs[:, None] * w2s_sn
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
            for k_base in range(0, INTER, BLOCK_K):
                h_even = tl.load(h_ptr + pair * h_s0 + k_base + k_even).to(tl.float32)
                h_odd = tl.load(h_ptr + pair * h_s0 + k_base + k_odd).to(tl.float32)
                packed = tl.load(
                    w2_base + (k_base // 2 + kp_offs)[None, :],
                    mask=n_mask[:, None],
                    other=0,
                )
                sc_u8 = tl.load(
                    w2s_base + (k_base // 32 + blk_of_pair)[None, :],
                    mask=n_mask[:, None],
                    other=0,
                )
                sf = _triton_e8m0_to_f32(sc_u8)
                w_even = _triton_decode_e2m1_nibble(packed & 0xF) * sf
                w_odd = _triton_decode_e2m1_nibble((packed >> 4) & 0xF) * sf
                acc += tl.sum(w_even * h_even[None, :] + w_odd * h_odd[None, :], axis=1)
            out_acc += tw * acc

    tl.store(out_ptr + tok * out_s0 + n_offs, out_acc.to(out_ptr.dtype.element_ty), mask=n_mask)


# ---------------------------------------------------------------------------
# Runtime dispatcher & install() hook skeleton
# ---------------------------------------------------------------------------
def _require_sm120(dev: torch.device, where: str, capability_fn=None) -> tuple[int, int]:
    if capability_fn is not None:
        cap = capability_fn(dev)
    elif dev.type == "cuda":
        cap = torch.cuda.get_device_capability(dev)
    else:
        cap = None
    if cap is None or cap[0] != 12:
        raise RuntimeError(
            f"{MARKER} {where}: requires SM120 GPU (capability 12.x), got {dev} ({cap}); "
            "failing closed"
        )
    return cap


def _build_expert_route(
    local_ids: torch.Tensor, e_local: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic ``(pair_sorted, counts, starts)`` for active local pairs.

    Uses fixed-size ``scatter_add_`` instead of ``torch.bincount`` (which performs
    a D2H ``.max().item()`` sync on CUDA and fails CUDA-graph capture).
    """
    flat = local_ids.reshape(-1).to(torch.int64)
    keys = torch.where(flat >= 0, flat, torch.full_like(flat, e_local))
    order = torch.argsort(keys, stable=True).to(torch.int32)
    counts_full = torch.zeros((e_local + 1,), dtype=torch.int32, device=keys.device)
    if keys.numel() > 0:
        counts_full.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.int32))
    counts = counts_full[:e_local]
    starts = torch.cumsum(counts, dim=0, dtype=torch.int32) - counts
    return order.contiguous(), counts.contiguous(), starts.contiguous()


def ml5_moe_mxfp4_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    clamp_limit: float = DEFAULT_CLAMP_LIMIT,
    routed_scale: float = 1.0,
    expert_map: torch.Tensor | None = None,
    act_mode: str | None = None,
    min_m: int | None = None,
) -> torch.Tensor:
    """Single-layout SM120 MXFP4 MoE forward (MMA for ``M >= min_m``, W4A16 GEMV below)."""
    if triton is None:
        raise RuntimeError(f"{MARKER} Triton is not installed")
    _require_sm120(x.device, "ml5_moe_mxfp4_forward")
    m, h, inter, e_local, top_k = validate_shapes(
        x, w1, w1_scale, w2, w2_scale, topk_weights, topk_ids
    )
    out = torch.empty((m, h), dtype=x.dtype, device=x.device)
    if m == 0:
        return out

    x_c = x.contiguous()
    tw_c = topk_weights.to(torch.float32).contiguous()
    local_ids = map_local_experts(topk_ids, e_local, expert_map).contiguous()
    crossover = m_crossover() if min_m is None else int(min_m)
    inv_limit = 1.0 / float(clamp_limit)

    if m < crossover:
        # Token-major W4A16 GEMV directly on the single resident MXFP4 weights.
        pairs = m * top_k
        h_buf = torch.empty((pairs, inter), dtype=x.dtype, device=x.device)
        block_n1, block_k1 = 64, 64
        _ml5_moe_w4a16_fc1_gemv_kernel[(pairs, triton.cdiv(inter, block_n1))](
            x_c,
            x_c.stride(0),
            local_ids,
            w1,
            w1.stride(0),
            w1.stride(1),
            w1_scale,
            w1_scale.stride(0),
            w1_scale.stride(1),
            h_buf,
            h_buf.stride(0),
            float(clamp_limit),
            inv_limit,
            TOPK=top_k,
            H=h,
            INTER=inter,
            BLOCK_N=block_n1,
            BLOCK_K=block_k1,
            num_warps=4,
        )
        block_n2, block_k2 = 64, 64
        _ml5_moe_w4a16_fc2_combine_kernel[(m, triton.cdiv(h, block_n2))](
            h_buf,
            h_buf.stride(0),
            local_ids,
            tw_c,
            w2,
            w2.stride(0),
            w2.stride(1),
            w2_scale,
            w2_scale.stride(0),
            w2_scale.stride(1),
            out,
            out.stride(0),
            float(routed_scale),
            TOPK=top_k,
            H=h,
            INTER=inter,
            BLOCK_N=block_n2,
            BLOCK_K=block_k2,
            num_warps=4,
        )
        return out

    # Expert-grouped tl.dot_scaled MMA (e4m3 x e2m1 default, or e2m1 x e2m1).
    mode = act_mode_env() if act_mode is None else act_mode
    if mode not in VALID_ACT_MODES:
        raise ValueError(f"{MARKER} act_mode={mode!r}: want one of {VALID_ACT_MODES}")
    use_fp4 = mode == "fp4"
    act_fmt = "e2m1" if use_fp4 else "e4m3"
    pairs = m * top_k
    pair_sorted, counts, starts = _build_expert_route(local_ids, e_local)

    xq = torch.empty(
        (m, h // 2 if use_fp4 else h),
        dtype=torch.uint8 if use_fp4 else torch.float8_e4m3fn,
        device=x.device,
    )
    xs = torch.empty((m, h // MXFP_BLOCK), dtype=torch.uint8, device=x.device)
    _ml5_moe_quant_x_kernel[(triton.cdiv(m, 16),)](
        x_c,
        x_c.stride(0),
        xq,
        xq.stride(0),
        xs,
        xs.stride(0),
        m,
        H=h,
        BLOCK_M=16,
        USE_FP4=use_fp4,
        num_warps=4,
    )

    hq = torch.empty(
        (pairs, inter // 2 if use_fp4 else inter),
        dtype=torch.uint8 if use_fp4 else torch.float8_e4m3fn,
        device=x.device,
    )
    hs = torch.empty((pairs, inter // MXFP_BLOCK), dtype=torch.uint8, device=x.device)
    block_m, block_n1, block_k1 = 32, 64, 64
    _ml5_moe_fc1_dot_scaled_kernel[(e_local, triton.cdiv(inter, block_n1))](
        xq,
        xq.stride(0),
        xs,
        xs.stride(0),
        pair_sorted,
        counts,
        starts,
        w1,
        w1.stride(0),
        w1.stride(1),
        w1_scale,
        w1_scale.stride(0),
        w1_scale.stride(1),
        hq,
        hq.stride(0),
        hs,
        hs.stride(0),
        float(clamp_limit),
        inv_limit,
        TOPK=top_k,
        H=h,
        INTER=inter,
        BLOCK_M=block_m,
        BLOCK_N=block_n1,
        BLOCK_K=block_k1,
        ACT_FMT=act_fmt,
        num_warps=4,
    )

    y = torch.empty((pairs, h), dtype=torch.float32, device=x.device)
    block_n2, block_k2 = 64, 64
    _ml5_moe_fc2_dot_scaled_kernel[(e_local, triton.cdiv(h, block_n2))](
        hq,
        hq.stride(0),
        hs,
        hs.stride(0),
        pair_sorted,
        counts,
        starts,
        tw_c,
        w2,
        w2.stride(0),
        w2.stride(1),
        w2_scale,
        w2_scale.stride(0),
        w2_scale.stride(1),
        y,
        y.stride(0),
        float(routed_scale),
        H=h,
        INTER=inter,
        BLOCK_M=block_m,
        BLOCK_N=block_n2,
        BLOCK_K=block_k2,
        ACT_FMT=act_fmt,
        num_warps=4,
    )

    _ml5_moe_combine_kernel[(m, triton.cdiv(h, 128))](
        y,
        y.stride(0),
        local_ids,
        out,
        out.stride(0),
        H=h,
        TOPK=top_k,
        BLOCK_H=128,
        num_warps=4,
    )
    return out


def _is_clamped_relu2_no_mul(activation: Any) -> bool:
    if isinstance(activation, str):
        return activation == "clamped_relu2_no_mul"
    val = getattr(activation, "value", None)
    name = getattr(activation, "name", None)
    return val == "clamped_relu2_no_mul" or name == "CLAMPED_RELU2_NO_MUL"


def _backend_name(backend: Any) -> str:
    """Normalize a vLLM Mxfp4MoeBackend (or test stand-in) to an upper-case name."""
    if backend is None:
        return ""
    for attr in ("name", "value"):
        val = getattr(backend, attr, None)
        if isinstance(val, str) and val:
            return val.upper()
    return str(backend).upper()


def _check_checkpoint_weight_layout(layer: Any, backend: Any = None) -> None:
    """Fail closed unless the layer holds the single checkpoint MXFP4 layout.

    The custom kernel reads the checkpoint layout directly:
      w13_weight       uint8 [E_local, I, H_lat // 2]
      w13_weight_scale uint8 [E_local, I, H_lat // 32]
      w2_weight        uint8 [E_local, H_lat, I // 2]
      w2_weight_scale  uint8 [E_local, H_lat, I // 32]

    vLLM's Marlin (and other repacking) backends replace these tensors with
    repacked/swizzled layouts during process_weights_after_loading. Refuse
    loudly instead of computing on the wrong layout.
    """
    name = _backend_name(backend)
    if name and name not in ("EMULATION", "NONE"):
        raise RuntimeError(
            f"{MARKER} refusing backend {name}: weights are repacked/swizzled "
            "away from the checkpoint MXFP4 layout (e.g. Marlin weight "
            "repacking); the single-layout kernel requires checkpoint "
            "[E, I, H//2] uint8 + UE8M0 scales. Fail closed."
        )

    w1 = getattr(layer, "w13_weight", None)
    w1s = getattr(layer, "w13_weight_scale", None)
    w2 = getattr(layer, "w2_weight", None)
    w2s = getattr(layer, "w2_weight_scale", None)
    missing = [
        n
        for n, t in (
            ("w13_weight", w1),
            ("w13_weight_scale", w1s),
            ("w2_weight", w2),
            ("w2_weight_scale", w2s),
        )
        if not isinstance(t, torch.Tensor)
    ]
    if missing:
        raise RuntimeError(
            f"{MARKER} Marlin weight repacking mismatch: missing checkpoint "
            f"MXFP4 tensor(s) {missing}; the single-layout kernel requires "
            "w13_weight/w13_weight_scale/w2_weight/w2_weight_scale in the "
            "checkpoint layout. Fail closed."
        )
    if w1.dim() != 3 or w2.dim() != 3:
        raise RuntimeError(
            f"{MARKER} Marlin weight repacking mismatch: expected 3D checkpoint "
            f"weights, got w13_weight={tuple(w1.shape)} "
            f"w2_weight={tuple(w2.shape)}. Fail closed."
        )
    e_local, inter, h_half = (int(v) for v in w1.shape)
    h = h_half * 2
    expected = {
        "w13_weight": ((e_local, inter, h // 2), torch.uint8),
        "w13_weight_scale": ((e_local, inter, h // MXFP_BLOCK), torch.uint8),
        "w2_weight": ((e_local, h, inter // 2), torch.uint8),
        "w2_weight_scale": ((e_local, h, inter // MXFP_BLOCK), torch.uint8),
    }
    actual = {
        "w13_weight": (tuple(w1.shape), w1.dtype),
        "w13_weight_scale": (tuple(w1s.shape), w1s.dtype),
        "w2_weight": (tuple(w2.shape), w2.dtype),
        "w2_weight_scale": (tuple(w2s.shape), w2s.dtype),
    }
    for key, (shape, dtype) in expected.items():
        got_shape, got_dtype = actual[key]
        if got_shape != shape or got_dtype != dtype:
            raise RuntimeError(
                f"{MARKER} Marlin weight repacking mismatch: {key} is "
                f"{got_shape}:{got_dtype}, expected checkpoint layout "
                f"{shape}:{dtype}. The single-layout kernel cannot read "
                "repacked/swizzled weights. Fail closed."
            )
    if h % 64 != 0 or inter % 64 != 0:
        raise RuntimeError(
            f"{MARKER} Marlin weight repacking mismatch: H={h} and I={inter} "
            "must be multiples of 64 (two 32-element MXFP blocks). Fail closed."
        )


def _resolve_native_backend(mxfp4_mod: Any) -> Any:
    """Resolve the EMULATION backend enum (or string sentinel) for the hook."""
    enum_cls = getattr(mxfp4_mod, "Mxfp4MoeBackend", None)
    if enum_cls is not None:
        emu = getattr(enum_cls, "EMULATION", None)
        if emu is not None:
            return emu
    try:
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
            Mxfp4MoeBackend,
        )

        return Mxfp4MoeBackend.EMULATION
    except Exception:
        return "EMULATION"


def _is_qualifying_layer(method: Any, layer: Any) -> bool:
    """True only for the ML5 single-layout non-gated MXFP4 MoE contract."""
    activation = getattr(
        layer, "activation", getattr(getattr(method, "moe", None), "activation", None)
    )
    if not _is_clamped_relu2_no_mul(activation):
        return False
    moe = getattr(method, "moe", None)
    if getattr(moe, "w13_num_shards", 1) != 1:
        return False
    if getattr(layer, "shared_experts", None) is not None:
        return False
    if getattr(moe, "shared_expert_prefix", None) is not None:
        return False
    if getattr(moe, "is_fused_shared_expert_requested", False):
        return False
    if getattr(moe, "has_bias", False):
        return False
    if (
        getattr(layer, "w13_bias", None) is not None
        or getattr(layer, "w2_bias", None) is not None
    ):
        return False
    return True


def install(mxfp4_mod=None, *, capability_fn=None) -> bool:
    """Install the single-layout SM120 MXFP4 MoE hook when ``SUFFIX_ML5_MOE_MXFP4=1``.

    Fails closed loud on non-SM120 GPUs, non-matching MoE activations
    (anything other than ``clamped_relu2_no_mul``), or gated/multi-shard
    ``w13`` weights.
    """
    if not gate_on():
        return False

    # Validate env knobs immediately at startup.
    min_m = m_crossover()
    mode = act_mode_env()

    if capability_fn is not None:
        _require_sm120(torch.device("cuda", 0), "install", capability_fn=capability_fn)
    elif torch.cuda.is_available():
        _require_sm120(torch.device("cuda", torch.cuda.current_device()), "install")
    else:
        raise RuntimeError(
            f"{MARKER} {GATE}=1 requires an SM120 CUDA device, but CUDA is unavailable"
        )

    if mxfp4_mod is None:
        try:
            import vllm.model_executor.layers.quantization.mxfp4 as mxfp4_mod
        except ImportError as exc:
            raise RuntimeError(
                f"{MARKER} {GATE}=1 but vllm.model_executor.layers.quantization.mxfp4 "
                f"could not be imported: {exc}"
            ) from exc

    cls = getattr(mxfp4_mod, "Mxfp4MoEMethod", None)
    if cls is None or not hasattr(cls, "apply"):
        raise RuntimeError(
            f"{MARKER} anchor drift in {getattr(mxfp4_mod, '__name__', mxfp4_mod)}: "
            "missing Mxfp4MoEMethod.apply"
        )
    if not hasattr(cls, "process_weights_after_loading"):
        raise RuntimeError(
            f"{MARKER} anchor drift in {getattr(mxfp4_mod, '__name__', mxfp4_mod)}: "
            "missing Mxfp4MoEMethod.process_weights_after_loading"
        )
    if getattr(cls, "__suffix_ml5_moe_mxfp4_installed__", False):
        return True

    orig_apply = cls.apply
    orig_process_weights_after_loading = cls.process_weights_after_loading
    native_backend = _resolve_native_backend(mxfp4_mod)

    def _ml5_mxfp4_process_weights_after_loading(self, layer):
        if _is_qualifying_layer(self, layer):
            # Validate the resident checkpoint layout before accepting it.
            # The custom kernel reads these tensors directly; never let
            # Marlin repack them.
            _check_checkpoint_weight_layout(layer, None)
            self.mxfp4_backend = native_backend
            self.moe_kernel = None
            self.moe_quant_config = None
            self._suffix_ml5_native_checkpoint = True
            if not _INSTALLED["native_logged"]:
                _INSTALLED["native_logged"] = True
                _log(
                    "retaining checkpoint MXFP4 layout (no Marlin repack; "
                    f"mxfp4_backend -> {_backend_name(native_backend)})"
                )
            return
        return orig_process_weights_after_loading(self, layer)

    def _ml5_mxfp4_apply(
        self,
        layer,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts=None,
        shared_experts_input=None,
    ):
        _require_sm120(x.device, "Mxfp4MoEMethod.apply", capability_fn=capability_fn)
        activation = getattr(layer, "activation", getattr(getattr(self, "moe", None), "activation", None))
        if not _is_clamped_relu2_no_mul(activation):
            raise RuntimeError(
                f"{MARKER} refusing non-matching activation {activation!r} "
                "(requires clamped_relu2_no_mul; fail closed)"
            )
        w13_shards = getattr(getattr(self, "moe", None), "w13_num_shards", 1)
        if w13_shards != 1:
            raise RuntimeError(
                f"{MARKER} refusing gated MoE with w13_num_shards={w13_shards} "
                "(MistralLarge5 non-gated w1-only contract requires w13_num_shards=1)"
            )
        if shared_experts is not None:
            raise RuntimeError(
                f"{MARKER} fused shared_experts inside routed apply is not supported "
                "(MistralLarge5 executes shared_experts separately)"
            )
        _check_checkpoint_weight_layout(layer, getattr(self, "mxfp4_backend", None))
        limit = getattr(
            layer,
            "activation_clamped_relu2_limit",
            getattr(
                getattr(self, "moe", None),
                "activation_clamped_relu2_limit",
                DEFAULT_CLAMP_LIMIT,
            ),
        )
        if limit is None:
            limit = DEFAULT_CLAMP_LIMIT
        return ml5_moe_mxfp4_forward(
            x,
            layer.w13_weight,
            layer.w13_weight_scale,
            layer.w2_weight,
            layer.w2_weight_scale,
            topk_weights,
            topk_ids,
            clamp_limit=float(limit),
            routed_scale=1.0,
            expert_map=getattr(layer, "expert_map", None),
            act_mode=mode,
            min_m=min_m,
        )

    cls.apply = _ml5_mxfp4_apply
    cls.process_weights_after_loading = _ml5_mxfp4_process_weights_after_loading
    cls.__suffix_ml5_moe_mxfp4_installed__ = True
    _INSTALLED.update(
        done=True,
        orig_apply=orig_apply,
        orig_process_weights_after_loading=orig_process_weights_after_loading,
        native_backend=native_backend,
    )
    _log(
        f"ACTIVE: single-layout SM120 MXFP4 MoE armed on Mxfp4MoEMethod "
        f"(W4A16 GEMV M<{min_m}, tl.dot_scaled {mode}xFP4 M>={min_m}, "
        f"clamped_relu2_no_mul; native checkpoint layout retained, no Marlin repack)."
    )
    return True
