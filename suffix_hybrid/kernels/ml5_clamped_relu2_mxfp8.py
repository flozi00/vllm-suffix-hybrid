# SPDX-License-Identifier: Apache-2.0
"""SM120 fused Clamped-ReLU^2 + MXFP8 dynamic quantization for MistralLarge5.

Gate: ``SUFFIX_SM120_CLAMPED_RELU2_MXFP8=1`` (default OFF).

Target: ``nemochonk_vllm.model.mlp.ClampedReLU2FeedForward.forward``.
In stock ML5, every dense FFN / MoE shared-expert / MTP dense MLP runs:
  1. ``w1`` (ColumnParallelLinear -> BF16 ``[M, D]``)
  2. ``mistral_large5_clamped_relu2`` (Triton kernel -> BF16 ``[M, D]``)
  3. ``w2`` (RowParallelLinear with MXFP8 input quant -> separate FlashInfer
     MXFP8 quantize launch -> MXFP8 GEMM).

This module fuses steps (2) and (3a) into ONE Triton kernel
``_clamped_relu2_mxfp8_quant_kernel``:
  - computes ``y = relu(clamp_scale * tanh(x / clamp_scale))^2`` rounded to BF16
    (matching stock ``nemochonk_vllm.model.mlp._clamped_relu2_kernel``);
  - computes per-32 UE8M0 scales using ``nemochonk_vllm.model.wide_residual``'s
    exact IEEE-754 bit arithmetic (including zero/subnormal handling);
  - quantizes to ``torch.float8_e4m3fn`` with ``rtne`` rounding;
  - writes ``F8_128x4`` swizzled UE8M0 scale bytes, zeroing padding rows
    ``M <= row < ceil128(M)`` and any padding group columns
    ``G <= g < ceil4(G)``;
  - passes ``QuantizedActivation(..., kMxfp8Dynamic)`` directly to
    ``call_row_parallel(self.w2, qa)`` when
    ``get_input_quant_key(self.w2) == kMxfp8Dynamic``.

Eliminates 1 full BF16 activation HBM round-trip + 1 kernel launch per FFN layer.
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
from typing import Any

import torch

try:
    from vllm.triton_utils import tl, tldevice, triton

    _HAS_TRITON = True
except ImportError:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice as tldevice

        _HAS_TRITON = True
    except ImportError:
        triton = tl = tldevice = None  # type: ignore[assignment]
        _HAS_TRITON = False

GATE_ENV = "SUFFIX_SM120_CLAMPED_RELU2_MXFP8"
TAG = "[suffix ml5-clamped-relu2-mxfp8]"
TARGET_MODULE = "nemochonk_vllm.model.mlp"
CUSTOM_OP_NAME = "suffix_ml5_clamped_relu2_mxfp8"

MXFP8_GROUP_SIZE = 32
FP8_E4M3_MAX = 448.0
DEFAULT_BLOCK_G = 32  # 32 groups x 32 elems = 1024 elems per CTA (multiple of 4)

_STATE: dict[str, Any] = {
    "installed": False,
    "patched": False,
    "sm120_checked": False,
    "op_registered": False,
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


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def mxfp8_scale_num_bytes(num_tokens: int, width: int) -> int:
    """Flat byte length of ``F8_128x4`` swizzled UE8M0 scales for ``[M, D]``.

    Equals ``ceil128(M) * (D // 32)`` whenever ``D % 128 == 0`` (matching
    ``wide_residual.py``) and ``ceil128(M) * ceil4(D // 32) * 4`` for any
    ``D % 32 == 0``.
    """
    if width % MXFP8_GROUP_SIZE != 0:
        raise ValueError(
            f"{TAG} width {width} must be a multiple of {MXFP8_GROUP_SIZE}"
        )
    n_groups = width // MXFP8_GROUP_SIZE
    return cdiv(num_tokens, 128) * 128 * cdiv(n_groups, 4) * 4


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
# Triton GPU kernel (CUDA-graph safe, zero host syncs, PDL-aware)
# ---------------------------------------------------------------------------
@_triton_jit(do_not_specialize=["num_tokens"])
def _clamped_relu2_mxfp8_quant_kernel(
    x_ptr,
    q_ptr,
    scale_ptr,
    num_tokens,
    x_row_stride,
    clamp_scale,
    inv_clamp_scale,
    WIDTH: tl.constexpr,
    N_GROUPS: tl.constexpr,
    N_GROUPS_PAD: tl.constexpr,
    N_GROUPS_4: tl.constexpr,
    BLOCK_G: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    """Fused clamped-ReLU^2 (rounded to BF16) + per-32 MXFP8 E4M3 quantization
    with ``F8_128x4`` swizzled UE8M0 scales.

    Grid: ``(ceil128(num_tokens), cdiv(N_GROUPS_PAD, BLOCK_G))``.
    Padding rows ``num_tokens <= row < ceil128(num_tokens)`` skip activation
    loads/math and zero only their swizzled scale bytes.
    """
    row = tl.program_id(0).to(tl.int64)
    g_tile = tl.program_id(1).to(tl.int64)
    valid_row = row < num_tokens

    groups = g_tile * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
    g_pad_mask = groups < N_GROUPS_PAD

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    sf_offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (row % 32) * 16
        + ((row % 128) // 32) * 4
        + (row // 128) * 512 * N_GROUPS_4
    )

    if valid_row:
        offs = groups[:, None] * 32 + tl.arange(0, 32).to(tl.int64)[None, :]
        col_mask = offs < WIDTH

        # 1. Clamped ReLU^2 rounded to BF16 (matching nemochonk_vllm/model/mlp.py)
        x = tl.load(x_ptr + row * x_row_stride + offs, mask=col_mask, other=0.0).to(
            tl.float32
        )
        clamped = clamp_scale * tldevice.tanh(x * inv_clamp_scale)
        relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
        y_bf16 = (relu * relu).to(tl.bfloat16)
        y = y_bf16.to(tl.float32)

        # 2. Per-32 UE8M0 scale (exact wide_residual.py bit arithmetic)
        bits = (tl.max(tl.abs(y), axis=1) * (1.0 / 448.0)).to(
            tl.int32, bitcast=True
        )
        exponent = (bits >> 23) & 0xFF
        mantissa = bits & 0x7FFFFF
        round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
        e8m0 = tl.minimum(exponent + round_up.to(tl.int32), 254)
        inv_scale = tl.where(
            e8m0 == 0,
            0.0,
            ((254 - e8m0) << 23).to(tl.float32, bitcast=True),
        )

        # 3. Quantize to FP8 E4M3FN (rtne) and store
        q = tl.maximum(tl.minimum(y * inv_scale[:, None], 448.0), -448.0)
        tl.store(
            q_ptr + row * WIDTH + offs,
            q.to(tl.float8e4nv, fp_downcast_rounding="rtne"),
            mask=col_mask,
        )

        # 4. Store swizzled UE8M0 scale (zeroing padding group columns >= N_GROUPS)
        e8m0_out = tl.where(groups < N_GROUPS, e8m0, 0)
        tl.store(scale_ptr + sf_offs, e8m0_out.to(tl.uint8), mask=g_pad_mask)
    else:
        zeros = tl.zeros((BLOCK_G,), dtype=tl.uint8)
        tl.store(scale_ptr + sf_offs, zeros, mask=g_pad_mask)


# ---------------------------------------------------------------------------
# Pure-PyTorch reference (K3 oracle + exact CPU/GPU math & swizzle spec)
# ---------------------------------------------------------------------------
def clamped_relu2_mxfp8_reference(
    x: torch.Tensor,
    clamp_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch reference for fused clamped-ReLU^2 + MXFP8 quant.

    Args:
        x: ``[M, D]`` BF16 (or FP32/FP16) input tensor, ``D % 32 == 0``.
        clamp_scale: positive tanh clamp scale (``> 0``).

    Returns:
        ``(q, scale)`` where:
          - ``q`` is ``[M, D]`` ``torch.float8_e4m3fn``
          - ``scale`` is ``[ceil128(M) * ceil4(D // 32) * 4]`` ``torch.uint8``
            in ``F8_128x4`` swizzle order with padding rows & columns zeroed.
    """
    if x.ndim != 2:
        raise ValueError(f"{TAG} expected 2D tensor [M, D], got {tuple(x.shape)}")
    M, D = x.shape
    if D % MXFP8_GROUP_SIZE != 0:
        raise ValueError(
            f"{TAG} width D={D} must be a multiple of {MXFP8_GROUP_SIZE}"
        )
    if clamp_scale <= 0.0:
        raise ValueError(f"{TAG} clamp_scale must be > 0, got {clamp_scale}")

    n_groups = D // MXFP8_GROUP_SIZE
    n_groups_4 = cdiv(n_groups, 4)
    num_scale_bytes = mxfp8_scale_num_bytes(M, D)

    if M == 0:
        return (
            torch.empty((0, D), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((0,), dtype=torch.uint8, device=x.device),
        )

    # 1. Clamped ReLU^2 rounded to BF16 (matching nemochonk_vllm/model/mlp.py)
    xf = x.float()
    inv_clamp_scale = float(torch.tensor(1.0 / clamp_scale, dtype=torch.float32).item())
    clamped = float(clamp_scale) * torch.tanh(xf * inv_clamp_scale)
    relu = torch.maximum(torch.zeros_like(clamped), clamped)
    y_bf16 = (relu * relu).to(torch.bfloat16)
    y = y_bf16.to(torch.float32).reshape(M, n_groups, MXFP8_GROUP_SIZE)

    # 2. Per-32 UE8M0 scale (exact wide_residual.py bit arithmetic)
    amax = y.abs().amax(dim=-1)
    scaled = (amax * torch.tensor(1.0 / FP8_E4M3_MAX, dtype=torch.float32, device=x.device)).contiguous()
    bits = scaled.view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.clamp(exponent + round_up.to(torch.int32), max=254)

    inv_scale_bits = torch.where(
        e8m0 == 0,
        torch.zeros_like(e8m0),
        (254 - e8m0) << 23,
    ).to(torch.int32)
    inv_scale = inv_scale_bits.view(torch.float32)

    # 3. Quantize to FP8 E4M3FN
    q_f32 = torch.clamp(y * inv_scale.unsqueeze(-1), min=-FP8_E4M3_MAX, max=FP8_E4M3_MAX)
    q = q_f32.to(torch.float8_e4m3fn).reshape(M, D)

    # 4. Write F8_128x4 swizzled scales (padding rows M..ceil128(M)-1 and
    #    padding group columns n_groups..n_groups_4*4-1 stay zero)
    scale = torch.zeros((num_scale_bytes,), dtype=torch.uint8, device=x.device)
    rows = torch.arange(M, dtype=torch.int64, device=x.device)[:, None]
    groups = torch.arange(n_groups, dtype=torch.int64, device=x.device)[None, :]
    sf_offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (rows // 128) * 512 * n_groups_4
    )
    scale[sf_offs] = e8m0.to(torch.uint8)
    return q, scale


# ---------------------------------------------------------------------------
# GPU launcher + optional torch custom op registration
# ---------------------------------------------------------------------------
def _clamped_relu2_mxfp8_fake(
    hidden_states: torch.Tensor, clamp_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    M, D = hidden_states.shape
    num_scales = mxfp8_scale_num_bytes(M, D)
    return (
        hidden_states.new_empty((M, D), dtype=torch.float8_e4m3fn),
        hidden_states.new_empty((num_scales,), dtype=torch.uint8),
    )


def clamped_relu2_mxfp8(
    hidden_states: torch.Tensor, clamp_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch ``_clamped_relu2_mxfp8_quant_kernel`` on SM120 GPU."""
    if not _HAS_TRITON:
        raise RuntimeError(f"{TAG} Triton is unavailable; cannot launch GPU kernel")
    if not _STATE["sm120_checked"]:
        check_sm120()
    if hidden_states.ndim != 2:
        raise ValueError(
            f"{TAG} expected 2D [M, D] tensor, got {tuple(hidden_states.shape)}"
        )
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError(
            f"{TAG} expected torch.bfloat16 input, got {hidden_states.dtype}"
        )
    if hidden_states.stride(1) != 1:
        raise ValueError(
            f"{TAG} expected stride(-1) == 1, got strides {hidden_states.stride()}"
        )
    M, D = hidden_states.shape
    if D % MXFP8_GROUP_SIZE != 0:
        raise ValueError(
            f"{TAG} width D={D} must be a multiple of {MXFP8_GROUP_SIZE}"
        )
    if clamp_scale <= 0.0:
        raise ValueError(f"{TAG} clamp_scale must be > 0, got {clamp_scale}")

    q, scale = _clamped_relu2_mxfp8_fake(hidden_states, clamp_scale)
    if M == 0:
        return q, scale

    n_groups = D // MXFP8_GROUP_SIZE
    n_groups_4 = cdiv(n_groups, 4)
    n_groups_pad = n_groups_4 * 4
    padded_m = cdiv(M, 128) * 128
    block_g = DEFAULT_BLOCK_G

    launch_pdl = False
    try:
        from vllm.platforms import current_platform

        launch_pdl = bool(current_platform.is_arch_support_pdl())
    except Exception:
        launch_pdl = False

    grid = (padded_m, cdiv(n_groups_pad, block_g))
    _clamped_relu2_mxfp8_quant_kernel[grid](
        hidden_states,
        q,
        scale,
        M,
        hidden_states.stride(0),
        float(clamp_scale),
        1.0 / float(clamp_scale),
        WIDTH=D,
        N_GROUPS=n_groups,
        N_GROUPS_PAD=n_groups_pad,
        N_GROUPS_4=n_groups_4,
        BLOCK_G=block_g,
        launch_pdl=launch_pdl,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q, scale


def _ensure_custom_op() -> Any | None:
    """Register the torch.compile-friendly vLLM custom op if vLLM is available."""
    if _STATE["op_registered"]:
        return getattr(torch.ops.vllm, CUSTOM_OP_NAME, None)
    try:
        from vllm.utils.torch_utils import direct_register_custom_op

        direct_register_custom_op(
            op_name=CUSTOM_OP_NAME,
            op_func=clamped_relu2_mxfp8,
            fake_impl=_clamped_relu2_mxfp8_fake,
        )
        _STATE["op_registered"] = True
        return getattr(torch.ops.vllm, CUSTOM_OP_NAME)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Runtime hook on nemochonk_vllm.model.mlp.ClampedReLU2FeedForward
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


def _resolve_quant_helpers(module):
    """Resolve (QuantizedActivation, get_input_quant_key, kMxfp8Dynamic) lazily."""
    qa_cls = getattr(module, "QuantizedActivation", None)
    get_key = getattr(module, "get_input_quant_key", None)
    mxfp8_key = getattr(module, "kMxfp8Dynamic", None)
    if qa_cls is None:
        from vllm.model_executor.layers.fusion.quant_activation import (
            QuantizedActivation as qa_cls,
        )
    if get_key is None:
        from vllm.model_executor.layers.fusion.quant_activation import (
            get_input_quant_key as get_key,
        )
    if mxfp8_key is None:
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kMxfp8Dynamic as mxfp8_key,
        )
    return qa_cls, get_key, mxfp8_key


def _is_batch_invariant() -> bool:
    try:
        import vllm.envs as envs

        return bool(getattr(envs, "VLLM_BATCH_INVARIANT", False))
    except Exception:
        return False


def apply_to_module(module) -> None:
    """Wrap ``nemochonk_vllm.model.mlp.ClampedReLU2FeedForward.forward``.

    Fails closed loudly if the ``ClampedReLU2FeedForward`` anchor drifted.
    """
    cls = getattr(module, "ClampedReLU2FeedForward", None)
    if cls is None:
        raise RuntimeError(
            f"{TAG} anchor drift: {module.__name__} has no ClampedReLU2FeedForward"
        )
    orig_forward = getattr(cls, "forward", None)
    if orig_forward is None:
        raise RuntimeError(
            f"{TAG} anchor drift: ClampedReLU2FeedForward has no forward method"
        )
    params = list(inspect.signature(orig_forward).parameters)
    if params != ["self", "hidden_states"]:
        raise RuntimeError(
            f"{TAG} anchor drift: ClampedReLU2FeedForward.forward signature "
            f"{params} != ['self', 'hidden_states']"
        )
    call_row_parallel = getattr(module, "call_row_parallel", None)
    if call_row_parallel is None:
        raise RuntimeError(
            f"{TAG} anchor drift: {module.__name__} has no call_row_parallel"
        )
    if getattr(cls, "_suffix_ml5_clamped_relu2_mxfp8_patched", False):
        return

    custom_op = _ensure_custom_op()
    # Resolve the vLLM helpers and the batch-invariant env flag once at
    # install time so the per-call forward has no lazy imports or env lookups
    # (Dynamo / CUDA-graph capture must not graph-break on them).
    qa_cls, get_key, mxfp8_key = _resolve_quant_helpers(module)
    batch_invariant = _is_batch_invariant()

    def _fused_forward(self, hidden_states):
        if (
            batch_invariant
            or get_key(self.w2) != mxfp8_key
            or hasattr(getattr(self.w2, "quant_method", None), "_lora")
            or hasattr(self.w2, "punica_wrapper")
        ):
            return orig_forward(self, hidden_states)

        if not _STATE["sm120_checked"]:
            check_sm120()

        x, _ = self.w1(hidden_states)
        if x.dtype != torch.bfloat16 or x.ndim != 2 or x.shape[-1] % MXFP8_GROUP_SIZE != 0:
            raise RuntimeError(
                f"{TAG} unexpected w1 output for MXFP8 w2: dtype={x.dtype} "
                f"shape={tuple(x.shape)} (requires 2D bf16 with D % {MXFP8_GROUP_SIZE} == 0)"
            )
        op = custom_op if custom_op is not None else clamped_relu2_mxfp8
        data, scale = op(x, float(self.clamp_scale))
        qa = qa_cls(
            data=data,
            scale=scale,
            orig_dtype=x.dtype,
            orig_shape=data.shape,
            quant_key=mxfp8_key,
        )
        if not _STATE["launch_logged"] and not torch.compiler.is_compiling():
            _STATE["launch_logged"] = True
            _log(
                f"ACTIVE first fused forward: shape={tuple(x.shape)} "
                f"clamp_scale={self.clamp_scale}"
            )
        out, _ = call_row_parallel(self.w2, qa)
        return out

    cls.forward = _fused_forward
    cls._suffix_ml5_clamped_relu2_mxfp8_patched = True
    _STATE["patched"] = True


def install() -> bool:
    """Env-gated (``SUFFIX_SM120_CLAMPED_RELU2_MXFP8=1``) hook installer.

    Returns ``True`` if armed/applied, ``False`` if gate is off.
    """
    if not gate_on():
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
        _log("installed")
    return True


install_post_import_hook = install
