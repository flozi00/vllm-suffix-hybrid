# SPDX-License-Identifier: Apache-2.0
"""SM120 BF16->FP32 MoE router gate (`GateLinear`) PluggableLayer upgrade.

Upstream vLLM's ``GateLinear`` (`vllm/model_executor/layers/fused_moe/router/
gate_linear.py`) only treats SM90/SM100 as having specialized BF16->FP32 router
kernels. On SM120, ``force_fp32_compute=True`` promotes ``params_dtype`` to
``torch.float32`` (2x weight bandwidth) and disables the BF16->FP32 cuBLAS TC
path.

This zero-fork OOT ``PluggableLayer`` override restores SM90/SM100 parity on
SM120 (RTX PRO 6000 / RTX 5090):
  1. Keeps ``weight`` in ``torch.bfloat16`` when ``force_fp32_compute=True``,
     ``params_dtype is None``, ``not bias``, and ``not VLLM_BATCH_INVARIANT``.
  2. Routes BF16->FP32 forwards through a Dynamo-opaque custom op
     ``torch.ops.vllm.suffix_sm120_gate_linear``:
       * ``0 < M <= SUFFIX_SM120_GATE_LINEAR_MAX_M`` (default 32):
         ``sm12x_bf16_ll_gemm(x, weight, out_dtype=torch.float32)``
       * ``M > max_m``:
         ``torch.mm(x, weight.t(), out_dtype=torch.float32)`` (cuBLAS BF16->FP32 TC)

Gate: ``SUFFIX_SM120_GATE_LINEAR=1`` (default OFF; unset = inert, no vLLM/torch
import). Entry points:
  * ``register()`` — ``vllm.general_plugins`` entry point
  * ``install()`` — ``sitecustomize.py`` entry point (fail-closed)

Seam: ``PluggableLayer.__new__`` (`vllm/model_executor/custom_op.py`) looks up
``cls.__name__`` in ``op_registry_oot``, so ``PluggableLayer.register_oot(...,
name="GateLinear")`` intercepts every ``GateLinear(...)`` instantiation even
though ``GateLinear`` is decorated with ``@PluggableLayer.register("gate_linear")``.
"""
from __future__ import annotations

import os
import sys

GATE = "SUFFIX_SM120_GATE_LINEAR"
MAX_M_ENV = "SUFFIX_SM120_GATE_LINEAR_MAX_M"
MARKER = "[suffix sm120-gate-linear]"
LAYER_NAME = "GateLinear"
OP_NAME = "suffix_sm120_gate_linear"
DEFAULT_MAX_M = 32
HARD_MAX_M = 32  # ll_gemm_sm120.MAX_M

_state = {
    "armed": False,
    "op_registered": False,
    "max_m": DEFAULT_MAX_M,
    "layers": 0,
    "kept_bf16": 0,
}


def _log(msg: str) -> None:
    print(f"{MARKER} {msg}", file=sys.stderr, flush=True)


def gate_on() -> bool:
    return os.environ.get(GATE, "").strip() == "1"


def max_m_env() -> int:
    """SUFFIX_SM120_GATE_LINEAR_MAX_M (default 32): largest M routed to
    ``sm12x_bf16_ll_gemm``; larger batches take cuBLAS BF16->FP32 TC."""
    raw = os.environ.get(MAX_M_ENV, "").strip()
    if not raw:
        return DEFAULT_MAX_M
    if not raw.isdigit() or not 1 <= int(raw) <= HARD_MAX_M:
        raise ValueError(f"{MAX_M_ENV}={raw!r}: need an integer in 1..{HARD_MAX_M}")
    return int(raw)


def _call_ll_gemm(x2, weight):
    import torch
    from suffix_hybrid.inkling2.nvidia.ops.ll_gemm_sm120 import sm12x_bf16_ll_gemm

    return sm12x_bf16_ll_gemm(x2, weight, out_dtype=torch.float32)


def _cublas_bf16_to_f32(x2, weight):
    import torch

    if x2.is_cuda:
        return torch.mm(x2, weight.t(), out_dtype=torch.float32)
    return torch.mm(x2.float(), weight.float().t())


def _sm120_gate_linear_impl(
    x: "torch.Tensor",
    weight: "torch.Tensor",
    max_m: int,
) -> "torch.Tensor":
    """Dynamo-opaque SM120 BF16->FP32 router GEMM dispatch.

    Wrapped in a custom op because vLLM drops Dynamo guards during model
    compilation, so a Python branch on ``x.shape[0]`` would freeze at first
    trace.
    """
    import torch

    if x.numel() == 0:
        return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    if 0 < m <= max_m and weight.stride(-1) == 1:
        out = _call_ll_gemm(x2, weight)
    else:
        out = _cublas_bf16_to_f32(x2, weight)
    return out.view(*lead, weight.shape[0])


def _sm120_gate_linear_fake(
    x: "torch.Tensor",
    weight: "torch.Tensor",
    max_m: int,
) -> "torch.Tensor":
    import torch

    return x.new_empty((*x.shape[:-1], weight.shape[0]), dtype=torch.float32)


def _register_custom_op() -> None:
    if _state["op_registered"]:
        return
    import torch
    from vllm.utils.torch_utils import direct_register_custom_op

    # With `from __future__ import annotations`, annotations are stringified
    # under PEP 563 and torch.library.infer_schema cannot resolve 'torch.Tensor'
    # when `torch` is not a module global. Bind concrete type objects explicitly.
    def _impl(x, weight, max_m):
        return _sm120_gate_linear_impl(x, weight, max_m)

    def _fake(x, weight, max_m):
        return _sm120_gate_linear_fake(x, weight, max_m)

    sig = {"x": torch.Tensor, "weight": torch.Tensor, "max_m": int, "return": torch.Tensor}
    _impl.__annotations__ = dict(sig)
    _fake.__annotations__ = dict(sig)

    direct_register_custom_op(
        op_name=OP_NAME,
        op_func=_impl,
        fake_impl=_fake,
    )
    _state["op_registered"] = True


def _make_gate_linear_cls(max_m: int):
    import torch
    import vllm.envs as envs
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.platforms import current_platform

    class SuffixSm120GateLinear(GateLinear):
        """SM120 GateLinear: BF16 weights + FP32 TC / ll_gemm_sm120 dispatch."""

        def __init__(
            self,
            input_size: int,
            output_size: int,
            bias: bool = False,
            out_dtype: torch.dtype | None = None,
            params_dtype: torch.dtype | None = None,
            force_fp32_compute: bool = False,
            skip_bias_add: bool = False,
            quant_config=None,
            prefix: str = "",
            return_bias: bool = True,
        ):
            is_sm120 = (
                current_platform.is_cuda()
                and current_platform.is_device_capability_family(120)
            )
            batch_invariant = bool(getattr(envs, "VLLM_BATCH_INVARIANT", False))
            keep_bf16 = (
                is_sm120
                and force_fp32_compute
                and params_dtype is None
                and not bias
                and not batch_invariant
            )
            if keep_bf16:
                params_dtype = torch.bfloat16
                # Prevent GateLinear.__init__ from promoting params_dtype back
                # to torch.float32 when SM90/SM100 specialized kernels are off.
                force_fp32_compute = False
            super().__init__(
                input_size,
                output_size,
                bias=bias,
                out_dtype=out_dtype,
                params_dtype=params_dtype,
                force_fp32_compute=force_fp32_compute,
                skip_bias_add=skip_bias_add,
                quant_config=quant_config,
                prefix=prefix,
                return_bias=return_bias,
            )
            self._suffix_max_m = max_m
            self._suffix_sm120_router_eligible = (
                is_sm120
                and bool(getattr(self, "is_unquantized", True))
                and not bias
                and not batch_invariant
                and self.weight.dtype == torch.bfloat16
            )
            self.allow_suffix_sm120_gate_linear = (
                self._suffix_sm120_router_eligible
                and self.out_dtype == torch.float32
            )
            _state["layers"] += 1
            if keep_bf16:
                _state["kept_bf16"] += 1

        def set_out_dtype(self, out_dtype: torch.dtype) -> None:
            super().set_out_dtype(out_dtype)
            self.allow_suffix_sm120_gate_linear = (
                self._suffix_sm120_router_eligible
                and self.out_dtype == torch.float32
            )

        def forward(self, x: torch.Tensor):
            if (
                self.allow_suffix_sm120_gate_linear
                and x.dtype == torch.bfloat16
                and x.ndim >= 2
            ):
                output = torch.ops.vllm.suffix_sm120_gate_linear(
                    x, self.weight, self._suffix_max_m
                )
                return self._return(output)
            return super().forward(x)

    return SuffixSm120GateLinear


def register():
    """vllm.general_plugins entry point. No-op unless SUFFIX_SM120_GATE_LINEAR=1.
    Fail-closed on non-SM120, missing GateLinear, or duplicate OOT override."""
    if not gate_on():
        return None
    if _state["armed"]:
        return _state
    max_m = max_m_env()
    try:
        from vllm.platforms import current_platform
    except Exception as exc:
        msg = f"{GATE}=1 but vllm.platforms is unavailable: {exc}"
        _log(f"FAIL: {msg}")
        raise RuntimeError(msg) from exc

    if not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(120)
    ):
        msg = (
            f"{GATE}=1 requires CUDA SM120 (family 120); "
            f"is_cuda={current_platform.is_cuda()}"
        )
        _log(f"FAIL: {msg}")
        raise RuntimeError(msg)

    try:
        from vllm.model_executor.custom_op import PluggableLayer, op_registry_oot
        from vllm.model_executor.layers.fused_moe.router.gate_linear import (
            GateLinear,  # noqa: F401 - verify availability before OOT reg
        )
    except Exception as exc:
        msg = f"{GATE}=1 but GateLinear/PluggableLayer is unavailable: {exc}"
        _log(f"FAIL: {msg}")
        raise RuntimeError(msg) from exc

    if LAYER_NAME in op_registry_oot:
        msg = (
            f"{GATE}=1: {LAYER_NAME} already OOT-replaced by "
            f"{op_registry_oot[LAYER_NAME]}"
        )
        _log(f"FAIL: {msg}")
        raise RuntimeError(msg)

    _register_custom_op()
    PluggableLayer.register_oot(_make_gate_linear_cls(max_m), name=LAYER_NAME)
    _state["armed"] = True
    _state["max_m"] = max_m
    _log(
        f"armed: {LAYER_NAME} OOT-registered (SM120 BF16 weight -> FP32; "
        f"0 < M <= {max_m} -> ll_gemm_sm120, M > {max_m} -> cuBLAS BF16->FP32)"
    )
    return _state


def install():
    """sitecustomize.py entry point. No-op unless SUFFIX_SM120_GATE_LINEAR=1;
    fail-closed with a loud log if enabled on non-SM120 or if GateLinear is
    unavailable."""
    if not gate_on():
        return None
    return register()
