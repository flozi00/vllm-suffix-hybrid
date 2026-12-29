# SPDX-License-Identifier: Apache-2.0
"""K1 + K3 oracle unit tests for two zero-fork PluggableLayer SM120 upgrades:
  1. suffix_hybrid.kernels.nvfp4_lm_head:
     - out_dtype=torch.float32 exact top-64 FP32 rescore parity vs FP64
     - SuffixNvFp4LogitsProcessor OOT _apply_head interception + fail-closed delegation
     - eagle_head placeholder ParallelLMHead skip in process_weights_after_loading
     - VocabParallelEmbeddingWithLoRA / active extra-vocab safety
     - FP32 replay() + BF16 backward compatibility
  2. suffix_hybrid.kernels.sm120_gate_linear (+ ll_gemm_sm120 MAX_M=32):
     - gate-off inertia, max_m env validation, fail-closed non-SM120 / missing GateLinear
     - PluggableLayer OOT registration under exact cls.__name__ key "GateLinear"
     - BF16 weight retention under force_fp32_compute=True on SM120
     - Dynamo-opaque custom op dispatch across M in {1, 4, 16, 32, 64} + FP64 parity
     - ll_gemm_sm120 MAX_M=32 shared-memory budget + qkv_bmm M<=16 backward compat
"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from suffix_hybrid.kernels import nvfp4_gemm as ng
from suffix_hybrid.kernels import nvfp4_lm_head as lh
from suffix_hybrid.kernels import sm120_gate_linear as gl


# ---------------------------------------------------------------------------
# Helpers: CPU NVFP4 twins + minimal vLLM PluggableLayer / GateLinear fakes
# ---------------------------------------------------------------------------
def _twins(w_packed, w_sf_swz, k, *, seen_gemm_dtypes=None):
    nkb = k // 16

    def quant(x2, g):
        xq, bits, _ = ng.quantize(x2.float().numpy(), float(g))
        return torch.from_numpy(xq), torch.from_numpy(ng.swizzle_sf(bits))

    def gemm(xq, xsf, alpha):
        m = xq.shape[0]
        xbits = xsf.numpy()[lh.sf_index(np.arange(m), nkb)]
        n = w_packed.shape[0]
        wbits = w_sf_swz[lh.sf_index(np.arange(n), nkb)]
        out = torch.from_numpy(
            lh.ref_logits(xq.numpy(), xbits, w_packed, wbits, 1.0, 1.0 / alpha)
        ).bfloat16()
        if seen_gemm_dtypes is not None:
            seen_gemm_dtypes.append(out.dtype)
        return out

    return quant, gemm


def _lm_problem(n=2048, k=512, m=8, seed=0):
    rng = np.random.default_rng(seed)
    w = torch.from_numpy((rng.standard_normal((n, k)) * 0.02).astype(np.float32)).bfloat16()
    x = torch.from_numpy(rng.standard_normal((m, k)).astype(np.float32)).bfloat16()
    g_w = lh.FP4_RANGE / float(w.float().abs().max())
    wq, bits, _ = ng.quantize(w.float().numpy(), g_w)
    return w, x, g_w, wq, ng.swizzle_sf(bits)


def _install_fake_vllm(
    monkeypatch,
    *,
    is_cuda=True,
    sm_family=120,
    batch_invariant=False,
    include_gate_linear=True,
    model_tag="backbone",
    use_get_model_tag=True,
    head_dtype=None,
):
    """Install a self-contained fake `vllm` package in sys.modules matching
    upstream vLLM's PluggableLayer, LogitsProcessor, ParallelLMHead, and
    GateLinear contracts."""
    op_registry: dict[str, type] = {}
    op_registry_oot: dict[str, type] = {}

    class PluggableLayer(nn.Module):
        def __new__(cls, *args, **kwargs):
            layer_class_name = cls.__name__
            target = op_registry_oot.get(layer_class_name, cls)
            return super().__new__(target)

        @classmethod
        def register(cls, name: str):
            def decorator(op_cls):
                op_cls.name = name
                op_registry[name] = op_cls
                return op_cls

            return decorator

        @classmethod
        def register_oot(cls, _decorated_layer_cls=None, name: str | None = None):
            def decorator(layer_cls):
                reg_name = name if name is not None else cls.__name__
                assert reg_name not in op_registry_oot, f"Duplicate: {reg_name}"
                op_registry_oot[reg_name] = layer_cls
                return layer_cls

            if _decorated_layer_cls is None:
                return decorator
            return decorator(_decorated_layer_cls)

    class UnquantizedEmbeddingMethod:
        def process_weights_after_loading(self, layer):
            layer._inner_processed = True

        def tie_weights(self, layer, embed_tokens):
            layer.weight = embed_tokens.weight
            return layer

        def apply(self, layer, x, bias=None):
            return F.linear(x, layer.weight, bias)

    class UnquantizedLinearMethod:
        def process_weights_after_loading(self, layer):
            pass

        def apply(self, layer, x, bias=None):
            return F.linear(x, layer.weight, bias)

    @PluggableLayer.register("parallel_lm_head")
    class ParallelLMHead(PluggableLayer):
        def __init__(self, num_embeddings, embedding_dim, *, quant_method=None,
                     org_num_embeddings=None):
            super().__init__()
            self.num_embeddings = num_embeddings
            self.org_vocab_size = org_num_embeddings or num_embeddings
            self.num_added_embeddings = num_embeddings - self.org_vocab_size
            self.weight = nn.Parameter(
                torch.randn(num_embeddings, embedding_dim, dtype=torch.bfloat16) * 0.02,
                requires_grad=False,
            )
            self.quant_method = quant_method or UnquantizedEmbeddingMethod()

    @PluggableLayer.register("logits_processor")
    class LogitsProcessor(PluggableLayer):
        def __init__(self, vocab_size, head_dtype=None):
            super().__init__()
            self.vocab_size = vocab_size
            self.head_dtype = head_dtype
            self.super_calls = 0

        def _apply_head(self, lm_head, hidden_states, embedding_bias):
            self.super_calls += 1
            if self.head_dtype is None or self.head_dtype == hidden_states.dtype:
                return lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
            return F.linear(
                hidden_states.to(self.head_dtype),
                lm_head.weight.to(self.head_dtype),
                embedding_bias.to(self.head_dtype) if embedding_bias is not None else None,
            )

    class ReplicatedLinear(PluggableLayer):
        def __init__(
            self,
            input_size,
            output_size,
            bias=False,
            skip_bias_add=False,
            params_dtype=None,
            quant_config=None,
            prefix="",
            return_bias=True,
        ):
            super().__init__()
            self.input_size = input_size
            self.output_size = output_size
            self.return_bias = return_bias
            self.prefix = prefix
            dtype = params_dtype if params_dtype is not None else torch.bfloat16
            self.weight = nn.Parameter(
                torch.randn(output_size, input_size, dtype=dtype) * 0.02,
                requires_grad=False,
            )
            self.bias = (
                nn.Parameter(torch.zeros(output_size, dtype=dtype), requires_grad=False)
                if bias
                else None
            )
            self.quant_method = (
                UnquantizedLinearMethod()
                if quant_config is None
                else quant_config
            )

        def forward(self, x):
            out = F.linear(x, self.weight, self.bias)
            return (out, None) if self.return_bias else out

    class _FakePlatform:
        def is_cuda(self):
            return is_cuda

        def is_device_capability(self, cap):
            return is_cuda and cap == (sm_family // 10, sm_family % 10)

        def is_device_capability_family(self, fam):
            return is_cuda and fam == sm_family

    platform = _FakePlatform()
    envs_mod = types.ModuleType("vllm.envs")
    envs_mod.VLLM_BATCH_INVARIANT = batch_invariant

    @PluggableLayer.register("gate_linear")
    class GateLinear(ReplicatedLinear):
        def __init__(
            self,
            input_size,
            output_size,
            bias=False,
            out_dtype=None,
            params_dtype=None,
            force_fp32_compute=False,
            skip_bias_add=False,
            quant_config=None,
            prefix="",
            return_bias=True,
        ):
            is_hopper = platform.is_device_capability((9, 0))
            is_blackwell = platform.is_device_capability_family(100)
            can_use_specialized = (
                platform.is_cuda()
                and (is_hopper or is_blackwell)
                and not bias
                and not envs_mod.VLLM_BATCH_INVARIANT
            )
            if force_fp32_compute and not can_use_specialized:
                params_dtype = torch.float32
            super().__init__(
                input_size,
                output_size,
                bias=bias,
                skip_bias_add=skip_bias_add,
                params_dtype=params_dtype,
                quant_config=quant_config,
                prefix=prefix,
                return_bias=return_bias,
            )
            self.out_dtype = out_dtype
            self.is_unquantized = isinstance(self.quant_method, UnquantizedLinearMethod)
            self.super_forward_calls = 0

        def set_out_dtype(self, out_dtype):
            if self.out_dtype is not None:
                raise ValueError("out_dtype has already been set")
            self.out_dtype = out_dtype

        def _return(self, output):
            return output if not self.return_bias else (output, None)

        def forward(self, x):
            self.super_forward_calls += 1
            if self.out_dtype is not None and self.is_unquantized and x.dtype != self.weight.dtype:
                x = x.to(self.weight.dtype)
            res = super().forward(x)
            out, out_bias = res if isinstance(res, tuple) else (res, None)
            if self.out_dtype is not None and out.dtype != self.out_dtype:
                out = out.to(self.out_dtype)
            return (out, out_bias) if self.return_bias else out

    # Custom op registry backed by real torch.library.infer_schema + callable stub
    registered_ops: dict[str, dict] = {}
    vllm_ops_ns = types.SimpleNamespace()

    def direct_register_custom_op(op_name, op_func, mutates_args=None, fake_impl=None, **_kw):
        schema = torch.library.infer_schema(op_func, mutates_args=mutates_args or ())
        registered_ops[op_name] = {
            "schema": schema,
            "op_func": op_func,
            "fake_impl": fake_impl,
        }
        setattr(vllm_ops_ns, op_name, op_func)

    # Wire modules cleanly via monkeypatch
    def _mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    _mod("vllm")
    _mod("vllm.envs", VLLM_BATCH_INVARIANT=batch_invariant)
    _mod("vllm.platforms", current_platform=platform)
    _mod("vllm.config",
         get_current_vllm_config_or_none=lambda: types.SimpleNamespace(
             model_config=types.SimpleNamespace(head_dtype=head_dtype)
         ))
    _mod("vllm.compilation")
    backends_attrs = {"model_tag": model_tag}
    if use_get_model_tag:
        backends_attrs["get_model_tag"] = lambda: backends_mod.model_tag
    backends_mod = _mod("vllm.compilation.backends", **backends_attrs)
    _mod("vllm.utils")
    _mod("vllm.utils.torch_utils", direct_register_custom_op=direct_register_custom_op)
    _mod("vllm.model_executor")
    _mod("vllm.model_executor.custom_op",
         PluggableLayer=PluggableLayer,
         op_registry=op_registry,
         op_registry_oot=op_registry_oot)
    _mod("vllm.model_executor.layers")
    _mod("vllm.model_executor.layers.vocab_parallel_embedding",
         ParallelLMHead=ParallelLMHead,
         UnquantizedEmbeddingMethod=UnquantizedEmbeddingMethod)
    _mod("vllm.model_executor.layers.logits_processor",
         LogitsProcessor=LogitsProcessor)
    _mod("vllm.model_executor.layers.linear",
         ReplicatedLinear=ReplicatedLinear,
         UnquantizedLinearMethod=UnquantizedLinearMethod)
    _mod("vllm.model_executor.layers.fused_moe")
    _mod("vllm.model_executor.layers.fused_moe.router")
    if include_gate_linear:
        _mod("vllm.model_executor.layers.fused_moe.router.gate_linear",
             GateLinear=GateLinear)
    else:
        monkeypatch.delitem(
            sys.modules,
            "vllm.model_executor.layers.fused_moe.router.gate_linear",
            raising=False,
        )
    monkeypatch.setattr(torch.ops, "vllm", vllm_ops_ns, raising=False)
    return types.SimpleNamespace(
        PluggableLayer=PluggableLayer,
        op_registry=op_registry,
        op_registry_oot=op_registry_oot,
        ParallelLMHead=ParallelLMHead,
        LogitsProcessor=LogitsProcessor,
        GateLinear=GateLinear,
        UnquantizedEmbeddingMethod=UnquantizedEmbeddingMethod,
        UnquantizedLinearMethod=UnquantizedLinearMethod,
        backends=backends_mod,
        registered_ops=registered_ops,
        vllm_ops_ns=vllm_ops_ns,
        envs=envs_mod,
    )


# ===========================================================================
# Part A: nvfp4_lm_head FP32 head_dtype + SuffixNvFp4LogitsProcessor + eagle
# ===========================================================================
@pytest.mark.parametrize("m", [1, 4, 16])
def test_logits_nvfp4_fp32_top64_exact_parity_vs_fp64(m):
    """K3 oracle: NVFP4 screen runs in BF16, top-64 rescore runs in exact FP32,
    matching x.double() @ w.double().T to FP32 precision (not BF16!)."""
    n, k = 2048, 512
    w, x, g_w, wq, wsf_swz = _lm_problem(n=n, k=k, m=m, seed=10 + m)
    seen_dtypes: list[torch.dtype] = []
    quant, gemm = _twins(wq, wsf_swz, k, seen_gemm_dtypes=seen_dtypes)

    # Capture the screen's top-64 indices (the exact candidates rescored)
    orig_rescore = lh.RESCORE
    lh.RESCORE = 0
    try:
        screen_only = lh.logits_nvfp4(x, w, g_w, quant, gemm)
    finally:
        lh.RESCORE = orig_rescore
    top64 = screen_only.topk(lh.RESCORE, dim=-1).indices

    # Run FP32 path with both fresh allocation and static out_f32 buffer
    seen_dtypes.clear()
    got_f32 = lh.logits_nvfp4(x, w, g_w, quant, gemm, out_dtype=torch.float32)
    assert got_f32.dtype == torch.float32
    assert got_f32.shape == (m, n)
    assert seen_dtypes == [torch.bfloat16]  # screen GEMM stays in BF16

    out_buf = torch.empty(m, n, dtype=torch.float32)
    got_buf = lh.logits_nvfp4(
        x, w, g_w, quant, gemm, out_dtype=torch.float32, out_f32=out_buf
    )
    assert got_buf.data_ptr() == out_buf.data_ptr()
    assert torch.equal(got_buf, got_f32)

    # Exact FP64 ground truth on the BF16 operands
    ref_f64 = (x.double() @ w.double().T).float()
    torch.testing.assert_close(
        got_f32.gather(1, top64),
        ref_f64.gather(1, top64),
        rtol=1e-6,
        atol=1e-5,
    )
    # Non-rescored tail matches the BF16 screen promoted to FP32
    tail_mask = torch.ones((m, n), dtype=torch.bool)
    tail_mask.scatter_(1, top64, False)
    assert torch.equal(got_f32[tail_mask], screen_only.float()[tail_mask])
    # Greedy argmax is exact
    assert torch.equal(got_f32.argmax(-1), ref_f64.argmax(-1))


def test_logits_nvfp4_fp32_mistral_large5_k3072_and_bf16_compat():
    """MistralLarge5 hidden K=3072 (divisible by 64) + BF16 backward compat."""
    n, k, m = 512, 3072, 4
    assert lh.eligible(262144, 3072, "torch.bfloat16") is None
    w, x, g_w, wq, wsf_swz = _lm_problem(n=n, k=k, m=m, seed=7)
    quant, gemm = _twins(wq, wsf_swz, k)

    bf16_default = lh.logits_nvfp4(x, w, g_w, quant, gemm)
    bf16_explicit = lh.logits_nvfp4(x, w, g_w, quant, gemm, out_dtype=torch.bfloat16)
    assert bf16_default.dtype == torch.bfloat16
    assert torch.equal(bf16_default, bf16_explicit)

    orig_rescore = lh.RESCORE
    lh.RESCORE = 0
    try:
        screen_only = lh.logits_nvfp4(x, w, g_w, quant, gemm)
    finally:
        lh.RESCORE = orig_rescore
    screen_top64 = screen_only.topk(lh.RESCORE, dim=-1).indices

    got_f32 = lh.logits_nvfp4(x, w, g_w, quant, gemm, out_dtype=torch.float32)
    ref_f64 = (x.double() @ w.double().T).float()
    torch.testing.assert_close(
        got_f32.gather(1, screen_top64), ref_f64.gather(1, screen_top64), rtol=1e-6, atol=1e-5
    )
    assert torch.equal(got_f32.argmax(-1), ref_f64.argmax(-1))

    with pytest.raises(ValueError, match="unsupported out_dtype"):
        lh.logits_nvfp4(x, w, g_w, quant, gemm, out_dtype=torch.float16)


def test_replay_fp32_and_bf16_backward_compat():
    n, k, max_m = 512, 256, 8
    w, _x, g_w, wq, wsf_swz = _lm_problem(n=n, k=k, m=1, seed=3)
    quant, gemm = _twins(wq, wsf_swz, k)

    class GBF16:
        def __init__(self, m):
            self.m = m

        def replay(self):
            st["gout"][:self.m].copy_(lh.logits_nvfp4(st["gx"][:self.m], w, g_w, quant, gemm))

    class GF32:
        def __init__(self, m):
            self.m = m

        def replay(self):
            lh.logits_nvfp4(
                st["gx"][:self.m], w, g_w, quant, gemm,
                out_dtype=torch.float32, out_f32=st["gout_f32"][:self.m],
            )

    st = {
        "gx": torch.zeros(max_m, k, dtype=torch.bfloat16),
        "gout": torch.empty(max_m, n, dtype=torch.bfloat16),
        "gout_f32": torch.empty(max_m, n, dtype=torch.float32),
        "graphs": [None] + [GBF16(m) for m in range(1, max_m + 1)],
        "graphs_f32": [None] + [GF32(m) for m in range(1, max_m + 1)],
    }
    for m in (1, 4, max_m):
        x = _lm_problem(n=n, k=k, m=m, seed=100 + m)[1]
        got_bf16 = lh.replay(st, x)
        assert got_bf16.dtype == torch.bfloat16
        assert got_bf16.data_ptr() == st["gout"].data_ptr()
        assert torch.equal(got_bf16, lh.logits_nvfp4(x, w, g_w, quant, gemm))

        got_f32 = lh.replay(st, x, out_dtype=torch.float32)
        assert got_f32.dtype == torch.float32
        assert got_f32.data_ptr() == st["gout_f32"].data_ptr()
        assert torch.equal(
            got_f32, lh.logits_nvfp4(x, w, g_w, quant, gemm, out_dtype=torch.float32)
        )


def test_logits_processor_oot_intercept_and_fail_closed_delegation(monkeypatch):
    """SuffixNvFp4LogitsProcessor intercepts head_dtype=float32 for eligible
    _sfx_lmhead layers and delegates to super()._apply_head otherwise."""
    fake = _install_fake_vllm(monkeypatch)
    lp_cls = lh._make_logits_processor_cls()
    fake.PluggableLayer.register_oot(lp_cls, name="LogitsProcessor")

    n, k = 1024, 256
    w, x, g_w, wq, wsf_swz = _lm_problem(n=n, k=k, m=4, seed=21)
    quant, gemm = _twins(wq, wsf_swz, k)

    calls: list[dict] = []

    class FakeQuantMethod:
        def apply(self, layer, hidden, bias=None, out_dtype=None):
            calls.append({"bias": bias, "out_dtype": out_dtype, "rows": hidden.shape[0]})
            return lh.logits_nvfp4(hidden, layer.weight, g_w, quant, gemm, out_dtype=out_dtype)

    lm_head = fake.ParallelLMHead(n, k, quant_method=FakeQuantMethod())
    lm_head.weight = nn.Parameter(w, requires_grad=False)
    lm_head._sfx_lmhead = {"n": n, "k": k, "max_m": 16}

    # Instantiating LogitsProcessor resolves to SuffixNvFp4LogitsProcessor via PluggableLayer
    lp_f32 = fake.LogitsProcessor(n, head_dtype=torch.float32)
    assert isinstance(lp_f32, lp_cls)

    # Eligible FP32 call -> intercepted!
    orig_rescore = lh.RESCORE
    lh.RESCORE = 0
    try:
        screen_only = lh.logits_nvfp4(x, w, g_w, quant, gemm)
    finally:
        lh.RESCORE = orig_rescore
    screen_top64 = screen_only.topk(lh.RESCORE, dim=-1).indices

    out = lp_f32._apply_head(lm_head, x, None)
    assert out.dtype == torch.float32
    assert len(calls) == 1 and calls[0] == {"bias": None, "out_dtype": torch.float32, "rows": 4}
    assert lp_f32.super_calls == 0
    ref_f64 = (x.double() @ w.double().T).float()
    torch.testing.assert_close(
        out.gather(1, screen_top64), ref_f64.gather(1, screen_top64), rtol=1e-6, atol=1e-5
    )
    assert torch.equal(out.argmax(-1), ref_f64.argmax(-1))

    # Every fail-closed / fallback condition must delegate to super()._apply_head:
    # 1. rows > max_m
    x_big = torch.randn(17, k, dtype=torch.bfloat16)
    lp_f32._apply_head(lm_head, x_big, None)
    assert lp_f32.super_calls == 1
    # 2. embedding_bias is not None
    lp_f32._apply_head(lm_head, x, torch.zeros(n, dtype=torch.bfloat16))
    assert lp_f32.super_calls == 2
    # 3. hidden_states.dtype != bfloat16
    lp_f32._apply_head(lm_head, x.float(), None)
    assert lp_f32.super_calls == 3
    # 4. empty rows == 0
    lp_f32._apply_head(lm_head, x[:0], None)
    assert lp_f32.super_calls == 4
    # 5. head_dtype != float32
    lp_bf16 = fake.LogitsProcessor(n, head_dtype=torch.bfloat16)
    lp_bf16._apply_head(lm_head, x, None)
    assert lp_bf16.super_calls == 1
    # 6. VocabParallelEmbeddingWithLoRA wrapper (must NEVER intercept!)
    class VocabParallelEmbeddingWithLoRA:
        def __init__(self, base_layer):
            self.base_layer = base_layer
            self.weight = base_layer.weight
            self._sfx_lmhead = base_layer._sfx_lmhead
            self.quant_method = base_layer.quant_method

    lora_wrapped = VocabParallelEmbeddingWithLoRA(lm_head)
    lp_f32._apply_head(lora_wrapped, x, None)
    assert lp_f32.super_calls == 5
    # 7. Active extra vocab on lm_head
    lm_head.num_added_embeddings = 16
    lp_f32._apply_head(lm_head, x, None)
    assert lp_f32.super_calls == 6
    lm_head.num_added_embeddings = 0
    # 8. Missing _sfx_lmhead
    lm_head._sfx_lmhead = None
    lp_f32._apply_head(lm_head, x, None)
    assert lp_f32.super_calls == 7
    # Only the single eligible FP32 call hit the intercepted out_dtype=fp32 path
    assert [c for c in calls if c["out_dtype"] == torch.float32] == [
        {"bias": None, "out_dtype": torch.float32, "rows": 4}
    ]


@pytest.mark.parametrize("use_get_model_tag", [True, False])
def test_eagle_head_placeholder_skipped_and_lora_extra_vocab_safe(
    monkeypatch, capsys, use_get_model_tag
):
    """process_weights_after_loading must skip eagle_head's uninitialized
    placeholder ParallelLMHead (both get_model_tag() and module model_tag)
    and never quantize active LoRA extra vocab."""
    fake = _install_fake_vllm(
        monkeypatch,
        model_tag="eagle_head",
        use_get_model_tag=use_get_model_tag,
    )
    # Stub _device_ops so _make_head_cls needs no CUDA / FlashInfer
    monkeypatch.setattr(
        lh, "_device_ops",
        lambda _native: (
            lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("prepare must not run")),
            lambda *_a, **_k: None,
            lambda *_a, **_k: None,
            lambda *_a, **_k: None,
            lambda *_a, **_k: None,
        ),
    )
    orig_state = dict(lh._state)
    monkeypatch.setitem(lh._state, "heads", 0)
    monkeypatch.setitem(lh._state, "stock", 0)
    try:
        head_cls = lh._make_head_cls(native=object())
        fake.PluggableLayer.register_oot(head_cls, name="ParallelLMHead")

        # Uninitialized NaN placeholder under eagle_head tag
        placeholder = fake.ParallelLMHead(256, 64)
        placeholder.weight.data.fill_(float("nan"))
        placeholder.quant_method.process_weights_after_loading(placeholder)
        err = capsys.readouterr().err
        assert "[suffix nvfp4-lmhead] skipping eagle_head placeholder lm_head" in err
        assert placeholder._sfx_lmhead is None
        assert getattr(placeholder, "_inner_processed", False) is True
        assert lh._state["heads"] == 0 and lh._state["stock"] == 0

        # Active LoRA extra vocab under backbone tag -> stays bf16, never quantized
        fake.backends.model_tag = "backbone"
        lora_head = fake.ParallelLMHead(256 + 64, 64, org_num_embeddings=256)
        lora_head.quant_method.process_weights_after_loading(lora_head)
        err2 = capsys.readouterr().err
        assert "active LoRA extra vocab" in err2
        assert lora_head._sfx_lmhead is None
        assert lh._state["heads"] == 0 and lh._state["stock"] == 1
    finally:
        lh._state.update(orig_state)


def test_nvfp4_lm_head_register_registers_both_oot_layers(monkeypatch):
    """register() registers both ParallelLMHead and LogitsProcessor and fails
    closed if LogitsProcessor is already OOT-replaced."""
    fake = _install_fake_vllm(monkeypatch)
    monkeypatch.setenv(lh.GATE, "1")
    monkeypatch.delenv(lh.MAX_M_ENV, raising=False)
    monkeypatch.delenv(lh.BACKEND_ENV, raising=False)
    monkeypatch.setenv("SUFFIX_HELION_NVFP4_GEMM", "oxide")

    fake_native = types.SimpleNamespace(nvfp4_gemm_q_cuda=lambda *a: None)
    from suffix_hybrid import oxide_kernels
    monkeypatch.setattr(oxide_kernels, "native", lambda: fake_native)
    monkeypatch.setattr(oxide_kernels, "manifest", lambda: {"kernels": [{"name": lh.FAMILY}]})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(lh, "_make_head_cls", lambda _n: type("H", (), {}))

    saved_state = dict(lh._state)
    lh._state["armed"] = False
    lh._state["hook"] = None
    try:
        lh.register()
        assert "ParallelLMHead" in fake.op_registry_oot
        assert "LogitsProcessor" in fake.op_registry_oot
        # Clean up global pre-hook installed by register()
        h = lh._state.pop("hook", None)
        if h is not None:
            h.remove()

        # Conflict on LogitsProcessor must fail closed before modifying ParallelLMHead
        fake.op_registry_oot.pop("ParallelLMHead")
        lh._state["armed"] = False
        with pytest.raises(RuntimeError, match="LogitsProcessor already OOT-replaced"):
            lh.register()
        assert "ParallelLMHead" not in fake.op_registry_oot
    finally:
        h = lh._state.pop("hook", None)
        if h is not None:
            h.remove()
        lh._state.clear()
        lh._state.update(saved_state)


def test_nvfp4_lm_head_high_m_dispatch_fallback_257_and_env_override(monkeypatch, capsys):
    """End-to-end apply() + LogitsProcessor dispatch for M=1..256 + M=257 fallback:
    - M <= 64 (not capturing): replays captured CUDA graph
    - M <= 64 (inside foreign CUDA graph capture): runs eager/in-graph directly
    - M in {65, 80, 128, 160, 256} (eager or capturing): runs direct flashinfer NVFP4
    - M = 257: falls back to stock BF16 (inner.apply / _fallback_fp32 / super()._apply_head)
    - SUFFIX_NVFP4_LMHEAD_MAX_M=128 override: M=128 -> NVFP4, M=129 -> stock BF16
    - register() logs updated M<=256 threshold and rejects BACKEND=ours + MAX_M>64
    """
    fake = _install_fake_vllm(monkeypatch)
    n, k = 512, 256
    w, _x, g_w, wq, wsf_swz = _lm_problem(n=n, k=k, m=1, seed=42)
    quant, gemm = _twins(wq, wsf_swz, k)

    events: list[tuple[str, int, str | None]] = []

    def fake_run(st, x2, out=None, backend=None, out_dtype=None, out_f32=None):
        b = backend or st["backend"][x2.shape[0]]
        events.append(("run", x2.shape[0], b))
        return lh.logits_nvfp4(x2, st["w"], st["g_w"], quant, gemm,
                               out_dtype=out_dtype, out_f32=out_f32)

    monkeypatch.setattr(
        lh, "_device_ops",
        lambda _native: (
            lambda *_a, **_k: None,
            quant,
            fake_run,
            lambda *_a, **_k: None,
            lambda *_a, **_k: None,
        ),
    )

    orig_replay = lh.replay

    def tracked_replay(st, x2, out_dtype=None):
        events.append(("replay", x2.shape[0], st["backend"][x2.shape[0]]))
        return orig_replay(st, x2, out_dtype=out_dtype)

    monkeypatch.setattr(lh, "replay", tracked_replay)

    capturing = {"flag": False}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing["flag"])

    head_cls = lh._make_head_cls(native=object())
    lp_cls = lh._make_logits_processor_cls()
    fake.PluggableLayer.register_oot(head_cls, name="ParallelLMHead")
    fake.PluggableLayer.register_oot(lp_cls, name="LogitsProcessor")

    lm_head = fake.ParallelLMHead(n, k)
    lm_head.weight = nn.Parameter(w, requires_grad=False)

    # Track inner stock BF16 calls
    orig_inner_apply = lm_head.quant_method.inner.apply

    def tracked_inner_apply(layer, x, bias=None):
        events.append(("stock_bf16", x.shape[0], None))
        return orig_inner_apply(layer, x, bias)

    lm_head.quant_method.inner.apply = tracked_inner_apply

    class FakeGraph:
        def __init__(self, m, is_f32=False):
            self.m = m
            self.is_f32 = is_f32

        def replay(self):
            if self.is_f32:
                lh.logits_nvfp4(
                    st["gx"][:self.m], w, g_w, quant, gemm,
                    out_dtype=torch.float32, out_f32=st["gout_f32"][:self.m],
                )
            else:
                st["gout"][:self.m].copy_(
                    lh.logits_nvfp4(st["gx"][:self.m], w, g_w, quant, gemm)
                )

    st = {
        "n": n,
        "k": k,
        "w": w,
        "g_w": g_w,
        "max_m": 256,
        "backend": [None] + ["ours"] * 64 + ["flashinfer"] * 192,
        "gx": torch.zeros(64, k, dtype=torch.bfloat16),
        "gout": torch.empty(64, n, dtype=torch.bfloat16),
        "gout_f32": torch.empty(64, n, dtype=torch.float32),
        "graphs": [None] + [FakeGraph(m, False) for m in range(1, 65)],
        "graphs_f32": [None] + [FakeGraph(m, True) for m in range(1, 65)],
    }
    lm_head._sfx_lmhead = st
    lp_f32 = fake.LogitsProcessor(n, head_dtype=torch.float32)

    saved_state = dict(lh._state)
    lh._state["active"] = True  # skip summary log dependency on _state["backend"]
    try:
        # 1. M=64 (not capturing) -> graph replay (both BF16 and FP32)
        x64 = torch.randn(64, k, dtype=torch.bfloat16)
        events.clear()
        out64 = lm_head.quant_method.apply(lm_head, x64)
        assert out64.shape == (64, n) and out64.dtype == torch.bfloat16
        assert events == [("replay", 64, "ours")]

        events.clear()
        out64_f32 = lp_f32._apply_head(lm_head, x64, None)
        assert out64_f32.shape == (64, n) and out64_f32.dtype == torch.float32
        assert events == [("replay", 64, "ours")] and lp_f32.super_calls == 0

        # 2. M=64 inside foreign CUDA graph capture -> direct run (no nested graph replay)
        capturing["flag"] = True
        events.clear()
        lm_head.quant_method.apply(lm_head, x64)
        assert events == [("run", 64, "ours")]
        capturing["flag"] = False

        # 3. High-M {65, 80, 128, 160, 256}: direct flashinfer NVFP4 (eager AND capturing)
        for m in (65, 80, 128, 160, 256):
            xm = torch.randn(m, k, dtype=torch.bfloat16)
            for cap_flag in (False, True):
                capturing["flag"] = cap_flag
                events.clear()
                got_bf16 = lm_head.quant_method.apply(lm_head, xm)
                assert got_bf16.shape == (m, n) and got_bf16.dtype == torch.bfloat16
                assert events == [("run", m, "flashinfer")]
                assert lh.greedy_ok(xm @ w.t(), got_bf16)

                events.clear()
                got_f32 = lp_f32._apply_head(lm_head, xm, None)
                assert got_f32.shape == (m, n) and got_f32.dtype == torch.float32
                assert events == [("run", m, "flashinfer")]
                assert lp_f32.super_calls == 0
                assert lh.greedy_ok(xm @ w.t(), got_f32)
        capturing["flag"] = False

        # 4. M=257 -> fallback to stock BF16 (BF16 inner.apply, FP32 super()._apply_head)
        x257 = torch.randn(257, k, dtype=torch.bfloat16)
        events.clear()
        out257 = lm_head.quant_method.apply(lm_head, x257)
        assert out257.shape == (257, n) and out257.dtype == torch.bfloat16
        assert events == [("stock_bf16", 257, None)]

        events.clear()
        out257_f32 = lp_f32._apply_head(lm_head, x257, None)
        assert out257_f32.shape == (257, n) and out257_f32.dtype == torch.float32
        assert events == [] and lp_f32.super_calls == 1

        # 5. SUFFIX_NVFP4_LMHEAD_MAX_M=128 env override: M=128 NVFP4, M=129 fallback
        monkeypatch.setenv(lh.MAX_M_ENV, "128")
        assert lh.max_m_env() == 128
        st["max_m"] = lh.max_m_env()
        st["backend"] = [None] + ["ours"] * 64 + ["flashinfer"] * 64
        events.clear()
        lm_head.quant_method.apply(lm_head, torch.randn(128, k, dtype=torch.bfloat16))
        assert events == [("run", 128, "flashinfer")]
        events.clear()
        lm_head.quant_method.apply(lm_head, torch.randn(129, k, dtype=torch.bfloat16))
        assert events == [("stock_bf16", 129, None)]

        # 6. register() boot marker + BACKEND=ours interaction
        monkeypatch.setenv(lh.GATE, "1")
        monkeypatch.setenv("SUFFIX_HELION_NVFP4_GEMM", "oxide")
        fake_native = types.SimpleNamespace(nvfp4_gemm_q_cuda=lambda *a: None)
        from suffix_hybrid import oxide_kernels
        monkeypatch.setattr(oxide_kernels, "native", lambda: fake_native)
        monkeypatch.setattr(oxide_kernels, "manifest",
                            lambda: {"kernels": [{"name": lh.FAMILY}]})
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
        monkeypatch.setattr(lh, "_make_head_cls", lambda _n: type("H", (), {}))

        # 6a. Default (unset MAX_M_ENV) -> M<=256 + graphs M<=64, eager/in-graph flashinfer M=65..256
        monkeypatch.delenv(lh.MAX_M_ENV, raising=False)
        monkeypatch.delenv(lh.BACKEND_ENV, raising=False)
        fake.op_registry_oot.clear()
        lh._state["armed"] = False
        lh.register()
        h = lh._state.pop("hook", None)
        if h is not None:
            h.remove()
        err = capsys.readouterr().err
        assert "M<=256 -> NVFP4 decode GEMM, graphs M<=64, eager/in-graph flashinfer M=65..256" in err

        # 6b. BACKEND=ours + explicit MAX_M=128 -> fail loud
        monkeypatch.setenv(lh.BACKEND_ENV, "ours")
        monkeypatch.setenv(lh.MAX_M_ENV, "128")
        fake.op_registry_oot.clear()
        lh._state["armed"] = False
        with pytest.raises(ValueError, match="M<=64"):
            lh.register()

        # 6c. BACKEND=ours + unset MAX_M_ENV -> caps cleanly to M<=64
        monkeypatch.delenv(lh.MAX_M_ENV, raising=False)
        fake.op_registry_oot.clear()
        lh._state["armed"] = False
        lh.register()
        h = lh._state.pop("hook", None)
        if h is not None:
            h.remove()
        err2 = capsys.readouterr().err
        assert "M<=64 -> NVFP4 decode GEMM, bf16/fp32 head_dtype" in err2

        # 6d. GRAPH_MAX_M_ENV=256 logs high-M buckets and routes M=65..256 through replay()
        monkeypatch.delenv(lh.BACKEND_ENV, raising=False)
        monkeypatch.setenv(lh.GRAPH_MAX_M_ENV, "256")
        fake.op_registry_oot.clear()
        lh._state["armed"] = False
        lh.register()
        h = lh._state.pop("hook", None)
        if h is not None:
            h.remove()
        err3 = capsys.readouterr().err
        assert "graphs M<=256 (1..64 + buckets 80,96,128,160,192,240,256)" in err3

        # Build bucketed 1..256 graphs on st and verify M in {65, 80, 200, 240, 256} hit replay()
        cap_ms = lh.graph_capture_ms(256)
        cap_bf16 = {m: FakeGraph(m, False) for m in cap_ms}
        cap_f32 = {m: FakeGraph(m, True) for m in cap_ms}
        st["max_m"] = 256
        st["backend"] = [None] + ["ours"] * 64 + ["flashinfer"] * 192
        st["gx"] = torch.zeros(256, k, dtype=torch.bfloat16)
        st["gout"] = torch.empty(256, n, dtype=torch.bfloat16)
        st["gout_f32"] = torch.empty(256, n, dtype=torch.float32)
        st["graphs"] = [None] + [cap_bf16[lh.graph_bucket_for_m(m, 256)] for m in range(1, 257)]
        st["graphs_f32"] = [None] + [cap_f32[lh.graph_bucket_for_m(m, 256)] for m in range(1, 257)]
        st["graph_m"] = [0] + [lh.graph_bucket_for_m(m, 256) for m in range(1, 257)]
        for m in (65, 80, 200, 240, 256):
            xm = torch.randn(m, k, dtype=torch.bfloat16)
            st["gx"].fill_(1e4)
            events.clear()
            got_bf16 = lm_head.quant_method.apply(lm_head, xm)
            assert got_bf16.shape == (m, n) and events == [("replay", m, "flashinfer")]
            assert lh.greedy_ok(xm @ w.t(), got_bf16)

            st["gx"].fill_(1e4)
            events.clear()
            got_f32 = lp_f32._apply_head(lm_head, xm, None)
            assert got_f32.shape == (m, n) and got_f32.dtype == torch.float32
            assert events == [("replay", m, "flashinfer")]
            assert lh.greedy_ok(xm @ w.t(), got_f32)
        # Inside foreign capture at M=240 -> bypasses replay and runs directly
        capturing["flag"] = True
        events.clear()
        lm_head.quant_method.apply(lm_head, torch.randn(240, k, dtype=torch.bfloat16))
        assert events == [("run", 240, "flashinfer")]
        capturing["flag"] = False
    finally:
        h = lh._state.pop("hook", None)
        if h is not None:
            h.remove()
        lh._state.clear()
        lh._state.update(saved_state)


# ===========================================================================
# Part B: sm120_gate_linear + ll_gemm_sm120 MAX_M=32
# ===========================================================================
def _reset_gl_state():
    gl._state.update(
        armed=False, op_registered=False, max_m=gl.DEFAULT_MAX_M,
        layers=0, kept_bf16=0,
    )


def test_sm120_gate_linear_gate_off_is_inert(monkeypatch):
    monkeypatch.delenv(gl.GATE, raising=False)
    before = set(sys.modules)
    assert gl.register() is None
    assert gl.install() is None
    assert not any(m.startswith("vllm") for m in set(sys.modules) - before)


def test_sm120_gate_linear_max_m_env(monkeypatch):
    monkeypatch.delenv(gl.MAX_M_ENV, raising=False)
    assert gl.max_m_env() == 32
    for good in ("1", "16", "32"):
        monkeypatch.setenv(gl.MAX_M_ENV, good)
        assert gl.max_m_env() == int(good)
    for bad in ("0", "33", "-1", "abc"):
        monkeypatch.setenv(gl.MAX_M_ENV, bad)
        with pytest.raises(ValueError, match="1..32"):
            gl.max_m_env()


def test_sm120_gate_linear_fail_closed_non_sm120_and_missing_layer(monkeypatch, capsys):
    _reset_gl_state()
    monkeypatch.setenv(gl.GATE, "1")
    monkeypatch.delenv(gl.MAX_M_ENV, raising=False)

    # Non-SM120 (e.g. SM90 Hopper) -> loud log + RuntimeError
    _install_fake_vllm(monkeypatch, is_cuda=True, sm_family=90)
    with pytest.raises(RuntimeError, match="SM120"):
        gl.install()
    assert "[suffix sm120-gate-linear] FAIL:" in capsys.readouterr().err
    assert not gl._state["armed"]

    # Non-CUDA -> loud log + RuntimeError
    _install_fake_vllm(monkeypatch, is_cuda=False, sm_family=120)
    with pytest.raises(RuntimeError, match="SM120"):
        gl.register()
    assert "[suffix sm120-gate-linear] FAIL:" in capsys.readouterr().err

    # Missing GateLinear on SM120 -> loud log + RuntimeError
    _install_fake_vllm(monkeypatch, is_cuda=True, sm_family=120, include_gate_linear=False)
    with pytest.raises(RuntimeError, match="GateLinear/PluggableLayer is unavailable"):
        gl.install()
    assert "[suffix sm120-gate-linear] FAIL:" in capsys.readouterr().err
    assert not gl._state["armed"]

    # Duplicate OOT registration -> loud log + RuntimeError
    fake = _install_fake_vllm(monkeypatch, is_cuda=True, sm_family=120)
    fake.op_registry_oot["GateLinear"] = object
    with pytest.raises(RuntimeError, match="already OOT-replaced"):
        gl.register()
    assert "[suffix sm120-gate-linear] FAIL:" in capsys.readouterr().err
    _reset_gl_state()


def test_sm120_gate_linear_bf16_weight_and_dispatch_parity(monkeypatch, capsys):
    """End-to-end K1 + K3 oracle on CPU/mock SM120:
    - OOT registered under cls.__name__ == 'GateLinear' (while op_registry has 'gate_linear')
    - Keeps weight in BF16 when force_fp32_compute=True, params_dtype=None, not bias
    - Dispatches M in {1, 4, 16, 32} to ll_gemm_sm120 and M=64 to cuBLAS BF16->FP32
    - Matches x.double() @ weight.double().T across M in {1, 4, 16, 32, 64}
    """
    _reset_gl_state()
    fake = _install_fake_vllm(monkeypatch, is_cuda=True, sm_family=120, batch_invariant=False)
    monkeypatch.setenv(gl.GATE, "1")
    monkeypatch.delenv(gl.MAX_M_ENV, raising=False)

    # Record dispatch route for every call
    route_log: list[tuple[str, int]] = []

    def mock_ll_gemm(x2, weight):
        route_log.append(("ll_gemm", x2.shape[0]))
        return torch.mm(x2.float(), weight.float().t())

    def mock_cublas(x2, weight):
        route_log.append(("cublas", x2.shape[0]))
        return torch.mm(x2.float(), weight.float().t())

    monkeypatch.setattr(gl, "_call_ll_gemm", mock_ll_gemm)
    monkeypatch.setattr(gl, "_cublas_bf16_to_f32", mock_cublas)

    st = gl.install()
    assert st is gl._state and st["armed"] is True
    # Exact lookup key verification: op_registry has "gate_linear", op_registry_oot has "GateLinear"
    assert "gate_linear" in fake.op_registry
    assert "GateLinear" in fake.op_registry_oot
    assert gl.OP_NAME in fake.registered_ops
    assert "Tensor" in fake.registered_ops[gl.OP_NAME]["schema"]
    # Idempotent second call (e.g. sitecustomize + vllm.general_plugins both calling)
    assert gl.register() is st
    assert "armed: GateLinear OOT-registered" in capsys.readouterr().err

    # 1. MistralLarge5-like gate: force_fp32_compute=True, params_dtype=None, bias=False
    gate = fake.GateLinear(
        input_size=256, output_size=128, out_dtype=torch.float32,
        force_fp32_compute=True, prefix="model.layers.0.mlp.gate",
    )
    assert type(gate).__name__ == "SuffixSm120GateLinear"
    assert gate.weight.dtype == torch.bfloat16
    assert gate.allow_suffix_sm120_gate_linear is True

    # Test M in {1, 4, 16, 32, 64}
    for m in (1, 4, 16, 32, 64):
        route_log.clear()
        x = torch.randn(m, 256, dtype=torch.bfloat16)
        out, out_bias = gate(x)
        assert out_bias is None
        assert out.dtype == torch.float32 and out.shape == (m, 128)
        expected_route = "ll_gemm" if m <= 32 else "cublas"
        assert route_log == [(expected_route, m)]
        ref = (x.double() @ gate.weight.double().T).float()
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-4)

    # 3D input + empty M=0 + return_bias=False
    gate_no_bias_ret = fake.GateLinear(
        input_size=256, output_size=64, out_dtype=torch.float32,
        force_fp32_compute=True, return_bias=False,
    )
    route_log.clear()
    x3 = torch.randn(2, 8, 256, dtype=torch.bfloat16)  # 16 rows -> ll_gemm
    out3 = gate_no_bias_ret(x3)
    assert isinstance(out3, torch.Tensor) and out3.shape == (2, 8, 64) and out3.dtype == torch.float32
    assert route_log == [("ll_gemm", 16)]
    torch.testing.assert_close(
        out3, (x3.double() @ gate_no_bias_ret.weight.double().T).float(), rtol=1e-5, atol=1e-4
    )
    route_log.clear()
    out0 = gate_no_bias_ret(torch.empty(0, 256, dtype=torch.bfloat16))
    assert out0.shape == (0, 64) and out0.dtype == torch.float32 and route_log == []

    # Fake impl works on Meta tensors (for Dynamo / torch.compile tracing)
    fake_impl = fake.registered_ops[gl.OP_NAME]["fake_impl"]
    meta_out = fake_impl(
        torch.empty(16, 256, dtype=torch.bfloat16, device="meta"),
        torch.empty(128, 256, dtype=torch.bfloat16, device="meta"),
        32,
    )
    assert meta_out.device.type == "meta" and meta_out.shape == (16, 128)
    assert meta_out.dtype == torch.float32

    # 2. Explicit params_dtype=torch.float32 is respected (NOT downgraded to bf16)
    gate_fp32_explicit = fake.GateLinear(
        input_size=256, output_size=64, out_dtype=torch.float32,
        params_dtype=torch.float32, force_fp32_compute=True,
    )
    assert gate_fp32_explicit.weight.dtype == torch.float32
    assert gate_fp32_explicit.allow_suffix_sm120_gate_linear is False

    # 3. bias=True stays on stock FP32 path
    gate_bias = fake.GateLinear(
        input_size=256, output_size=64, bias=True, out_dtype=torch.float32,
        force_fp32_compute=True,
    )
    assert gate_bias.weight.dtype == torch.float32
    assert gate_bias.allow_suffix_sm120_gate_linear is False

    # 4. Deferred set_out_dtype(torch.float32) enables SM120 path
    gate_late = fake.GateLinear(
        input_size=256, output_size=64, out_dtype=None, force_fp32_compute=True,
    )
    assert gate_late.weight.dtype == torch.bfloat16
    assert gate_late.allow_suffix_sm120_gate_linear is False
    gate_late.set_out_dtype(torch.float32)
    assert gate_late.allow_suffix_sm120_gate_linear is True

    # 5. VLLM_BATCH_INVARIANT=True disables BF16 override and custom op
    fake.envs.VLLM_BATCH_INVARIANT = True
    sys.modules["vllm.envs"].VLLM_BATCH_INVARIANT = True
    gate_bi = fake.GateLinear(
        input_size=256, output_size=64, out_dtype=torch.float32, force_fp32_compute=True,
    )
    assert gate_bi.weight.dtype == torch.float32
    assert gate_bi.allow_suffix_sm120_gate_linear is False

    _reset_gl_state()


def test_sm120_gate_linear_custom_max_m_threshold(monkeypatch):
    """SUFFIX_SM120_GATE_LINEAR_MAX_M=16 routes M<=16 to ll_gemm and M=32 to cuBLAS."""
    _reset_gl_state()
    fake = _install_fake_vllm(monkeypatch, is_cuda=True, sm_family=120)
    monkeypatch.setenv(gl.GATE, "1")
    monkeypatch.setenv(gl.MAX_M_ENV, "16")

    seen: list[tuple[str, int]] = []
    monkeypatch.setattr(
        gl, "_call_ll_gemm",
        lambda x2, w: (seen.append(("ll_gemm", x2.shape[0])), torch.mm(x2.float(), w.float().t()))[1],
    )
    monkeypatch.setattr(
        gl, "_cublas_bf16_to_f32",
        lambda x2, w: (seen.append(("cublas", x2.shape[0])), torch.mm(x2.float(), w.float().t()))[1],
    )

    gl.register()
    gate = fake.GateLinear(128, 64, out_dtype=torch.float32, force_fp32_compute=True)
    for m, want in ((1, "ll_gemm"), (16, "ll_gemm"), (32, "cublas"), (64, "cublas")):
        seen.clear()
        out, _ = gate(torch.randn(m, 128, dtype=torch.bfloat16))
        assert out.dtype == torch.float32 and seen == [(want, m)]
    _reset_gl_state()


def test_ll_gemm_sm120_max_m_32_config_and_smem_budget(monkeypatch):
    """K1/K2 check for ll_gemm_sm120 MAX_M=32 extension:
    - MAX_M is 32 while qkv_bmm remains capped at 16
    - _config(nb, n, k, mp=32) stays strictly under SM120's 99 KiB smem limit
    """
    _install_fake_vllm(monkeypatch, is_cuda=True, sm_family=120)
    triton_stub = types.SimpleNamespace(
        jit=lambda fn: fn,
        cdiv=lambda a, b: (a + b - 1) // b,
        next_power_of_2=lambda x: 1 << (x - 1).bit_length(),
    )
    monkeypatch.setitem(
        sys.modules, "vllm.triton_utils",
        types.SimpleNamespace(tl=types.SimpleNamespace(constexpr=int), triton=triton_stub),
    )
    monkeypatch.setitem(
        sys.modules, "vllm.utils.platform_utils",
        types.SimpleNamespace(num_compute_units=lambda: 188),
    )
    monkeypatch.setitem(
        sys.modules, "vllm.utils.torch_utils",
        types.SimpleNamespace(
            current_stream=lambda: types.SimpleNamespace(cuda_stream=0),
            direct_register_custom_op=lambda **_k: None,
        ),
    )
    sys.modules.pop("suffix_hybrid.inkling2.nvidia.ops.ll_gemm_sm120", None)
    from suffix_hybrid.inkling2.nvidia.ops import ll_gemm_sm120 as ll

    assert ll.MAX_M == 32
    assert ll._QKV_MAX_M == 16

    sm120_smem_limit = 99 * 1024
    # Router shapes (split-K active) and wide shapes (split=1) for both mp=16 and mp=32
    for nb, n, k in ((1, 128, 3072), (1, 256, 5120), (1, 384, 7168), (1, 4096, 3072)):
        for mp in (16, 32):
            cfg = ll._config(nb, n, k, mp)
            smem_bytes = (mp * cfg.bk * 2 + cfg.bn * cfg.bk * 2) * cfg.num_stages
            assert smem_bytes <= sm120_smem_limit, (
                f"nb={nb} n={n} k={k} mp={mp}: {cfg} uses {smem_bytes} B > {sm120_smem_limit} B"
            )
    # mp=16 preserves the exact original split=1 num_stages=3 behavior
    assert ll._config(1, 4096, 3072, 16).num_stages == 3
    assert ll._config(1, 4096, 3072, 32).num_stages == 2
