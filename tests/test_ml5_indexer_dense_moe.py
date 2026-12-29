# SPDX-License-Identifier: Apache-2.0
"""K1 + K3 oracle unit tests for the three SM120 MistralLarge5 (nemochonk-v8) modules:

  A. sm120/fp8_dense_patch: bbeefbde finalize_model_weights anchor, version guard,
     BaseLayerWithLoRA unwrapping, denylist protection, and ML5 RMSNorm bounds.
  B. suffix_hybrid/kernels/ml5_dsa_indexer.py: native H=4, D=128 (G in {1, 4} +
     prefill) exact parity vs DeepGEMM 4->32 padded reference, install() hook,
     fail-closed checks, and Triton AST/import verification.
  C. suffix_hybrid/kernels/ml5_moe_mxfp4.py: single-layout MXFP4 non-gated MoE
     (W4A16, W4A8 MXFP8xMXFP4, W4A4 MXFP4xMXFP4) vs exact FP64 reference across
     balanced, skewed, hot-expert, and off-rank EP routing, install() hook, and
     Triton AST/import verification.
"""
from __future__ import annotations

import ast
import math
import sys
import types
from pathlib import Path

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "sm120") not in sys.path:
    sys.path.insert(0, str(REPO / "sm120"))

import fp8_dense_patch as FD  # noqa: E402
from fp8_dense_patch import nvfp4 as FDN  # noqa: E402
from fp8_dense_patch import runtime as FDR  # noqa: E402
from suffix_hybrid.kernels import ml5_dsa_indexer as IDX  # noqa: E402
from suffix_hybrid.kernels import ml5_moe_mxfp4 as MOE  # noqa: E402
from suffix_hybrid.tools import quantize_nvfp4 as QT  # noqa: E402


def _rel_frob(a: torch.Tensor, b: torch.Tensor) -> float:
    a64, b64 = a.detach().double(), b.detach().double()
    return float((a64 - b64).norm() / b64.norm().clamp_min(1e-30))


# ===========================================================================
# A. sm120/fp8_dense_patch: bbeefbde anchor, LoRA unwrap, ML5 RMSNorm bounds
# ===========================================================================
BBEEFBDE_UTILS_SAMPLE = '''\
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

def process_weights_after_loading(model, model_config, target_device):
    for name, module in model.named_modules():
        quant_method = getattr(module, "quant_method", None)
        if quant_method is not None:
            quant_method.process_weights_after_loading(module)

    finalize_model_weights(model, target_device)
'''


class _FakeBaseLayerWithLoRA(nn.Module):
    """Minimal stand-in for vllm.lora.layers.BaseLayerWithLoRA."""

    def __init__(self, base_layer: nn.Module, lora_delta: float = 0.05):
        super().__init__()
        self.base_layer = base_layer
        self.input_size = getattr(base_layer, "input_size", base_layer.weight.shape[1])
        self.output_size = getattr(base_layer, "output_size", base_layer.weight.shape[0])
        self._delta = lora_delta

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base_layer(x) + self._delta


class _FakeUnquantizedLinearMethod:
    def apply(self, layer, x, bias=None):
        return nn.functional.linear(x, layer.weight, bias)


class _FakeLinearMethodBase:
    pass


class _FakeLinearBase(nn.Module):
    def __init__(self, n: int, k: int, scale: float = 0.02):
        super().__init__()
        self.weight = nn.Parameter((torch.randn(n, k) * scale).bfloat16(), requires_grad=False)
        self.bias = None
        self.quant_method = _FakeUnquantizedLinearMethod()
        self.input_size = self.input_size_per_partition = k
        self.output_size = n
        self.output_partition_sizes = [n]
        self.params_dtype = torch.bfloat16
        self.weight_loader_v2 = lambda *a, **kw: None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.quant_method.apply(self, x, self.bias)


class _FakeRMSNorm(nn.Module):
    def __init__(self, d: int, peak: float = 3.5):
        super().__init__()
        w = torch.ones(d, dtype=torch.bfloat16)
        w[0] = peak
        self.weight = nn.Parameter(w, requires_grad=False)


class _FakeFp8Ops:
    @staticmethod
    def cutlass_scaled_mm_supports_fp8(cap: int) -> bool:
        return cap == 120

    @staticmethod
    def scaled_fp8_quant(x: torch.Tensor, use_per_token_if_dynamic: bool = False):
        assert use_per_token_if_dynamic
        s = x.float().abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 448.0
        return (x.float() / s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn), s

    @staticmethod
    def cutlass_scaled_mm(a, b, scale_a, scale_b, out_dtype, bias=None):
        out = (a.float() * scale_a.view(-1, 1)) @ (b.float() * scale_b.view(1, -1))
        return (out if bias is None else out + bias.float()).to(out_dtype)


class _FakeNvfp4Ops:
    @staticmethod
    def scaled_fp4_quant(w, g, is_sf_swizzled_layout=True):
        assert not is_sf_swizzled_layout
        q, sf, _ = QT.quantize_weight(w, FDN.FP4_RANGE / float(g))
        return q, sf


class _FakeModelOptNvfp4Method:
    def __init__(self, cfg, algo, prefix):
        assert algo == "NVFP4"
        self.prefix = prefix

    def create_weights(self, layer, isp, ops, input_size, output_size, params_dtype, weight_loader=None):
        n, parts = sum(ops), len(ops)
        layer.register_parameter("weight", nn.Parameter(torch.empty(n, isp // 2, dtype=torch.uint8), requires_grad=False))
        layer.register_parameter("weight_scale", nn.Parameter(torch.empty(n, isp // 16, dtype=torch.float8_e4m3fn), requires_grad=False))
        layer.register_parameter("weight_scale_2", nn.Parameter(torch.empty(parts), requires_grad=False))
        layer.register_parameter("input_scale", nn.Parameter(torch.empty(parts), requires_grad=False))

    def process_weights_after_loading(self, layer):
        layer.weight_global_scale = layer.weight_scale_2.max()
        layer.input_global_scale = layer.input_scale.max()
        layer.input_global_scale_inv = 1.0 / layer.input_global_scale
        layer.alpha = layer.input_global_scale * layer.weight_global_scale
        del layer.weight_scale_2, layer.input_scale

    def apply(self, layer, x, bias=None):
        x2 = x.reshape(-1, x.shape[-1]).float()
        xq, xsf, xs2 = QT.quantize_weight(x2, float(layer.input_global_scale) * FDN.FP4_RANGE)
        wd = QT.dequantize_weight(layer.weight.data, layer.weight_scale.data, float(layer.weight_global_scale))
        out = QT.dequantize_weight(xq, xsf, float(xs2)) @ wd.t()
        out = out if bias is None else out + bias.float()
        return out.to(x.dtype).view(*x.shape[:-1], layer.weight.shape[0])


def _ml5_lora_model() -> nn.Module:
    torch.manual_seed(7)
    root = nn.Module()
    root.language_model = nn.Module()
    root.language_model.model = nn.Module()
    layer = nn.Module()
    layer.input_layernorm = _FakeRMSNorm(64, peak=4.0)

    attn = layer.self_attn = nn.Module()
    attn.wqkv_gate = _FakeBaseLayerWithLoRA(_FakeLinearBase(96, 64))
    attn.o_proj = _FakeBaseLayerWithLoRA(_FakeLinearBase(64, 64))
    attn.w_decay_beta = _FakeBaseLayerWithLoRA(_FakeLinearBase(32, 64))
    attn.conv1d = _FakeLinearBase(64, 64)
    attn.indexer = nn.Module()
    attn.indexer.wk_weights_proj = _FakeLinearBase(32, 64)

    mlp = layer.mlp = nn.Module()
    mlp.shortcut_norm = _FakeRMSNorm(64, peak=2.5)
    mlp.routed_expert_down_proj = _FakeBaseLayerWithLoRA(_FakeLinearBase(32, 64))
    mlp.routed_expert_norm = _FakeRMSNorm(32, peak=3.0)
    mlp.routed_expert_up_proj = _FakeBaseLayerWithLoRA(_FakeLinearBase(64, 32))
    mlp.gate = _FakeBaseLayerWithLoRA(_FakeLinearBase(32, 64))

    root.language_model.model.layers = nn.ModuleDict({"0": layer})
    root.language_model.lm_head = _FakeLinearBase(128, 64)
    return root


@pytest.fixture
def _fake_vllm_env(monkeypatch):
    lin = types.ModuleType("vllm.model_executor.layers.linear")
    lin.LinearBase = _FakeLinearBase
    lin.UnquantizedLinearMethod = _FakeUnquantizedLinearMethod
    lin.LinearMethodBase = _FakeLinearMethodBase
    lora = types.ModuleType("vllm.lora.layers")
    lora.BaseLayerWithLoRA = _FakeBaseLayerWithLoRA
    monkeypatch.setitem(sys.modules, lin.__name__, lin)
    monkeypatch.setitem(sys.modules, lora.__name__, lora)
    monkeypatch.setattr(FDR, "_OPS", _FakeFp8Ops)
    monkeypatch.setattr(FDR, "_METHOD_CLS", None)
    monkeypatch.setattr(FDR, "_SELFTESTED", set())
    monkeypatch.setattr(FDR, "_capability", lambda dev: (12, 0))
    monkeypatch.setattr(FDN, "_OPS", _FakeNvfp4Ops)
    monkeypatch.setattr(FDN, "_BUILD", _FakeModelOptNvfp4Method)
    monkeypatch.setattr(FDN, "_SELFTESTED", set())
    for env in (FD.GATE_ENV, FD.LAYERS_ENV, FD.NVFP4_GATE_ENV, FD.NVFP4_LAYERS_ENV, FDN.ACT_ENV):
        monkeypatch.delenv(env, raising=False)


def test_fp8_dense_bbeefbde_finalize_anchor_and_version_guard(tmp_path, monkeypatch):
    new_src, applied = FD.patch_source(BBEEFBDE_UTILS_SAMPLE)
    assert applied == ["convert_after_finalize_model_weights"]
    fn = next(
        n for n in ast.walk(ast.parse(new_src))
        if isinstance(n, ast.FunctionDef) and n.name == "process_weights_after_loading"
    )
    body = ast.unparse(fn)
    assert body.index("finalize_model_weights(model, target_device)") < body.index(
        "_suffix_fp8_dense_convert(model)"
    )

    # Double-patching, duplicated anchor, missing anchor, and ambiguous dual anchor fail closed.
    with pytest.raises(FD.PatchDriftError):
        FD.patch_source(new_src)
    with pytest.raises(FD.PatchDriftError, match="expected 1, found 2"):
        FD.patch_source(BBEEFBDE_UTILS_SAMPLE + "    finalize_model_weights(model, target_device)\n")
    with pytest.raises(FD.PatchDriftError, match="expected 1, found 0"):
        FD.patch_source("def process_weights_after_loading(model, cfg, dev): pass\n")
    both = BBEEFBDE_UTILS_SAMPLE + FD.EDITS[0][1]
    with pytest.raises(FD.PatchDriftError):
        FD.patch_source(both)

    # Version guard accepts 0.30.0, 0.31.1 nightly, and bbeefbde (0.36+); refuses 0.31.0 / 0.29.
    assert FD.version_supported("0.30.0")
    assert FD.version_supported("0.31.1rc1.dev273+g2eb491e18")
    assert FD.version_supported("0.36.0rc1.dev42+gbbeefbde")
    assert FD.version_supported("0.40.0")
    assert not FD.version_supported("0.31.0")
    assert not FD.version_supported("0.29.9")
    assert not FD.version_supported("")

    # Full apply() on a bbeefbde utils.py module executes cleanly.
    monkeypatch.setenv(FD.GATE_ENV, "1")
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(__version__="0.36.0rc1+gbbeefbde"))
    f = tmp_path / "utils.py"
    f.write_text(BBEEFBDE_UTILS_SAMPLE.replace(
        "from vllm.model_executor.model_loader.weight_utils import finalize_model_weights\n",
        "def finalize_model_weights(model, target_device): pass\n",
    ))
    mod = types.ModuleType(FD.TARGET_MODULE)
    mod.__file__ = str(f)
    assert FD.apply(mod) is True
    assert getattr(mod, FD.MARKER_ATTR) == FD.PATCH_REVISION


def test_fp8_dense_lora_unwrap_and_denylist(_fake_vllm_env, monkeypatch):
    root = _ml5_lora_model()
    layer = root.language_model.model.layers["0"]
    # Snapshot original BF16 outputs (including LoRA adapter delta) before conversion.
    x64 = torch.randn(4, 64).bfloat16()
    x32 = torch.randn(4, 32).bfloat16()
    ref_wqkv = layer.self_attn.wqkv_gate(x64)
    ref_o = layer.self_attn.o_proj(x64)
    ref_down = layer.mlp.routed_expert_down_proj(x64)
    ref_up = layer.mlp.routed_expert_up_proj(x32)

    done = FDR.convert_model(root)
    names = [d[0] for d in done]
    assert names == [
        "language_model.model.layers.0.self_attn.wqkv_gate",
        "language_model.model.layers.0.self_attn.o_proj",
        "language_model.model.layers.0.mlp.routed_expert_down_proj",
        "language_model.model.layers.0.mlp.routed_expert_up_proj",
    ]

    # Base layers are FP8 while LoRA wrappers remain intact and produce accurate outputs.
    for mod, x_in, ref_out in (
        (layer.self_attn.wqkv_gate, x64, ref_wqkv),
        (layer.self_attn.o_proj, x64, ref_o),
        (layer.mlp.routed_expert_down_proj, x64, ref_down),
        (layer.mlp.routed_expert_up_proj, x32, ref_up),
    ):
        assert isinstance(mod, _FakeBaseLayerWithLoRA)
        assert mod.base_layer.weight.dtype == torch.float8_e4m3fn
        assert isinstance(mod.base_layer.quant_method, _FakeLinearMethodBase)
        assert _rel_frob(mod(x_in), ref_out) < FDR.QUANT_BOUND

    # Denied layers stay untouched BF16 even under wildcard allowlist.
    monkeypatch.setenv(FD.LAYERS_ENV, "*")
    assert FDR.convert_model(root) == []  # already-converted base_layers are not re-converted
    for denied in (
        layer.self_attn.w_decay_beta.base_layer,
        layer.self_attn.conv1d,
        layer.self_attn.indexer.wk_weights_proj,
        layer.mlp.gate.base_layer,
        root.language_model.lm_head,
    ):
        assert denied.weight.dtype == torch.bfloat16
        assert type(denied.quant_method) is _FakeUnquantizedLinearMethod


def test_nvfp4_dense_ml5_rmsnorm_bounds_and_lora_unwrap(_fake_vllm_env, monkeypatch):
    root = _ml5_lora_model()
    mods = dict(root.named_modules())
    l0 = "language_model.model.layers.0"

    a_wqkv, r_wqkv = FDN.act_bound(f"{l0}.self_attn.wqkv_gate", mods)
    assert r_wqkv == "input_layernorm"
    assert a_wqkv == pytest.approx(1.01 * math.sqrt(64) * 4.0)

    a_down, r_down = FDN.act_bound(f"{l0}.mlp.routed_expert_down_proj", mods)
    assert r_down == "shortcut_norm"
    assert a_down == pytest.approx(1.01 * math.sqrt(64) * 2.5)

    a_up, r_up = FDN.act_bound(f"{l0}.mlp.routed_expert_up_proj", mods)
    assert r_up == "routed_expert_norm"
    assert a_up == pytest.approx(1.01 * math.sqrt(32) * 3.0)

    monkeypatch.setenv(
        FD.NVFP4_LAYERS_ENV,
        "*.self_attn.wqkv_gate,*.mlp.routed_expert_down_proj,*.mlp.routed_expert_up_proj,*.mlp.gate,*.w_decay_beta",
    )
    done = FDN.convert_model(root)
    assert [d[0] for d in done] == [
        f"{l0}.self_attn.wqkv_gate",
        f"{l0}.mlp.routed_expert_down_proj",
        f"{l0}.mlp.routed_expert_up_proj",
    ]
    layer = root.language_model.model.layers["0"]
    assert isinstance(layer.self_attn.wqkv_gate.base_layer.quant_method, _FakeModelOptNvfp4Method)
    assert isinstance(layer.mlp.routed_expert_down_proj.base_layer.quant_method, _FakeModelOptNvfp4Method)
    assert isinstance(layer.mlp.routed_expert_up_proj.base_layer.quant_method, _FakeModelOptNvfp4Method)
    assert layer.mlp.gate.base_layer.weight.dtype == torch.bfloat16
    assert layer.self_attn.w_decay_beta.base_layer.weight.dtype == torch.bfloat16


# ===========================================================================
# B. suffix_hybrid/kernels/ml5_dsa_indexer.py: H=4 vs padded H=32 reference
# ===========================================================================
def _make_paged_k_cache(
    num_blocks: int,
    page_size: int,
    seed: int = 0,
    extra_stride_bytes: int = 0,
):
    """Build a split-page [blocks, page_size, 132] uint8 FP8+fp32-scale K-cache."""
    g = torch.Generator().manual_seed(seed)
    row_bytes = IDX.CACHE_ROW_BYTES
    page_bytes = page_size * row_bytes
    stride_bytes = ((page_bytes + extra_stride_bytes + 127) // 128) * 128
    storage = torch.zeros(num_blocks * stride_bytes, dtype=torch.uint8)
    k_fp8_all = (torch.randn(num_blocks, page_size, IDX.HEAD_DIM, generator=g) * 1.5).to(
        torch.float8_e4m3fn
    )
    k_scales_all = (torch.rand(num_blocks, page_size, generator=g) * 1.5 + 0.25).to(
        torch.float32
    )
    for b in range(num_blocks):
        base = b * stride_bytes
        storage[base : base + page_size * IDX.HEAD_DIM].copy_(
            k_fp8_all[b].reshape(-1).view(torch.uint8)
        )
        s_off = base + page_size * IDX.HEAD_DIM
        storage[s_off : s_off + page_size * 4].copy_(
            k_scales_all[b].reshape(-1).view(torch.uint8)
        )
    cache = storage.as_strided((num_blocks, page_size, row_bytes), (stride_bytes, row_bytes, 1))
    return cache, k_fp8_all, k_scales_all


def _deepgemm_padded_paged_ref(
    q_h4: torch.Tensor,
    w_h4: torch.Tensor,
    k_fp8_all: torch.Tensor,
    k_scales_all: torch.Tensor,
    bt: torch.Tensor,
    cl: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Independent DeepGEMM-style H=4 -> H=32 zero-padded reference."""
    if q_h4.dim() == 4:
        bsz, g, h, d = q_h4.shape
        q3 = q_h4.reshape(bsz * g, h, d)
        bt_rows = bt.repeat_interleave(g, dim=0) if bt.shape[0] == bsz else bt
    else:
        q3 = q_h4
        bt_rows = bt
    rows = q3.shape[0]
    page_size = k_fp8_all.shape[1]
    q_pad = torch.zeros((rows, 32, IDX.HEAD_DIM), dtype=torch.float32)
    q_pad[:, :4, :] = q3.float()
    w_pad = torch.zeros((rows, 32), dtype=torch.float32)
    w_pad[:, :4] = w_h4.reshape(rows, 4).float()
    cl_flat = cl.reshape(rows).to(torch.int64)

    out = torch.full((rows, max_model_len), float("-inf"), dtype=torch.float32)
    for r in range(rows):
        hi = int(min(max(int(cl_flat[r].item()), 0), max_model_len))
        for n in range(hi):
            pg = int(bt_rows[r, n // page_size].item())
            slot = n % page_size
            kv = k_fp8_all[pg, slot].float()
            ks = float(k_scales_all[pg, slot].item())
            dots = q_pad[r] @ kv  # [32]
            out[r, n] = float((torch.relu(dots) * w_pad[r]).sum().item()) * ks
    return out


@pytest.mark.parametrize("group_g", [1, 4])
@pytest.mark.parametrize("extra_stride", [0, 512])
def test_ml5_dsa_indexer_reference_exact_parity_vs_padded_32(group_g, extra_stride):
    gen = torch.Generator().manual_seed(100 + group_g + extra_stride)
    bsz, page_size, num_blocks = 3, 64, 24
    max_blocks = 5
    max_model_len = 200
    cache, k_fp8_all, k_scales_all = _make_paged_k_cache(
        num_blocks, page_size, seed=17, extra_stride_bytes=extra_stride
    )
    # Random per-request block tables (non-monotonic physical pages).
    bt = torch.stack([torch.randperm(num_blocks, generator=gen)[:max_blocks] for _ in range(bsz)]).to(torch.int32)
    # Ragged context lengths: includes 0, sub-page, exact-page, multi-page, and > max_model_len.
    if group_g == 4:
        cl = torch.tensor(
            [[0, 1, 64, 65], [17, 63, 128, 199], [190, 200, 215, 220]],
            dtype=torch.int32,
        )
    else:
        cl = torch.tensor([[0], [64], [215]], dtype=torch.int32)

    q = (torch.randn(bsz, group_g, 4, 128, generator=gen) * 2.0).to(torch.float8_e4m3fn)
    w = torch.randn(bsz, group_g, 4, generator=gen, dtype=torch.float32) * 0.5

    got = IDX.ml5_dsa_indexer_reference(q, w, cache, bt, cl, max_model_len=max_model_len)
    want = _deepgemm_padded_paged_ref(q, w, k_fp8_all, k_scales_all, bt, cl, max_model_len)

    assert got.shape == (bsz * group_g, max_model_len)
    cl_flat = cl.reshape(-1)
    for r in range(bsz * group_g):
        hi = int(min(int(cl_flat[r].item()), max_model_len))
        if hi > 0:
            torch.testing.assert_close(got[r, :hi], want[r, :hi], rtol=1e-5, atol=1e-5)
        if hi < max_model_len:
            assert torch.isneginf(got[r, hi:]).all()

    # Also verify 4D cache [blocks, P, 1, 132] and 3D flat q [rows, 4, 128] give identical results.
    cache_4d = cache.unsqueeze(2)
    got_flat = IDX.ml5_dsa_indexer_reference(
        q.reshape(-1, 4, 128), w.reshape(-1, 4), cache_4d, bt, cl.reshape(-1), max_model_len=max_model_len
    )
    torch.testing.assert_close(got_flat, got, equal_nan=True)


def test_ml5_dsa_indexer_prefill_reference_compressed_and_absolute():
    gen = torch.Generator().manual_seed(202)
    m, n = 7, 150
    q = (torch.randn(m, 4, 128, generator=gen) * 1.5).to(torch.float8_e4m3fn)
    w = torch.randn(m, 4, generator=gen, dtype=torch.float32)
    k = (torch.randn(n, 128, generator=gen) * 1.5).to(torch.float8_e4m3fn)
    ks_scale = torch.rand(n, generator=gen, dtype=torch.float32) + 0.1
    lo = torch.tensor([0, 0, 10, 10, 50, 100, 140], dtype=torch.int32)
    hi = torch.tensor([1, 45, 10, 75, 120, 150, 150], dtype=torch.int32)
    max_seqlen_k = 70

    got_comp = IDX.ml5_dsa_indexer_prefill_reference(
        q, w, k, ks_scale, lo, hi, max_seqlen_k=max_seqlen_k, compressed=True
    )
    got_abs = IDX.ml5_dsa_indexer_prefill_reference(
        q, w, k, ks_scale, lo, hi, compressed=False
    )
    # Compare against padded H=32 exact math.
    q_pad = torch.zeros((m, 32, 128), dtype=torch.float32)
    q_pad[:, :4, :] = q.float()
    w_pad = torch.zeros((m, 32), dtype=torch.float32)
    w_pad[:, :4] = w
    for r in range(m):
        l_i, h_i = int(lo[r]), int(hi[r])
        for pos in range(l_i, h_i):
            expected = float((torch.relu(q_pad[r] @ k[pos].float()) * w_pad[r]).sum()) * float(ks_scale[pos])
            assert got_abs[r, pos].item() == pytest.approx(expected, rel=1e-5, abs=1e-5)
            c = pos - l_i
            if c < max_seqlen_k:
                assert got_comp[r, c].item() == pytest.approx(expected, rel=1e-5, abs=1e-5)


def test_ml5_dsa_indexer_install_hook_and_fail_closed(monkeypatch):
    def _make_fake_indexer_mod():
        mod = types.ModuleType("nemochonk_vllm.model.indexer")

        def _padded_indexer_num_heads(num_heads: int) -> int:
            return 32 if num_heads <= 32 else 64

        class MistralLarge5Indexer:
            def __init__(self, n_heads: int = 4, head_dim: int = 128, is_fp8: bool = True):
                self.n_heads = n_heads
                self.head_dim = head_dim
                self.is_fp8 = is_fp8
                self.n_heads_padded = mod._padded_indexer_num_heads(n_heads) if is_fp8 else n_heads

        mod._padded_indexer_num_heads = _padded_indexer_num_heads
        mod.MistralLarge5Indexer = MistralLarge5Indexer
        return mod

    # Gate off -> inert.
    monkeypatch.delenv(IDX.GATE, raising=False)
    mod = _make_fake_indexer_mod()
    assert IDX.install(indexer_mod=mod) is False
    assert mod.MistralLarge5Indexer(4, 128).n_heads_padded == 32

    # Gate on -> bypasses 4 -> 32 pad and fails closed on H != 4 / D != 128.
    monkeypatch.setenv(IDX.GATE, "1")
    assert IDX.install(indexer_mod=mod) is True
    assert IDX.install(indexer_mod=mod) is True  # idempotent
    inst = mod.MistralLarge5Indexer(4, 128)
    assert inst.n_heads_padded == 4

    with pytest.raises(RuntimeError, match="requires index_n_heads=4"):
        mod.MistralLarge5Indexer(8, 128)
    with pytest.raises(ValueError, match="unsupported indexer shape"):
        mod.MistralLarge5Indexer(4, 64)
    with pytest.raises(ValueError, match="unsupported indexer shape"):
        IDX.ml5_dsa_indexer_reference(
            torch.zeros(1, 8, 128, dtype=torch.float8_e4m3fn),
            torch.zeros(1, 8),
            torch.zeros(2, 64, 132, dtype=torch.uint8),
            torch.zeros(1, 2, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
        )


def test_ml5_dsa_indexer_triton_ast_and_exports():
    src = (REPO / "suffix_hybrid/kernels/ml5_dsa_indexer.py").read_text()
    tree = ast.parse(src)
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {
        "_ml5_dsa_paged_g4_kernel",
        "_ml5_dsa_paged_g1_kernel",
        "_ml5_dsa_prefill_kernel",
        "ml5_dsa_paged_logits",
        "ml5_dsa_prefill_logits",
        "ml5_dsa_indexer_reference",
        "install",
    } <= fn_names
    assert "tl.dot(" in src
    assert "tl.reshape(weighted, (4, 4, BLOCK_N))" in src


# ===========================================================================
# C. suffix_hybrid/kernels/ml5_moe_mxfp4.py: K3 oracle vs FP64 + install()
# ===========================================================================
def _make_mxfp4_moe_weights(e_local: int, h: int, inter: int, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    w1_f = torch.randn(e_local, inter, h, generator=gen) * 0.08
    w2_f = torch.randn(e_local, h, inter, generator=gen) * 0.04
    w1, w1s = MOE.quantize_mxfp4(w1_f)
    w2, w2s = MOE.quantize_mxfp4(w2_f)
    return w1, w1s, w2, w2s


def _make_routing(
    mode: str,
    m: int,
    e_global: int,
    e_local: int,
    top_k: int,
    seed: int = 0,
    ep_offset: int = 0,
):
    gen = torch.Generator().manual_seed(seed)
    expert_map = torch.full((e_global,), -1, dtype=torch.int32)
    expert_map[ep_offset : ep_offset + e_local] = torch.arange(e_local, dtype=torch.int32)

    if mode == "balanced":
        ids = torch.stack([torch.randperm(e_global, generator=gen)[:top_k] for _ in range(m)]).to(torch.int32)
    elif mode == "skewed":
        # Heavy concentration on first 3 local experts + tail over all global experts.
        probs = torch.full((e_global,), 0.05)
        probs[ep_offset : ep_offset + min(3, e_local)] = 3.0
        ids = torch.multinomial(probs, m * top_k, replacement=True, generator=gen).reshape(m, top_k).to(torch.int32)
    elif mode == "hot":
        # Every token routes its primary weight to the same hot local expert.
        ids = torch.full((m, top_k), ep_offset, dtype=torch.int32)
        if top_k > 1:
            ids[:, 1:] = (ep_offset + torch.arange(1, top_k, dtype=torch.int32)) % e_global
    elif mode == "off_rank":
        # Half of tokens are 100% off-rank; the rest mix local and off-rank experts.
        off_start = (ep_offset + e_local) % e_global
        off_count = e_global - e_local
        assert off_count >= top_k
        ids = torch.zeros((m, top_k), dtype=torch.int32)
        for i in range(m):
            if i % 2 == 0:
                ids[i] = off_start + (torch.arange(top_k, dtype=torch.int32) % off_count)
            else:
                ids[i, : top_k // 2] = ep_offset + (torch.arange(top_k // 2, dtype=torch.int32) % e_local)
                ids[i, top_k // 2 :] = off_start + (torch.arange(top_k - top_k // 2, dtype=torch.int32) % off_count)
    else:
        raise ValueError(mode)

    raw_w = torch.sigmoid(torch.randn(m, top_k, generator=gen))
    tw = (raw_w / raw_w.sum(dim=-1, keepdim=True)).to(torch.float32)
    return ids, tw, expert_map


def test_mxfp4_quant_dequant_and_clamped_relu2_primitives():
    # Verify low-nibble = even, high-nibble = odd, and E8M0 power-of-two scaling.
    w_packed = torch.zeros(1, 16, dtype=torch.uint8)
    w_packed[0, 0] = 0x7 | (0xD << 4)  # even=+6.0 (0x7), odd=-3.0 (0xD = 8 | 5)
    scale = torch.tensor([[129]], dtype=torch.uint8)  # 2^(129-127) = 4.0
    dq = MOE.dequantize_mxfp4(w_packed, scale, dtype=torch.float64)
    assert dq.shape == (1, 32)
    assert dq[0, 0].item() == 24.0
    assert dq[0, 1].item() == -12.0
    assert dq[0, 2:].abs().sum().item() == 0.0

    # E8M0 0xFF (NaN) must fail closed.
    with pytest.raises(ValueError, match="NaN"):
        MOE.dequantize_mxfp4(w_packed, torch.tensor([[0xFF]], dtype=torch.uint8))

    # Branch-free tanh approximation used in Triton kernels matches exact clamped_relu2_no_mul.
    xs = torch.cat([
        torch.linspace(-100.0, 100.0, 2001, dtype=torch.float32),
        torch.tensor([-1e6, -1e-4, 0.0, 1e-6, 1e-3, 0.16, 16.0, 1e6], dtype=torch.float32),
    ])
    limit = 16.0
    exact = MOE.clamped_relu2_no_mul_ref(xs.double(), limit).float()
    z = xs * (1.0 / limit)
    z_pos = torch.clamp(z, min=0.0)
    t_small = z_pos * (1.0 - z_pos * z_pos * (1.0 / 3.0))
    e_neg = torch.exp(-2.0 * z_pos)
    t_large = (1.0 - e_neg) / (1.0 + e_neg)
    t = torch.where(z_pos < 1e-2, t_small, t_large)
    clamped = limit * torch.where(xs > 0.0, t, torch.zeros_like(t))
    approx = clamped * clamped
    torch.testing.assert_close(approx, exact, rtol=1e-5, atol=1e-6)
    assert (exact[xs <= 0] == 0.0).all()
    assert exact[-1].item() == pytest.approx(limit * limit, rel=1e-6)


@pytest.mark.parametrize("routing_mode", ["balanced", "skewed", "hot", "off_rank"])
def test_ml5_moe_mxfp4_reference_w4a16_w4a8_w4a4_vs_fp64(routing_mode):
    e_global, e_local, h, inter, top_k, m = 16, 8, 128, 128, 4, 12
    ep_offset = 4
    w1, w1s, w2, w2s = _make_mxfp4_moe_weights(e_local, h, inter, seed=31)
    ids, tw, expert_map = _make_routing(
        routing_mode, m, e_global, e_local, top_k, seed=77, ep_offset=ep_offset
    )
    gen = torch.Generator().manual_seed(99)
    x = (torch.randn(m, h, generator=gen) * 0.8).bfloat16()
    routed_scale = 2.5

    ref_f64 = MOE.ml5_moe_mxfp4_reference(
        x, w1, w1s, w2, w2s, tw, ids,
        clamp_limit=16.0, routed_scale=routed_scale, expert_map=expert_map,
        act_mode="bf16", compute_dtype=torch.float64,
    )
    ref_w4a8_f64 = MOE.ml5_moe_mxfp4_reference(
        x, w1, w1s, w2, w2s, tw, ids,
        clamp_limit=16.0, routed_scale=routed_scale, expert_map=expert_map,
        act_mode="fp8", compute_dtype=torch.float64,
    )
    ref_w4a4_f64 = MOE.ml5_moe_mxfp4_reference(
        x, w1, w1s, w2, w2s, tw, ids,
        clamp_limit=16.0, routed_scale=routed_scale, expert_map=expert_map,
        act_mode="fp4", compute_dtype=torch.float64,
    )
    out_w4a16 = MOE.ml5_moe_mxfp4_reference(
        x, w1, w1s, w2, w2s, tw, ids,
        clamp_limit=16.0, routed_scale=routed_scale, expert_map=expert_map,
        act_mode="bf16", compute_dtype=torch.float32,
    )
    out_w4a8 = MOE.ml5_moe_mxfp4_reference(
        x, w1, w1s, w2, w2s, tw, ids,
        clamp_limit=16.0, routed_scale=routed_scale, expert_map=expert_map,
        act_mode="fp8", compute_dtype=torch.float32,
    )
    out_w4a4 = MOE.ml5_moe_mxfp4_reference(
        x, w1, w1s, w2, w2s, tw, ids,
        clamp_limit=16.0, routed_scale=routed_scale, expert_map=expert_map,
        act_mode="fp4", compute_dtype=torch.float32,
    )

    for label, out in (("w4a16", out_w4a16), ("w4a8", out_w4a8), ("w4a4", out_w4a4)):
        assert torch.isfinite(out).all(), f"{label} produced non-finite values"
        assert out.shape == (m, h)

    # Off-rank tokens (all top_k experts off-rank) must be exact 0.0.
    local_ids = MOE.map_local_experts(ids, e_local, expert_map)
    dead_tokens = (local_ids < 0).all(dim=1)
    if dead_tokens.any():
        assert (ref_f64[dead_tokens] == 0.0).all()
        assert (out_w4a16[dead_tokens] == 0.0).all()
        assert (out_w4a8[dead_tokens] == 0.0).all()
        assert (out_w4a4[dead_tokens] == 0.0).all()

    live = ~dead_tokens
    assert live.any()
    # Exact FP32 vs FP64 parity for each quantization mode.
    assert _rel_frob(out_w4a16[live], ref_f64[live]) < 1e-5
    assert _rel_frob(out_w4a8[live], ref_w4a8_f64[live]) < 1e-5
    assert _rel_frob(out_w4a4[live], ref_w4a4_f64[live]) < 1e-5
    # End-to-end quantization fidelity vs unquantized-activation FP64 oracle
    # (note clamped_relu2_no_mul squares FC1 output, doubling FC1 quant noise).
    assert _rel_frob(out_w4a8[live], ref_f64[live]) < 6e-2
    assert _rel_frob(out_w4a4[live], ref_f64[live]) < 0.25


def test_ml5_moe_mxfp4_install_hook_fail_closed_and_dispatch(monkeypatch):
    def _make_fake_mxfp4_mod():
        mod = types.ModuleType("vllm.model_executor.layers.quantization.mxfp4")

        class Mxfp4MoEMethod:
            def __init__(self, activation="clamped_relu2_no_mul", w13_num_shards=1):
                self.moe = types.SimpleNamespace(
                    activation=activation,
                    w13_num_shards=w13_num_shards,
                    activation_clamped_relu2_limit=16.0,
                )

            def apply(self, layer, x, topk_weights, topk_ids, shared_experts=None, shared_experts_input=None):
                return "stock"

            def process_weights_after_loading(self, layer):
                return None

        mod.Mxfp4MoEMethod = Mxfp4MoEMethod
        return mod

    # Gate off -> inert.
    monkeypatch.delenv(MOE.GATE, raising=False)
    mod = _make_fake_mxfp4_mod()
    assert MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (12, 0)) is False

    # Non-SM120 -> fail closed loud.
    monkeypatch.setenv(MOE.GATE, "1")
    with pytest.raises(RuntimeError, match="requires SM120"):
        MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (9, 0))

    # SM120 -> installs cleanly; refuses wrong activation and gated MoE.
    assert MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (12, 0)) is True
    assert MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (12, 0)) is True  # idempotent

    w1, w1s, w2, w2s = _make_mxfp4_moe_weights(4, 64, 64, seed=1)
    layer = types.SimpleNamespace(
        activation="silu",
        w13_weight=w1,
        w13_weight_scale=w1s,
        w2_weight=w2,
        w2_weight_scale=w2s,
        expert_map=None,
        activation_clamped_relu2_limit=16.0,
    )
    x = torch.randn(4, 64).bfloat16()
    tw = torch.full((4, 2), 0.5)
    ids = torch.zeros((4, 2), dtype=torch.int32)

    with pytest.raises(RuntimeError, match="refusing non-matching activation"):
        mod.Mxfp4MoEMethod("silu", 1).apply(layer, x, tw, ids)

    layer.activation = "clamped_relu2_no_mul"
    with pytest.raises(RuntimeError, match="refusing gated MoE"):
        mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 2).apply(layer, x, tw, ids)

    # Matching ML5 non-gated layer dispatches to ml5_moe_mxfp4_forward with exact same weights.
    seen = {}

    def _fake_forward(x_in, w1_in, w1s_in, w2_in, w2s_in, tw_in, ids_in, **kw):
        seen["same_weights"] = (
            w1_in is w1 and w1s_in is w1s and w2_in is w2 and w2s_in is w2s
        )
        seen["kw"] = kw
        return torch.zeros_like(x_in)

    monkeypatch.setattr(MOE, "ml5_moe_mxfp4_forward", _fake_forward)
    out = mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 1).apply(layer, x, tw, ids)
    assert out.shape == x.shape
    assert seen["same_weights"] is True
    assert seen["kw"]["clamp_limit"] == 16.0
    assert seen["kw"]["act_mode"] == "fp8"
    assert seen["kw"]["min_m"] == 256


def test_ml5_moe_mxfp4_rejects_marlin_repacked_weights(monkeypatch):
    """Fail closed loud on Marlin-repacked weights / non-checkpoint layouts."""
    def _make_fake_mxfp4_mod():
        mod = types.ModuleType("vllm.model_executor.layers.quantization.mxfp4")

        class Mxfp4MoEMethod:
            def __init__(self, activation="clamped_relu2_no_mul", w13_num_shards=1,
                         mxfp4_backend=None):
                self.moe = types.SimpleNamespace(
                    activation=activation,
                    w13_num_shards=w13_num_shards,
                    activation_clamped_relu2_limit=16.0,
                )
                self.mxfp4_backend = mxfp4_backend

            def apply(self, layer, x, topk_weights, topk_ids,
                      shared_experts=None, shared_experts_input=None):
                return "stock"

            def process_weights_after_loading(self, layer):
                return None

        mod.Mxfp4MoEMethod = Mxfp4MoEMethod
        return mod

    monkeypatch.setenv(MOE.GATE, "1")
    mod = _make_fake_mxfp4_mod()
    assert MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (12, 0)) is True

    w1, w1s, w2, w2s = _make_mxfp4_moe_weights(4, 64, 64, seed=2)
    x = torch.randn(4, 64).bfloat16()
    tw = torch.full((4, 2), 0.5)
    ids = torch.zeros((4, 2), dtype=torch.int32)

    def _layer(**overrides):
        base = dict(
            activation="clamped_relu2_no_mul",
            w13_weight=w1,
            w13_weight_scale=w1s,
            w2_weight=w2,
            w2_weight_scale=w2s,
            expert_map=None,
            activation_clamped_relu2_limit=16.0,
        )
        base.update(overrides)
        return types.SimpleNamespace(**base)

    # 1. Marlin backend name is refused even when shapes happen to look valid.
    marlin_backend = types.SimpleNamespace(name="MARLIN", value="MARLIN")
    with pytest.raises(RuntimeError, match="refusing backend MARLIN.*Marlin weight repacking"):
        mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 1, marlin_backend).apply(
            _layer(), x, tw, ids
        )

    # 2. Repacked shape under an otherwise-allowed backend fails loud.
    repacked_w1 = torch.zeros(4, 64, 16, dtype=torch.uint8)
    with pytest.raises(RuntimeError, match="Marlin weight repacking mismatch.*w13_weight"):
        mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 1, "EMULATION").apply(
            _layer(w13_weight=repacked_w1), x, tw, ids
        )

    # 3. Missing scale tensor (e.g. TRITON backend frees it) fails loud.
    with pytest.raises(RuntimeError, match="missing checkpoint MXFP4 tensor.*w13_weight_scale"):
        mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 1, "EMULATION").apply(
            _layer(w13_weight_scale=None), x, tw, ids
        )

    # 4. Wrong dtype fails loud.
    with pytest.raises(RuntimeError, match="Marlin weight repacking mismatch.*w13_weight"):
        mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 1, "EMULATION").apply(
            _layer(w13_weight=w1.float()), x, tw, ids
        )

    # 5. Valid checkpoint layout under EMULATION still dispatches.
    seen = {}

    def _fake_forward(x_in, w1_in, w1s_in, w2_in, w2s_in, tw_in, ids_in, **kw):
        seen["same_weights"] = (
            w1_in is w1 and w1s_in is w1s and w2_in is w2 and w2s_in is w2s
        )
        return torch.zeros_like(x_in)

    monkeypatch.setattr(MOE, "ml5_moe_mxfp4_forward", _fake_forward)
    out = mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 1, "EMULATION").apply(
        _layer(), x, tw, ids
    )
    assert out.shape == x.shape
    assert seen["same_weights"] is True


def _make_fake_mxfp4_mod_with_process_weights():
    mod = types.ModuleType("vllm.model_executor.layers.quantization.mxfp4")

    class Mxfp4MoeBackend:
        EMULATION = "EMULATION"
        MARLIN = "MARLIN"

    mod.Mxfp4MoeBackend = Mxfp4MoeBackend

    class Mxfp4MoEMethod:
        def __init__(
            self,
            activation="clamped_relu2_no_mul",
            w13_num_shards=1,
            mxfp4_backend="MARLIN",
            shared_expert_prefix=None,
            is_fused_shared_expert_requested=False,
            has_bias=False,
        ):
            self.moe = types.SimpleNamespace(
                activation=activation,
                w13_num_shards=w13_num_shards,
                activation_clamped_relu2_limit=16.0,
                shared_expert_prefix=shared_expert_prefix,
                is_fused_shared_expert_requested=is_fused_shared_expert_requested,
                has_bias=has_bias,
            )
            self.mxfp4_backend = mxfp4_backend
            self.experts_cls = types.SimpleNamespace(is_monolithic=lambda: False)
            self.moe_kernel = None
            self.moe_quant_config = None
            self.pwal_calls = []

        def process_weights_after_loading(self, layer):
            self.pwal_calls.append(layer)
            # Simulate Marlin repacking: replace the checkpoint tensors with a
            # repacked layout (wrong shape/dtype for the custom kernel).
            layer.w13_weight = torch.zeros(1, 1, 1, dtype=torch.int32)
            layer.w2_weight = torch.zeros(1, 1, 1, dtype=torch.int32)

        def apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        ):
            return "stock"

    mod.Mxfp4MoEMethod = Mxfp4MoEMethod
    return mod


def _reset_moe_installed(monkeypatch):
    monkeypatch.setattr(
        MOE,
        "_INSTALLED",
        {
            "done": False,
            "orig_apply": None,
            "orig_process_weights_after_loading": None,
            "native_backend": None,
            "native_logged": False,
        },
    )


def test_ml5_moe_mxfp4_process_weights_retains_checkpoint_layout(monkeypatch):
    """Qualifying ML5 layer skips Marlin repack, keeps the single resident
    checkpoint tensors untouched, and apply() dispatches cleanly."""
    monkeypatch.setenv(MOE.GATE, "1")
    _reset_moe_installed(monkeypatch)
    mod = _make_fake_mxfp4_mod_with_process_weights()
    assert MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (12, 0)) is True

    w1, w1s, w2, w2s = _make_mxfp4_moe_weights(4, 64, 64, seed=3)
    layer = types.SimpleNamespace(
        activation="clamped_relu2_no_mul",
        w13_weight=w1,
        w13_weight_scale=w1s,
        w2_weight=w2,
        w2_weight_scale=w2s,
        expert_map=None,
        activation_clamped_relu2_limit=16.0,
    )
    method = mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 1, "MARLIN")
    method.process_weights_after_loading(layer)

    # Original Marlin repack was skipped; single resident tensors untouched.
    assert method.pwal_calls == []
    assert layer.w13_weight is w1
    assert layer.w13_weight_scale is w1s
    assert layer.w2_weight is w2
    assert layer.w2_weight_scale is w2s
    assert MOE._backend_name(method.mxfp4_backend) == "EMULATION"
    assert method.moe_kernel is None
    assert method.moe_quant_config is None
    assert method._suffix_ml5_native_checkpoint is True
    # apply() passes the layout guard and dispatches with the same tensors.
    MOE._check_checkpoint_weight_layout(layer, method.mxfp4_backend)

    seen = {}

    def _fake_forward(x_in, w1_in, w1s_in, w2_in, w2s_in, tw_in, ids_in, **kw):
        seen["same_weights"] = (
            w1_in is w1 and w1s_in is w1s and w2_in is w2 and w2s_in is w2s
        )
        return torch.zeros_like(x_in)

    monkeypatch.setattr(MOE, "ml5_moe_mxfp4_forward", _fake_forward)
    x = torch.randn(4, 64).bfloat16()
    tw = torch.full((4, 2), 0.5)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    out = method.apply(layer, x, tw, ids)
    assert out.shape == x.shape
    assert seen["same_weights"] is True


def test_ml5_moe_mxfp4_process_weights_non_qualifying_falls_through(monkeypatch):
    """Non-qualifying layers fall through cleanly to the original Marlin path."""
    monkeypatch.setenv(MOE.GATE, "1")
    _reset_moe_installed(monkeypatch)
    mod = _make_fake_mxfp4_mod_with_process_weights()
    assert MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (12, 0)) is True

    w1, w1s, w2, w2s = _make_mxfp4_moe_weights(4, 64, 64, seed=4)

    def _layer(**overrides):
        base = dict(
            activation="clamped_relu2_no_mul",
            w13_weight=w1,
            w13_weight_scale=w1s,
            w2_weight=w2,
            w2_weight_scale=w2s,
            expert_map=None,
            activation_clamped_relu2_limit=16.0,
        )
        base.update(overrides)
        return types.SimpleNamespace(**base)

    cases = [
        ("silu", dict(activation="silu"), {}),
        ("gated", {}, dict(w13_num_shards=2)),
        ("shared_experts_attr", dict(shared_experts=object()), {}),
        (
            "shared_expert_prefix",
            {},
            dict(shared_expert_prefix="model.layers.0.mlp.shared_experts"),
        ),
        ("fused_shared_requested", {}, dict(is_fused_shared_expert_requested=True)),
        ("has_bias", {}, dict(has_bias=True)),
        ("layer_bias", dict(w13_bias=torch.zeros(4, 64)), {}),
    ]
    for name, layer_over, method_kw in cases:
        layer = _layer(**layer_over)
        method = mod.Mxfp4MoEMethod(
            method_kw.get("activation", "clamped_relu2_no_mul"),
            method_kw.get("w13_num_shards", 1),
            "MARLIN",
            shared_expert_prefix=method_kw.get("shared_expert_prefix"),
            is_fused_shared_expert_requested=method_kw.get(
                "is_fused_shared_expert_requested", False
            ),
            has_bias=method_kw.get("has_bias", False),
        )
        method.process_weights_after_loading(layer)
        assert method.pwal_calls == [layer], name
        assert method.mxfp4_backend == "MARLIN", name
        assert not getattr(method, "_suffix_ml5_native_checkpoint", False), name
        # Original simulated Marlin repack ran.
        assert layer.w13_weight.dtype == torch.int32, name


def test_ml5_moe_mxfp4_gate_off_process_weights_untouched(monkeypatch):
    """SUFFIX_ML5_MOE_MXFP4=0 leaves process_weights_after_loading and apply
    completely untouched."""
    monkeypatch.delenv(MOE.GATE, raising=False)
    mod = _make_fake_mxfp4_mod_with_process_weights()
    assert MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (12, 0)) is False

    w1, w1s, w2, w2s = _make_mxfp4_moe_weights(4, 64, 64, seed=5)
    layer = types.SimpleNamespace(
        activation="clamped_relu2_no_mul",
        w13_weight=w1,
        w13_weight_scale=w1s,
        w2_weight=w2,
        w2_weight_scale=w2s,
        expert_map=None,
        activation_clamped_relu2_limit=16.0,
    )
    method = mod.Mxfp4MoEMethod("clamped_relu2_no_mul", 1, "MARLIN")
    method.process_weights_after_loading(layer)
    assert method.pwal_calls == [layer]
    assert method.mxfp4_backend == "MARLIN"
    assert layer.w13_weight.dtype == torch.int32  # original repack ran
    assert not hasattr(method, "_suffix_ml5_native_checkpoint")

    x = torch.randn(4, 64).bfloat16()
    tw = torch.full((4, 2), 0.5)
    ids = torch.zeros((4, 2), dtype=torch.int32)
    assert method.apply(layer, x, tw, ids) == "stock"


def test_ml5_moe_mxfp4_install_requires_process_weights_anchor(monkeypatch):
    monkeypatch.setenv(MOE.GATE, "1")
    mod = types.ModuleType("vllm.model_executor.layers.quantization.mxfp4")

    class Mxfp4MoEMethod:
        def apply(
            self,
            layer,
            x,
            topk_weights,
            topk_ids,
            shared_experts=None,
            shared_experts_input=None,
        ):
            return "stock"

    mod.Mxfp4MoEMethod = Mxfp4MoEMethod
    with pytest.raises(
        RuntimeError, match="missing Mxfp4MoEMethod.process_weights_after_loading"
    ):
        MOE.install(mxfp4_mod=mod, capability_fn=lambda dev: (12, 0))


def test_ml5_moe_mxfp4_triton_ast_and_single_layout():
    src = (REPO / "suffix_hybrid/kernels/ml5_moe_mxfp4.py").read_text()
    tree = ast.parse(src)
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {
        "_triton_clamped_relu2",
        "_triton_e8m0_to_f32",
        "_triton_decode_e2m1_nibble",
        "_triton_quant_mxfp8_tile",
        "_triton_quant_mxfp4_tile",
        "_ml5_moe_quant_x_kernel",
        "_ml5_moe_fc1_dot_scaled_kernel",
        "_ml5_moe_fc2_dot_scaled_kernel",
        "_ml5_moe_combine_kernel",
        "_ml5_moe_w4a16_fc1_gemv_kernel",
        "_ml5_moe_w4a16_fc2_combine_kernel",
        "ml5_moe_mxfp4_forward",
        "ml5_moe_mxfp4_reference",
        "install",
    } <= fn_names
    assert src.count("tl.dot_scaled(") >= 2
    assert "SUFFIX_ML5_MOE_MXFP4_MIN_M" in src
    assert "SUFFIX_ML5_MOE_MXFP4_ACT" in src
    assert not any(
        isinstance(n, ast.Call) and ast.unparse(n.func) == "torch.bincount"
        for n in ast.walk(tree)
    )


def test_ml5_moe_mxfp4_build_expert_route_is_cudagraph_safe_and_exact(monkeypatch):
    """_build_expert_route must never call torch.bincount (D2H sync breaks CUDA graphs)
    and must match exact counts/starts/order across balanced, skewed, empty, and -1 inputs."""
    def _forbid_bincount(*_a, **_kw):
        raise AssertionError("torch.bincount is forbidden (D2H sync breaks CUDA graph capture)")

    monkeypatch.setattr(torch, "bincount", _forbid_bincount)

    # Mixed active + off-rank (-1) experts
    local_ids = torch.tensor([[3, -1, 1, 3], [0, 3, -1, 1], [-1, -1, 2, 0]], dtype=torch.int32)
    order, counts, starts = MOE._build_expert_route(local_ids, e_local=5)
    assert counts.tolist() == [2, 2, 1, 3, 0]
    assert starts.tolist() == [0, 2, 4, 5, 8]
    flat = local_ids.reshape(-1)
    for e in range(5):
        s, c = int(starts[e]), int(counts[e])
        pairs = order[s : s + c].tolist()
        assert pairs == sorted(pairs)
        assert all(int(flat[p]) == e for p in pairs)

    # Empty input & all off-rank (-1)
    order0, counts0, starts0 = MOE._build_expert_route(torch.empty((0, 4), dtype=torch.int32), e_local=4)
    assert order0.numel() == 0 and counts0.tolist() == [0, 0, 0, 0] and starts0.tolist() == [0, 0, 0, 0]

    off = torch.full((3, 2), -1, dtype=torch.int32)
    _, counts_off, starts_off = MOE._build_expert_route(off, e_local=4)
    assert counts_off.tolist() == [0, 0, 0, 0] and starts_off.tolist() == [0, 0, 0, 0]
