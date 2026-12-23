# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Wave-2 items (B) and (C):

  (B) suffix_hybrid/kernels/sm120_indexer_meta_fast.py:
      - Env gate (SUFFIX_SM120_INDEXER_META_FAST), SM120-only guard, anchor drift
        fail-closed against the real vllm_39983a5e7 indexer_backend.py fixture.
      - Dead get_paged_mqa_logits_metadata skipping (build + update_draft) ONLY
        when verified unused (SUFFIX_ML5_INDEXER / ml5_dsa_indexer / non-vendor
        deep_gemm SM120 fallback), and fail-closed refusal when stock DeepGEMM
        would consume schedule_metadata.
      - Native grouped decode (_supports_native_decode) for next_n in (1, 2, 4, 5)
        without touching expanded_block_table_buffer.
      - 1-launch Triton pure-decode metadata kernel (_fused_indexer_decode_meta_kernel,
        grid=(1,)) and byte-identical buffer writes + CUDA-graph address stability
        vs stock DeepseekV32IndexerMetadataBuilder.build() and exact oracle.

  (C) sm120/hisparse_mtp_patch (standalone SUFFIX_SM120_HISPARSE_SPLIT=1 + k=4)
      & suffix_hybrid/kernels/ml5_dsa_indexer.py (native G=5 grouped paged decode):
      - SPLIT_GATE_ENV, idempotent install_split (__suffix_hisparse_split_installed__),
        apply_split() with all 7 SPLIT_ANCHORS and NO SUPPORTED_VLLM version hardcode,
        install_split_post_import_hook() on vllm.v1.hisparse.runtime.
      - MistralLarge5 k=4 (q=5, top_k=2048, hot=12288, r=4, 94,756 B <= 101,376 B)
        arithmetic and split_oracle.py coverage.
      - ml5_dsa_indexer G=5 (and G=2) grouped dispatch, exact K3 parity vs padded
        H=32 DeepGEMM reference, and preserved G=4 path.
"""
from __future__ import annotations

import ast
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "sm120") not in sys.path:
    sys.path.insert(0, str(REPO / "sm120"))

import hisparse_mtp_patch as HS  # noqa: E402
from suffix_hybrid.kernels import ml5_dsa_indexer as IDX  # noqa: E402
from suffix_hybrid.kernels import sm120_indexer_meta_fast as META  # noqa: E402

INDEXER_FIXTURE = REPO / "tests/fixtures/vllm_39983a5e7/indexer_backend.py.txt"
HISPARSE_FIX_031 = REPO / "sm120/tests/fixtures/vllm_0.31.1rc1.dev273/hisparse_runtime.py"
HISPARSE_FIX_030 = REPO / "sm120/tests/fixtures/vllm_0.30.0/hisparse_runtime.py"
SPLIT_UTILS_FIX = REPO / "sm120/tests/fixtures/vllm_0.30.0/attention_backends_utils.py"


# ===========================================================================
# Helpers to load the real DeepseekV32IndexerMetadataBuilder from fixture
# ===========================================================================
def _load_real_split_decodes_and_prefills():
    src = SPLIT_UTILS_FIX.read_text()
    tree = ast.parse(src)
    fn = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "split_decodes_and_prefills"
    )
    lines = src.splitlines(keepends=True)
    fn_src = "".join(lines[fn.lineno - 1 : fn.end_lineno])
    ns: dict = {"torch": torch, "CommonAttentionMetadata": object}
    exec(compile(fn_src, str(SPLIT_UTILS_FIX), "exec"), ns)
    return ns["split_decodes_and_prefills"]


@dataclass
class _FakeCommonAttnMetadata:
    num_reqs: int
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    query_start_loc: torch.Tensor
    query_start_loc_cpu: torch.Tensor
    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor
    block_table_tensor: torch.Tensor
    dcp_local_seq_lens: torch.Tensor | None = None
    seq_lens_cpu_upper_bound: torch.Tensor | None = None
    req_idx: object | None = None
    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None
    is_prefilling: torch.Tensor | None = None


def _load_indexer_fixture_module(
    tmp_path: Path,
    monkeypatch,
    *,
    is_cuda: bool = True,
    cap_family: int = 120,
    deep_gemm_available: bool = True,
    num_sms: int = 128,
):
    """Execute the real vllm_39983a5e7 indexer_backend.py fixture into a module
    with lightweight stubs for vLLM dependencies so stock vs patched behavior is
    tested against the exact upstream code."""
    src_text = INDEXER_FIXTURE.read_text()
    tmp_path.mkdir(parents=True, exist_ok=True)
    src_file = tmp_path / "indexer.py"
    src_file.write_text(src_text)

    sched_calls: list[dict] = []

    def _fake_get_paged_mqa_logits_metadata(
        context_lens, block_size, num_sms_arg, indices=None
    ):
        sched_calls.append(
            {
                "shape": tuple(context_lens.shape),
                "block_size": block_size,
                "num_sms": num_sms_arg,
                "indices": indices,
            }
        )
        out = torch.zeros((num_sms_arg + 1, 2), dtype=torch.int32)
        out[0, 0] = 42
        return out

    class _FakePlatform:
        def is_cuda(self) -> bool:
            return is_cuda

        def is_rocm(self) -> bool:
            return False

        def is_device_capability_family(self, fam: int) -> bool:
            return fam == cap_family

    class _FakeCGSupport:
        ALWAYS = "ALWAYS"
        UNIFORM_BATCH = "UNIFORM_BATCH"

    class _FakeBuilderBase:
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

    class _FakeTritonKernelBase:
        def __class_getitem__(cls, _item):
            return cls

    class _FakeLogger:
        def info_once(self, *_a, **_kw):
            pass

        def info(self, *_a, **_kw):
            pass

        def warning(self, *_a, **_kw):
            pass

    class _FakeTriton:
        @staticmethod
        def jit(fn=None, **_kw):
            if fn is not None:
                return fn
            return lambda f: f

        @staticmethod
        def cdiv(a, b):
            return (a + b - 1) // b

    class _FakeTL:
        constexpr = int

    # Stub the minimal vllm.* module hierarchy needed by indexer_backend.py.
    def _reg(name: str, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    _reg("vllm")
    _reg("vllm.envs", VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64, VLLM_DISABLE_PYNCCL=False,
         VLLM_USE_NCCL_SYMM_MEM=False, VLLM_BATCH_INVARIANT=False)
    _reg("vllm.config", CUDAGraphMode=types.SimpleNamespace(
             NONE=types.SimpleNamespace(mixed_mode=lambda: 0), FULL=1),
         VllmConfig=object, get_current_vllm_config=lambda: None)
    _reg("vllm.distributed", get_dcp_group=lambda: types.SimpleNamespace(rank_in_group=0),
         get_pcp_group=lambda: types.SimpleNamespace(rank_in_group=0))
    _reg("vllm.logger", init_logger=lambda _n: _FakeLogger())
    _reg("vllm.model_executor")
    _reg("vllm.model_executor.warmup")
    _reg("vllm.model_executor.warmup.jit_warmup",
         kernel_launcher=lambda fn: fn, zip_inputs=lambda *a: a)
    _reg("vllm.model_executor.warmup.jit_warmup_triton_helper",
         LaunchSpec=object, TritonPointerInputVariant=object,
         TritonWarmupTensor=object, VllmTritonJitKernel=_FakeTritonKernelBase,
         triton_scalar_specialization_rep=lambda x: x)
    _reg("vllm.platforms", current_platform=_FakePlatform())
    _reg("vllm.transformers_utils")
    _reg("vllm.transformers_utils.deepseek_v4_utils", get_compress_ratios=lambda _c: (1,))
    _reg("vllm.triton_utils", tl=_FakeTL, triton=_FakeTriton)
    _reg("vllm.utils")
    _reg("vllm.utils.deep_gemm",
         get_paged_mqa_logits_metadata=_fake_get_paged_mqa_logits_metadata,
         get_paged_mqa_page_sizes=lambda: [64],
         has_deep_gemm=lambda: deep_gemm_available,
         native_next_n_supported=lambda n: n in (1, 2))
    _reg("vllm.utils.math_utils", round_down=lambda x, y: (x // y) * y)
    _reg("vllm.utils.platform_utils", num_compute_units=lambda _i: num_sms)
    _reg("vllm.utils.torch_utils", PIN_MEMORY=False, async_tensor_h2d=lambda t, device=None: t)
    _reg("vllm.v1")
    _reg("vllm.v1.attention")
    _reg("vllm.v1.attention.backend",
         AttentionBackend=object, AttentionCGSupport=_FakeCGSupport,
         AttentionMetadataBuilder=_FakeBuilderBase,
         CommonAttentionMetadata=_FakeCommonAttnMetadata, MultipleOf=int)
    _reg("vllm.v1.attention.backends")
    _reg("vllm.v1.attention.backends.mla")
    _reg("vllm.v1.attention.backends.mla.compressor_utils",
         get_compressed_slot_mapping=lambda *a, **kw: a[1])
    _reg("vllm.v1.attention.backends.mla.sparse_utils", request_row_bounds=lambda x: x)
    _reg("vllm.v1.attention.backends.utils",
         get_dcp_local_seq_lens=lambda s, *a, **kw: s,
         split_decodes_and_prefills=_load_real_split_decodes_and_prefills())
    _reg("vllm.v1.kv_cache_interface",
         AttentionSpec=object, KVCacheLayout=types.SimpleNamespace(BLHNC=0, BLNHC=1),
         KVCacheSpec=object, MLAAttentionSpec=type("MLAAttentionSpec", (), {}))

    mod = types.ModuleType("vllm.v1.attention.backends.mla.indexer")
    mod.__file__ = str(src_file)
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    exec(compile(src_text, str(src_file), "exec"), mod.__dict__)
    return mod, sched_calls


def _make_builder(
    mod,
    *,
    num_spec_tokens: int = 3,
    max_num_batched_tokens: int = 2048,
    max_num_seqs: int = 512,
    block_table_width: int = 32,
    dcp_world_size: int = 1,
    pcp_world_size: int = 1,
):
    spec_cfg = (
        types.SimpleNamespace(
            num_speculative_tokens=num_spec_tokens,
            enable_adaptive_verification=False,
        )
        if num_spec_tokens > 0
        else None
    )
    vllm_config = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
        ),
        parallel_config=types.SimpleNamespace(
            decode_context_parallel_size=dcp_world_size,
            tensor_parallel_size=1,
            prefill_context_parallel_size=pcp_world_size,
            cp_kv_cache_interleave_size=1,
        ),
        model_config=types.SimpleNamespace(max_model_len=4096),
        attention_config=types.SimpleNamespace(
            sparse_mla_prefill_workspace_factor=1,
            resolve_indexer_kv_dtype=lambda default: "fp8",
            indexer_tp_shard_min_rows=1024,
        ),
        speculative_config=spec_cfg,
        num_speculative_tokens=num_spec_tokens,
        compilation_config=types.SimpleNamespace(cudagraph_mode=None),
    )
    kv_spec = types.SimpleNamespace(block_size=64, num_states=64)
    return mod.DeepseekV32IndexerMetadataBuilder(
        kv_spec, ["layer0"], vllm_config, torch.device("cpu"), block_table_width=block_table_width
    )


def _make_uniform_common(seq_lens_list: list[int], g: int, block_table_width: int = 32):
    b = len(seq_lens_list)
    total = b * g
    qsl = torch.arange(0, total + 1, g, dtype=torch.int32)
    sl = torch.tensor(seq_lens_list, dtype=torch.int32)
    bt = torch.arange(b * block_table_width, dtype=torch.int32).view(b, block_table_width)
    sm = torch.arange(total, dtype=torch.int64)
    return _FakeCommonAttnMetadata(
        num_reqs=b,
        num_actual_tokens=total,
        max_query_len=g,
        max_seq_len=max(seq_lens_list) if seq_lens_list else 0,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=sl,
        slot_mapping=sm,
        block_table_tensor=bt,
        seq_lens_cpu_upper_bound=sl.clone(),
    )


# ===========================================================================
# Item (B): sm120_indexer_meta_fast tests
# ===========================================================================
def test_indexer_meta_fast_gate_and_sm120_guards(tmp_path, monkeypatch, capsys):
    mod, _ = _load_indexer_fixture_module(tmp_path, monkeypatch)
    monkeypatch.delenv(META.GATE_ENV, raising=False)
    assert META.is_enabled() is False
    assert META.apply(mod) is False
    assert not getattr(mod, META.MARKER_ATTR, False)

    # Gate on, off-SM120 -> inert with 1 stderr log line.
    monkeypatch.setenv(META.GATE_ENV, "1")
    monkeypatch.setattr(META, "is_sm120", lambda cap=None: False)
    assert META.is_enabled() is True
    assert META.apply(mod) is False
    err = capsys.readouterr().err
    assert META.MARKER in err and "inert" in err
    assert not getattr(mod, META.MARKER_ATTR, False)


def test_indexer_meta_fast_anchor_checks_and_drift_fail_closed(tmp_path, monkeypatch):
    real_src = INDEXER_FIXTURE.read_text()
    rewritten = META.check_indexer_source(real_src)
    assert set(rewritten) == {"build", "update_draft_decode_metadata"}
    assert "_suffix_need_schedule_metadata()" in rewritten["build"]
    assert "_suffix_need_schedule_metadata()" in rewritten["update_draft_decode_metadata"]

    # Drifted anchors fail closed with PatchDriftError.
    for target, label in (
        ("def _supports_native_decode(next_n: int) -> bool:\n", "supports_native_decode_def"),
        ("        self.decode_seq_lens_buffer = torch.zeros(\n", "decode_seq_lens_buf"),
        (META.BUILD_SCHED_META_OLD, "build_sched_meta"),
        (META.UPDATE_SCHED_META_OLD, "update_sched_meta"),
    ):
        drifted = real_src.replace(target, "# drifted\n", 1)
        with pytest.raises(META.PatchDriftError, match=label):
            META.check_indexer_source(drifted)

    # Missing __file__ fails closed in apply().
    mod, _ = _load_indexer_fixture_module(tmp_path, monkeypatch)
    mod.__file__ = None
    monkeypatch.setenv(META.GATE_ENV, "1")
    monkeypatch.setattr(META, "is_sm120", lambda cap=None: True)
    with pytest.raises(META.PatchDriftError, match="__file__"):
        META.apply(mod)


def test_indexer_meta_fast_can_skip_schedule_metadata_policy(monkeypatch):
    monkeypatch.delenv("SUFFIX_ML5_INDEXER", raising=False)
    monkeypatch.setattr(IDX, "_INSTALLED", {"done": False, "orig_padded": None, "orig_init": None})
    monkeypatch.delitem(sys.modules, "deep_gemm", raising=False)

    # Stock DeepGEMM (nothing active) -> MUST NOT skip.
    ok, reason = META.can_skip_schedule_metadata()
    assert ok is False and "stock_deep_gemm" in reason

    # Vendor-first shim where vendor_paged_ok() == True -> MUST NOT skip!
    dg_vendor = types.SimpleNamespace(
        __suffix_shim__=True,
        _use_fallback=True,
        _fallback=types.SimpleNamespace(vendor_paged_ok=lambda: True),
    )
    ok, reason = META.can_skip_schedule_metadata(dg_vendor)
    assert ok is False and "vendor" in reason

    # Shim using Triton stand-in (vendor_paged_ok() == False) -> safe to skip.
    dg_triton = types.SimpleNamespace(
        __suffix_shim__=True,
        _use_fallback=True,
        _fallback=types.SimpleNamespace(vendor_paged_ok=lambda: False),
    )
    ok, reason = META.can_skip_schedule_metadata(dg_triton)
    assert ok is True and "triton_fallback" in reason

    # SUFFIX_ML5_INDEXER=1 -> safe to skip even without shim.
    monkeypatch.setenv("SUFFIX_ML5_INDEXER", "1")
    ok, reason = META.can_skip_schedule_metadata()
    assert ok is True and reason == "ml5_dsa_indexer"

    # ml5_dsa_indexer.is_active() alone (even if env unset later) -> safe to skip.
    monkeypatch.delenv("SUFFIX_ML5_INDEXER", raising=False)
    monkeypatch.setattr(IDX, "_INSTALLED", {"done": True, "orig_padded": None, "orig_init": None})
    ok, reason = META.can_skip_schedule_metadata()
    assert ok is True and reason == "ml5_dsa_indexer"


@pytest.mark.parametrize("g", [1, 2, 4, 5])
@pytest.mark.parametrize("batch_size", [1, 4, 17, 300])
def test_indexer_meta_fast_byte_identical_vs_stock_and_oracle(
    tmp_path, monkeypatch, g, batch_size
):
    """Compare patched fast build() vs stock native build() + Python oracle across
    G in {1, 2, 4, 5} and B up to 300 (> BLOCK_B=256), including seq_len=0 padding."""
    monkeypatch.setenv("SUFFIX_ML5_INDEXER", "1")
    monkeypatch.setenv(META.GATE_ENV, "1")
    monkeypatch.setattr(META, "is_sm120", lambda cap=None: True)
    META._LOGGED_KEYS.clear()

    # Load two independent copies of the exact fixture: stock (cap 100 native) vs patched (SM120).
    stock_mod, stock_sched = _load_indexer_fixture_module(
        tmp_path / "stock", monkeypatch, cap_family=120
    )
    # Force stock_mod to allow native decode for g so we compare against stock native math.
    stock_mod._supports_native_decode = lambda n: n in (1, 2, 4, 5)
    patched_mod, patched_sched = _load_indexer_fixture_module(
        tmp_path / "patched", monkeypatch, cap_family=120
    )
    assert META.apply(patched_mod) is True
    assert META.apply(patched_mod) is True  # idempotent

    # Verify _supports_native_decode unlocked (1, 2, 4, 5) and left 3/6 stock-False.
    for ok_n in (1, 2, 4, 5):
        assert patched_mod._supports_native_decode(ok_n) is True
    assert patched_mod._supports_native_decode(3) is False
    assert patched_mod._supports_native_decode(6) is False

    num_spec = g - 1
    max_toks = max(2048, batch_size * g)
    b_stock = _make_builder(
        stock_mod, num_spec_tokens=num_spec, max_num_batched_tokens=max_toks, max_num_seqs=batch_size
    )
    b_fast = _make_builder(
        patched_mod, num_spec_tokens=num_spec, max_num_batched_tokens=max_toks, max_num_seqs=batch_size
    )
    assert b_fast.use_flattening is False

    # Poison expanded_block_table_buffer to prove native grouped decode never touches it!
    b_fast.expanded_block_table_buffer.fill_(-777)

    # Diverse seq_lens: 0 (padding), 1, 2, 3, 4, 5, 64, 4096, etc.
    seq_lens_list = [0 if i % 11 == 0 else (i % 7) + (i * 13) for i in range(batch_size)]
    common_stock = _make_uniform_common(seq_lens_list, g)
    common_fast = _make_uniform_common(seq_lens_list, g)

    # Stock reference build.
    out_stock = b_stock.build(0, common_stock)

    # Patched fast build must NOT call torch.diff!
    orig_diff = torch.diff

    def _forbid_diff(*_a, **_kw):
        raise AssertionError("fast pure-decode path must not call torch.diff")

    monkeypatch.setattr(torch, "diff", _forbid_diff)
    try:
        out_fast = b_fast.build(0, common_fast)
    finally:
        monkeypatch.setattr(torch, "diff", orig_diff)

    # Dead get_paged_mqa_logits_metadata skipped on fast path, called on stock.
    assert len(stock_sched) == 1
    assert len(patched_sched) == 0

    # expanded_block_table_buffer completely untouched; block_table is direct view.
    assert (b_fast.expanded_block_table_buffer == -777).all()
    assert out_fast.decode.block_table.data_ptr() == common_fast.block_table_tensor.data_ptr()
    assert torch.equal(out_fast.decode.block_table, out_stock.decode.block_table)

    # Exact byte-identical buffer contents vs stock AND vs Python oracle.
    ref_dl, ref_pr, ref_sl = META._indexer_decode_meta_reference(
        common_fast.seq_lens, batch_size, g
    )
    assert torch.equal(out_fast.decode.decode_lens, out_stock.decode.decode_lens)
    assert torch.equal(out_fast.decode.decode_lens, ref_dl)
    assert torch.equal(out_fast.decode.per_req_decode_lens, out_stock.decode.per_req_decode_lens)
    assert torch.equal(out_fast.decode.per_req_decode_lens, ref_pr)
    assert out_fast.decode.seq_lens.shape == (batch_size, g)
    assert torch.equal(out_fast.decode.seq_lens, out_stock.decode.seq_lens)
    assert torch.equal(out_fast.decode.seq_lens, ref_sl)
    assert (out_fast.decode.seq_lens >= 0).all()

    # Exact CUDA-graph buffer view addresses preserved.
    assert out_fast.decode.decode_lens.data_ptr() == b_fast.decode_lens_buffer.data_ptr()
    assert out_fast.decode.per_req_decode_lens.data_ptr() == b_fast.per_req_decode_lens_buffer.data_ptr()
    assert out_fast.decode.seq_lens.data_ptr() == b_fast.decode_seq_lens_buffer.data_ptr()
    assert out_fast.decode.requires_padding is False
    assert out_fast.decode.decode_is_uniform is True
    assert out_fast.decode.write_max_decode_len == g
    assert out_fast.num_decodes == batch_size
    assert out_fast.num_decode_tokens == batch_size * g
    assert out_fast.num_prefills == 0
    assert out_fast.prefill is None


def test_indexer_meta_fast_refuses_skip_when_stock_deep_gemm_consumes_metadata(
    tmp_path, monkeypatch, capsys
):
    """Fail-closed: without SUFFIX_ML5_INDEXER or Triton fallback, BOTH build()
    and update_draft_decode_metadata() MUST call get_paged_mqa_logits_metadata."""
    monkeypatch.delenv("SUFFIX_ML5_INDEXER", raising=False)
    monkeypatch.setattr(IDX, "_INSTALLED", {"done": False, "orig_padded": None, "orig_init": None})
    monkeypatch.delitem(sys.modules, "deep_gemm", raising=False)
    monkeypatch.setenv(META.GATE_ENV, "1")
    monkeypatch.setattr(META, "is_sm120", lambda cap=None: True)
    META._LOGGED_KEYS.clear()

    mod, sched_calls = _load_indexer_fixture_module(tmp_path, monkeypatch, cap_family=120)
    assert META.apply(mod) is True

    # next_n=1 (plain decode, supported natively even without ML5 indexer).
    builder = _make_builder(mod, num_spec_tokens=0)
    common = _make_uniform_common([10, 20, 30], g=1)
    meta = builder.build(0, common)
    assert len(sched_calls) == 1
    assert meta.decode.schedule_metadata[0, 0].item() == 42

    builder.update_draft_decode_metadata(meta)
    assert len(sched_calls) == 2
    err = capsys.readouterr().err
    assert "REFUSING to skip get_paged_mqa_logits_metadata" in err


def test_indexer_meta_fast_update_draft_skips_when_ml5_active_and_ragged_falls_back(
    tmp_path, monkeypatch
):
    """Verify update_draft_decode_metadata skips dead metadata when ML5 is active,
    and ragged decode batches fall cleanly to the verified original build()."""
    monkeypatch.setenv("SUFFIX_ML5_INDEXER", "1")
    monkeypatch.setenv(META.GATE_ENV, "1")
    monkeypatch.setattr(META, "is_sm120", lambda cap=None: True)
    META._LOGGED_KEYS.clear()

    mod, sched_calls = _load_indexer_fixture_module(tmp_path, monkeypatch, cap_family=120)
    assert META.apply(mod) is True

    # 1. update_draft_decode_metadata with g=1 skips get_paged_mqa_logits_metadata
    #    and still updates decode.seq_lens / decode_lens / per_req_decode_lens.
    b1 = _make_builder(mod, num_spec_tokens=0)
    common1 = _make_uniform_common([10, 25, 50], g=1)
    meta1 = b1.build(0, common1)
    assert len(sched_calls) == 0
    meta1.seq_lens = torch.tensor([11, 26, 51], dtype=torch.int32)
    b1.update_draft_decode_metadata(meta1)
    assert len(sched_calls) == 0
    assert meta1.decode.seq_lens.view(-1).tolist() == [11, 26, 51]
    assert meta1.decode.decode_lens.tolist() == [1, 1, 1]
    assert meta1.decode.per_req_decode_lens.tolist() == [1, 1, 1]

    # 2. Ragged decode ([4, 4, 2] -> num_tokens=10 != 3*4=12) falls back to stock build(),
    #    which STILL skips dead get_paged_mqa_logits_metadata via guarded build!
    b4 = _make_builder(mod, num_spec_tokens=3)
    qsl = torch.tensor([0, 4, 8, 10], dtype=torch.int32)
    sl = torch.tensor([100, 200, 50], dtype=torch.int32)
    bt = torch.arange(3 * 32, dtype=torch.int32).view(3, 32)
    common_ragged = _FakeCommonAttnMetadata(
        num_reqs=3,
        num_actual_tokens=10,
        max_query_len=4,
        max_seq_len=200,
        query_start_loc=qsl,
        query_start_loc_cpu=qsl.clone(),
        seq_lens=sl,
        slot_mapping=torch.arange(10, dtype=torch.int64),
        block_table_tensor=bt,
        seq_lens_cpu_upper_bound=sl.clone(),
    )
    meta_ragged = b4.build(0, common_ragged)
    assert len(sched_calls) == 0
    assert meta_ragged.num_decodes == 2  # require_uniform=True splits the len-2 tail
    assert meta_ragged.num_prefills == 1


def test_indexer_meta_fast_post_import_hook_and_triton_ast(tmp_path, monkeypatch):
    # Triton kernel AST & zero _custom_ops check.
    src = (REPO / "suffix_hybrid/kernels/sm120_indexer_meta_fast.py").read_text()
    tree = ast.parse(src)
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {
        "is_enabled",
        "apply",
        "install_post_import_hook",
        "_fused_indexer_decode_meta_kernel",
        "_indexer_decode_meta_reference",
        "can_skip_schedule_metadata",
    } <= fn_names
    assert "[(1,)]" in src
    assert "_custom_ops" not in src

    # Post-import hook: inert when gate off.
    monkeypatch.delenv(META.GATE_ENV, raising=False)
    assert META.install_post_import_hook() is False

    # Post-import hook: applies immediately when target is already in sys.modules.
    mod, _ = _load_indexer_fixture_module(tmp_path, monkeypatch, cap_family=120)
    monkeypatch.setitem(sys.modules, META.TARGET_MODULE, mod)
    monkeypatch.setenv(META.GATE_ENV, "1")
    monkeypatch.setenv("SUFFIX_ML5_INDEXER", "1")
    monkeypatch.setattr(META, "is_sm120", lambda cap=None: True)
    assert META.install_post_import_hook() is True
    assert getattr(mod, META.MARKER_ATTR, False) is True

    # Post-import hook: arms _PostImportFinder at sys.meta_path[0] when not yet imported.
    monkeypatch.delitem(sys.modules, META.TARGET_MODULE, raising=False)
    orig_meta_path = list(sys.meta_path)
    try:
        assert META.install_post_import_hook() is True
        from nvfp4_kv_patch import _PostImportFinder

        assert isinstance(sys.meta_path[0], _PostImportFinder)
        assert sys.meta_path[0].target == META.TARGET_MODULE
        # Second call is idempotent (no duplicate finder).
        count_before = len(sys.meta_path)
        assert META.install_post_import_hook() is True
        assert len(sys.meta_path) == count_before
    finally:
        sys.meta_path[:] = orig_meta_path


# ===========================================================================
# Item (C.1 & C.2): Standalone SUFFIX_SM120_HISPARSE_SPLIT=1 + k=4 oracle case
# ===========================================================================
def _make_fake_hisparse_runtime_mod(fixture_path: Path):
    mod = types.ModuleType(HS.RUNTIME_MODULE)
    mod.__file__ = str(fixture_path)

    class _FakeHiSparseRuntime:
        def __init__(self, config, *a, **kw):
            self.device = types.SimpleNamespace(type="cpu", index=0)
            self.is_group_leader = True
            self.config = config

        def _resolve_residency(self, **kw):
            return "orig_resolve"

        def _swap_rows(self, shared_rows):
            return "orig_swap"

    mod.HiSparseRuntime = _FakeHiSparseRuntime
    mod._check_residency_shared_memory = lambda dev, cfg: None
    mod.get_max_shared_memory_bytes = lambda _idx: 101376
    return mod


def test_hisparse_split_standalone_gate_sm120_and_no_version_hardcode(
    monkeypatch, capsys
):
    assert HS.SPLIT_GATE_ENV == "SUFFIX_SM120_HISPARSE_SPLIT"
    rt_mod = _make_fake_hisparse_runtime_mod(HISPARSE_FIX_031)

    # Gate off -> inert.
    monkeypatch.delenv(HS.SPLIT_GATE_ENV, raising=False)
    assert HS.apply_split(rt_mod) is False
    assert not getattr(rt_mod, "__suffix_hisparse_split_installed__", False)

    # Gate on, non-SM120 -> inert with 1 stderr log line.
    monkeypatch.setenv(HS.SPLIT_GATE_ENV, "1")
    monkeypatch.setattr(HS, "is_sm120", lambda cap=None: False)
    assert HS.apply_split(rt_mod) is False
    err = capsys.readouterr().err
    assert "[suffix sm120-hisparse-split]" in err and "inert" in err

    # Gate on, SM120, arbitrary vLLM version (NOT in SUPPORTED_VLLM!) -> SUCCEEDS!
    monkeypatch.setattr(HS, "is_sm120", lambda cap=None: True)
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(__version__="0.99.0rc1+gfuture"))
    orig_init = rt_mod.HiSparseRuntime.__init__
    assert HS.apply_split(rt_mod) is True
    assert getattr(rt_mod, "__suffix_hisparse_split_installed__", False) is True
    wrapped_init = rt_mod.HiSparseRuntime.__init__
    assert wrapped_init is not orig_init
    err = capsys.readouterr().err
    assert "[suffix sm120-hisparse-split] ACTIVE on SM120" in err

    # Idempotency guard: calling install_split or apply_split again does NOT re-wrap!
    HS.install_split(rt_mod, auto=True)
    assert HS.apply_split(rt_mod) is True
    assert rt_mod.HiSparseRuntime.__init__ is wrapped_init


def test_hisparse_split_standalone_fails_closed_on_drift_and_v030(tmp_path, monkeypatch):
    monkeypatch.setenv(HS.SPLIT_GATE_ENV, "1")
    monkeypatch.setattr(HS, "is_sm120", lambda cap=None: True)

    # vLLM 0.30.0 fixture has no union resolver -> PatchDriftError.
    rt_030 = _make_fake_hisparse_runtime_mod(HISPARSE_FIX_030)
    with pytest.raises(HS.PatchDriftError, match="no _check_residency_shared_memory"):
        HS.apply_split(rt_030)

    # Drifted nightly anchor -> PatchDriftError naming the drifted anchor.
    drifted_file = tmp_path / "drifted_runtime.py"
    drifted_file.write_text(
        HISPARSE_FIX_031.read_text().replace(
            "        self.max_union_rows = config.max_union_rows\n",
            "        self.max_union_rows = config.union_rows\n",
        )
    )
    rt_drift = _make_fake_hisparse_runtime_mod(drifted_file)
    with pytest.raises(HS.PatchDriftError, match="init_union"):
        HS.apply_split(rt_drift)


def test_hisparse_split_post_import_hook(monkeypatch):
    monkeypatch.delenv(HS.SPLIT_GATE_ENV, raising=False)
    assert HS.install_split_post_import_hook() is False

    # Already imported -> applies immediately.
    rt_mod = _make_fake_hisparse_runtime_mod(HISPARSE_FIX_031)
    monkeypatch.setitem(sys.modules, HS.RUNTIME_MODULE, rt_mod)
    monkeypatch.setenv(HS.SPLIT_GATE_ENV, "1")
    monkeypatch.setattr(HS, "is_sm120", lambda cap=None: True)
    assert HS.install_split_post_import_hook() is True
    assert getattr(rt_mod, "__suffix_hisparse_split_installed__", False) is True

    # Not yet imported -> arms _PostImportFinder on vllm.v1.hisparse.runtime.
    monkeypatch.delitem(sys.modules, HS.RUNTIME_MODULE, raising=False)
    orig_meta_path = list(sys.meta_path)
    try:
        assert HS.install_split_post_import_hook() is True
        from nvfp4_kv_patch import _PostImportFinder

        assert isinstance(sys.meta_path[0], _PostImportFinder)
        assert sys.meta_path[0].target == HS.RUNTIME_MODULE
    finally:
        sys.meta_path[:] = orig_meta_path


def test_hisparse_split_k4_ml5_sm120_math_and_oracle():
    # MistralLarge5 SM120 k=4: q=5, top_k=2048, hot=12288, r=4
    q, top_k, hot, sm120_smem = 5, 2048, 12288, 101376
    assert HS.residency_smem_bytes(q * top_k, hot) == 111140 > sm120_smem
    assert HS.residency_smem_bytes(4 * top_k, hot) == 94756 <= sm120_smem
    assert HS.residency_pass_rows(q, top_k, hot, sm120_smem) == 4

    # Verify pass assignment for q=5, r=4 (2 passes: [0,0,0,0,1] per request).
    ids = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.int32)
    rows = torch.arange(ids.numel(), dtype=torch.int32)
    assert HS.residency_passes(ids, rows, 4, 2).tolist() == [0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    # Verify split_oracle.py parses and contains the k=4 (q=5, hot=12288, r=4) case.
    oracle_src = (REPO / "sm120/hisparse_mtp_patch/split_oracle.py").read_text()
    ast.parse(oracle_src)
    assert "94756" in oracle_src and "101376" in oracle_src and "k=4" in oracle_src


# ===========================================================================
# Item (C.3): ml5_dsa_indexer.py G=5 (and G=2) native grouped support
# ===========================================================================
def _make_paged_k_cache(num_blocks: int, page_size: int, seed: int = 0, extra_stride: int = 0):
    g = torch.Generator().manual_seed(seed)
    row_bytes = IDX.CACHE_ROW_BYTES
    stride_bytes = ((page_size * row_bytes + extra_stride + 127) // 128) * 128
    storage = torch.zeros(num_blocks * stride_bytes, dtype=torch.uint8)
    k_fp8_all = (torch.randn(num_blocks, page_size, IDX.HEAD_DIM, generator=g) * 1.5).to(
        torch.float8_e4m3fn
    )
    k_scales_all = (torch.rand(num_blocks, page_size, generator=g) * 1.5 + 0.25).to(torch.float32)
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


def _padded_h32_ref(q_h4, w_h4, k_fp8_all, k_scales_all, bt, cl, max_model_len):
    bsz, g, h, d = q_h4.shape
    rows = bsz * g
    q3 = q_h4.reshape(rows, h, d)
    bt_rows = bt.repeat_interleave(g, dim=0)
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
            dots = q_pad[r] @ k_fp8_all[pg, slot].float()
            out[r, n] = float((torch.relu(dots) * w_pad[r]).sum().item()) * float(
                k_scales_all[pg, slot].item()
            )
    return out


def test_ml5_dsa_indexer_group_dispatch_supports_g5_g4_g2_g1():
    # 4D MTP-grouped dispatch: G in {2, 4, 5} stay grouped without repeat_interleave!
    assert IDX._select_paged_group_size(4, (4, 5, 4, 128), 4) == (5, 5)
    assert IDX._select_paged_group_size(4, (4, 4, 4, 128), 4) == (4, 4)
    assert IDX._select_paged_group_size(4, (4, 2, 4, 128), 4) == (2, 2)
    assert IDX._select_paged_group_size(4, (4, 1, 4, 128), 4) == (1, 1)
    assert IDX._select_paged_group_size(4, (4, 3, 4, 128), 4) == (1, 3)

    # 3D flat q with shared request block_tables [B, max_blocks]:
    # Even when rows=20 (divisible by both 4 and 5), bt_rows=4 uniquely selects G=5!
    assert IDX._select_paged_group_size(3, (20, 4, 128), 4) == (5, 5)
    assert IDX._select_paged_group_size(3, (20, 4, 128), 5) == (4, 4)
    assert IDX._select_paged_group_size(3, (6, 4, 128), 3) == (2, 2)
    assert IDX._select_paged_group_size(3, (20, 4, 128), 20) == (1, 1)


@pytest.mark.parametrize("group_g", [2, 5])
@pytest.mark.parametrize("extra_stride", [0, 512])
def test_ml5_dsa_indexer_g5_and_g2_exact_parity_vs_padded_32(group_g, extra_stride):
    gen = torch.Generator().manual_seed(500 + group_g + extra_stride)
    bsz, page_size, num_blocks = 3, 64, 24
    max_blocks, max_model_len = 5, 200
    cache, k_fp8_all, k_scales_all = _make_paged_k_cache(
        num_blocks, page_size, seed=29, extra_stride=extra_stride
    )
    bt = torch.stack(
        [torch.randperm(num_blocks, generator=gen)[:max_blocks] for _ in range(bsz)]
    ).to(torch.int32)
    if group_g == 5:
        cl = torch.tensor(
            [[0, 1, 2, 64, 65], [17, 63, 128, 129, 199], [180, 195, 200, 210, 220]],
            dtype=torch.int32,
        )
    else:
        cl = torch.tensor([[0, 64], [63, 128], [199, 215]], dtype=torch.int32)

    q = (torch.randn(bsz, group_g, 4, 128, generator=gen) * 2.0).to(torch.float8_e4m3fn)
    w = torch.randn(bsz, group_g, 4, generator=gen, dtype=torch.float32) * 0.5

    got = IDX.ml5_dsa_indexer_reference(q, w, cache, bt, cl, max_model_len=max_model_len)
    want = _padded_h32_ref(q, w, k_fp8_all, k_scales_all, bt, cl, max_model_len)
    assert got.shape == (bsz * group_g, max_model_len)
    cl_flat = cl.reshape(-1)
    for r in range(bsz * group_g):
        hi = int(min(int(cl_flat[r].item()), max_model_len))
        if hi > 0:
            torch.testing.assert_close(got[r, :hi], want[r, :hi], rtol=1e-5, atol=1e-5)
        if hi < max_model_len:
            assert torch.isneginf(got[r, hi:]).all()

    # 3D flat q with shared [B, max_blocks] block table gives identical result.
    got_3d = IDX.ml5_dsa_indexer_reference(
        q.reshape(-1, 4, 128), w.reshape(-1, 4), cache.unsqueeze(2), bt, cl.reshape(-1),
        max_model_len=max_model_len,
    )
    torch.testing.assert_close(got_3d, got, equal_nan=True)


def test_ml5_dsa_indexer_g5_triton_ast_and_g4_preserved():
    src = (REPO / "suffix_hybrid/kernels/ml5_dsa_indexer.py").read_text()
    tree = ast.parse(src)
    fn_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert {
        "_ml5_dsa_paged_g4_kernel",
        "_ml5_dsa_paged_g5_kernel",
        "_ml5_dsa_paged_g2_kernel",
        "_ml5_dsa_paged_g1_kernel",
        "_select_paged_group_size",
        "is_active",
    } <= fn_names
    assert "tl.reshape(weighted, (4, 4, BLOCK_N))" in src
    assert "tl.reshape(weighted, (8, 4, BLOCK_N))" in src
    assert "g_offs < 5" in src


def test_hisparse_split_bbeefbde_launch_residency_kernel_and_no_row_indices():
    """vLLM nightly bbeefbde renamed _resolve_residency -> _launch_residency_kernel
    and removed HiSparseIndexGroup.row_indices."""
    calls: list[tuple[int, torch.Tensor]] = []

    class _FakeSharedTopK:
        def __init__(self, _dev, cap, top_k):
            self.physical_topk_indices = torch.full((cap, top_k), -1, dtype=torch.int32)
            self.valid_topk_counts = torch.zeros((cap,), dtype=torch.int32)

    class _FakeGroup:
        def __init__(self, cap, top_k):
            self.shared_topk = _FakeSharedTopK("cpu", cap, top_k)

    class _FakeRuntime:
        def __init__(self, config, *a, **kw):
            self.device = torch.device("cpu")
            self.is_group_leader = True
            self.max_union_rows = config.max_union_rows
            self.index_group = _FakeGroup(cap=16, top_k=config.top_k)

        def _launch_residency_kernel(self, **kw):
            ids = kw["req_id_per_token"]
            sl = kw["shared_rows"]
            calls.append((len(calls), ids.clone()))
            active = ids >= 0
            out = kw.get("attention_indices_out")
            if out is None:
                out = self.index_group.shared_topk.physical_topk_indices[sl]
            # Fill each active row with its row index + 100 for exact pass merge verification.
            for idx in range(ids.shape[0]):
                if active[idx]:
                    out[idx].fill_(idx + 100)

        def _swap_rows(self, shared_rows):
            pass

    rt_mod = types.SimpleNamespace(
        HiSparseRuntime=_FakeRuntime,
        _SharedTopKState=_FakeSharedTopK,
        _check_residency_shared_memory=lambda *_a, **_kw: None,
        get_max_shared_memory_bytes=lambda _i: 101376,
    )
    HS.install_split(rt_mod, auto=True)
    cfg = types.SimpleNamespace(top_k=4, device_buffer_size=24, max_union_rows=20)
    rt = rt_mod.HiSparseRuntime(cfg)
    passes = HS.enable_split(rt_mod, rt, pass_rows=4, rows=5, top_k=4)
    assert passes == 2
    assert hasattr(rt.index_group, "_suffix_row_indices")

    # Pass an oversized req_id_per_token buffer (12 > n=10) as bbeefbde does.
    ids_full = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1, -1, -1], dtype=torch.int32)
    topk = torch.zeros((10, 4), dtype=torch.int32)
    rt._launch_residency_kernel(
        device_handle=None,
        req_id_per_token=ids_full,
        num_valid_rows=None,
        block_table=None,
        topk_indices=topk,
        block_size=64,
        shared_rows=slice(0, 10),
    )
    assert len(calls) == 2
    # Pass 0 owns rows 0..3 and 5..8; pass 1 owns rows 4 and 9.
    assert calls[0][1].tolist() == [0, 0, 0, 0, -1, 1, 1, 1, 1, -1]
    assert calls[1][1].tolist() == [-1, -1, -1, -1, 0, -1, -1, -1, -1, 1]
    got = rt.index_group.shared_topk.physical_topk_indices[:10, 0].tolist()
    assert got == [100 + i for i in range(10)]

    # Fail closed if neither method exists.
    bad_mod = types.SimpleNamespace(
        HiSparseRuntime=type("BadRT", (), {"__init__": lambda self: None, "_swap_rows": lambda self, s: None}),
    )
    with pytest.raises(HS.PatchDriftError):
        HS.install_split(bad_mod, auto=True)


def test_indexer_meta_fast_bbeefbde_comment_anchor_and_query_start_loc(tmp_path, monkeypatch):
    """vLLM nightly bbeefbde added a comment above schedule_metadata in
    update_draft_decode_metadata, added query_start_loc to DecodeMetadata, and
    replaced self.num_sms with get_num_sms()."""
    src_text = INDEXER_FIXTURE.read_text().replace(
        META.UPDATE_SCHED_META_OLD,
        "        if current_platform.is_cuda() and has_deep_gemm():\n"
        "            # One slot per SM: drafts decode one token, so no KV multicast.\n"
        "            schedule_metadata = get_paged_mqa_logits_metadata(\n",
    )
    rewritten = META.check_indexer_source(src_text)
    assert "_suffix_need_schedule_metadata()" in rewritten["update_draft_decode_metadata"]
    assert "# One slot per SM:" in rewritten["update_draft_decode_metadata"]

    # Also test apply() + _fast_build when decode_meta_cls has query_start_loc
    # and builder lacks self.num_sms (falls back to indexer_mod.get_num_sms()).
    mod, _ = _load_indexer_fixture_module(tmp_path, monkeypatch)
    src_file = Path(mod.__file__)
    src_file.write_text(src_text)

    @dataclass
    class _DecodeMetaWithQSL(mod.DeepSeekV32IndexerDecodeMetadata):
        query_start_loc: torch.Tensor | None = None

    mod.DeepSeekV32IndexerDecodeMetadata = _DecodeMetaWithQSL
    mod.get_num_sms = lambda: 128

    monkeypatch.setenv(META.GATE_ENV, "1")
    monkeypatch.setenv("SUFFIX_ML5_INDEXER", "1")
    monkeypatch.setattr(META, "is_sm120", lambda: True)
    assert META.apply(mod) is True

    builder = _make_builder(mod, num_spec_tokens=3)
    if hasattr(builder, "num_sms"):
        delattr(builder, "num_sms")
    cam = _FakeCommonAttnMetadata(
        num_reqs=2,
        num_actual_tokens=8,
        max_query_len=4,
        max_seq_len=64,
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4, 8], dtype=torch.int32),
        seq_lens=torch.tensor([32, 48], dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int64),
        block_table_tensor=torch.zeros((2, 32), dtype=torch.int32),
    )
    out = builder.build(0, cam)
    assert out.decode is not None
    assert out.decode.query_start_loc is not None
    assert out.decode.query_start_loc.tolist() == [0, 4, 8]
