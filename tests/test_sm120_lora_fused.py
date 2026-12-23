# SPDX-License-Identifier: Apache-2.0
"""Unit tests for suffix_hybrid/kernels/sm120_lora_fused.py.

Covers:
  1. Env gating (SUFFIX_SM120_LORA_FUSED off by default, MAX_M / MAX_R parsing,
     inert with a single log line on non-SM120, fail-closed loud on anchor drift).
  2. Grid / BLOCK_R sizing and Triton kernel AST/constexpr/signature structure
     (zero host syncs, no HBM scratch, ADD_INPUTS + lora_id==-1 zeroing,
     custom-op schema inference with mutates_args=["y"]).
  3. Exact reference parity against an independent per-token naive oracle across:
     - num_slices in {1, 2, 3, 4} (incl. nemochonk wqkv_gate / w_decay_beta shapes)
     - multi-LoRA batches with shuffled token ordering
     - mixed active (>= 0) and inactive (-1) tokens
     - non-multiple N_s (20, 40), non-multiple K (100), non-pow2 R (12, 24)
     - add_inputs=True and add_inputs=False (incl. zeroing -1 rows on garbage y)
     - scale != 1.0, offset_start > 0, bf16 and fp16, no_lora_flag_cpu
     - M > max_m and unsupported dtype/rank/buffer/None-slice delegation.
  4. Post-import hook installation, firing, and idempotency with mock
     PunicaWrapperGPU (both LoRAKernelMeta token_mapping_meta and direct attrs).
"""
from __future__ import annotations

import ast
import importlib.abc
import importlib.machinery
import inspect
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from suffix_hybrid.kernels import sm120_lora_fused as LF  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers: authentic LoRAKernelMeta builder + independent naive oracle
# ---------------------------------------------------------------------------
def _build_lora_meta(
    token_lora_ids: list[int],
    max_loras: int,
    *,
    include_no_lora_slot: bool = True,
    pad_token_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct vLLM LoRAKernelMeta tensors from per-token adapter IDs."""
    m = len(token_lora_ids)
    total_len = max(m, pad_token_len or m)
    num_slots = max_loras + (1 if include_no_lora_slot else 0)

    grouped: dict[int, list[int]] = {}
    for tok_idx, lid in enumerate(token_lora_ids):
        grouped.setdefault(lid, []).append(tok_idx)

    # Match vLLM LoRAKernelMeta ordering: sorted unique IDs (so -1 comes first
    # when present), followed by unused -1 slots with count 0.
    unique_ids = sorted(grouped.keys())
    assert len(unique_ids) <= num_slots

    active_lora_ids = torch.full((num_slots,), -1, dtype=torch.int32)
    num_tokens_per_lora = torch.zeros((num_slots,), dtype=torch.int32)
    lora_token_start_loc = torch.zeros((num_slots + 1,), dtype=torch.int32)
    token_indices = torch.full((total_len,), -1, dtype=torch.int32)

    cursor = 0
    for slot, lid in enumerate(unique_ids):
        toks = grouped[lid]
        active_lora_ids[slot] = lid
        num_tokens_per_lora[slot] = len(toks)
        lora_token_start_loc[slot] = cursor
        for t in toks:
            token_indices[cursor] = t
            cursor += 1
    for slot in range(len(unique_ids), num_slots + 1):
        lora_token_start_loc[slot] = cursor

    no_lora = all(lid < 0 for lid in token_lora_ids)
    no_lora_flag_cpu = torch.tensor([no_lora], dtype=torch.bool, device="cpu")
    return (
        active_lora_ids,
        num_tokens_per_lora,
        lora_token_start_loc,
        token_indices,
        no_lora_flag_cpu,
    )


def _naive_per_token_oracle(
    y_init: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: tuple[torch.Tensor, ...],
    lora_b_stacked: tuple[torch.Tensor, ...],
    scale: float,
    output_slices: tuple[int, ...],
    token_lora_ids: list[int],
    *,
    offset_start: int = 0,
    add_inputs: bool = True,
) -> torch.Tensor:
    """Completely independent per-token reference (never uses sorted meta)."""
    out = y_init.clone()
    for t, lid in enumerate(token_lora_ids):
        col = offset_start
        for s, n_s in enumerate(output_slices):
            if lid < 0:
                if not add_inputs:
                    out[t, col : col + n_s] = 0
            else:
                a = lora_a_stacked[s][lid, 0]  # [R, K]
                b = lora_b_stacked[s][lid, 0, :n_s, :]  # [N_s, R]
                h = (x[t].float() @ a.float().t()) * float(scale)
                h = h.to(b.dtype).float()
                delta = h @ b.float().t()
                if add_inputs:
                    out[t, col : col + n_s] = (
                        out[t, col : col + n_s].float() + delta
                    ).to(out.dtype)
                else:
                    out[t, col : col + n_s] = delta.to(out.dtype)
            col += n_s
    return out


def _make_lora_weights(
    num_loras: int,
    max_rank: int,
    k: int,
    output_slices: tuple[int, ...],
    dtype: torch.dtype,
    *,
    extra_b_rows: int = 0,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    a_list = []
    b_list = []
    for n_s in output_slices:
        a = (torch.randn(num_loras, 1, max_rank, k) * 0.25).to(dtype)
        b = (torch.randn(num_loras, 1, n_s + extra_b_rows, max_rank) * 0.25).to(dtype)
        a_list.append(a)
        b_list.append(b)
    return tuple(a_list), tuple(b_list)


def _make_mock_punica_module(
    *,
    use_token_mapping_meta: bool = True,
    record_orig_calls: list[dict[str, Any]] | None = None,
) -> types.ModuleType:
    """Create a realistic mock ``vllm.lora.punica_wrapper.punica_gpu`` module."""
    mod = types.ModuleType(LF.TARGET_MODULE)
    calls = record_orig_calls if record_orig_calls is not None else []

    if use_token_mapping_meta:

        class PunicaWrapperGPU:
            def __init__(self, meta_tuple):
                (
                    active_lora_ids,
                    num_tokens_per_lora,
                    lora_token_start_loc,
                    token_indices,
                    no_lora_flag_cpu,
                ) = meta_tuple
                self.token_mapping_meta = types.SimpleNamespace(
                    active_lora_ids=active_lora_ids,
                    num_tokens_per_lora=num_tokens_per_lora,
                    lora_token_start_loc=lora_token_start_loc,
                    token_indices_sorted_by_lora_ids=token_indices,
                    no_lora_flag_cpu=no_lora_flag_cpu,
                )

            def add_lora_linear(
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
                calls.append(
                    {
                        "m": int(x.shape[0]),
                        "scale": scale,
                        "output_slices": output_slices,
                        "buffer": buffer,
                        "kwargs": dict(kwargs),
                    }
                )
                # Compute exact result via reference so caller observes valid y
                meta = self.token_mapping_meta
                if all(a is not None for a in lora_a_stacked) and all(
                    b is not None for b in lora_b_stacked
                ):
                    LF._lora_fused_reference(
                        y,
                        x,
                        lora_a_stacked,
                        lora_b_stacked,
                        scale,
                        output_slices,
                        meta.active_lora_ids,
                        meta.num_tokens_per_lora,
                        meta.lora_token_start_loc,
                        meta.token_indices_sorted_by_lora_ids,
                        offset_start=int(kwargs.get("offset_start", 0)),
                        add_inputs=bool(kwargs.get("add_inputs", True)),
                    )

    else:

        class PunicaWrapperGPU:
            def __init__(self, meta_tuple):
                (
                    lora_ids,
                    num_tokens_per_lora,
                    lora_token_start_loc,
                    token_indices,
                    no_lora_flag_cpu,
                ) = meta_tuple
                self.lora_ids = lora_ids
                self.num_tokens_per_lora = num_tokens_per_lora
                self.lora_token_start_loc = lora_token_start_loc
                self.token_indices_sorted_by_lora_ids = token_indices
                self.no_lora_flag_cpu = no_lora_flag_cpu

            def add_lora_linear(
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
                calls.append({"m": int(x.shape[0]), "kwargs": dict(kwargs)})
                if all(a is not None for a in lora_a_stacked) and all(
                    b is not None for b in lora_b_stacked
                ):
                    LF._lora_fused_reference(
                        y,
                        x,
                        lora_a_stacked,
                        lora_b_stacked,
                        scale,
                        output_slices,
                        self.lora_ids,
                        self.num_tokens_per_lora,
                        self.lora_token_start_loc,
                        self.token_indices_sorted_by_lora_ids,
                        offset_start=int(kwargs.get("offset_start", 0)),
                        add_inputs=bool(kwargs.get("add_inputs", True)),
                    )

    mod.PunicaWrapperGPU = PunicaWrapperGPU
    return mod


@pytest.fixture(autouse=True)
def _clean_env_and_state(monkeypatch):
    """Isolate env vars, module _STATE, _PUNICA_REGISTRY, and sys.meta_path."""
    for env in (LF.GATE_ENV, LF.MAX_M_ENV, LF.MAX_R_ENV):
        monkeypatch.delenv(env, raising=False)

    orig_state = dict(LF._STATE)
    orig_reg = dict(LF._PUNICA_REGISTRY)
    orig_meta_path = list(sys.meta_path)
    LF._STATE.update(
        installed=False,
        patched=False,
        op_registered=False,
        non_sm120_logged=False,
        launch_logged=False,
        fallback_logged=False,
        max_m=LF.DEFAULT_MAX_M,
        max_r=LF.DEFAULT_MAX_R,
        orig_add_lora_linear=None,
    )
    LF._PUNICA_REGISTRY.clear()
    try:
        yield
    finally:
        LF._STATE.clear()
        LF._STATE.update(orig_state)
        LF._PUNICA_REGISTRY.clear()
        LF._PUNICA_REGISTRY.update(orig_reg)
        sys.meta_path[:] = orig_meta_path


# ===========================================================================
# 1. Env gating, non-SM120 inert behavior, and fail-closed anchor drift
# ===========================================================================
def test_env_gating_defaults_and_parsing(monkeypatch):
    assert LF.is_enabled() is False
    assert LF.max_m_env() == 64
    assert LF.max_r_env() == 32

    for off_val in ("", "0", "false", "true", "yes", "2"):
        monkeypatch.setenv(LF.GATE_ENV, off_val)
        assert LF.is_enabled() is False

    monkeypatch.setenv(LF.GATE_ENV, "1")
    assert LF.is_enabled() is True

    monkeypatch.setenv(LF.MAX_M_ENV, "128")
    monkeypatch.setenv(LF.MAX_R_ENV, "16")
    assert LF.max_m_env() == 128
    assert LF.max_r_env() == 16

    for bad in ("0", "-4", "abc", "99999"):
        monkeypatch.setenv(LF.MAX_M_ENV, bad)
        with pytest.raises(ValueError, match=LF.MAX_M_ENV):
            LF.max_m_env()
    for bad in ("0", "-1", "xyz", "128"):
        monkeypatch.setenv(LF.MAX_R_ENV, bad)
        with pytest.raises(ValueError, match=LF.MAX_R_ENV):
            LF.max_r_env()


@pytest.mark.parametrize("cap", [None, (8, 9), (9, 0), (10, 0), (11, 0)])
def test_inert_on_non_sm120_with_single_log_line(monkeypatch, capsys, cap):
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setattr(LF, "_device_capability", lambda: cap)

    mod = _make_mock_punica_module()
    orig_fn = mod.PunicaWrapperGPU.add_lora_linear

    assert LF.apply(mod) is False
    assert LF.apply(mod) is False  # second call must NOT log again
    assert mod.PunicaWrapperGPU.add_lora_linear is orig_fn
    assert not getattr(mod.PunicaWrapperGPU, "_suffix_sm120_lora_fused_patched", False)

    stderr_lines = [ln for ln in capsys.readouterr().err.splitlines() if LF.TAG in ln]
    assert len(stderr_lines) == 1
    assert "INERT" in stderr_lines[0]


def test_apply_inert_when_gate_off(monkeypatch):
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))
    mod = _make_mock_punica_module()
    orig_fn = mod.PunicaWrapperGPU.add_lora_linear
    assert LF.apply(mod) is False
    assert mod.PunicaWrapperGPU.add_lora_linear is orig_fn


def test_fail_closed_on_anchor_drift(monkeypatch):
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))

    # 1. Missing PunicaWrapperGPU class
    empty_mod = types.ModuleType(LF.TARGET_MODULE)
    with pytest.raises(RuntimeError, match="anchor drift.*PunicaWrapperGPU"):
        LF.apply(empty_mod)

    # 2. Missing add_lora_linear method
    no_meth_mod = types.ModuleType(LF.TARGET_MODULE)

    class PunicaWrapperGPU:
        def __init__(self):
            self.token_mapping_meta = None

    no_meth_mod.PunicaWrapperGPU = PunicaWrapperGPU
    with pytest.raises(RuntimeError, match="anchor drift.*add_lora_linear"):
        LF.apply(no_meth_mod)

    # 3. Drifted add_lora_linear parameter names/order
    bad_sig_mod = types.ModuleType(LF.TARGET_MODULE)

    class PunicaWrapperGPU_BadSig:
        def __init__(self):
            self.token_mapping_meta = None

        def add_lora_linear(self, y, x, a_weights, b_weights, scale, slices):
            pass

    bad_sig_mod.PunicaWrapperGPU = PunicaWrapperGPU_BadSig
    with pytest.raises(RuntimeError, match="anchor drift.*parameters"):
        LF.apply(bad_sig_mod)

    # 4. Missing metadata attributes on class
    bad_meta_mod = types.ModuleType(LF.TARGET_MODULE)

    class PunicaWrapperGPU_NoMeta:
        def __init__(self):
            self.some_renamed_table = None

        def add_lora_linear(
            self, y, x, lora_a_stacked, lora_b_stacked, scale, output_slices
        ):
            pass

    bad_meta_mod.PunicaWrapperGPU = PunicaWrapperGPU_NoMeta
    with pytest.raises(RuntimeError, match="anchor drift.*metadata"):
        LF.apply(bad_meta_mod)

    # 5. Runtime instance metadata drift (token_mapping_meta missing required tensor)
    ok_mod = _make_mock_punica_module()
    assert LF.apply(ok_mod) is True
    inst = ok_mod.PunicaWrapperGPU(_build_lora_meta([0, 1], max_loras=2))
    del inst.token_mapping_meta.lora_token_start_loc
    a, b = _make_lora_weights(2, 16, 32, (64,), torch.bfloat16)
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    y = torch.zeros(2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="anchor drift.*lora_token_start_loc"):
        inst.add_lora_linear(y, x, a, b, 1.0, (64,))


# ===========================================================================
# 2. Grid / BLOCK_R sizing, Triton AST inspection, and custom-op schema
# ===========================================================================
def test_compute_block_r_and_grid():
    assert LF.compute_block_r(1) == 16
    assert LF.compute_block_r(8) == 16
    assert LF.compute_block_r(16) == 16
    assert LF.compute_block_r(17) == 32
    assert LF.compute_block_r(24) == 32
    assert LF.compute_block_r(32) == 32
    assert LF.compute_block_r(48) == 64
    with pytest.raises(ValueError):
        LF.compute_block_r(0)

    # Nemochonk shapes:
    # wqkv_gate (4-slice, max_n=4096): N_CTAS capped at 8
    assert LF.compute_grid(m=16, max_slice_n=4096, num_lora_slots=5, num_slices=4) == (8, 1, 20)
    assert LF.compute_grid(m=64, max_slice_n=4096, num_lora_slots=5, num_slices=4) == (8, 4, 20)
    # qkv_proj (3-slice, max_n=512): N_CTAS = 4
    assert LF.compute_grid(m=17, max_slice_n=512, num_lora_slots=4, num_slices=3) == (4, 2, 12)
    # w_decay_beta (2-slice, N_s=(20, 40)): N_CTAS = 1
    assert LF.compute_grid(m=1, max_slice_n=40, num_lora_slots=5, num_slices=2) == (1, 1, 10)
    # 1-slice o_proj (N=300): N_CTAS = 3
    assert LF.compute_grid(m=33, max_slice_n=300, num_lora_slots=3, num_slices=1) == (3, 3, 3)


def test_triton_kernel_ast_signature_and_constexprs():
    kernel_fn = getattr(LF._sm120_lora_fused_kernel, "fn", LF._sm120_lora_fused_kernel)
    src = inspect.getsource(kernel_fn)
    tree = ast.parse(src)
    fn_def = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    assert fn_def.name == "_sm120_lora_fused_kernel"

    # Verify required tl.constexpr annotations on parameters
    constexpr_params = {
        arg.arg
        for arg in fn_def.args.args
        if arg.annotation is not None and "constexpr" in ast.unparse(arg.annotation)
    }
    expected_constexpr = {
        "NUM_SLICES",
        "N_CTAS",
        "BLOCK_M",
        "BLOCK_R",
        "BLOCK_N",
        "BLOCK_K",
        "ADD_INPUTS",
    }
    assert expected_constexpr.issubset(constexpr_params)

    # Ensure NO local `: tl.constexpr` AnnAssign (breaks some Triton JIT versions)
    for node in ast.walk(fn_def):
        if isinstance(node, ast.AnnAssign) and node.annotation is not None:
            assert "constexpr" not in ast.unparse(node.annotation)

    # Verify two tl.dot calls with out_dtype=tl.float32 (shrink + expand), tl.trans,
    # zero .item() syncs, and explicit lora_id < 0 handling.
    dot_calls = [
        n
        for n in ast.walk(fn_def)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "tl.dot"
    ]
    assert len(dot_calls) == 2
    for call in dot_calls:
        kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
        assert kw.get("out_dtype") == "tl.float32"

    assert "tl.trans" in src
    assert ".item()" not in src
    assert "lora_id < 0" in src
    assert "pid_n * BLOCK_N >= cur_n" in src
    assert "if ADD_INPUTS:" in src


def test_custom_op_schema_and_direct_register_registration(monkeypatch):
    # Verify torch.library.infer_schema accepts our exact custom op signature
    registered: list[dict[str, Any]] = []

    def _fake_direct_register_custom_op(
        *,
        op_name: str,
        op_func,
        mutates_args=None,
        fake_impl=None,
    ):
        schema = torch.library.infer_schema(op_func, mutates_args=tuple(mutates_args or ()))
        registered.append(
            {
                "op_name": op_name,
                "schema": schema,
                "mutates_args": list(mutates_args or ()),
                "op_func": op_func,
                "fake_impl": fake_impl,
            }
        )
        # Expose on torch.ops.vllm namespace for test lookup
        if not hasattr(torch.ops, "vllm"):
            pass
        vllm_ns = getattr(torch.ops, "vllm")
        monkeypatch.setattr(vllm_ns, op_name, op_func, raising=False)

    fake_utils = types.ModuleType("vllm.utils.torch_utils")
    fake_utils.direct_register_custom_op = _fake_direct_register_custom_op
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", fake_utils)

    op = LF._ensure_custom_op()
    assert op is not None
    assert len(registered) == 1
    rec = registered[0]
    assert rec["op_name"] == LF.OP_NAME
    assert rec["mutates_args"] == ["y"]
    assert "Tensor(a0!) y" in rec["schema"]
    assert "Tensor[] lora_a_stacked" in rec["schema"]
    assert "Tensor[] lora_b_stacked" in rec["schema"]
    assert rec["fake_impl"](*[None] * 16) is None

    # Idempotent second call does not re-register
    op2 = LF._ensure_custom_op()
    assert op2 is op
    assert len(registered) == 1


# ===========================================================================
# 3. Exact reference oracle & end-to-end CPU path parity
# ===========================================================================
@pytest.mark.parametrize("output_slices", [
    (64,),                    # 1-slice (o_proj / w1 / w2)
    (20, 40),                 # 2-slice non-multiple N_s (w_decay_beta)
    (128, 64, 64),            # 3-slice (qkv_proj)
    (256, 20, 40, 192),       # 4-slice heterogeneous (wqkv_gate + non-multiple N_s)
])
@pytest.mark.parametrize("add_inputs", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_reference_exact_parity_all_slices_and_mixed_loras(
    output_slices, add_inputs, dtype
):
    torch.manual_seed(42)
    num_loras = 4
    max_rank = 24  # non-pow2 rank (<= 32)
    k = 100        # non-multiple of BLOCK_K=64
    scale = 0.75
    # Shuffled multi-LoRA batch with mixed active (0,1,2,3) and inactive (-1) tokens
    token_lora_ids = [2, -1, 0, 3, -1, 1, 2, 0, -1, 3, 1, 0, 2, -1, 3, 1, 0, 2, -1]
    m = len(token_lora_ids)
    total_n = sum(output_slices)

    x = torch.randn(m, k, dtype=dtype)
    if add_inputs:
        y_init = torch.randn(m, total_n, dtype=dtype)
    else:
        # Poison with non-zero garbage so zeroing of -1 tokens is strictly tested
        y_init = torch.full((m, total_n), 13.5, dtype=dtype)

    a_stacked, b_stacked = _make_lora_weights(
        num_loras, max_rank, k, output_slices, dtype, extra_b_rows=5
    )
    lora_ids, num_toks, start_loc, tok_idx, _ = _build_lora_meta(
        token_lora_ids, max_loras=num_loras, pad_token_len=m + 8
    )

    y_ref = y_init.clone()
    LF._lora_fused_reference(
        y_ref,
        x,
        a_stacked,
        b_stacked,
        scale,
        output_slices,
        lora_ids,
        num_toks,
        start_loc,
        tok_idx,
        add_inputs=add_inputs,
    )
    y_naive = _naive_per_token_oracle(
        y_init,
        x,
        a_stacked,
        b_stacked,
        scale,
        output_slices,
        token_lora_ids,
        add_inputs=add_inputs,
    )

    # Batched fp32 BLAS vs single-row matvec can differ by 1 fp32 ULP at an
    # fp16/bf16 rounding midpoint, so check <= 1 output ULP (rtol=2e-3, atol=2e-3)
    # and exact bitwise equality on untouched/zeroed inactive (-1) rows.
    torch.testing.assert_close(y_ref, y_naive, rtol=2e-3, atol=2e-3)
    # Verify inactive (-1) rows specifically
    inactive_rows = [i for i, lid in enumerate(token_lora_ids) if lid < 0]
    if add_inputs:
        assert torch.equal(y_ref[inactive_rows], y_init[inactive_rows])
    else:
        assert torch.equal(
            y_ref[inactive_rows], torch.zeros_like(y_ref[inactive_rows])
        )


def test_offset_start_and_non_unit_scale():
    torch.manual_seed(7)
    dtype = torch.bfloat16
    output_slices = (20, 40)
    offset_start = 17
    total_y_cols = offset_start + sum(output_slices) + 11
    token_lora_ids = [1, -1, 0, 1, -1, 0]
    m, k, max_rank, num_loras = len(token_lora_ids), 64, 16, 2
    scale = 2.25

    x = torch.randn(m, k, dtype=dtype)
    y_init = torch.randn(m, total_y_cols, dtype=dtype)
    a_stacked, b_stacked = _make_lora_weights(num_loras, max_rank, k, output_slices, dtype)
    lora_ids, num_toks, start_loc, tok_idx, _ = _build_lora_meta(
        token_lora_ids, max_loras=num_loras
    )

    for add_inputs in (True, False):
        y_got = y_init.clone()
        LF._lora_fused_reference(
            y_got,
            x,
            a_stacked,
            b_stacked,
            scale,
            output_slices,
            lora_ids,
            num_toks,
            start_loc,
            tok_idx,
            offset_start=offset_start,
            add_inputs=add_inputs,
        )
        y_exp = _naive_per_token_oracle(
            y_init,
            x,
            a_stacked,
            b_stacked,
            scale,
            output_slices,
            token_lora_ids,
            offset_start=offset_start,
            add_inputs=add_inputs,
        )
        assert torch.equal(y_got, y_exp)
        # Columns outside [offset_start, offset_start + sum(output_slices)) must be untouched
        assert torch.equal(y_got[:, :offset_start], y_init[:, :offset_start])
        assert torch.equal(
            y_got[:, offset_start + sum(output_slices) :],
            y_init[:, offset_start + sum(output_slices) :],
        )


@pytest.mark.parametrize("use_token_mapping_meta", [True, False])
def test_wrapped_punica_dispatch_and_fallbacks(
    monkeypatch, capsys, use_token_mapping_meta
):
    torch.manual_seed(123)
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setenv(LF.MAX_M_ENV, "16")
    monkeypatch.setenv(LF.MAX_R_ENV, "32")
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))

    orig_calls: list[dict[str, Any]] = []
    mod = _make_mock_punica_module(
        use_token_mapping_meta=use_token_mapping_meta,
        record_orig_calls=orig_calls,
    )
    assert LF.apply(mod) is True
    # Idempotent re-apply
    wrapped_fn = mod.PunicaWrapperGPU.add_lora_linear
    assert LF.apply(mod) is True
    assert mod.PunicaWrapperGPU.add_lora_linear is wrapped_fn

    dtype = torch.bfloat16
    num_loras = 3
    k = 64
    slices = (20, 40, 32)
    total_n = sum(slices)
    a_ok, b_ok = _make_lora_weights(num_loras, 16, k, slices, dtype)

    # --- Case A: M <= max_m (12 <= 16) -> handled by fused path (orig NOT called) ---
    tok_lids = [0, -1, 2, 1, 0, -1, 2, 0, 1, -1, 2, 1]
    meta = _build_lora_meta(tok_lids, max_loras=num_loras)
    punica = mod.PunicaWrapperGPU(meta)

    x = torch.randn(len(tok_lids), k, dtype=dtype)
    y_init = torch.randn(len(tok_lids), total_n, dtype=dtype)
    y_got = y_init.clone()
    punica.add_lora_linear(y_got, x, a_ok, b_ok, 1.5, slices)
    assert len(orig_calls) == 0
    y_exp = _naive_per_token_oracle(y_init, x, a_ok, b_ok, 1.5, slices, tok_lids)
    assert torch.equal(y_got, y_exp)

    # --- Case B: M <= max_m with add_inputs=False -> zeroes -1 rows ---
    y_dirty = torch.full((len(tok_lids), total_n), 7.0, dtype=dtype)
    punica.add_lora_linear(y_dirty, x, a_ok, b_ok, 1.5, slices, add_inputs=False)
    assert len(orig_calls) == 0
    y_exp_no_add = _naive_per_token_oracle(
        torch.full((len(tok_lids), total_n), 7.0, dtype=dtype),
        x,
        a_ok,
        b_ok,
        1.5,
        slices,
        tok_lids,
        add_inputs=False,
    )
    assert torch.equal(y_dirty, y_exp_no_add)

    # --- Case C: no_lora_flag_cpu=True -> fast no-op (add_inputs=True) / zero (False) ---
    all_neg_meta = _build_lora_meta([-1] * 8, max_loras=num_loras)
    punica_nolora = mod.PunicaWrapperGPU(all_neg_meta)
    x8 = torch.randn(8, k, dtype=dtype)
    y8_init = torch.randn(8, total_n, dtype=dtype)
    y8 = y8_init.clone()
    punica_nolora.add_lora_linear(y8, x8, a_ok, b_ok, 1.0, slices, add_inputs=True)
    assert len(orig_calls) == 0
    assert torch.equal(y8, y8_init)

    y8_zero = torch.full((8, total_n), 5.0, dtype=dtype)
    punica_nolora.add_lora_linear(y8_zero, x8, a_ok, b_ok, 1.0, slices, add_inputs=False)
    assert len(orig_calls) == 0
    assert torch.equal(y8_zero, torch.zeros_like(y8_zero))

    # --- Case D: M == 0 -> no-op without calling orig ---
    x0 = torch.empty(0, k, dtype=dtype)
    y0 = torch.empty(0, total_n, dtype=dtype)
    punica.add_lora_linear(y0, x0, a_ok, b_ok, 1.0, slices)
    assert len(orig_calls) == 0

    # --- Case E: M > max_m (20 > 16) -> delegates cleanly to orig (no fallback log) ---
    capsys.readouterr()  # clear previous stderr
    tok_lids_big = [i % num_loras for i in range(20)]
    punica_big = mod.PunicaWrapperGPU(_build_lora_meta(tok_lids_big, max_loras=num_loras))
    x_big = torch.randn(20, k, dtype=dtype)
    y_big_init = torch.randn(20, total_n, dtype=dtype)
    y_big = y_big_init.clone()
    punica_big.add_lora_linear(y_big, x_big, a_ok, b_ok, 1.0, slices)
    assert len(orig_calls) == 1
    assert orig_calls[-1]["m"] == 20
    assert "fallback" not in capsys.readouterr().err
    assert torch.equal(
        y_big,
        _naive_per_token_oracle(y_big_init, x_big, a_ok, b_ok, 1.0, slices, tok_lids_big),
    )

    # --- Case F: R > max_r (40 > 32) at M <= max_m -> logs ONCE and delegates ---
    a_big_r, b_big_r = _make_lora_weights(num_loras, 40, k, slices, dtype)
    y_r = y_init.clone()
    punica.add_lora_linear(y_r, x, a_big_r, b_big_r, 1.0, slices)
    assert len(orig_calls) == 2
    err1 = capsys.readouterr().err
    assert "fallback to original add_lora_linear" in err1

    # Second unexpected fallback (fp32 dtype) delegates silently (logged once)
    a_f32, b_f32 = _make_lora_weights(num_loras, 16, k, slices, torch.float32)
    punica.add_lora_linear(
        y_init.float(), x.float(), a_f32, b_f32, 1.0, slices
    )
    assert len(orig_calls) == 3
    assert "fallback" not in capsys.readouterr().err

    # --- Case G: Static fallbacks (num_slices=5, buffer!=None, None slice, unknown kwarg) ---
    a5, b5 = _make_lora_weights(num_loras, 16, k, (16, 16, 16, 16, 16), dtype)
    punica.add_lora_linear(
        torch.zeros(len(tok_lids), 80, dtype=dtype),
        x,
        a5,
        b5,
        1.0,
        (16, 16, 16, 16, 16),
    )
    assert len(orig_calls) == 4

    punica.add_lora_linear(
        y_init.clone(),
        x,
        a_ok,
        b_ok,
        1.0,
        slices,
        buffer=torch.zeros(3, len(tok_lids), 16, dtype=torch.float32),
    )
    assert len(orig_calls) == 5

    punica.add_lora_linear(
        y_init.clone(),
        x,
        (a_ok[0], None, a_ok[2]),  # type: ignore[arg-type]
        (b_ok[0], None, b_ok[2]),  # type: ignore[arg-type]
        1.0,
        slices,
    )
    assert len(orig_calls) == 6

    punica.add_lora_linear(
        y_init.clone(), x, a_ok, b_ok, 1.0, slices, future_vllm_kwarg=True
    )
    assert len(orig_calls) == 7


# ===========================================================================
# 4. Post-import hook installation, firing on import, and idempotency
# ===========================================================================
def test_install_post_import_hook_off_is_inert():
    before = list(sys.meta_path)
    assert LF.install_post_import_hook() is False
    assert sys.meta_path == before


def test_install_post_import_hook_already_imported_is_idempotent(monkeypatch):
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))

    mod = _make_mock_punica_module()
    monkeypatch.setitem(sys.modules, LF.TARGET_MODULE, mod)

    assert LF.install_post_import_hook() is True
    wrapped = mod.PunicaWrapperGPU.add_lora_linear
    assert getattr(mod.PunicaWrapperGPU, "_suffix_sm120_lora_fused_patched", False) is True

    # Calling again is idempotent and does not double-wrap
    assert LF.install_post_import_hook() is True
    assert mod.PunicaWrapperGPU.add_lora_linear is wrapped


def test_install_post_import_hook_fires_on_deferred_import(monkeypatch):
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))

    # Ensure target module is not loaded yet
    monkeypatch.delitem(sys.modules, LF.TARGET_MODULE, raising=False)
    # Register synthetic parent packages + a dummy finder for the mock module
    dummy_target = "vllm.lora.punica_wrapper.punica_gpu"
    pkg_vllm = types.ModuleType("vllm")
    pkg_vllm.__path__ = []
    pkg_lora = types.ModuleType("vllm.lora")
    pkg_lora.__path__ = []
    pkg_pw = types.ModuleType("vllm.lora.punica_wrapper")
    pkg_pw.__path__ = []
    monkeypatch.setitem(sys.modules, "vllm", pkg_vllm)
    monkeypatch.setitem(sys.modules, "vllm.lora", pkg_lora)
    monkeypatch.setitem(sys.modules, "vllm.lora.punica_wrapper", pkg_pw)

    mock_template = _make_mock_punica_module()

    class _MockLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return types.ModuleType(spec.name)

        def exec_module(self, module):
            module.PunicaWrapperGPU = mock_template.PunicaWrapperGPU

    class _MockFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == dummy_target:
                return importlib.machinery.ModuleSpec(fullname, _MockLoader())
            return None

    sys.meta_path.append(_MockFinder())

    # Arm hook twice -> only ONE _PostImportFinder inserted at index 0
    assert LF.install_post_import_hook() is True
    assert LF.install_post_import_hook() is True
    finders = [
        f
        for f in sys.meta_path
        if isinstance(f, LF._PostImportFinder) and f.target == dummy_target
    ]
    assert len(finders) == 1
    assert sys.meta_path[0] is finders[0]

    # Importing the target module triggers apply() and removes the one-shot finder
    imported = importlib.import_module(dummy_target)
    assert getattr(imported.PunicaWrapperGPU, "_suffix_sm120_lora_fused_patched", False) is True
    assert not any(
        isinstance(f, LF._PostImportFinder) and f.target == dummy_target
        for f in sys.meta_path
    )
