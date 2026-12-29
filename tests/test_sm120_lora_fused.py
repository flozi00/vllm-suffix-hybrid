# SPDX-License-Identifier: Apache-2.0
"""Unit tests for suffix_hybrid/kernels/sm120_lora_fused.py (2-stage SM120 LoRA).

Covers:
  1. Env gating (SUFFIX_SM120_LORA_FUSED off by default, MAX_M / MAX_R parsing,
     inert with a single log line on non-SM120, fail-closed loud on anchor drift).
  2. Grid / BLOCK_R sizing (incl. MistralLarge5 wqkv_gate (3072, 9216, 4608, 1536))
     and strict Triton 3.6 AST verification on both kernels + launcher:
     - zero FillFunctor (torch.empty, no torch.zeros), zero atomic_add, zero .item()
     - no .to() on Python scalar ints, no tl.full(..., runtime_int, ...)
     - tl.dot(..., out_dtype=tl.float32, allow_tf32=False)
     - min_id / max_id fast paths + vectorized while-loop mixed-LoRA path.
  3. Exact tile-algorithm simulator verifying Fast Path 1, Fast Path 2, and
     Mixed-LoRA while-loop dot counts and numerical parity against an
     independent naive per-token oracle across:
     - uniform active LoRA, all -1 (inactive/base), mixed 2/3/4 LoRAs per tile
     - M in (1, 4, 15, 16, 17, 64), R in (1, 8, 16, 32)
     - slices in (1, 2, 3, 4) incl. exact MistralLarge5 wqkv_gate (3072, 9216, 4608, 1536)
     - add_inputs in (True, False), y.dtype in (bf16, fp16, fp32)
     - out-of-range lora_id >= num_loras (incl. int64 wraparound >= 2^32)
     - non-contiguous & zero-stride edge cases on x, y, A, B, token_lora_indices.
  4. Custom-op schema inference, CUDA-graph fake-op registration, wrapped
     PunicaWrapperGPU dispatch/fallbacks across all metadata layouts, and
     post-import hook installation/firing/idempotency.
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
# Helpers: independent naive oracle, 2-stage tile simulator, mock Punica
# ---------------------------------------------------------------------------
def _tol_for(dtype: torch.dtype) -> tuple[float, float]:
    """Return ``(rtol, atol)`` matching <= 1 output ULP (fp32 vs fp16 vs bf16)."""
    if dtype == torch.float32:
        return (2e-5, 2e-5)
    if dtype == torch.float16:
        return (2e-3, 2e-3)
    # bf16 has 7 mantissa bits -> 1 ULP is 2^-7 = 0.0078125 (PyTorch default rtol=1.6e-2)
    return (1.6e-2, 1e-2)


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
    """Completely independent per-token reference (never uses tile/group logic)."""
    out = y_init.clone()
    num_loras = int(lora_a_stacked[0].shape[0])
    for t, raw_lid in enumerate(token_lora_ids):
        lid = raw_lid if 0 <= raw_lid < num_loras else -1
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


def _simulate_2stage_triton_tiles(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: tuple[torch.Tensor, ...],
    lora_b_stacked: tuple[torch.Tensor, ...],
    scale: float,
    output_slices: tuple[int, ...],
    token_lora_indices: torch.Tensor,
    *,
    offset_start: int = 0,
    add_inputs: bool = True,
    block_m: int = LF.BLOCK_M,
    block_n: int = LF.BLOCK_N,
    block_k: int = LF.BLOCK_K,
    split_k: int | None = None,
) -> dict[str, int]:
    """Exact CPU simulation of _sm120_lora_shrink_kernel + _sm120_lora_expand_kernel.

    Mirrors the Triton tile-level control flow (3D deterministic SPLIT_K shrink,
    empty-tail-split zero stores, min_id/max_id fast paths, vectorized
    unique-LoRA while loop, uninitialized 4D partial buffer, fused SPLIT_K
    reduction + scaling in expand, write_mask) and returns execution counters
    so tests can verify zero wasted dots and zero NaN leakage.
    """
    m, k = int(x.shape[0]), int(x.shape[1])
    num_slices = len(lora_a_stacked)
    num_loras = int(lora_a_stacked[0].shape[0])
    r = int(lora_a_stacked[0].shape[2])
    max_slice_n = max(int(n) for n in output_slices)

    sk = (
        LF.compute_split_k(m, k, num_slices, block_m=block_m, block_k=block_k)
        if split_k is None
        else int(split_k)
    )
    k_per_split = LF.compute_k_per_split(k, sk, block_k=block_k)

    # Poison partial with NaN to PROVE Stage 1 overwrites every valid element (zero FillFunctor)
    partial = torch.full((sk, num_slices, m, r), float("nan"), dtype=torch.float32)

    stats = {
        "split_k": sk,
        "k_per_split": k_per_split,
        "shrink_empty_splits": 0,
        "shrink_fast1_inactive": 0,
        "shrink_fast2_uniform": 0,
        "shrink_mixed_tiles": 0,
        "shrink_dots": 0,
        "expand_early_n_exit": 0,
        "expand_fast1_inactive": 0,
        "expand_fast2_uniform": 0,
        "expand_mixed_tiles": 0,
        "expand_dots": 0,
    }

    m_tiles = LF.cdiv(m, block_m)
    n_tiles = LF.cdiv(max_slice_n, block_n)

    def _tile_lora_ids(pid_m: int) -> tuple[torch.Tensor, torch.Tensor]:
        offs_m = torch.arange(pid_m * block_m, (pid_m + 1) * block_m, dtype=torch.long)
        m_mask = offs_m < m
        raw_64 = torch.full((block_m,), -1, dtype=torch.int64)
        valid_idx = offs_m[m_mask]
        raw_64[m_mask] = token_lora_indices[valid_idx].to(torch.int64)
        in_bounds = m_mask & (raw_64 >= 0) & (raw_64 < num_loras)
        lora_ids = torch.where(in_bounds, raw_64.to(torch.int32), torch.tensor(-1, dtype=torch.int32))
        return m_mask, lora_ids

    # Stage 1: 3D SPLIT_K shrink
    for pid_m in range(m_tiles):
        m_mask, lora_ids = _tile_lora_ids(pid_m)
        min_id = int(torch.where(m_mask, lora_ids, torch.tensor(2147483647, dtype=torch.int32)).min().item())
        max_id = int(torch.where(m_mask, lora_ids, torch.tensor(-2147483647, dtype=torch.int32)).max().item())
        m_start = pid_m * block_m
        m_end = min(m_start + block_m, m)
        tile_rows = m_end - m_start

        for pid_s in range(num_slices):
            for pid_k in range(sk):
                if sk == 1:
                    k_start = 0
                    k_end = k
                else:
                    k_start = pid_k * k_per_split
                    k_end = min(k_start + k_per_split, k)

                if sk > 1 and k_start >= k:
                    stats["shrink_empty_splits"] += 1
                    partial[pid_k, pid_s, m_start:m_end, :] = 0.0
                    continue

                if max_id < 0:
                    stats["shrink_fast1_inactive"] += 1
                    partial[pid_k, pid_s, m_start:m_end, :] = 0.0
                elif min_id == max_id and min_id >= 0:
                    stats["shrink_fast2_uniform"] += 1
                    acc = torch.zeros((block_m, r), dtype=torch.float32)
                    k_len = k_end - k_start
                    for k_rel in range(0, k_len, block_k):
                        kb = k_start + k_rel
                        ke = min(kb + block_k, k_end)
                        x_tile = torch.zeros((block_m, ke - kb), dtype=x.dtype)
                        x_tile[:tile_rows] = x[m_start:m_end, kb:ke]
                        a_tile = lora_a_stacked[pid_s][min_id, 0, :, kb:ke]
                        acc = acc + (x_tile.float() @ a_tile.float().t())
                    stats["shrink_dots"] += 1
                    partial[pid_k, pid_s, m_start:m_end, :] = acc[:tile_rows]
                else:
                    stats["shrink_mixed_tiles"] += 1
                    acc = torch.zeros((block_m, r), dtype=torch.float32)
                    rem = m_mask & (lora_ids >= 0)
                    k_len = k_end - k_start
                    while int(rem.to(torch.int32).max().item()) > 0:
                        cur_id = int(torch.where(rem, lora_ids, torch.tensor(2147483647, dtype=torch.int32)).min().item())
                        row_match = rem & (lora_ids == cur_id)
                        dot_acc = torch.zeros((block_m, r), dtype=torch.float32)
                        for k_rel in range(0, k_len, block_k):
                            kb = k_start + k_rel
                            ke = min(kb + block_k, k_end)
                            x_tile = torch.zeros((block_m, ke - kb), dtype=x.dtype)
                            x_tile[:tile_rows] = x[m_start:m_end, kb:ke]
                            x_tile = torch.where(row_match[:, None], x_tile, torch.zeros_like(x_tile))
                            a_tile = lora_a_stacked[pid_s][cur_id, 0, :, kb:ke]
                            dot_acc = dot_acc + (x_tile.float() @ a_tile.float().t())
                        stats["shrink_dots"] += 1
                        acc = torch.where(row_match[:, None], dot_acc, acc)
                        rem = rem & (lora_ids != cur_id)
                    partial[pid_k, pid_s, m_start:m_end, :] = acc[:tile_rows]

    assert not torch.isnan(partial).any(), "Stage 1 left NaN in partial!"

    # Stage 2: expand with fused SPLIT_K reduction + scaling
    slice_offs = []
    running = int(offset_start)
    for n_s in output_slices:
        slice_offs.append(running)
        running += int(n_s)

    for pid_m in range(m_tiles):
        m_mask, lora_ids = _tile_lora_ids(pid_m)
        min_id = int(torch.where(m_mask, lora_ids, torch.tensor(2147483647, dtype=torch.int32)).min().item())
        max_id = int(torch.where(m_mask, lora_ids, torch.tensor(-2147483647, dtype=torch.int32)).max().item())
        m_start = pid_m * block_m
        m_end = min(m_start + block_m, m)
        tile_rows = m_end - m_start

        for pid_s in range(num_slices):
            cur_n = int(output_slices[pid_s])
            cur_off = slice_offs[pid_s]
            b_dtype = lora_b_stacked[pid_s].dtype

            for pid_n in range(n_tiles):
                n_start = pid_n * block_n
                if n_start >= cur_n:
                    stats["expand_early_n_exit"] += 1
                    continue
                n_end = min(n_start + block_n, cur_n)
                n_cols = n_end - n_start

                if max_id < 0:
                    stats["expand_fast1_inactive"] += 1
                    if not add_inputs:
                        y[m_start:m_end, cur_off + n_start : cur_off + n_end] = 0
                    continue

                active_mask = (lora_ids[:tile_rows] >= 0)[:, None]
                mid_acc = torch.zeros((block_m, r), dtype=torch.float32)
                for sk_i in range(sk):
                    chunk = torch.where(
                        active_mask,
                        partial[sk_i, pid_s, m_start:m_end, :],
                        torch.zeros((tile_rows, r), dtype=torch.float32),
                    )
                    mid_acc[:tile_rows] += chunk
                mid_tile = (mid_acc * float(scale)).to(b_dtype)

                if min_id == max_id and min_id >= 0:
                    stats["expand_fast2_uniform"] += 1
                    b_tile = lora_b_stacked[pid_s][min_id, 0, n_start:n_end, :]
                    delta = mid_tile.float() @ b_tile.float().t()
                    stats["expand_dots"] += 1
                else:
                    stats["expand_mixed_tiles"] += 1
                    delta = torch.zeros((block_m, n_cols), dtype=torch.float32)
                    rem = m_mask & (lora_ids >= 0)
                    while int(rem.to(torch.int32).max().item()) > 0:
                        cur_id = int(torch.where(rem, lora_ids, torch.tensor(2147483647, dtype=torch.int32)).min().item())
                        row_match = rem & (lora_ids == cur_id)
                        b_tile = lora_b_stacked[pid_s][cur_id, 0, n_start:n_end, :]
                        cur_delta = mid_tile.float() @ b_tile.float().t()
                        stats["expand_dots"] += 1
                        delta = torch.where(row_match[:, None], cur_delta, delta)
                        rem = rem & (lora_ids != cur_id)

                delta_valid = delta[:tile_rows]
                if add_inputs:
                    active_rows = (lora_ids[:tile_rows] >= 0)
                    y_slice = y[m_start:m_end, cur_off + n_start : cur_off + n_end]
                    prev = y_slice[active_rows].float()
                    y_slice[active_rows] = (prev + delta_valid[active_rows]).to(y.dtype)
                else:
                    y[m_start:m_end, cur_off + n_start : cur_off + n_end] = delta_valid.to(y.dtype)

    return stats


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


def _make_token_lora_tensor(
    token_lora_ids: list[int],
    *,
    dtype: torch.dtype = torch.int64,
    pad_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = len(token_lora_ids)
    total = max(m, pad_len or m)
    t = torch.full((total,), -1, dtype=dtype)
    if m > 0:
        t[:m] = torch.tensor(token_lora_ids, dtype=dtype)
    no_lora = all(lid < 0 for lid in token_lora_ids)
    no_lora_flag_cpu = torch.tensor([no_lora], dtype=torch.bool, device="cpu")
    return t, no_lora_flag_cpu


def _make_mock_punica_module(
    *,
    meta_layout: str = "property",
    record_orig_calls: list[dict[str, Any]] | None = None,
) -> types.ModuleType:
    """Create a realistic mock ``vllm.lora.punica_wrapper.punica_gpu`` module.

    ``meta_layout`` selects how per-token LoRA indices are exposed:
      - ``"property"``: PunicaWrapperBase ``_token_lora_indices`` + ``@property token_lora_indices``
        + ``token_mapping_meta.no_lora_flag_cpu`` (matches real vLLM PunicaWrapperGPU)
      - ``"private_attr"``: direct ``_token_lora_indices`` + ``no_lora_flag_cpu``
      - ``"token_mapping_meta"``: ``token_mapping_meta.token_lora_mapping`` + ``no_lora_flag_cpu``
    """
    mod = types.ModuleType(LF.TARGET_MODULE)
    calls = record_orig_calls if record_orig_calls is not None else []

    if meta_layout == "property":

        class PunicaWrapperBase:
            def __init__(self, token_lora: torch.Tensor):
                self._token_lora_indices = token_lora

            @property
            def token_lora_indices(self) -> torch.Tensor:
                return self._token_lora_indices

        class PunicaWrapperGPU(PunicaWrapperBase):
            def __init__(self, meta_tuple: tuple[torch.Tensor, torch.Tensor]):
                tok_lora, no_lora_flag_cpu = meta_tuple
                super().__init__(tok_lora)
                self.token_mapping_meta = types.SimpleNamespace(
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
                        self.token_lora_indices,
                        offset_start=int(kwargs.get("offset_start", 0)),
                        add_inputs=bool(kwargs.get("add_inputs", True)),
                    )

    elif meta_layout == "private_attr":

        class PunicaWrapperGPU:
            def __init__(self, meta_tuple: tuple[torch.Tensor, torch.Tensor]):
                tok_lora, no_lora_flag_cpu = meta_tuple
                self._token_lora_indices = tok_lora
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
                        self._token_lora_indices,
                        offset_start=int(kwargs.get("offset_start", 0)),
                        add_inputs=bool(kwargs.get("add_inputs", True)),
                    )

    elif meta_layout == "token_mapping_meta":

        class PunicaWrapperGPU:
            def __init__(self, meta_tuple: tuple[torch.Tensor, torch.Tensor]):
                tok_lora, no_lora_flag_cpu = meta_tuple
                self.token_mapping_meta = types.SimpleNamespace(
                    token_lora_mapping=tok_lora,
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
                        self.token_mapping_meta.token_lora_mapping,
                        offset_start=int(kwargs.get("offset_start", 0)),
                        add_inputs=bool(kwargs.get("add_inputs", True)),
                    )

    else:
        raise ValueError(f"unknown meta_layout={meta_layout!r}")

    mod.PunicaWrapperGPU = PunicaWrapperGPU
    return mod


@pytest.fixture(autouse=True)
def _clean_env_and_state(monkeypatch):
    """Isolate env vars, module _STATE, _PUNICA_REGISTRY, and sys.meta_path."""
    for env in (
        LF.GATE_ENV,
        LF.SORTED_ENV,
        LF.MAX_M_ENV,
        LF.MAX_M_ALIAS_ENV,
        LF.MAX_R_ENV,
    ):
        monkeypatch.delenv(env, raising=False)

    orig_state = dict(LF._STATE)
    orig_reg = dict(LF._PUNICA_REGISTRY)
    orig_devs = set(LF._SM120_VERIFIED_DEVICES)
    orig_meta_path = list(sys.meta_path)
    LF._STATE.update(
        installed=False,
        patched=False,
        op_registered=False,
        sorted_op_registered=False,
        sorted_enabled=False,
        non_sm120_logged=False,
        launch_logged=False,
        fallback_logged=False,
        fully_sharded_logged=False,
        max_m=LF.DEFAULT_MAX_M,
        max_r=LF.DEFAULT_MAX_R,
        orig_add_lora_linear=None,
    )
    LF._PUNICA_REGISTRY.clear()
    LF._SM120_VERIFIED_DEVICES.clear()
    try:
        yield
    finally:
        LF._STATE.clear()
        LF._STATE.update(orig_state)
        LF._PUNICA_REGISTRY.clear()
        LF._PUNICA_REGISTRY.update(orig_reg)
        LF._SM120_VERIFIED_DEVICES.clear()
        LF._SM120_VERIFIED_DEVICES.update(orig_devs)
        sys.meta_path[:] = orig_meta_path


# ===========================================================================
# 1. Env gating, non-SM120 inert behavior, and fail-closed anchor drift
# ===========================================================================
def test_env_gating_defaults_and_parsing(monkeypatch):
    assert LF.is_enabled() is False
    assert LF.DEFAULT_MAX_M == 256
    assert LF.max_m_env() == 256
    assert LF.max_r_env() == 32

    for off_val in ("", "0", "false", "true", "yes", "2"):
        monkeypatch.setenv(LF.GATE_ENV, off_val)
        assert LF.is_enabled() is False

    monkeypatch.setenv(LF.GATE_ENV, "1")
    assert LF.is_enabled() is True

    # Both SUFFIX_SM120_LORA_MAX_M and SUFFIX_SM120_LORA_FUSED_MAX_M override max_m
    monkeypatch.setenv(LF.MAX_M_ALIAS_ENV, "192")
    assert LF.max_m_env() == 192
    monkeypatch.setenv(LF.MAX_M_ENV, "128")
    monkeypatch.setenv(LF.MAX_R_ENV, "16")
    assert LF.max_m_env() == 128
    assert LF.max_r_env() == 16

    monkeypatch.delenv(LF.MAX_M_ENV, raising=False)
    for bad in ("0", "-4", "abc", "99999"):
        monkeypatch.setenv(LF.MAX_M_ALIAS_ENV, bad)
        with pytest.raises(ValueError, match=LF.MAX_M_ALIAS_ENV):
            LF.max_m_env()
    monkeypatch.delenv(LF.MAX_M_ALIAS_ENV, raising=False)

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
            self._token_lora_indices = None

    no_meth_mod.PunicaWrapperGPU = PunicaWrapperGPU
    with pytest.raises(RuntimeError, match="anchor drift.*add_lora_linear"):
        LF.apply(no_meth_mod)

    # 3. Drifted add_lora_linear parameter names/order
    bad_sig_mod = types.ModuleType(LF.TARGET_MODULE)

    class PunicaWrapperGPU_BadSig:
        def __init__(self):
            self._token_lora_indices = None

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
    with pytest.raises(RuntimeError, match="anchor drift.*per-token"):
        LF.apply(bad_meta_mod)

    # 5. Runtime instance metadata drift (missing per-token LoRA Tensor)
    ok_mod = _make_mock_punica_module(meta_layout="property")
    assert LF.apply(ok_mod) is True
    inst = ok_mod.PunicaWrapperGPU(_make_token_lora_tensor([0, 1]))
    inst._token_lora_indices = None  # type: ignore[assignment]
    a, b = _make_lora_weights(2, 16, 32, (64,), torch.bfloat16)
    x = torch.randn(2, 32, dtype=torch.bfloat16)
    y = torch.zeros(2, 64, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="anchor drift.*per-token LoRA"):
        inst.add_lora_linear(y, x, a, b, 1.0, (64,))


# ===========================================================================
# 2. Grid / BLOCK_R sizing, Triton 3.6 AST verification, and custom-op schema
# ===========================================================================
def test_compute_block_r_and_2stage_grids():
    assert LF.BLOCK_K == 64
    assert LF.compute_block_r(1) == 16
    assert LF.compute_block_r(8) == 16
    assert LF.compute_block_r(16) == 16
    assert LF.compute_block_r(17) == 32
    assert LF.compute_block_r(24) == 32
    assert LF.compute_block_r(32) == 32
    assert LF.compute_block_r(48) == 64
    with pytest.raises(ValueError):
        LF.compute_block_r(0)

    # MistralLarge5 / Nemochonk wqkv_gate (3072, 9216, 4608, 1536), K=3072:
    # 3D shrink grid saturates 188-SM SM120 with SPLIT_K in (1, 4, 8, 16)
    assert LF.compute_shrink_grid(m=16, num_slices=4, k=3072) == (1, 4, 16)
    assert LF.compute_expand_grid(m=16, max_slice_n=9216, num_slices=4) == (1, 4, 72)
    assert LF.compute_shrink_grid(m=64, num_slices=4, k=3072) == (4, 4, 16)
    assert LF.compute_expand_grid(m=64, max_slice_n=9216, num_slices=4) == (4, 4, 72)
    assert LF.compute_shrink_grid(m=160, num_slices=4, k=3072) == (10, 4, 8)
    assert LF.compute_shrink_grid(m=256, num_slices=4, k=3072) == (16, 4, 4)

    # Edge M values with small K -> SPLIT_K=1
    assert LF.compute_shrink_grid(m=1, num_slices=1, k=128) == (1, 1, 1)
    assert LF.compute_shrink_grid(m=15, num_slices=2, k=256) == (1, 2, 1)
    assert LF.compute_shrink_grid(m=17, num_slices=3, k=64) == (2, 3, 1)
    assert LF.compute_shrink_grid(m=17, num_slices=3) == (2, 3, 1)
    assert LF.compute_expand_grid(m=17, max_slice_n=40, num_slices=2) == (2, 2, 1)

    with pytest.raises(ValueError, match="split_k"):
        LF.compute_shrink_grid(m=16, num_slices=4, split_k=3)


def test_compute_split_k_and_k_per_split_saturation():
    # Small K (< 512) always selects SPLIT_K=1
    for k in (1, 64, 140, 256, 511):
        for m in (1, 16, 64, 160, 256):
            assert LF.compute_split_k(m, k, 4) == 1

    # 512 <= K < 1024 selects SPLIT_K=4 (unless base_ctas >= 256)
    for k in (512, 768, 1023):
        assert LF.compute_split_k(16, k, 1) == 4
        assert LF.compute_split_k(64, k, 4) == 4
        assert LF.compute_split_k(256, k, 4) == 4

    # 1024 <= K < 2048 selects 16 for tiny base grids (<=8), 8 for medium, 4 for large
    assert LF.compute_split_k(16, 1024, 1) == 16
    assert LF.compute_split_k(16, 1024, 4) == 16
    assert LF.compute_split_k(64, 1024, 4) == 8   # 16 * 8 = 128 CTAs
    assert LF.compute_split_k(160, 1536, 4) == 8  # 40 * 8 = 320 CTAs
    assert LF.compute_split_k(256, 1024, 4) == 4  # 64 * 4 = 256 CTAs

    # K >= 2048 saturates SM120 (~128-384 CTAs across 188 SMs)
    assert LF.compute_split_k(5, 3072, 1) == 16
    assert LF.compute_split_k(64, 2048, 4) == 16   # 16 * 16 = 256 CTAs
    assert LF.compute_split_k(64, 3072, 4) == 16   # 16 * 16 = 256 CTAs (Wave-3 fix!)
    assert LF.compute_split_k(80, 3072, 4) == 16   # 20 * 16 = 320 CTAs
    assert LF.compute_split_k(128, 3072, 4) == 8   # 32 * 8 = 256 CTAs
    assert LF.compute_split_k(160, 3072, 4) == 8   # 40 * 8 = 320 CTAs
    assert LF.compute_split_k(192, 3072, 4) == 8   # 48 * 8 = 384 CTAs
    assert LF.compute_split_k(256, 3072, 4) == 4   # 64 * 4 = 256 CTAs
    assert LF.compute_split_k(256, 3072, 1) == 16  # 16 * 16 = 256 CTAs (o_proj/down_proj)
    assert LF.compute_split_k(256, 3072, 2) == 8   # 32 * 8 = 256 CTAs (gate_up)
    # Already saturated base grid (>= 256 CTAs) -> SPLIT_K=1
    assert LF.compute_split_k(1024, 3072, 4) == 1

    # BLOCK_K=64 alignment of k_per_split
    assert LF.compute_k_per_split(3072, 16) == 192  # exact 3 * 64!
    assert LF.compute_k_per_split(2048, 16) == 128  # exact 2 * 64
    assert LF.compute_k_per_split(1024, 16) == 64   # exact 1 * 64
    assert LF.compute_k_per_split(1024, 8) == 128   # exact 2 * 64
    assert LF.compute_k_per_split(512, 4) == 128    # exact 2 * 64
    assert LF.compute_k_per_split(140, 1) == 140
    # Non-multiple K rounds up to BLOCK_K multiples so every split starts aligned
    for k in (37, 513, 1000, 2055, 3000):
        for sk in (4, 8, 16):
            kps = LF.compute_k_per_split(k, sk)
            assert kps % LF.BLOCK_K == 0
            assert kps * sk >= k

    with pytest.raises(ValueError):
        LF.compute_split_k(0, 3072, 4)
    with pytest.raises(ValueError):
        LF.compute_k_per_split(3072, 0)


def _inspect_triton_kernel(kernel_obj) -> tuple[str, ast.FunctionDef]:
    fn = getattr(kernel_obj, "fn", kernel_obj)
    src = inspect.getsource(fn)
    tree = ast.parse(src)
    fn_def = next(n for n in tree.body if isinstance(n, ast.FunctionDef))
    return src, fn_def


def _assert_triton_36_rules(
    src: str,
    fn_def: ast.FunctionDef,
    expected_constexpr: set[str],
    scalar_param_names: set[str],
    min_dot_count: int,
) -> None:
    constexpr_params = {
        arg.arg
        for arg in fn_def.args.args
        if arg.annotation is not None and "constexpr" in ast.unparse(arg.annotation)
    }
    assert expected_constexpr.issubset(constexpr_params)

    # Rule: NO local `: tl.constexpr` AnnAssign
    for node in ast.walk(fn_def):
        if isinstance(node, ast.AnnAssign) and node.annotation is not None:
            assert "constexpr" not in ast.unparse(node.annotation)

    # Rule: NO tl.full, NO tl.atomic_add, NO .item()
    for node in ast.walk(fn_def):
        if isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            assert callee != "tl.full", f"forbidden tl.full in {fn_def.name}"
            assert callee != "tl.atomic_add", f"forbidden tl.atomic_add in {fn_def.name}"
            if isinstance(node.func, ast.Attribute):
                assert node.func.attr != "item", f"forbidden .item() in {fn_def.name}"
                # Rule: NO .to() on Python scalar int/float parameters
                if node.func.attr == "to" and isinstance(node.func.value, ast.Name):
                    assert node.func.value.id not in scalar_param_names, (
                        f"forbidden .to() on scalar parameter {node.func.value.id!r} "
                        f"in {fn_def.name}"
                    )

    # Rule: Every tl.dot specifies out_dtype=tl.float32 and allow_tf32=False
    dot_calls = [
        n
        for n in ast.walk(fn_def)
        if isinstance(n, ast.Call) and ast.unparse(n.func) == "tl.dot"
    ]
    assert len(dot_calls) >= min_dot_count
    for call in dot_calls:
        kw = {k.arg: ast.unparse(k.value) for k in call.keywords}
        assert kw.get("out_dtype") == "tl.float32"
        assert kw.get("allow_tf32") == "False"

    # Rule: Mixed-LoRA vectorized while loop condition present
    while_conds = [
        ast.unparse(n.test) for n in ast.walk(fn_def) if isinstance(n, ast.While)
    ]
    assert any("tl.max(rem.to(tl.int32), axis=0) > 0" in c for c in while_conds)

    # Rule: Avoid -2147483648 int64 literal promotion (use -2147483647)
    assert "-2147483648" not in src
    assert "2147483647" in src
    assert "min_id" in src and "max_id" in src


def test_triton_36_ast_both_kernels_and_zero_fillfunctor_launcher():
    # Stage 1: shrink kernel (3D lock-free SPLIT_K)
    shrink_src, shrink_def = _inspect_triton_kernel(LF._sm120_lora_shrink_kernel)
    assert shrink_def.name == "_sm120_lora_shrink_kernel"
    _assert_triton_36_rules(
        shrink_src,
        shrink_def,
        expected_constexpr={"NUM_SLICES", "SPLIT_K", "BLOCK_M", "BLOCK_R", "BLOCK_K"},
        scalar_param_names={
            "x_sm",
            "partial_sk",
            "partial_ss",
            "partial_sm",
            "a0_s0",
            "a0_sr",
            "a1_s0",
            "a1_sr",
            "a2_s0",
            "a2_sr",
            "a3_s0",
            "a3_sr",
            "token_lora_s0",
            "M",
            "K",
            "R",
            "num_loras",
            "k_per_split",
        },
        min_dot_count=2,  # Fast path 2 + mixed path
    )
    assert "if k_start >= K:" in shrink_src

    # Stage 2: expand kernel (with fused SPLIT_K reduction + scaling)
    expand_src, expand_def = _inspect_triton_kernel(LF._sm120_lora_expand_kernel)
    assert expand_def.name == "_sm120_lora_expand_kernel"
    _assert_triton_36_rules(
        expand_src,
        expand_def,
        expected_constexpr={
            "NUM_SLICES",
            "SPLIT_K",
            "BLOCK_M",
            "BLOCK_N",
            "BLOCK_R",
            "ADD_INPUTS",
        },
        scalar_param_names={
            "partial_sk",
            "partial_ss",
            "partial_sm",
            "y_sm",
            "b0_s0",
            "b0_sn",
            "b1_s0",
            "b1_sn",
            "b2_s0",
            "b2_sn",
            "b3_s0",
            "b3_sn",
            "n0",
            "n1",
            "n2",
            "n3",
            "off0",
            "off1",
            "off2",
            "off3",
            "token_lora_s0",
            "M",
            "R",
            "num_loras",
            "scale",
        },
        min_dot_count=2,  # Fast path 2 + mixed path
    )
    assert "if n_start >= cur_n:" in expand_src
    assert "if ADD_INPUTS:" in expand_src
    assert "tl.static_range(SPLIT_K)" in expand_src

    # Launcher: MUST use torch.empty for partial (ZERO FillFunctor<float>, NO torch.zeros)
    # and stay well within SM120's 99 KB shared memory budget.
    launcher_src = inspect.getsource(LF._launch_sm120_lora_fused_triton)
    assert "torch.empty(" in launcher_src
    assert "torch.zeros(" not in launcher_src
    assert "SPLIT_K=split_k" in launcher_src
    assert "num_warps=4" in launcher_src
    assert "num_stages=2" in launcher_src

    # SMEM sanity check for SM120 (99 KB limit), even at worst-case BLOCK_R=64, num_stages=2:
    # Shrink per-stage: (BLOCK_M * BLOCK_K + BLOCK_R * BLOCK_K) * 2 bytes
    shrink_smem_r64 = 2 * (LF.BLOCK_M * LF.BLOCK_K + 64 * LF.BLOCK_K) * 2
    expand_smem_r64 = 2 * (LF.BLOCK_M * 64 + LF.BLOCK_N * 64) * 2
    assert shrink_smem_r64 <= 99 * 1024
    assert expand_smem_r64 <= 99 * 1024


def test_custom_op_schema_and_cuda_graph_fake_impl(monkeypatch):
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
    assert "Tensor token_lora_indices" in rec["schema"]
    # Fake impl for Dynamo / CUDA graph tracing returns None and does not touch args
    assert rec["fake_impl"](*[None] * 13) is None

    # Idempotent second call does not re-register
    op2 = LF._ensure_custom_op()
    assert op2 is op
    assert len(registered) == 1


# ===========================================================================
# 3. Exact 2-stage parity across shapes, ranks, slices, dtypes, and patterns
# ===========================================================================
@pytest.mark.parametrize("pattern", ["uniform", "all_inactive", "mixed_2", "mixed_3", "mixed_4"])
@pytest.mark.parametrize("m", [1, 4, 15, 16, 17, 64])
@pytest.mark.parametrize("add_inputs", [True, False])
def test_2stage_patterns_and_m_sweep_with_dot_counts(pattern, m, add_inputs):
    torch.manual_seed(100 + m)
    num_loras = 4
    k = 140  # non-multiple of BLOCK_K=128
    r = 24
    slices = (20, 40, 130)  # heterogeneous, non-multiple of BLOCK_N=128
    total_n = sum(slices)
    dtype = torch.bfloat16
    scale = 0.75

    if pattern == "uniform":
        token_lora_ids = [2] * m
    elif pattern == "all_inactive":
        token_lora_ids = [-1] * m
    elif pattern == "mixed_2":
        token_lora_ids = [([0, 3][i % 2]) if m >= 2 else 0 for i in range(m)]
    elif pattern == "mixed_3":
        token_lora_ids = [([2, -1, 0, 1][i % 4]) for i in range(m)]
    else:  # mixed_4
        token_lora_ids = [([3, 1, 0, 2, -1][i % 5]) for i in range(m)]

    x = torch.randn(m, k, dtype=dtype)
    y_init = torch.randn(m, total_n, dtype=dtype) if add_inputs else torch.full((m, total_n), 9.5, dtype=dtype)
    a_stacked, b_stacked = _make_lora_weights(num_loras, r, k, slices, dtype, extra_b_rows=3)
    tok_lora, _ = _make_token_lora_tensor(token_lora_ids, dtype=torch.int64, pad_len=m + 10)

    y_ref = y_init.clone()
    LF._lora_fused_reference(
        y_ref, x, a_stacked, b_stacked, scale, slices, tok_lora, add_inputs=add_inputs
    )

    y_sim = y_init.clone()
    stats = _simulate_2stage_triton_tiles(
        y_sim, x, a_stacked, b_stacked, scale, slices, tok_lora, add_inputs=add_inputs
    )

    y_naive = _naive_per_token_oracle(
        y_init, x, a_stacked, b_stacked, scale, slices, token_lora_ids, add_inputs=add_inputs
    )

    rtol, atol = _tol_for(dtype)
    torch.testing.assert_close(y_ref, y_naive, rtol=rtol, atol=atol)
    torch.testing.assert_close(y_sim, y_naive, rtol=rtol, atol=atol)

    # Verify inactive rows specifically (bitwise untouched if add_inputs, exact 0 if not)
    inactive = [i for i, lid in enumerate(token_lora_ids) if lid < 0]
    if inactive:
        if add_inputs:
            assert torch.equal(y_ref[inactive], y_init[inactive])
            assert torch.equal(y_sim[inactive], y_init[inactive])
        else:
            assert torch.equal(y_ref[inactive], torch.zeros_like(y_ref[inactive]))
            assert torch.equal(y_sim[inactive], torch.zeros_like(y_sim[inactive]))

    # Verify fast-path engagement & dot counts!
    m_tiles = LF.cdiv(m, LF.BLOCK_M)
    if pattern == "all_inactive":
        assert stats["shrink_dots"] == 0
        assert stats["expand_dots"] == 0
        assert stats["shrink_fast1_inactive"] == m_tiles * len(slices)
    elif pattern == "uniform":
        assert stats["shrink_fast2_uniform"] == m_tiles * len(slices)
        assert stats["shrink_dots"] == m_tiles * len(slices)
        assert stats["shrink_mixed_tiles"] == 0
        assert stats["expand_mixed_tiles"] == 0


@pytest.mark.parametrize("r", [1, 8, 16, 32])
@pytest.mark.parametrize("y_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("x_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("add_inputs", [True, False])
def test_rank_and_y_dtype_matrix(r, y_dtype, x_dtype, add_inputs):
    if x_dtype == torch.float16 and y_dtype == torch.bfloat16:
        # Cross half-precision (x=fp16, y=bf16) is intentionally rejected; test (fp16, fp16) instead
        y_dtype = torch.float16
    torch.manual_seed(7 + r)
    num_loras = 4
    m, k = 19, 96
    slices = (32, 64)
    total_n = sum(slices)
    token_lora_ids = [1, -1, 0, 3, 2, 1, -1, 0, 2, 3, 1, 0, -1, 2, 3, 0, 2, 2, 2]

    x = torch.randn(m, k, dtype=x_dtype)
    y_init = torch.randn(m, total_n, dtype=y_dtype) if add_inputs else torch.full((m, total_n), -4.25, dtype=y_dtype)
    a_stacked, b_stacked = _make_lora_weights(num_loras, r, k, slices, x_dtype)
    tok_lora, _ = _make_token_lora_tensor(token_lora_ids, dtype=torch.int32)

    ok, reason = LF._validate_fused_inputs(
        y_init, x, a_stacked, b_stacked, slices, 0, tok_lora, LF.DEFAULT_MAX_R
    )
    assert ok, f"expected eligible for x={x_dtype}, y={y_dtype}, r={r}: {reason}"

    y_ref = y_init.clone()
    LF._lora_fused_reference(
        y_ref, x, a_stacked, b_stacked, 1.25, slices, tok_lora, add_inputs=add_inputs
    )
    y_sim = y_init.clone()
    _simulate_2stage_triton_tiles(
        y_sim, x, a_stacked, b_stacked, 1.25, slices, tok_lora, add_inputs=add_inputs
    )
    y_naive = _naive_per_token_oracle(
        y_init, x, a_stacked, b_stacked, 1.25, slices, token_lora_ids, add_inputs=add_inputs
    )
    rtol_x, atol_x = _tol_for(x_dtype)
    rtol_y, atol_y = _tol_for(y_dtype)
    # Stage 2 casts mid (fp32) to x_dtype before mid @ B.T, so when y is fp32
    # with half-precision x/A/B, rounding is bounded by x_dtype precision.
    rtol = max(rtol_x, rtol_y) if x_dtype != torch.float16 or y_dtype != torch.float32 else 1e-2
    atol = max(atol_x, atol_y) if x_dtype != torch.float16 or y_dtype != torch.float32 else 1e-2
    torch.testing.assert_close(y_ref, y_naive, rtol=rtol, atol=atol)
    torch.testing.assert_close(y_sim, y_naive, rtol=rtol, atol=atol)


@pytest.mark.parametrize(
    "output_slices",
    [
        (128,),                         # 1-slice
        (20, 40),                       # 2-slice non-multiple
        (128, 64, 64),                  # 3-slice
        (3072, 9216, 4608, 1536),       # 4-slice exact MistralLarge5 wqkv_gate!
    ],
)
@pytest.mark.parametrize("y_dtype", [torch.bfloat16, torch.float32])
def test_all_slice_counts_including_ml5_wqkv_gate(output_slices, y_dtype):
    torch.manual_seed(314)
    num_loras = 4
    r = 32
    k = 64
    m = 17  # crosses 16-row tile boundary (tile 0 mixed, tile 1 single row)
    token_lora_ids = [0, 1, -1, 2, 3, 0, 1, 2, 3, -1, 0, 0, 1, 1, 2, 3, 2]
    total_n = sum(output_slices)

    x = torch.randn(m, k, dtype=torch.bfloat16)
    y_init = torch.randn(m, total_n, dtype=y_dtype)
    a_stacked, b_stacked = _make_lora_weights(num_loras, r, k, output_slices, torch.bfloat16)
    tok_lora, _ = _make_token_lora_tensor(token_lora_ids, dtype=torch.int64)

    ok, reason = LF._validate_fused_inputs(
        y_init, x, a_stacked, b_stacked, output_slices, 0, tok_lora, LF.DEFAULT_MAX_R
    )
    assert ok, reason

    y_ref = y_init.clone()
    LF._lora_fused_reference(
        y_ref, x, a_stacked, b_stacked, 0.5, output_slices, tok_lora, add_inputs=True
    )
    y_naive = _naive_per_token_oracle(
        y_init, x, a_stacked, b_stacked, 0.5, output_slices, token_lora_ids, add_inputs=True
    )
    rtol, atol = _tol_for(y_dtype)
    torch.testing.assert_close(y_ref, y_naive, rtol=rtol, atol=atol)

    # Also verify exact Stage 2 early-N exit count on ML5 wqkv_gate
    if output_slices == (3072, 9216, 4608, 1536):
        y_sim = y_init.clone()
        stats = _simulate_2stage_triton_tiles(
            y_sim, x, a_stacked, b_stacked, 0.5, output_slices, tok_lora, add_inputs=True
        )
        torch.testing.assert_close(y_sim, y_naive, rtol=rtol, atol=atol)
        # Per m-tile: slice 0 has 72-24=48 skipped, slice 1 has 0, slice 2 has 72-36=36, slice 3 has 72-12=60
        assert stats["expand_early_n_exit"] == LF.cdiv(m, LF.BLOCK_M) * (48 + 0 + 36 + 60)


def test_out_of_range_lora_ids_clamped_to_inactive():
    """lora_id >= num_loras, negative < -1, and int64 wraparound >= 2^32 clamp to -1."""
    torch.manual_seed(99)
    num_loras = 3
    m, k, r = 8, 64, 16
    slices = (32, 48)
    total_n = sum(slices)
    # Includes valid (0, 2), -1, -7, num_loras (3), num_loras+10 (13), and 1<<32 (wraparound test!)
    token_lora_ids = [0, 3, -1, 1 << 32, 2, -7, 13, (1 << 33) + 1]

    x = torch.randn(m, k, dtype=torch.bfloat16)
    a_stacked, b_stacked = _make_lora_weights(num_loras, r, k, slices, torch.bfloat16)
    tok_lora, _ = _make_token_lora_tensor(token_lora_ids, dtype=torch.int64)

    for add_inputs in (True, False):
        y_init = torch.full((m, total_n), 6.25, dtype=torch.float32)
        y_ref = y_init.clone()
        LF._lora_fused_reference(
            y_ref, x, a_stacked, b_stacked, 1.0, slices, tok_lora, add_inputs=add_inputs
        )
        y_sim = y_init.clone()
        _simulate_2stage_triton_tiles(
            y_sim, x, a_stacked, b_stacked, 1.0, slices, tok_lora, add_inputs=add_inputs
        )
        y_naive = _naive_per_token_oracle(
            y_init, x, a_stacked, b_stacked, 1.0, slices, token_lora_ids, add_inputs=add_inputs
        )
        torch.testing.assert_close(y_ref, y_naive, rtol=2e-5, atol=2e-5)
        torch.testing.assert_close(y_sim, y_naive, rtol=2e-5, atol=2e-5)

        oob_rows = [1, 2, 3, 5, 6, 7]
        if add_inputs:
            assert torch.equal(y_ref[oob_rows], y_init[oob_rows])
            assert torch.equal(y_sim[oob_rows], y_init[oob_rows])
        else:
            assert torch.equal(y_ref[oob_rows], torch.zeros_like(y_ref[oob_rows]))
            assert torch.equal(y_sim[oob_rows], torch.zeros_like(y_sim[oob_rows]))


def test_non_contiguous_and_zero_stride_edge_cases():
    torch.manual_seed(55)
    num_loras = 3
    m, k, r = 6, 64, 16
    slices = (20, 40)
    total_n = sum(slices)
    dtype = torch.bfloat16
    token_lora_ids = [1, -1, 0, 2, 1, 0]

    # 1. Non-contiguous outer strides on x, y, A, B + strided token_lora_indices
    x_backing = torch.randn(m * 2, k + 16, dtype=dtype)
    x_nc = x_backing[::2, :k]
    assert not x_nc.is_contiguous() and x_nc.stride(1) == 1

    y_backing = torch.randn(m * 2, total_n + 24, dtype=torch.float32)
    y_nc = y_backing[::2, 4 : 4 + total_n]
    assert not y_nc.is_contiguous() and y_nc.stride(1) == 1

    a_base, b_base = _make_lora_weights(num_loras, r, k, slices, dtype)
    # Non-contiguous outer stride on A/B (sliced along rank/N/loras with unit inner stride)
    a_nc = tuple(torch.cat([a, a], dim=0)[::2] for a in a_base)
    b_nc = tuple(torch.cat([b, b], dim=0)[::2] for b in b_base)
    assert all(not a.is_contiguous() and a.stride(3) == 1 for a in a_nc)

    tok_backing = torch.full((m * 2,), 99, dtype=torch.int64)
    tok_backing[::2] = torch.tensor(token_lora_ids, dtype=torch.int64)
    tok_strided = tok_backing[::2]
    assert tok_strided.stride(0) == 2

    ok, reason = LF._validate_fused_inputs(
        y_nc, x_nc, a_nc, b_nc, slices, 0, tok_strided, LF.DEFAULT_MAX_R
    )
    assert ok, reason

    y_init = y_nc.clone()
    LF._lora_fused_reference(y_nc, x_nc, a_nc, b_nc, 1.0, slices, tok_strided, add_inputs=True)
    y_exp = _naive_per_token_oracle(y_init, x_nc, a_nc, b_nc, 1.0, slices, token_lora_ids, add_inputs=True)
    torch.testing.assert_close(y_nc, y_exp, rtol=2e-5, atol=2e-5)

    # 2. Zero-stride broadcast x, A, B, and token_lora_indices (valid!)
    x_zero_row = torch.randn(1, k, dtype=dtype).expand(m, k)
    assert x_zero_row.stride(0) == 0 and x_zero_row.stride(1) == 1
    a_zero = tuple(a[:1].expand(num_loras, 1, r, k) for a in a_base)
    b_zero = tuple(b[:1].expand(num_loras, 1, b.shape[2], r) for b in b_base)
    tok_zero = torch.tensor([1], dtype=torch.int32).expand(m)
    assert tok_zero.stride(0) == 0

    y_zero_test = torch.randn(m, total_n, dtype=dtype)
    ok, reason = LF._validate_fused_inputs(
        y_zero_test, x_zero_row, a_zero, b_zero, slices, 0, tok_zero, LF.DEFAULT_MAX_R
    )
    assert ok, reason
    y_z_init = y_zero_test.clone()
    LF._lora_fused_reference(
        y_zero_test, x_zero_row, a_zero, b_zero, 1.0, slices, tok_zero, add_inputs=True
    )
    y_z_exp = _naive_per_token_oracle(
        y_z_init, x_zero_row, a_zero, b_zero, 1.0, slices, [1] * m, add_inputs=True
    )
    torch.testing.assert_close(y_zero_test, y_z_exp, rtol=2e-3, atol=2e-3)

    # 3. Zero-stride y with M > 1 MUST be rejected (aliased output rows -> data race)
    y_aliased = torch.randn(1, total_n, dtype=dtype).expand(m, total_n)
    ok, reason = LF._validate_fused_inputs(
        y_aliased, x_nc, a_base, b_base, slices, 0, tok_strided, LF.DEFAULT_MAX_R
    )
    assert not ok and "zero row stride" in reason

    # 4. Zero-stride y with M == 1 IS valid (single row, no aliasing)
    y_m1 = torch.randn(1, total_n, dtype=dtype).expand(1, total_n)
    ok, reason = LF._validate_fused_inputs(
        y_m1, x_nc[:1], a_base, b_base, slices, 0, tok_zero[:1], LF.DEFAULT_MAX_R
    )
    assert ok, reason

    # 5. Non-unit inner stride on y MUST be rejected
    y_col_major = torch.randn(total_n, m, dtype=dtype).t()
    ok, reason = LF._validate_fused_inputs(
        y_col_major, x_nc, a_base, b_base, slices, 0, tok_strided, LF.DEFAULT_MAX_R
    )
    assert not ok and "inner stride" in reason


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
    y_init = torch.randn(m, total_y_cols, dtype=torch.float32)
    a_stacked, b_stacked = _make_lora_weights(num_loras, max_rank, k, output_slices, dtype)
    tok_lora, _ = _make_token_lora_tensor(token_lora_ids)

    for add_inputs in (True, False):
        y_got = y_init.clone()
        LF._lora_fused_reference(
            y_got,
            x,
            a_stacked,
            b_stacked,
            scale,
            output_slices,
            tok_lora,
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
        torch.testing.assert_close(y_got, y_exp, rtol=2e-5, atol=2e-5)
        assert torch.equal(y_got[:, :offset_start], y_init[:, :offset_start])
        assert torch.equal(
            y_got[:, offset_start + sum(output_slices) :],
            y_init[:, offset_start + sum(output_slices) :],
        )


# ===========================================================================
# 4. Wrapped PunicaWrapperGPU dispatch, fp32 y support, and fallbacks
# ===========================================================================
@pytest.mark.parametrize("meta_layout", ["property", "private_attr", "token_mapping_meta"])
def test_wrapped_punica_dispatch_and_fallbacks(monkeypatch, capsys, meta_layout):
    torch.manual_seed(123)
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setenv(LF.MAX_M_ENV, "16")
    monkeypatch.setenv(LF.MAX_R_ENV, "32")
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))

    orig_calls: list[dict[str, Any]] = []
    mod = _make_mock_punica_module(
        meta_layout=meta_layout,
        record_orig_calls=orig_calls,
    )
    assert LF.apply(mod) is True
    wrapped_fn = mod.PunicaWrapperGPU.add_lora_linear
    assert LF.apply(mod) is True
    assert mod.PunicaWrapperGPU.add_lora_linear is wrapped_fn

    dtype = torch.bfloat16
    num_loras = 3
    k = 64
    slices = (20, 40, 32)
    total_n = sum(slices)
    a_ok, b_ok = _make_lora_weights(num_loras, 16, k, slices, dtype)

    # --- Case A: M <= max_m (12 <= 16), bf16 y -> handled by 2-stage path ---
    tok_lids = [0, -1, 2, 1, 0, -1, 2, 0, 1, -1, 2, 1]
    meta = _make_token_lora_tensor(tok_lids, pad_len=32)
    punica = mod.PunicaWrapperGPU(meta)

    x = torch.randn(len(tok_lids), k, dtype=dtype)
    y_init = torch.randn(len(tok_lids), total_n, dtype=dtype)
    y_got = y_init.clone()
    punica.add_lora_linear(y_got, x, a_ok, b_ok, 1.5, slices)
    assert len(orig_calls) == 0
    y_exp = _naive_per_token_oracle(y_init, x, a_ok, b_ok, 1.5, slices, tok_lids)
    torch.testing.assert_close(y_got, y_exp, rtol=2e-3, atol=2e-3)

    # --- Case A2: y.dtype == torch.float32 with x=bf16 -> NO fallback! ---
    y_fp32_init = torch.randn(len(tok_lids), total_n, dtype=torch.float32)
    y_fp32 = y_fp32_init.clone()
    punica.add_lora_linear(y_fp32, x, a_ok, b_ok, 1.5, slices)
    assert len(orig_calls) == 0
    y_fp32_exp = _naive_per_token_oracle(y_fp32_init, x, a_ok, b_ok, 1.5, slices, tok_lids)
    torch.testing.assert_close(y_fp32, y_fp32_exp, rtol=2e-5, atol=2e-5)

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
    torch.testing.assert_close(y_dirty, y_exp_no_add, rtol=2e-3, atol=2e-3)

    # --- Case C: no_lora_flag_cpu=True -> fast no-op (add_inputs=True) / zero (False) ---
    punica_nolora = mod.PunicaWrapperGPU(_make_token_lora_tensor([-1] * 8))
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
    capsys.readouterr()
    tok_lids_big = [i % num_loras for i in range(20)]
    punica_big = mod.PunicaWrapperGPU(_make_token_lora_tensor(tok_lids_big))
    x_big = torch.randn(20, k, dtype=dtype)
    y_big_init = torch.randn(20, total_n, dtype=dtype)
    y_big = y_big_init.clone()
    punica_big.add_lora_linear(y_big, x_big, a_ok, b_ok, 1.0, slices)
    assert len(orig_calls) == 1
    assert orig_calls[-1]["m"] == 20
    assert "fallback" not in capsys.readouterr().err
    torch.testing.assert_close(
        y_big,
        _naive_per_token_oracle(y_big_init, x_big, a_ok, b_ok, 1.0, slices, tok_lids_big),
        rtol=2e-3,
        atol=2e-3,
    )

    # --- Case F: R > max_r (40 > 32) at M <= max_m -> logs ONCE and delegates ---
    a_big_r, b_big_r = _make_lora_weights(num_loras, 40, k, slices, dtype)
    y_r = y_init.clone()
    punica.add_lora_linear(y_r, x, a_big_r, b_big_r, 1.0, slices)
    assert len(orig_calls) == 2
    err1 = capsys.readouterr().err
    assert "fallback to original add_lora_linear" in err1

    # Second unexpected fallback (fp32 x dtype) delegates silently (logged once)
    a_f32, b_f32 = _make_lora_weights(num_loras, 16, k, slices, torch.float32)
    punica.add_lora_linear(y_init.float(), x.float(), a_f32, b_f32, 1.0, slices)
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


def test_wrapped_punica_fully_sharded_is_inert_and_logs_once(monkeypatch, capsys):
    """lora_fully_sharded=true bypasses add_lora_linear in vLLM; the wrapper
    must delegate to the original and log INERT exactly once."""
    torch.manual_seed(7)
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))

    orig_calls: list[dict[str, Any]] = []
    mod = _make_mock_punica_module(record_orig_calls=orig_calls)
    assert LF.apply(mod) is True

    dtype = torch.bfloat16
    slices = (20, 40)
    total_n = sum(slices)
    a_ok, b_ok = _make_lora_weights(3, 16, 64, slices, dtype)
    tok_lids = [0, -1, 2, 1, 0, -1, 2, 0]
    punica = mod.PunicaWrapperGPU(_make_token_lora_tensor(tok_lids))
    punica.lora_config = types.SimpleNamespace(fully_sharded_loras=True)

    x = torch.randn(len(tok_lids), 64, dtype=dtype)
    y_init = torch.randn(len(tok_lids), total_n, dtype=dtype)
    y1 = y_init.clone()
    punica.add_lora_linear(y1, x, a_ok, b_ok, 1.5, slices)
    assert len(orig_calls) == 1
    err1 = capsys.readouterr().err
    assert "INERT under lora_fully_sharded=true" in err1
    torch.testing.assert_close(
        y1,
        _naive_per_token_oracle(y_init, x, a_ok, b_ok, 1.5, slices, tok_lids),
        rtol=2e-3,
        atol=2e-3,
    )

    # Second call still delegates but does not re-log.
    y2 = y_init.clone()
    punica.add_lora_linear(y2, x, a_ok, b_ok, 1.5, slices)
    assert len(orig_calls) == 2
    assert "INERT under lora_fully_sharded=true" not in capsys.readouterr().err

    # fully_sharded_loras=False still takes the fused path (no orig call).
    punica.lora_config = types.SimpleNamespace(fully_sharded_loras=False)
    y3 = y_init.clone()
    punica.add_lora_linear(y3, x, a_ok, b_ok, 1.5, slices)
    assert len(orig_calls) == 2
    torch.testing.assert_close(
        y3,
        _naive_per_token_oracle(y_init, x, a_ok, b_ok, 1.5, slices, tok_lids),
        rtol=2e-3,
        atol=2e-3,
    )


# ===========================================================================
# 5. Post-import hook installation, firing on import, and idempotency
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

    assert LF.install_post_import_hook() is True
    assert mod.PunicaWrapperGPU.add_lora_linear is wrapped


def test_install_post_import_hook_fires_on_deferred_import(monkeypatch):
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))

    monkeypatch.delitem(sys.modules, LF.TARGET_MODULE, raising=False)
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

    assert LF.install_post_import_hook() is True
    assert LF.install_post_import_hook() is True
    finders = [
        f
        for f in sys.meta_path
        if isinstance(f, LF._PostImportFinder) and f.target == dummy_target
    ]
    assert len(finders) == 1
    assert sys.meta_path[0] is finders[0]

    imported = importlib.import_module(dummy_target)
    assert getattr(imported.PunicaWrapperGPU, "_suffix_sm120_lora_fused_patched", False) is True
    assert not any(
        isinstance(f, LF._PostImportFinder) and f.target == dummy_target
        for f in sys.meta_path
    )


# ===========================================================================
# 6. Lock-free SPLIT_K (1, 4, 8, 16), high-M (80..256), 8-LoRA mixed tiles,
#    and end-to-end fake-Triton launcher tests on macOS CPU
# ===========================================================================
@pytest.mark.parametrize("split_k", [1, 4, 8, 16])
@pytest.mark.parametrize("k", [37, 513, 1000, 3072])
@pytest.mark.parametrize("pattern", ["uniform", "all_inactive", "mixed_8_with_inactive"])
@pytest.mark.parametrize("add_inputs", [True, False])
def test_split_k_all_values_aligned_and_non_aligned_k(split_k, k, pattern, add_inputs):
    """Verify exact numerical parity & zero NaN leakage across all SPLIT_K in (1, 4, 8, 16),
    including non-aligned K that produces empty tail splits (k_start >= K) and
    tiles with 8 distinct active LoRAs + inactive (-1) rows."""
    torch.manual_seed(400 + split_k * 17 + k)
    num_loras = 8
    m = 19  # 2 M-tiles (16 + 3)
    r = 16
    slices = (32, 70)
    total_n = sum(slices)
    dtype = torch.bfloat16
    scale = 0.625

    if pattern == "uniform":
        token_lora_ids = [5] * m
    elif pattern == "all_inactive":
        token_lora_ids = [-1] * m
    else:
        # Tile 0 contains all 8 distinct active LoRAs (0..7) plus -1 rows; tile 1 has mixed
        token_lora_ids = [0, 1, 2, 3, 4, 5, 6, 7, -1, 7, 5, -1, 3, 1, 0, -1, 6, -1, 2]

    x = torch.randn(m, k, dtype=dtype) * 0.25
    y_init = (
        torch.randn(m, total_n, dtype=torch.float32)
        if add_inputs
        else torch.full((m, total_n), -3.5, dtype=torch.float32)
    )
    a_stacked, b_stacked = _make_lora_weights(num_loras, r, k, slices, dtype)
    tok_lora, _ = _make_token_lora_tensor(token_lora_ids, dtype=torch.int64)

    y_sim = y_init.clone()
    stats = _simulate_2stage_triton_tiles(
        y_sim,
        x,
        a_stacked,
        b_stacked,
        scale,
        slices,
        tok_lora,
        add_inputs=add_inputs,
        split_k=split_k,
    )
    y_naive = _naive_per_token_oracle(
        y_init, x, a_stacked, b_stacked, scale, slices, token_lora_ids, add_inputs=add_inputs
    )

    # bf16 intermediate cast bounds error to bf16 precision (~1.6e-2 rtol)
    rtol, atol = _tol_for(dtype)
    torch.testing.assert_close(y_sim, y_naive, rtol=rtol, atol=atol)

    # Verify empty tail splits fired whenever the last split starts at/past K
    if split_k > 1 and (split_k - 1) * stats["k_per_split"] >= k:
        assert stats["shrink_empty_splits"] > 0
    else:
        assert stats["shrink_empty_splits"] == 0

    # Verify inactive rows stay bitwise identical (add_inputs=True) or exact 0 (False)
    inactive = [i for i, lid in enumerate(token_lora_ids) if lid < 0]
    if inactive:
        if add_inputs:
            assert torch.equal(y_sim[inactive], y_init[inactive])
        else:
            assert torch.equal(y_sim[inactive], torch.zeros_like(y_sim[inactive]))


@pytest.mark.parametrize("m", [80, 128, 160, 192, 256])
@pytest.mark.parametrize("num_slices", [1, 2, 3, 4])
@pytest.mark.parametrize("x_dtype,y_dtype", [(torch.bfloat16, torch.bfloat16), (torch.float16, torch.float16), (torch.bfloat16, torch.float32)])
def test_high_m_routing_and_parity_up_to_256(monkeypatch, m, num_slices, x_dtype, y_dtype):
    """M=80 (c=16 k=4), 128, 160 (c=32 k=4), 192 (c=32 k=5), 256 all route through
    the 2-stage kernel under DEFAULT_MAX_M=256 with zero fallback to orig Punica."""
    torch.manual_seed(900 + m + num_slices)
    monkeypatch.setenv(LF.GATE_ENV, "1")
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))

    orig_calls: list[dict[str, Any]] = []
    mod = _make_mock_punica_module(meta_layout="property", record_orig_calls=orig_calls)
    assert LF.apply(mod) is True

    num_loras = 8
    k = 1024  # triggers SPLIT_K in (4, 8, 16) depending on M & num_slices
    r = 16
    slices = tuple(48 + 16 * s for s in range(num_slices))
    total_n = sum(slices)

    # Mix all 8 active LoRAs + inactive (-1) rows across all M-tiles
    token_lora_ids = [(-1 if (i % 9 == 8) else (i % num_loras)) for i in range(m)]
    x = torch.randn(m, k, dtype=x_dtype) * 0.25
    y_init = torch.randn(m, total_n, dtype=y_dtype)
    a_stacked, b_stacked = _make_lora_weights(num_loras, r, k, slices, x_dtype)
    meta = _make_token_lora_tensor(token_lora_ids, dtype=torch.int64, pad_len=m + 8)
    punica = mod.PunicaWrapperGPU(meta)

    y_got = y_init.clone()
    punica.add_lora_linear(y_got, x, a_stacked, b_stacked, 0.5, slices)
    assert len(orig_calls) == 0, f"M={m} <= DEFAULT_MAX_M=256 must NOT fall back to orig"

    y_sim = y_init.clone()
    stats = _simulate_2stage_triton_tiles(
        y_sim, x, a_stacked, b_stacked, 0.5, slices, meta[0], add_inputs=True
    )
    assert stats["split_k"] in LF.SUPPORTED_SPLIT_K
    assert stats["split_k"] == LF.compute_split_k(m, k, num_slices)

    y_naive = _naive_per_token_oracle(
        y_init, x, a_stacked, b_stacked, 0.5, slices, token_lora_ids, add_inputs=True
    )
    rtol = max(_tol_for(x_dtype)[0], _tol_for(y_dtype)[0])
    atol = max(_tol_for(x_dtype)[1], _tol_for(y_dtype)[1])
    torch.testing.assert_close(y_got, y_naive, rtol=rtol, atol=atol)
    torch.testing.assert_close(y_sim, y_naive, rtol=rtol, atol=atol)

    # M = 257 (> DEFAULT_MAX_M=256) delegates cleanly to orig
    if m == 256 and num_slices == 1 and x_dtype == torch.bfloat16 and y_dtype == torch.bfloat16:
        tok_257 = [i % num_loras for i in range(257)]
        punica_257 = mod.PunicaWrapperGPU(_make_token_lora_tensor(tok_257))
        x257 = torch.randn(257, k, dtype=x_dtype)
        y257 = torch.randn(257, total_n, dtype=y_dtype)
        punica_257.add_lora_linear(y257, x257, a_stacked, b_stacked, 0.5, slices)
        assert len(orig_calls) == 1
        assert orig_calls[0]["m"] == 257


@pytest.mark.parametrize(
    "m,k,slices,expected_split_k,add_inputs,capturing",
    [
        # Wave-3 exact Nemochonk shape: M=64, K=3072, 4 slices -> SPLIT_K=16, 256 CTAs!
        (64, 3072, (64, 128, 96, 48), 16, True, False),
        # c=32 k=4 (M=160), K=3072, 4 slices -> SPLIT_K=8, 320 CTAs
        (160, 3072, (64, 96, 64, 32), 8, True, False),
        # M=256, K=3072, 4 slices -> SPLIT_K=4, 256 CTAs
        (256, 3072, (32, 64, 32, 32), 4, False, False),
        # Small non-aligned K -> SPLIT_K=1
        (19, 200, (40, 70), 1, True, False),
        # Non-aligned K with SPLIT_K=4 and empty tail split + CUDA graph capture mode
        (32, 513, (64, 48), 4, True, True),
    ],
)
def test_fake_triton_launcher_end_to_end_cpu(
    monkeypatch, m, k, slices, expected_split_k, add_inputs, capturing
):
    """Execute the real ``_launch_sm120_lora_fused_triton`` on CPU via fake Triton
    grid launchers, verifying 3D shrink_grid, NaN-poisoned torch.empty partial buffer,
    zero torch.zeros calls, exact strides/constexprs, and oracle numerical parity."""
    torch.manual_seed(1234 + m + k)
    num_loras = 8
    r = 16
    num_slices = len(slices)
    total_n = sum(slices)
    dtype = torch.bfloat16
    scale = 0.75

    token_lora_ids = [(-1 if (i % 7 == 0) else (i % num_loras)) for i in range(m)]
    x = torch.randn(m, k, dtype=dtype) * 0.25
    y_init = torch.randn(m, total_n, dtype=torch.float32)
    a_stacked, b_stacked = _make_lora_weights(num_loras, r, k, slices, dtype)
    tok_lora, _ = _make_token_lora_tensor(token_lora_ids, dtype=torch.int64)

    launches: list[dict[str, Any]] = []
    zeros_called = False
    orig_empty = torch.empty
    orig_zeros = torch.zeros

    def _poisoning_empty(*args, **kwargs):
        t = orig_empty(*args, **kwargs)
        if t.is_floating_point():
            t.fill_(float("nan"))
        return t

    def _forbid_zeros(*args, **kwargs):
        nonlocal zeros_called
        zeros_called = True
        return orig_zeros(*args, **kwargs)

    class _FakeShrinkKernel:
        def __getitem__(self, grid):
            def _call(
                x_t, x_sm, partial_t, p_sk, p_ss, p_sm,
                a0, a0_s0, a0_sr, a1, a1_s0, a1_sr, a2, a2_s0, a2_sr, a3, a3_s0, a3_sr,
                tok_t, tok_s0, M_arg, K_arg, R_arg, nl_arg, kps_arg,
                *, NUM_SLICES, SPLIT_K, BLOCK_M, BLOCK_R, BLOCK_K, num_warps, num_stages,
            ):
                launches.append(
                    {
                        "stage": "shrink",
                        "grid": grid,
                        "partial_shape": tuple(partial_t.shape),
                        "partial_dtype": partial_t.dtype,
                        "strides": (p_sk, p_ss, p_sm),
                        "k_per_split": kps_arg,
                        "NUM_SLICES": NUM_SLICES,
                        "SPLIT_K": SPLIT_K,
                        "BLOCK_M": BLOCK_M,
                        "BLOCK_R": BLOCK_R,
                        "BLOCK_K": BLOCK_K,
                        "num_warps": num_warps,
                        "num_stages": num_stages,
                    }
                )
                a_all = (a0, a1, a2, a3)[:NUM_SLICES]
                # Execute exact 3D SPLIT_K shrink into partial_t using its actual strides
                raw_ids = tok_t[:M_arg].to(torch.long)
                clamped = torch.where(
                    (raw_ids >= 0) & (raw_ids < nl_arg),
                    raw_ids,
                    torch.full_like(raw_ids, -1),
                )
                for pid_k in range(SPLIT_K):
                    k_start = 0 if SPLIT_K == 1 else pid_k * kps_arg
                    k_end = K_arg if SPLIT_K == 1 else min(k_start + kps_arg, K_arg)
                    for pid_s in range(NUM_SLICES):
                        if SPLIT_K > 1 and k_start >= K_arg:
                            partial_t[pid_k, pid_s].zero_()
                            continue
                        partial_t[pid_k, pid_s].zero_()
                        for lid in torch.unique(clamped).tolist():
                            if lid < 0:
                                continue
                            rows = torch.nonzero(clamped == lid, as_tuple=False).squeeze(-1)
                            a_w = a_all[pid_s][lid, 0, :R_arg, k_start:k_end].float()
                            partial_t[pid_k, pid_s, rows, :R_arg] = (
                                x_t[rows, k_start:k_end].float() @ a_w.t()
                            )
                assert not torch.isnan(partial_t).any(), "shrink left NaN in partial!"

            return _call

    class _FakeExpandKernel:
        def __getitem__(self, grid):
            def _call(
                partial_t, p_sk, p_ss, p_sm, y_t, y_sm,
                b0, b0_s0, b0_sn, b1, b1_s0, b1_sn, b2, b2_s0, b2_sn, b3, b3_s0, b3_sn,
                n0, n1, n2, n3, off0, off1, off2, off3,
                tok_t, tok_s0, M_arg, R_arg, nl_arg, scale_arg,
                *, NUM_SLICES, SPLIT_K, BLOCK_M, BLOCK_N, BLOCK_R, ADD_INPUTS, num_warps, num_stages,
            ):
                launches.append(
                    {
                        "stage": "expand",
                        "grid": grid,
                        "scale": scale_arg,
                        "NUM_SLICES": NUM_SLICES,
                        "SPLIT_K": SPLIT_K,
                        "BLOCK_M": BLOCK_M,
                        "BLOCK_N": BLOCK_N,
                        "BLOCK_R": BLOCK_R,
                        "ADD_INPUTS": ADD_INPUTS,
                        "num_warps": num_warps,
                        "num_stages": num_stages,
                    }
                )
                b_all = (b0, b1, b2, b3)[:NUM_SLICES]
                n_all = (n0, n1, n2, n3)[:NUM_SLICES]
                off_all = (off0, off1, off2, off3)[:NUM_SLICES]
                raw_ids = tok_t[:M_arg].to(torch.long)
                clamped = torch.where(
                    (raw_ids >= 0) & (raw_ids < nl_arg),
                    raw_ids,
                    torch.full_like(raw_ids, -1),
                )
                inactive = torch.nonzero(clamped < 0, as_tuple=False).squeeze(-1)
                for pid_s in range(NUM_SLICES):
                    cur_n = n_all[pid_s]
                    cur_off = off_all[pid_s]
                    if not ADD_INPUTS and inactive.numel() > 0:
                        y_t[inactive, cur_off : cur_off + cur_n] = 0
                    mid_reduced = partial_t[:, pid_s, :M_arg, :R_arg].sum(dim=0)
                    mid_scaled = (mid_reduced * float(scale_arg)).to(b_all[pid_s].dtype).float()
                    for lid in torch.unique(clamped).tolist():
                        if lid < 0:
                            continue
                        rows = torch.nonzero(clamped == lid, as_tuple=False).squeeze(-1)
                        b_w = b_all[pid_s][lid, 0, :cur_n, :R_arg].float()
                        delta = mid_scaled[rows] @ b_w.t()
                        if ADD_INPUTS:
                            prev = y_t[rows, cur_off : cur_off + cur_n].float()
                            y_t[rows, cur_off : cur_off + cur_n] = (prev + delta).to(y_t.dtype)
                        else:
                            y_t[rows, cur_off : cur_off + cur_n] = delta.to(y_t.dtype)

            return _call

    monkeypatch.setattr(LF, "_HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(LF, "_sm120_lora_shrink_kernel", _FakeShrinkKernel())
    monkeypatch.setattr(LF, "_sm120_lora_expand_kernel", _FakeExpandKernel())
    monkeypatch.setattr(torch, "empty", _poisoning_empty)
    monkeypatch.setattr(torch, "zeros", _forbid_zeros)

    y_got = y_init.clone()
    LF._launch_sm120_lora_fused_triton(
        y_got, x, a_stacked, b_stacked, scale, slices, 0, add_inputs, tok_lora
    )

    # Restore torch.zeros/empty before assertions/oracle
    monkeypatch.setattr(torch, "empty", orig_empty)
    monkeypatch.setattr(torch, "zeros", orig_zeros)

    assert zeros_called is False, "Launcher must NEVER call torch.zeros (zero FillFunctor!)"
    assert len(launches) == 2
    s_rec, e_rec = launches
    assert s_rec["stage"] == "shrink"
    assert s_rec["grid"] == (LF.cdiv(m, LF.BLOCK_M), num_slices, expected_split_k)
    assert s_rec["partial_shape"] == (expected_split_k, num_slices, m, r)
    assert s_rec["partial_dtype"] == torch.float32
    assert s_rec["SPLIT_K"] == expected_split_k
    assert s_rec["k_per_split"] == LF.compute_k_per_split(k, expected_split_k)
    assert s_rec["BLOCK_K"] == 64
    assert s_rec["num_warps"] == 4
    assert s_rec["num_stages"] == 2

    assert e_rec["stage"] == "expand"
    assert e_rec["grid"] == (LF.cdiv(m, LF.BLOCK_M), num_slices, LF.cdiv(max(slices), LF.BLOCK_N))
    assert e_rec["SPLIT_K"] == expected_split_k
    assert e_rec["scale"] == scale
    assert e_rec["ADD_INPUTS"] is add_inputs
    assert e_rec["num_warps"] == 4
    assert e_rec["num_stages"] == 2
    if capturing:
        assert LF._STATE["launch_logged"] is False

    y_naive = _naive_per_token_oracle(
        y_init, x, a_stacked, b_stacked, scale, slices, token_lora_ids, add_inputs=add_inputs
    )
    rtol, atol = _tol_for(dtype)
    torch.testing.assert_close(y_got, y_naive, rtol=rtol, atol=atol)


# ===========================================================================
# 7. LoRA-sorted tile coalescing (SUFFIX_SM120_LORA_SORTED=1)
# ===========================================================================
def _simulate_sorted_2stage_tiles(
    y: torch.Tensor,
    x: torch.Tensor,
    lora_a_stacked: tuple[torch.Tensor, ...],
    lora_b_stacked: tuple[torch.Tensor, ...],
    scale: float,
    output_slices: tuple[int, ...],
    token_lora_indices: torch.Tensor,
    sorted_token_indices: torch.Tensor,
    *,
    offset_start: int = 0,
    block_m: int = LF.BLOCK_M,
    block_n: int = LF.BLOCK_N,
    block_k: int = LF.BLOCK_K,
    split_k: int | None = None,
) -> dict[str, int]:
    """Exact CPU mirror of _sm120_lora_shrink_sorted_kernel + _sm120_lora_expand_sorted_kernel."""
    m, k = int(x.shape[0]), int(x.shape[1])
    num_slices = len(lora_a_stacked)
    num_loras = int(lora_a_stacked[0].shape[0])
    r = int(lora_a_stacked[0].shape[2])
    max_slice_n = max(int(n) for n in output_slices)

    sk = (
        LF.compute_split_k(m, k, num_slices, block_m=block_m, block_k=block_k)
        if split_k is None
        else int(split_k)
    )
    k_per_split = LF.compute_k_per_split(k, sk, block_k=block_k)
    partial = torch.full((sk, num_slices, m, r), float("nan"), dtype=torch.float32)

    stats = {
        "split_k": sk,
        "shrink_fast1_inactive": 0,
        "shrink_fast2_uniform": 0,
        "shrink_mixed_tiles": 0,
        "shrink_dots": 0,
        "expand_fast1_inactive": 0,
        "expand_fast2_uniform": 0,
        "expand_mixed_tiles": 0,
        "expand_dots": 0,
    }
    m_tiles = LF.cdiv(m, block_m)
    n_tiles = LF.cdiv(max_slice_n, block_n)

    def _tile_meta(pid_m: int):
        pos = torch.arange(pid_m * block_m, (pid_m + 1) * block_m, dtype=torch.long)
        pos_mask = pos < m
        raw_tok = torch.full((block_m,), -1, dtype=torch.int64)
        raw_tok[pos_mask] = sorted_token_indices[pos[pos_mask]].to(torch.int64)
        tok_valid = pos_mask & (raw_tok >= 0) & (raw_tok < m)
        tok_idx = torch.where(tok_valid, raw_tok, torch.zeros_like(raw_tok))
        raw_ids = torch.full((block_m,), -1, dtype=torch.int64)
        raw_ids[tok_valid] = token_lora_indices[tok_idx[tok_valid]].to(torch.int64)
        in_bounds = tok_valid & (raw_ids >= 0) & (raw_ids < num_loras)
        lora_ids = torch.where(in_bounds, raw_ids.to(torch.int32), torch.tensor(-1, dtype=torch.int32))
        return pos_mask, tok_valid, tok_idx, lora_ids

    for pid_m in range(m_tiles):
        pos_mask, tok_valid, tok_idx, lora_ids = _tile_meta(pid_m)
        min_id = int(torch.where(pos_mask, lora_ids, torch.tensor(2147483647, dtype=torch.int32)).min().item())
        max_id = int(torch.where(pos_mask, lora_ids, torch.tensor(-2147483647, dtype=torch.int32)).max().item())
        p_start = pid_m * block_m
        p_end = min(p_start + block_m, m)
        tile_rows = p_end - p_start

        for pid_s in range(num_slices):
            for pid_k in range(sk):
                k_start = 0 if sk == 1 else pid_k * k_per_split
                k_end = k if sk == 1 else min(k_start + k_per_split, k)
                if sk > 1 and k_start >= k:
                    partial[pid_k, pid_s, p_start:p_end, :] = 0.0
                    continue
                if max_id < 0:
                    stats["shrink_fast1_inactive"] += 1
                    partial[pid_k, pid_s, p_start:p_end, :] = 0.0
                elif min_id == max_id and min_id >= 0:
                    stats["shrink_fast2_uniform"] += 1
                    acc = torch.zeros((block_m, r), dtype=torch.float32)
                    for k_rel in range(0, k_end - k_start, block_k):
                        kb = k_start + k_rel
                        ke = min(kb + block_k, k_end)
                        x_tile = torch.zeros((block_m, ke - kb), dtype=x.dtype)
                        x_tile[tok_valid] = x[tok_idx[tok_valid], kb:ke]
                        a_tile = lora_a_stacked[pid_s][min_id, 0, :, kb:ke]
                        acc = acc + (x_tile.float() @ a_tile.float().t())
                    stats["shrink_dots"] += 1
                    partial[pid_k, pid_s, p_start:p_end, :] = acc[:tile_rows]
                else:
                    stats["shrink_mixed_tiles"] += 1
                    acc = torch.zeros((block_m, r), dtype=torch.float32)
                    rem = tok_valid & (lora_ids >= 0)
                    while int(rem.to(torch.int32).max().item()) > 0:
                        cur_id = int(torch.where(rem, lora_ids, torch.tensor(2147483647, dtype=torch.int32)).min().item())
                        row_match = rem & (lora_ids == cur_id)
                        dot_acc = torch.zeros((block_m, r), dtype=torch.float32)
                        for k_rel in range(0, k_end - k_start, block_k):
                            kb = k_start + k_rel
                            ke = min(kb + block_k, k_end)
                            x_tile = torch.zeros((block_m, ke - kb), dtype=x.dtype)
                            x_tile[row_match] = x[tok_idx[row_match], kb:ke]
                            a_tile = lora_a_stacked[pid_s][cur_id, 0, :, kb:ke]
                            dot_acc = dot_acc + (x_tile.float() @ a_tile.float().t())
                        stats["shrink_dots"] += 1
                        acc = torch.where(row_match[:, None], dot_acc, acc)
                        rem = rem & (lora_ids != cur_id)
                    partial[pid_k, pid_s, p_start:p_end, :] = acc[:tile_rows]

    assert not torch.isnan(partial).any(), "sorted shrink left NaN in partial!"

    slice_offs, running = [], int(offset_start)
    for n_s in output_slices:
        slice_offs.append(running)
        running += int(n_s)

    for pid_m in range(m_tiles):
        pos_mask, tok_valid, tok_idx, lora_ids = _tile_meta(pid_m)
        min_id = int(torch.where(pos_mask, lora_ids, torch.tensor(2147483647, dtype=torch.int32)).min().item())
        max_id = int(torch.where(pos_mask, lora_ids, torch.tensor(-2147483647, dtype=torch.int32)).max().item())
        p_start = pid_m * block_m
        p_end = min(p_start + block_m, m)
        tile_rows = p_end - p_start

        for pid_s in range(num_slices):
            cur_n = int(output_slices[pid_s])
            cur_off = slice_offs[pid_s]
            b_dtype = lora_b_stacked[pid_s].dtype
            for pid_n in range(n_tiles):
                n_start = pid_n * block_n
                if n_start >= cur_n:
                    continue
                n_end = min(n_start + block_n, cur_n)
                n_cols = n_end - n_start
                if max_id < 0:
                    stats["expand_fast1_inactive"] += 1
                    continue
                active_mask = (tok_valid[:tile_rows] & (lora_ids[:tile_rows] >= 0))[:, None]
                mid_acc = torch.zeros((block_m, r), dtype=torch.float32)
                for sk_i in range(sk):
                    chunk = torch.where(
                        active_mask,
                        partial[sk_i, pid_s, p_start:p_end, :],
                        torch.zeros((tile_rows, r), dtype=torch.float32),
                    )
                    mid_acc[:tile_rows] += chunk
                mid_tile = (mid_acc * float(scale)).to(b_dtype)
                if min_id == max_id and min_id >= 0:
                    stats["expand_fast2_uniform"] += 1
                    b_tile = lora_b_stacked[pid_s][min_id, 0, n_start:n_end, :]
                    delta = mid_tile.float() @ b_tile.float().t()
                    stats["expand_dots"] += 1
                else:
                    stats["expand_mixed_tiles"] += 1
                    delta = torch.zeros((block_m, n_cols), dtype=torch.float32)
                    rem = tok_valid & (lora_ids >= 0)
                    while int(rem.to(torch.int32).max().item()) > 0:
                        cur_id = int(torch.where(rem, lora_ids, torch.tensor(2147483647, dtype=torch.int32)).min().item())
                        row_match = rem & (lora_ids == cur_id)
                        b_tile = lora_b_stacked[pid_s][cur_id, 0, n_start:n_end, :]
                        cur_delta = mid_tile.float() @ b_tile.float().t()
                        stats["expand_dots"] += 1
                        delta = torch.where(row_match[:, None], cur_delta, delta)
                        rem = rem & (lora_ids != cur_id)
                write_rows = tok_valid[:tile_rows] & (lora_ids[:tile_rows] >= 0)
                if write_rows.any():
                    dst = tok_idx[:tile_rows][write_rows]
                    prev = y[dst, cur_off + n_start : cur_off + n_end].float()
                    y[dst, cur_off + n_start : cur_off + n_end] = (
                        prev + delta[:tile_rows][write_rows]
                    ).to(y.dtype)
    return stats


def test_triton_36_ast_sorted_kernels():
    shrink_src, shrink_def = _inspect_triton_kernel(LF._sm120_lora_shrink_sorted_kernel)
    assert shrink_def.name == "_sm120_lora_shrink_sorted_kernel"
    _assert_triton_36_rules(
        shrink_src,
        shrink_def,
        expected_constexpr={"NUM_SLICES", "SPLIT_K", "BLOCK_M", "BLOCK_R", "BLOCK_K"},
        scalar_param_names={
            "x_sm", "partial_sk", "partial_ss", "partial_sm",
            "a0_s0", "a0_sr", "a1_s0", "a1_sr", "a2_s0", "a2_sr", "a3_s0", "a3_sr",
            "token_lora_s0", "sorted_idx_s0", "M", "K", "R", "num_loras", "k_per_split",
        },
        min_dot_count=2,
    )
    assert "if k_start >= K:" in shrink_src

    expand_src, expand_def = _inspect_triton_kernel(LF._sm120_lora_expand_sorted_kernel)
    assert expand_def.name == "_sm120_lora_expand_sorted_kernel"
    _assert_triton_36_rules(
        expand_src,
        expand_def,
        expected_constexpr={"NUM_SLICES", "SPLIT_K", "BLOCK_M", "BLOCK_N", "BLOCK_R", "ADD_INPUTS"},
        scalar_param_names={
            "partial_sk", "partial_ss", "partial_sm", "y_sm",
            "b0_s0", "b0_sn", "b1_s0", "b1_sn", "b2_s0", "b2_sn", "b3_s0", "b3_sn",
            "n0", "n1", "n2", "n3", "off0", "off1", "off2", "off3",
            "token_lora_s0", "sorted_idx_s0", "M", "R", "num_loras", "scale",
        },
        min_dot_count=2,
    )
    assert "if n_start >= cur_n:" in expand_src


@pytest.mark.parametrize("y_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("omit_inactive_in_sorted", [False, True])
def test_sorted_tile_coalescing_parity_and_2x_dot_reduction(y_dtype, omit_inactive_in_sorted):
    """M=240 (48 reqs x 5 MTP tokens), 10 active LoRAs + base rows:
    1. Exact numerical parity vs _naive_per_token_oracle (including sentinel -1
       entries in sorted_idx when inactive rows are omitted).
    2. Proves >2.0x fewer shrink/expand Tensor-Core dot passes vs unsorted tiles."""
    torch.manual_seed(2026)
    num_loras = 10
    m = 240  # 48 reqs x 5 tokens/req (nemochonk-v8 max_num_seqs=48, k=4)
    k = 1024
    r = 32
    slices = (128, 256)
    total_n = sum(slices)
    scale = 0.5

    # Realistic 48-req MTP-4 batch: 40 active-LoRA reqs (round-robin across 10 LoRAs)
    # + 8 base-model (-1) reqs interleaved every 6th request.
    token_lora_ids: list[int] = []
    for req in range(48):
        lid = -1 if req % 6 == 5 else (req % num_loras)
        token_lora_ids.extend([lid] * 5)

    x = torch.randn(m, k, dtype=torch.bfloat16) * 0.2
    y_init = torch.randn(m, total_n, dtype=y_dtype)
    a_stacked, b_stacked = _make_lora_weights(num_loras, r, k, slices, torch.bfloat16)
    tok_lora = torch.tensor(token_lora_ids, dtype=torch.int32)

    if omit_inactive_in_sorted:
        active_order = [i for _, i in sorted((lid, i) for i, lid in enumerate(token_lora_ids) if lid >= 0)]
        sorted_idx = torch.tensor(
            active_order + [-1] * (m - len(active_order)), dtype=torch.int32
        )
    else:
        sorted_idx = torch.argsort(tok_lora, stable=True).to(torch.int32)

    y_unsorted = y_init.clone()
    st_unsorted = _simulate_2stage_triton_tiles(
        y_unsorted, x, a_stacked, b_stacked, scale, slices, tok_lora, add_inputs=True
    )
    y_sorted = y_init.clone()
    st_sorted = _simulate_sorted_2stage_tiles(
        y_sorted, x, a_stacked, b_stacked, scale, slices, tok_lora, sorted_idx
    )
    y_naive = _naive_per_token_oracle(
        y_init, x, a_stacked, b_stacked, scale, slices, token_lora_ids, add_inputs=True
    )

    rtol, atol = _tol_for(torch.bfloat16)
    torch.testing.assert_close(y_sorted, y_naive, rtol=rtol, atol=atol)
    torch.testing.assert_close(y_sorted, y_unsorted, rtol=rtol, atol=atol)

    # Inactive rows must stay bitwise identical to y_init
    inactive = [i for i, lid in enumerate(token_lora_ids) if lid < 0]
    assert torch.equal(y_sorted[inactive], y_init[inactive])

    # Sorted tiles cut mixed-LoRA dot passes by >= 2.0x and enable pure-skip + uniform tiles!
    assert st_unsorted["shrink_dots"] >= 2 * st_sorted["shrink_dots"], (
        f"expected >=2x shrink dot reduction: unsorted={st_unsorted}, sorted={st_sorted}"
    )
    assert st_unsorted["expand_dots"] >= 2 * st_sorted["expand_dots"], (
        f"expected >=2x expand dot reduction: unsorted={st_unsorted}, sorted={st_sorted}"
    )
    assert st_sorted["shrink_fast1_inactive"] > 0
    assert st_sorted["shrink_fast2_uniform"] > st_unsorted["shrink_fast2_uniform"]


def test_sorted_gate_fail_closed_custom_op_and_launcher(monkeypatch, capsys):
    # Gate off by default; requires SUFFIX_SM120_LORA_FUSED=1 too.
    assert LF.is_sorted_enabled() is False
    monkeypatch.setenv(LF.SORTED_ENV, "1")
    assert LF.is_sorted_enabled() is False
    monkeypatch.setenv(LF.GATE_ENV, "1")
    assert LF.is_sorted_enabled() is True

    # Register sorted custom op (14-arg schema, fake impl returns None).
    registered: list[dict[str, Any]] = []

    def _fake_reg(*, op_name, op_func, mutates_args=None, fake_impl=None, **_kw):
        schema = torch.library.infer_schema(op_func, mutates_args=mutates_args or ())
        registered.append({"op_name": op_name, "schema": schema, "fake_impl": fake_impl})
        monkeypatch.setattr(getattr(torch.ops, "vllm"), op_name, op_func, raising=False)

    fake_utils = types.ModuleType("vllm.utils.torch_utils")
    fake_utils.direct_register_custom_op = _fake_reg
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", fake_utils)

    sop = LF._ensure_sorted_custom_op()
    assert sop is not None
    assert registered[0]["op_name"] == LF.OP_NAME_SORTED
    assert "Tensor sorted_token_indices" in registered[0]["schema"]
    assert registered[0]["fake_impl"](*[None] * 14) is None

    # Fail-closed when token_indices_sorted_by_lora_ids is missing on PunicaWrapperGPU.
    monkeypatch.setattr(LF, "_device_capability", lambda: (12, 0))
    mod = _make_mock_punica_module(meta_layout="token_mapping_meta")
    assert LF.apply(mod) is True
    assert "sorted=on" in capsys.readouterr().err

    a_ok, b_ok = _make_lora_weights(4, 16, 64, (32, 32), torch.bfloat16)
    tok_lids = [2, 0, -1, 3, 1, 2, 0, 1]
    tok_t, no_lora = _make_token_lora_tensor(tok_lids)
    punica = mod.PunicaWrapperGPU((tok_t, no_lora))
    x = torch.randn(len(tok_lids), 64, dtype=torch.bfloat16)
    y = torch.randn(len(tok_lids), 64, dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="token_indices_sorted_by_lora_ids"):
        punica.add_lora_linear(y.clone(), x, a_ok, b_ok, 1.0, (32, 32))

    # Attach sorted indices -> succeeds and matches exact oracle.
    sorted_t = torch.argsort(tok_t[: len(tok_lids)], stable=True).to(torch.int32)
    punica.token_mapping_meta.token_indices_sorted_by_lora_ids = sorted_t
    y_got = y.clone()
    punica.add_lora_linear(y_got, x, a_ok, b_ok, 1.0, (32, 32))
    y_exp = _naive_per_token_oracle(y, x, a_ok, b_ok, 1.0, (32, 32), tok_lids)
    torch.testing.assert_close(y_got, y_exp, rtol=2e-3, atol=2e-3)

    # Verify launcher routes add_inputs=True to sorted kernels and add_inputs=False to unsorted.
    called: list[str] = []

    class _TagKernel:
        def __init__(self, tag):
            self.tag = tag

        def __getitem__(self, grid):
            return lambda *a, **kw: called.append(self.tag)

    monkeypatch.setattr(LF, "_HAS_TRITON", True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (12, 0))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(LF, "_sm120_lora_shrink_sorted_kernel", _TagKernel("shrink_sorted"))
    monkeypatch.setattr(LF, "_sm120_lora_expand_sorted_kernel", _TagKernel("expand_sorted"))
    monkeypatch.setattr(LF, "_sm120_lora_shrink_kernel", _TagKernel("shrink_unsorted"))
    monkeypatch.setattr(LF, "_sm120_lora_expand_kernel", _TagKernel("expand_unsorted"))

    LF._launch_sm120_lora_fused_triton(
        y.clone(), x, a_ok, b_ok, 1.0, (32, 32), 0, True, tok_t, sorted_token_indices=sorted_t
    )
    LF._launch_sm120_lora_fused_triton(
        y.clone(), x, a_ok, b_ok, 1.0, (32, 32), 0, False, tok_t, sorted_token_indices=sorted_t
    )
    assert called == ["shrink_sorted", "expand_sorted", "shrink_unsorted", "expand_unsorted"]

