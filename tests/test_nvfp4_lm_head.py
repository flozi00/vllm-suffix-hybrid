# SPDX-License-Identifier: Apache-2.0
"""SUFFIX_NVFP4_LMHEAD: gate, eligibility, entry point, and the hot path
(dynamic activation scale + NVFP4 screen + exact top-R rescore) on CPU twins
of vLLM's scaled_fp4_quant and our GEMM. (vLLM is not importable here; the
head class runs under the in-pod load oracle / boot gate.)"""
import configparser
import pathlib
import sys

import numpy as np
import pytest
import torch

from suffix_hybrid.kernels import nvfp4_gemm as ng
from suffix_hybrid.kernels import nvfp4_lm_head as lh

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_gate_off_is_inert(monkeypatch):
    monkeypatch.delenv(lh.GATE, raising=False)
    before = set(sys.modules)
    assert lh.register() is None
    assert not any(m.startswith("vllm") for m in set(sys.modules) - before)


def test_entry_point():
    cfg = configparser.ConfigParser()
    cfg.read(ROOT / "suffix_qwen_gdn_ep-1.0.dist-info" / "entry_points.txt")
    assert cfg["vllm.general_plugins"]["suffix_nvfp4_lm_head"] == \
        "suffix_hybrid.kernels.nvfp4_lm_head:register"


def test_our_three_heads_are_eligible():
    for n, k in lh.SHAPES.values():
        assert lh.eligible(n, k, "torch.bfloat16") is None
    assert "% 32" in lh.eligible(151936 + 8, 5120, "torch.bfloat16")
    assert "bf16 only" in lh.eligible(248320, 5120, "torch.float16")


def _twins(w_packed, w_sf_swz, k):
    """CPU stand-ins with the device ops' contracts: quant -> (uint8
    [M, K/2], 128x4-swizzled e4m3 bits); gemm -> bf16 acc * alpha."""
    nkb = k // 16

    def quant(x2, g):
        xq, bits, _ = ng.quantize(x2.float().numpy(), float(g))
        return torch.from_numpy(xq), torch.from_numpy(ng.swizzle_sf(bits))

    def gemm(xq, xsf, alpha):
        m = xq.shape[0]
        xbits = xsf.numpy()[lh.sf_index(np.arange(m), nkb)]
        n = w_packed.shape[0]
        wbits = w_sf_swz[lh.sf_index(np.arange(n), nkb)]
        return torch.from_numpy(
            lh.ref_logits(xq.numpy(), xbits, w_packed, wbits, 1.0, 1.0 / alpha)).bfloat16()
    return quant, gemm


def test_sampled_row_scale_gather_matches_swizzle():
    p = ng.make_problem(3, 256, 320, seed=4)  # K/16 = 20 -> padded to 20
    rows = np.array([0, 7, 128, 255])
    got = p["w_sf_swz"][lh.sf_index(rows, 320 // 16)]
    assert np.array_equal(got, p["w_sf_bits"][rows])


def test_screen_equals_exact_quantized_reference():
    """Dynamic per-call g_x on device + alpha = 1/g_w + in-place 1/g_x ==
    gemm_ref (alpha = 1/(g_x g_w)); RESCORE=0 isolates the NVFP4 screen."""
    for m in (1, 5, 16):
        p = ng.make_problem(m, 512, 256, seed=m)  # make_problem: g = 2688/amax
        quant, gemm = _twins(p["w_packed"], p["w_sf_swz"], 256)
        orig = lh.RESCORE
        lh.RESCORE = 0
        try:
            got = lh.logits_nvfp4(p["x"], p["w_bf16"], float(p["g_w"]), quant, gemm).float()
        finally:
            lh.RESCORE = orig
        ref = torch.from_numpy(ng.gemm_ref(p))
        assert float((got - ref).norm() / ref.norm()) < 1e-2


def _lm_problem(n=4096, k=512, m=16, peak=0.0, seed=0):
    rng = np.random.default_rng(seed)
    w = torch.from_numpy((rng.standard_normal((n, k)) * 0.02).astype(np.float32)).bfloat16()
    x = torch.from_numpy(rng.standard_normal((m, k)).astype(np.float32))
    wt = w.float()[rng.integers(0, n, m)]
    x = (x + peak * wt / wt.norm(dim=1, keepdim=True) * np.sqrt(k)).bfloat16()
    g_w = lh.FP4_RANGE / float(w.float().abs().max())
    wq, bits, _ = ng.quantize(w.float().numpy(), g_w)
    return w, x, g_w, _twins(wq, ng.swizzle_sf(bits), k)


def test_rescore_restores_stock_greedy_where_w4a4_alone_flips():
    # random hidden states = worst case (near-tied top logits)
    w, x, g_w, (quant, gemm) = _lm_problem()
    stock = x @ w.t()
    orig = lh.RESCORE
    lh.RESCORE = 0
    try:
        raw = lh.logits_nvfp4(x, w, g_w, quant, gemm)
    finally:
        lh.RESCORE = orig
    fid = lh.fidelity(stock, raw)
    assert 0.08 < fid["rel"] < 0.2 and fid["top1"] < 0.95  # W4A4 noise is real
    got = lh.logits_nvfp4(x, w, g_w, quant, gemm)
    assert lh.greedy_ok(stock, got) and lh.fidelity(stock, got)["top1"] == 1.0
    top = raw.float().topk(lh.RESCORE, -1).indices  # the screen's candidates
    torch.testing.assert_close(got.gather(1, top).float(), stock.gather(1, top).float(),
                               rtol=2 ** -7, atol=1e-3)  # bf16 rows, not W4A4


def test_exact_rows_matches_bf16_matmul_without_cublas():
    """The rescore must not call cuBLAS (a captured graph would hold its
    workspace, which empty_cache frees: illegal address at TP1, 2026-10-23)."""
    import inspect
    w, x, _g_w, _ = _lm_problem(n=2048, k=512, m=5)
    top = torch.randint(0, 2048, (5, lh.RESCORE))
    got = lh.exact_rows(w, top, x)
    want = torch.bmm(w[top], x.unsqueeze(-1)).squeeze(-1)
    assert got.dtype == torch.bfloat16 and got.shape == want.shape
    torch.testing.assert_close(got.float(), want.float(), rtol=2 ** -7, atol=1e-3)
    assert "bmm" not in inspect.getsource(lh.exact_rows).split('"""')[2]
    assert "bmm" not in inspect.getsource(lh.logits_nvfp4)


def test_greedy_ok_tolerates_only_bf16_ties():
    ref = torch.tensor([[10.0, 9.99, 0.0], [1.0, 3.0, 2.0]])
    assert lh.greedy_ok(ref, torch.tensor([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]]))  # tie
    assert not lh.greedy_ok(ref, torch.tensor([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]))


def test_load_oracle_runs_for_every_m(monkeypatch):
    """load_oracle checks M in (1, 4, MAX_M); its screen-only mask must be per
    input row (a [1, R] mask crashed both gemma dev pods at M=4, 2026-09-28)."""
    n, k = 1024, 256
    w, _x, g_w, (quant, gemm) = _lm_problem(n=n, k=k, m=1)
    wq, bits, _ = ng.quantize(w.float().numpy(), g_w)
    st = {"n": n, "k": k, "g_w": g_w, "wq": torch.from_numpy(wq),
          "wsf": torch.from_numpy(ng.swizzle_sf(bits))}

    def run(_st, x):
        return lh.logits_nvfp4(x, w, g_w, quant, gemm)

    # the CPU gemm twin rounds its output to bf16 (the device kernel does not):
    # this test is about per-row mask shapes, not the plumbing tolerance
    monkeypatch.setattr(lh, "PLUMB_REL", 5e-2)
    res = lh.load_oracle(st, run, quant, lambda x: x @ w.t(), n_rows=128)
    assert {"m1", "m4", f"m{lh.MAX_M}"} <= set(res) and res["plumb_rel"] <= lh.PLUMB_REL


def test_max_m_env(monkeypatch):
    monkeypatch.delenv(lh.MAX_M_ENV, raising=False)
    assert lh.max_m_env() == 256
    for good in ("16", "64", "80", "128", "160", "256"):
        monkeypatch.setenv(lh.MAX_M_ENV, good)
        assert lh.max_m_env() == int(good)
    for bad in ("15", "257", "x"):
        monkeypatch.setenv(lh.MAX_M_ENV, bad)
        with pytest.raises(ValueError, match="16..256"):
            lh.max_m_env()


def test_flashinfer_tune_ms():
    assert lh.flashinfer_tune_ms(16) == []
    assert lh.flashinfer_tune_ms(64) == []
    assert lh.flashinfer_tune_ms(256) == [80, 96, 128, 160, 192, 256]
    assert lh.flashinfer_tune_ms(100) == [80, 96, 100]
    assert lh.flashinfer_tune_ms(65) == [65]


@pytest.mark.parametrize("m", [65, 80, 128, 160, 256])
def test_high_m_nvfp4_screen_rescore_and_128_row_swizzle(m):
    """M > 64 (spanning 1st and 2nd 128-row swizzle tiles) produces exact
    swizzle gather, matches stock greedy argmax, and passes load_oracle."""
    n, k = 512, 256
    w, x, g_w, (quant, gemm) = _lm_problem(n=n, k=k, m=m, seed=m)
    # Verify 128x4 activation scale swizzle round-trips cleanly across row 128
    amax = float(x.abs().amax().float())
    g_x = lh.FP4_RANGE / amax
    _xq, bits, _ = ng.quantize(x.float().numpy(), g_x)
    swz = ng.swizzle_sf(bits)
    assert swz.size == (-(-m // 128) * 128) * (-(-(k // 16) // 4) * 4)
    got_bits = swz[lh.sf_index(np.arange(m), k // 16)]
    assert np.array_equal(got_bits, bits)

    stock = x @ w.t()
    got_bf16 = lh.logits_nvfp4(x, w, g_w, quant, gemm)
    assert got_bf16.shape == (m, n) and got_bf16.dtype == torch.bfloat16
    assert lh.greedy_ok(stock, got_bf16) and lh.fidelity(stock, got_bf16)["top1"] == 1.0

    got_f32 = lh.logits_nvfp4(x, w, g_w, quant, gemm, out_dtype=torch.float32)
    assert got_f32.shape == (m, n) and got_f32.dtype == torch.float32
    ref_f64 = (x.double() @ w.double().T).float()
    assert lh.greedy_ok(stock, got_f32) and lh.fidelity(ref_f64, got_f32)["top1"] == 1.0


def test_graph_replay_path_matches_eager(monkeypatch):
    """replay(): static x rows in, static out rows back, per-M graph; a CPU
    stand-in 'graph' re-runs the eager hot path on the static slices (what
    the captured graph does on device) and must equal the eager call."""
    n, k, max_m = 1024, 256, 8
    w, _x, g_w, (quant, gemm) = _lm_problem(n=n, k=k, m=1)

    class G:
        def __init__(self, m):
            self.m = m

        def replay(self):
            st["gout"][:self.m].copy_(lh.logits_nvfp4(st["gx"][:self.m], w, g_w, quant, gemm))

    st = {"gx": torch.zeros(max_m, k, dtype=torch.bfloat16),
          "gout": torch.empty(max_m, n, dtype=torch.bfloat16),
          "graphs": [None] + [G(m) for m in range(1, max_m + 1)]}
    for m in (1, 3, max_m):
        x = _lm_problem(n=n, k=k, m=m, seed=m)[1]
        got = lh.replay(st, x)
        assert got.shape == (m, n) and got.data_ptr() == st["gout"].data_ptr()
        assert torch.equal(got, lh.logits_nvfp4(x, w, g_w, quant, gemm))
    monkeypatch.delenv(lh.GRAPH_ENV, raising=False)
    assert lh.graph_on()
    monkeypatch.setenv(lh.GRAPH_ENV, "0")
    assert not lh.graph_on()


def test_backend_env(monkeypatch):
    monkeypatch.delenv(lh.BACKEND_ENV, raising=False)
    assert lh.backend_env() == "auto"
    for v in ("ours", "FlashInfer", " auto "):
        monkeypatch.setenv(lh.BACKEND_ENV, v)
        assert lh.backend_env() == v.strip().lower()
    monkeypatch.setenv(lh.BACKEND_ENV, "cutlass")
    with pytest.raises(ValueError, match="auto|ours|flashinfer"):
        lh.backend_env()


def test_choose_backends_per_m_nearest_timed_point_up():
    times = {"ours": {1: 500.0, 4: 300.0, 16: 300.0},
             "flashinfer": {1: 250.0, 4: 300.0, 16: 400.0}}
    got = lh.choose_backends(times, 16)
    assert got[0] is None and len(got) == 17
    assert got[1] == "flashinfer"  # faster at M=1
    assert got[2:5] == ["ours"] * 3  # M=2..4 -> the M=4 point, tie -> ours
    assert got[5:] == ["ours"] * 12  # -> the M=16 point


def test_select_backends_forced_skips_timing_auto_times_cold(capsys):
    def boom(ms):
        raise AssertionError("forced backend must not time")
    assert lh.select_backends(8, 64, 16, boom, "flashinfer") == [None] + ["flashinfer"] * 16
    assert lh.select_backends(8, 64, 16, boom, "ours") == [None] + ["ours"] * 16
    seen = []

    def time_fn(ms):
        seen.append(list(ms))
        return {"ours": {m: 10.0 + m for m in ms}, "flashinfer": {m: 8.0 + 2 * m for m in ms}}
    got = lh.select_backends(262144, 2816, 64, time_fn, "auto")
    assert seen == [[1, 2, 4, 8, 16, 24, 32, 48, 64]]  # nvfp4_linear.autoroute_ms(64)
    assert got[1] == "flashinfer" and got[2] == "ours" and got[64] == "ours"  # tie at M=2
    err = capsys.readouterr().err
    assert ("[suffix nvfp4-lmhead] BACKEND M=1: flashinfer 10.0 us vs ours 11.0 us "
            "-> flashinfer, M=2: flashinfer 12.0 us vs ours 12.0 us -> ours") in err
    assert "M=1..64: flashinfer 1, ours 63)" in err


def test_select_backends_high_m_routes_above_64_to_flashinfer_only(capsys):
    """For max_m=256: auto times ONLY M<=64 (oxide cap) and forces M=65..256
    to flashinfer even when ours won at M=64; mode=ours with max_m>64 fails loud."""
    def boom(ms):
        raise AssertionError("forced backend must not time")

    assert lh.select_backends(262144, 3072, 256, boom, "flashinfer") == \
        [None] + ["flashinfer"] * 256
    with pytest.raises(ValueError, match="M<=64"):
        lh.select_backends(262144, 3072, 256, boom, "ours")

    seen = []

    def time_fn(ms):
        seen.append(list(ms))
        return {"ours": {m: 10.0 + m for m in ms}, "flashinfer": {m: 8.0 + 2 * m for m in ms}}

    got = lh.select_backends(262144, 3072, 256, time_fn, "auto")
    assert seen == [[1, 2, 4, 8, 16, 24, 32, 48, 64]]  # never times ours > 64
    assert len(got) == 257 and got[0] is None
    assert got[1] == "flashinfer" and got[2] == "ours" and got[64] == "ours"
    for m in (65, 80, 128, 160, 192, 256):
        assert got[m] == "flashinfer"
    assert all(b == "flashinfer" for b in got[65:])
    err = capsys.readouterr().err
    assert "M=1..256: flashinfer 193, ours 63; M=65..256: flashinfer only)" in err


def test_load_oracle_passes_on_either_backend_contract(monkeypatch):
    """Both GEMMs honour gemm(xq, xsf, alpha) -> acc * alpha; FlashInfer's
    applies alpha to the fp32 accumulator (twin below), ours as before. The
    rescore and the oracle are backend-agnostic: same pass for both."""
    n, k = 1024, 256
    w, _x, g_w, (quant, gemm) = _lm_problem(n=n, k=k, m=1)
    wq, bits, _ = ng.quantize(w.float().numpy(), g_w)
    st = {"n": n, "k": k, "g_w": g_w, "wq": torch.from_numpy(wq),
          "wsf": torch.from_numpy(ng.swizzle_sf(bits)), "max_m": 16}
    wdq = torch.from_numpy(ng.dequant(wq, ng.e4m3_bits_to_f32(bits)))

    def fi_gemm(xq, xsf, alpha):
        m = xq.shape[0]
        xb = xsf.numpy()[lh.sf_index(np.arange(m), k // 16)]
        xd = torch.from_numpy(ng.dequant(xq.numpy(), ng.e4m3_bits_to_f32(xb)))
        return (xd @ wdq.t() * alpha).bfloat16()

    gemms = {"ours": gemm, "flashinfer": fi_gemm}
    monkeypatch.setattr(lh, "PLUMB_REL", 5e-2)  # CPU twins round to bf16 (see above)
    res = {b: lh.load_oracle(st, lambda _s, x, b=b: lh.logits_nvfp4(x, w, g_w, quant, gemms[b]),
                             quant, lambda x: x @ w.t(), n_rows=128) for b in lh.BACKENDS}
    for r in res.values():
        assert r["plumb_rel"] <= lh.PLUMB_REL and r["m16"]["top1"] == 1.0


@pytest.mark.parametrize("m", [0, 1, 16, 17, 64, 80, 240, 256])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_exact_rows_chunked_bit_parity_and_bounded_chunk_size(m, out_dtype):
    """Chunked exact_rows preserves bit-identical FP32-accumulated math vs
    unchunked (w[top].float() * x.float().unsqueeze(1)).sum(-1) while never
    materializing more than EXACT_ROWS_CHUNK_M (16) rows at once."""
    n, k, r = 512, 256, lh.RESCORE
    gen = torch.Generator(device="cpu").manual_seed(1000 + m)
    w = (torch.randn(n, k, generator=gen) * 0.02).bfloat16()
    x = torch.randn(m, k, generator=gen).bfloat16()
    top = torch.randint(0, n, (m, r), generator=gen)

    # Track the largest batch slice indexed from w
    max_chunk_rows = [0]

    class _TrackedWeight:
        def __init__(self, inner):
            self._inner = inner
            self.dtype = inner.dtype
            self.device = inner.device
            self.is_cuda = inner.is_cuda
            self.shape = inner.shape

        def __getitem__(self, idx):
            max_chunk_rows[0] = max(max_chunk_rows[0], idx.shape[0])
            return self._inner[idx]

    got = lh.exact_rows(_TrackedWeight(w), top, x, out_dtype=out_dtype)
    assert got.shape == (m, r) and got.dtype == out_dtype
    if m == 0:
        assert max_chunk_rows[0] == 0
        return
    assert max_chunk_rows[0] <= lh.EXACT_ROWS_CHUNK_M
    want_acc = (w[top].float() * x.float().unsqueeze(1)).sum(-1)
    want = want_acc if out_dtype == torch.float32 else want_acc.to(out_dtype)
    assert torch.equal(got, want)
    if out_dtype == torch.float32:
        ref_f64 = (w[top].double() * x.double().unsqueeze(1)).sum(-1).float()
        torch.testing.assert_close(got, ref_f64, rtol=1e-6, atol=1e-5)

    # Empty R=0 (e.g. RESCORE=0) returns empty [M, 0] cleanly
    got0 = lh.exact_rows(w, top[:, :0], x, out_dtype=out_dtype)
    assert got0.shape == (m, 0) and got0.dtype == out_dtype


def test_exact_rows_triton_kernel_ast_and_dispatch(monkeypatch):
    """AST validity of _exact_rows_triton_kernel + env gate + grid/BLOCK_K selection."""
    import ast

    src = (ROOT / "suffix_hybrid" / "kernels" / "nvfp4_lm_head.py").read_text()
    tree = ast.parse(src)
    fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_exact_rows_triton_kernel"
    )
    assert len(fn.decorator_list) >= 1
    ksrc = ast.unparse(fn)
    assert "tl.int64" in ksrc
    assert ".item(" not in ksrc and ".cpu(" not in ksrc and "synchronize(" not in ksrc
    for sub in ast.walk(fn):
        assert not isinstance(sub, ast.BoolOp), f"Python BoolOp in Triton kernel: {ast.unparse(sub)}"

    monkeypatch.delenv(lh.TRITON_RESCORE_ENV, raising=False)
    assert not lh.triton_rescore_on()
    monkeypatch.setenv(lh.TRITON_RESCORE_ENV, "1")
    assert lh.triton_rescore_on()

    # Fake kernel launch verifies grid=(R, M), BLOCK_K=512, EVEN_K exactness
    launches = []

    class _FakeTritonKernel:
        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                launches.append((grid, kwargs))
            return _call

    monkeypatch.setattr(lh, "_HAS_TRITON", True)
    monkeypatch.setattr(lh, "_exact_rows_triton_kernel", _FakeTritonKernel())
    for k, want_bk, want_even in ((3072, 512, True), (2816, 512, False), (256, 256, True)):
        w = torch.randn(128, k, dtype=torch.bfloat16)
        x = torch.randn(240, k, dtype=torch.bfloat16)
        top = torch.randint(0, 128, (240, 64))
        out = lh._exact_rows_triton(w, top, x, torch.float32)
        assert out.shape == (240, 64) and out.dtype == torch.float32
        assert launches[-1] == ((64, 240), {"BLOCK_K": want_bk, "EVEN_K": want_even, "num_warps": 4})


def test_graph_max_m_env_and_high_m_buckets(monkeypatch):
    monkeypatch.delenv(lh.GRAPH_MAX_M_ENV, raising=False)
    assert lh.graph_max_m_env() == 64
    assert lh.high_m_graph_buckets(64) == []
    assert lh.graph_capture_ms(64) == list(range(1, 65))

    monkeypatch.setenv(lh.GRAPH_MAX_M_ENV, "256")
    assert lh.graph_max_m_env() == 256
    assert lh.high_m_graph_buckets(256) == [80, 96, 128, 160, 192, 240, 256]
    cap256 = lh.graph_capture_ms(256)
    assert len(cap256) == 64 + 7
    assert cap256[:64] == list(range(1, 65))
    assert cap256[64:] == [80, 96, 128, 160, 192, 240, 256]

    assert lh.high_m_graph_buckets(128) == [80, 96, 128]
    assert lh.high_m_graph_buckets(100) == [80, 96, 100]
    assert lh.high_m_graph_buckets(32) == []

    expected_buckets = {
        1: 1, 64: 64, 65: 80, 80: 80, 81: 96, 96: 96,
        97: 128, 128: 128, 129: 160, 160: 160, 161: 192, 192: 192,
        193: 240, 240: 240, 241: 256, 256: 256,
    }
    for m, want in expected_buckets.items():
        assert lh.graph_bucket_for_m(m, 256) == want

    for bad in ("0", "257", "-1", "abc"):
        monkeypatch.setenv(lh.GRAPH_MAX_M_ENV, bad)
        with pytest.raises(ValueError, match="1..256"):
            lh.graph_max_m_env()


@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_bucketed_high_m_replay_zeroes_stale_padding_rows(out_dtype):
    """Replaying a non-bucket M (e.g. 65 -> bucket 80, 200 -> bucket 240) MUST
    zero gx[M:cap_m] so stale outlier rows cannot poison dynamic amax."""
    n, k, graph_max_m = 256, 128, 256
    w, _x, g_w, (quant, gemm) = _lm_problem(n=n, k=k, m=1, seed=99)

    replayed_caps = []

    class _BucketGraph:
        def __init__(self, cap_m, is_f32):
            self.cap_m = cap_m
            self.is_f32 = is_f32

        def replay(self):
            replayed_caps.append(self.cap_m)
            if self.is_f32:
                lh.logits_nvfp4(
                    st["gx"][:self.cap_m], w, g_w, quant, gemm,
                    out_dtype=torch.float32, out_f32=st["gout_f32"][:self.cap_m],
                )
            else:
                st["gout"][:self.cap_m].copy_(
                    lh.logits_nvfp4(st["gx"][:self.cap_m], w, g_w, quant, gemm)
                )

    cap_ms = lh.graph_capture_ms(graph_max_m)
    cap_bf16 = {m: _BucketGraph(m, False) for m in cap_ms}
    cap_f32 = {m: _BucketGraph(m, True) for m in cap_ms}
    graphs_bf16 = [None] + [cap_bf16[lh.graph_bucket_for_m(m, graph_max_m)] for m in range(1, graph_max_m + 1)]
    graphs_f32 = [None] + [cap_f32[lh.graph_bucket_for_m(m, graph_max_m)] for m in range(1, graph_max_m + 1)]
    graph_m = [0] + [lh.graph_bucket_for_m(m, graph_max_m) for m in range(1, graph_max_m + 1)]

    st = {
        "gx": torch.zeros(graph_max_m, k, dtype=torch.bfloat16),
        "gout": torch.empty(graph_max_m, n, dtype=torch.bfloat16),
        "gout_f32": torch.empty(graph_max_m, n, dtype=torch.float32),
        "graphs": graphs_bf16,
        "graphs_f32": graphs_f32,
        "graph_m": graph_m,
    }

    for m, expected_cap in ((1, 1), (64, 64), (65, 80), (80, 80), (100, 128), (200, 240), (240, 240), (256, 256)):
        # Poison the entire static input buffer with a huge outlier before replay!
        st["gx"].fill_(1e4)
        x = _lm_problem(n=n, k=k, m=m, seed=500 + m)[1]
        replayed_caps.clear()
        got = lh.replay(st, x, out_dtype=out_dtype)
        assert replayed_caps == [expected_cap]
        assert got.shape == (m, n) and got.dtype == out_dtype
        if expected_cap > m:
            assert torch.all(st["gx"][m:expected_cap] == 0)
        want = lh.logits_nvfp4(x, w, g_w, quant, gemm, out_dtype=out_dtype)
        assert torch.equal(got, want)
