# SPDX-License-Identifier: Apache-2.0
"""NVFP4 lm_head for decode: the bf16 vocab projection is the largest single
weight read per decode step on our NVFP4 checkpoints (they exclude lm_head),
e.g. qwen3.8-27b 248320 x 5120 x 2 B = 2.54 GB/step = ~15 % of all bytes.
This serves it as W4A4 NVFP4 (0.5625 B/param -> 0.72 GB) through our sm_120a
decode GEMM (kernels-oxide/nvfp4_gemm, prequant route).

Gate: ``SUFFIX_NVFP4_LMHEAD=1`` (default OFF). Entry: ``register()``, the
``vllm.general_plugins`` entry point ``suffix_nvfp4_lm_head``.

Seam (no fork, no _custom_ops patching): ``ParallelLMHead`` is a vLLM
PluggableLayer (vocab_parallel_embedding.py:568) -> ``register_oot`` swaps in
a subclass whose ``quant_method`` wraps the stock unquantized one
(UnquantizedEmbeddingMethod, or UnquantizedLinearMethod when a ModelOpt
config excludes lm_head). ``LogitsProcessor._apply_head`` calls
``lm_head.quant_method.apply`` (logits_processor.py:144). Our method
subclasses UnquantizedEmbeddingMethod so vLLM's isinstance checks (weight
re-tying, head_dtype) behave as stock; the bf16 weight stays resident (tied
embeddings, gemma MTP's centroid head and fallbacks read it).

Load (``process_weights_after_loading``, before profiling / graph capture):
per-tensor weight global scale g_w = 448*6/amax(W), vLLM's own
``scaled_fp4_quant`` -> packed [N, K/2] + 128x4-swizzled e4m3 scales (the
exact layout our GEMM reads), then a LOAD ORACLE per head: ours vs the exact
quantized reference on sampled vocab rows (fatal) + fidelity vs the stock
bf16 head (rel / cos / top-1 agreement, logged).

Hot path (M = rows <= SUFFIX_NVFP4_LMHEAD_MAX_M, default 256; bf16, no bias;
else the stock method): dynamic per-call activation scale on device (g_x =
448*6/amax(x), no host sync), ``scaled_fp4_quant`` -> NVFP4 GEMM with alpha =
1/g_w -> ``* 1/g_x`` in place -> top-RESCORE candidates per row recomputed
EXACTLY from the bf16 rows and scattered back. W4A4 alone has rel ~0.13 logit
noise (flips greedy on ~28 % of random-x rows, CPU twin); the rescore makes
greedy / top-k picks see stock logits, only the tail keeps the noise.
CUDA-graph capturable.

Host path (``SUFFIX_NVFP4_LMHEAD_GRAPH``, default ON, ``0`` = eager): the
V2 runner calls compute_logits EAGERLY every step, and the ~15 launches
above cost ~0.3-0.5 ms of Python/dispatch per step (gemma c=1 profile,
2026-10-07). At load we capture one CUDA graph per M = 1..min(max_m, 64)
over static x / out buffers (one shared pool, intermediates reused across M);
the hot path for M <= 64 is then ``x_static[:M].copy_(x)`` +
``graphs[M].replay()`` and returns a view of the static out rows (overwritten
by the next call on the same head; every V2 consumer reads it before that, in
stream order). Bit-identity graph vs eager is checked at load (fatal). For
M = 65..max_m (or inside a foreign capture, e.g. vLLM FULL CUDA graph or a
drafter graph) the eager ops run directly on FlashInfer CUTLASS without
bloating boot time or static VRAM with 192 extra captures.

GEMM backend per M (``SUFFIX_NVFP4_LMHEAD_BACKEND`` = auto (default) | ours
| flashinfer): for M <= 64 (OXIDE_MAX_M = 4 m16 tiles), the screen GEMM runs
on OUR kernel or on FlashInfer's CUTLASS FP4 GEMM (``flashinfer_scaled_fp4_mm_out``
backend "cutlass", what vLLM's ModelOpt NVFP4 linear serves); for M > 64,
FlashInfer CUTLASS is the sole NVFP4 backend (oxide/Helion cap at 64). Same
operands: our ``scaled_fp4_quant`` weight layout (packed [N, K/2] +
128x4-swizzled scales, N % 32 / K % 64 -> no CUTLASS padding) IS FlashInfer's,
so no second copy; same activation quant, same ``alpha = 1/g_w`` then
``* 1/g_x``, same rescore -> same output contract. ``auto``: FlashInfer is
autotuned at the timed M points (<= 64) plus high-M points (80..256 up to
max_m), then the whole hot path is timed per backend at
nvfp4_linear.autoroute_ms(min(max_m, 64)) cold-L2 (nvfp4_gemm._graph_us with
a 2x-L2 scratch read before every replay, median of AUTOROUTE_REPS); each
M <= 64 takes the faster backend at the nearest timed M >= it (ties -> ours),
and M = 65..max_m takes flashinfer. Line: ``BACKEND M=1: flashinfer a us vs
ours b us -> ...``. The load oracle runs on every backend in use (up to 64
for ours, up to max_m for flashinfer) and the graph check runs for M <= 64.

Helion (``SUFFIX_HELION_NVFP4_GEMM`` = oxide (default) | helion | auto, the
nvfp4_linear knob): "ours" per M runs the Helion port's prequant GEMM
(suffix_hybrid/helion_kernels/nvfp4_gemm.py, same call) where its tuned
config is shipped (auto) or everywhere (helion: a missing bucket is a load
error). The backend timing, LOAD ORACLE and graph check above all see it;
every Helion bucket's warm M runs before graph capture. oxide = unchanged,
Helion never imported. Line: ``HELION NxK: M1:nvfp4_gemm_q ...``.

Markers: ``[suffix nvfp4-lmhead] armed`` / ``BACKEND`` / ``LOAD ORACLE PASS`` /
``ACTIVE``.
CLI (in-pod, no model): ``python -m suffix_hybrid.kernels.nvfp4_lm_head
oracle|bench|both``; boot gates ``nvfp4_lmhead_oracle`` / ``nvfp4_lmhead_bench``.
"""
from __future__ import annotations

import os
import sys

import numpy as np

try:
    from vllm.triton_utils import tl, triton

    _HAS_TRITON = True
except ImportError:
    try:
        import triton
        import triton.language as tl

        _HAS_TRITON = True
    except ImportError:
        triton = tl = None  # type: ignore[assignment]
        _HAS_TRITON = False

from suffix_hybrid.kernels.nvfp4_gemm import (
    PARAMS,
    dequant,
    e4m3_bits_to_f32,
    partial_elems,
    plan,
    sf_offset,
)

GATE = "SUFFIX_NVFP4_LMHEAD"
MARKER = "[suffix nvfp4-lmhead]"
FAMILY = "nvfp4_gemm"
OXIDE_MAX_M = 64  # oxide / helion kernel limit (4 m16 tiles)
GRAPH_MAX_M = 64  # default per-M CUDA graph capture cap (M > 64 runs eager / in vLLM graph)
GRAPH_MAX_M_ENV = "SUFFIX_NVFP4_LMHEAD_GRAPH_MAX_M"  # 1..256 (default 64; >64 uses high-M buckets)
HIGH_M_GRAPH_BUCKETS = (80, 96, 128, 160, 192, 240, 256)
EXACT_ROWS_CHUNK_M = 16  # cap eager/chunked exact_rows FP32 temp (<=12.6 MB vs 188.7 MB at M=240)
TRITON_RESCORE_ENV = "SUFFIX_NVFP4_LMHEAD_TRITON_RESCORE"  # "1" -> zero-temp fused Triton exact_rows
MAX_M = 256  # default of MAX_M_ENV; M > OXIDE_MAX_M runs FlashInfer CUTLASS
MAX_M_ENV = "SUFFIX_NVFP4_LMHEAD_MAX_M"  # 16..256 (default 256; 64 = pre-2026-12 cap)
GRAPH_ENV = "SUFFIX_NVFP4_LMHEAD_GRAPH"  # "0" -> eager hot path
BACKEND_ENV = "SUFFIX_NVFP4_LMHEAD_BACKEND"  # auto | ours | flashinfer
BACKENDS = ("ours", "flashinfer")
# Every oxide tile bucket + non-multiple-of-16 rows + high-M (c=16/32 MTP + 128-row swizzle)
ORACLE_MS = (1, 4, 16, 17, 40, 64, 80, 128, 160, 256)
FLASHINFER_TUNE_MS = (80, 96, 128, 160, 192, 256)  # high-M (> OXIDE_MAX_M) autotune points
FP4_RANGE = 448.0 * 6.0  # e4m3 max * e2m1 max: g = FP4_RANGE / amax
PLUMB_REL = 2e-2  # ours vs exact quantized reference (same bar as nvfp4_gemm)
RESCORE = 64  # NVFP4 top candidates per row re-scored exactly in bf16
# (N, K) per rank: qwen3.8-27b (TP1), gemma-4-26b-a4b (tied, TP1),
# GLM-5.3 vocab-parallel TP8 (154880 / 8).
SHAPES = {"qwen": (248320, 5120), "gemma": (262144, 2816), "glm_tp8": (19360, 6144)}
_state = {"armed": False, "heads": 0, "stock": 0, "active": False, "hook": None,
          "checked": False, "oracle": {}, "backend": {}}


def _log(msg: str) -> None:
    print(f"{MARKER} {msg}", file=sys.stderr, flush=True)


def gate_on() -> bool:
    return os.environ.get(GATE, "").strip() == "1"


def max_m_env() -> int:
    """SUFFIX_NVFP4_LMHEAD_MAX_M (default 256): largest M on the NVFP4 head."""
    raw = os.environ.get(MAX_M_ENV, "").strip()
    if not raw:
        return MAX_M
    if not raw.isdigit() or not 16 <= int(raw) <= MAX_M:
        raise ValueError(f"{MAX_M_ENV}={raw!r}: need an integer in 16..{MAX_M}")
    return int(raw)


def flashinfer_tune_ms(max_m: int) -> list:
    """High-M (> OXIDE_MAX_M) points up to max_m for FlashInfer autotuning."""
    if max_m <= OXIDE_MAX_M:
        return []
    return sorted({m for m in FLASHINFER_TUNE_MS if OXIDE_MAX_M < m <= max_m} | {max_m})


def graph_on() -> bool:
    return os.environ.get(GRAPH_ENV, "1").strip() != "0"


def graph_max_m_env() -> int:
    """SUFFIX_NVFP4_LMHEAD_GRAPH_MAX_M (default 64): largest M covered by
    captured CUDA graphs (1..64 exact per-M; 65..256 via HIGH_M_GRAPH_BUCKETS)."""
    raw = os.environ.get(GRAPH_MAX_M_ENV, "").strip()
    if not raw:
        return GRAPH_MAX_M
    if not raw.isdigit() or not 1 <= int(raw) <= MAX_M:
        raise ValueError(f"{GRAPH_MAX_M_ENV}={raw!r}: need an integer in 1..{MAX_M}")
    return int(raw)


def high_m_graph_buckets(graph_max_m: int) -> list[int]:
    """Bucket M sizes above GRAPH_MAX_M (64) captured up to graph_max_m."""
    if graph_max_m <= GRAPH_MAX_M:
        return []
    return sorted(
        {b for b in HIGH_M_GRAPH_BUCKETS if GRAPH_MAX_M < b <= graph_max_m}
        | {graph_max_m}
    )


def graph_capture_ms(graph_max_m: int) -> list[int]:
    """Exact M sizes captured at load: dense 1..min(graph_max_m, 64) plus
    HIGH_M_GRAPH_BUCKETS up to graph_max_m."""
    dense_cap = min(graph_max_m, GRAPH_MAX_M)
    return list(range(1, dense_cap + 1)) + high_m_graph_buckets(graph_max_m)


def graph_bucket_for_m(m: int, graph_max_m: int) -> int:
    """Captured M size serving runtime batch ``m`` (1 <= m <= graph_max_m)."""
    if not 1 <= m <= graph_max_m:
        raise ValueError(f"M={m} out of graph range 1..{graph_max_m}")
    if m <= GRAPH_MAX_M:
        return m
    for b in high_m_graph_buckets(graph_max_m):
        if b >= m:
            return b
    return graph_max_m


def triton_rescore_on() -> bool:
    """SUFFIX_NVFP4_LMHEAD_TRITON_RESCORE=1 (default OFF): zero-temp fused
    Triton kernel for exact_rows on CUDA."""
    return os.environ.get(TRITON_RESCORE_ENV, "").strip() == "1"


def _triton_jit(fn=None, **kwargs):
    if _HAS_TRITON:
        return triton.jit(fn, **kwargs) if fn is not None else triton.jit(**kwargs)
    return fn if fn is not None else (lambda f: f)


@_triton_jit
def _exact_rows_triton_kernel(
    w_ptr,
    sw_n,
    top_ptr,
    st_m,
    st_r,
    x_ptr,
    sx_m,
    out_ptr,
    so_m,
    so_r,
    K,
    BLOCK_K: tl.constexpr,
    EVEN_K: tl.constexpr,
):
    """Fused zero-temp top-R rescore dot product: out[m, r] = sum_k w[top[m, r], k] * x[m, k]
    with FP32 products and FP32 accumulation. Grid = (R, M) so all R candidates
    of row m launch together and share x[m] in L2."""
    r = tl.program_id(0).to(tl.int64)
    m = tl.program_id(1).to(tl.int64)
    row = tl.load(top_ptr + m * st_m + r * st_r).to(tl.int64)
    w_base = w_ptr + row * sw_n
    x_base = x_ptr + m * sx_m
    acc = tl.zeros((BLOCK_K,), dtype=tl.float32)
    offs = tl.arange(0, BLOCK_K)
    for k0 in tl.range(0, K, BLOCK_K):
        ks = k0 + offs
        if EVEN_K:
            wv = tl.load(w_base + ks).to(tl.float32)
            xv = tl.load(x_base + ks).to(tl.float32)
        else:
            mask = ks < K
            wv = tl.load(w_base + ks, mask=mask, other=0.0).to(tl.float32)
            xv = tl.load(x_base + ks, mask=mask, other=0.0).to(tl.float32)
        acc += wv * xv
    val = tl.sum(acc, axis=0)
    tl.store(out_ptr + m * so_m + r * so_r, val.to(out_ptr.dtype.element_ty))


def _exact_rows_triton(w, top, x2, dst):
    import torch

    m, r = top.shape
    k = w.shape[1]
    out = torch.empty((m, r), dtype=dst, device=w.device)
    if m == 0 or r == 0:
        return out
    block_k = 512 if k >= 512 else 256
    even_k = (k % block_k) == 0
    _exact_rows_triton_kernel[(r, m)](
        w,
        w.stride(0),
        top,
        top.stride(0),
        top.stride(1),
        x2,
        x2.stride(0),
        out,
        out.stride(0),
        out.stride(1),
        k,
        BLOCK_K=block_k,
        EVEN_K=even_k,
        num_warps=4,
    )
    return out


def backend_env() -> str:
    """SUFFIX_NVFP4_LMHEAD_BACKEND: auto (default) | ours | flashinfer."""
    raw = os.environ.get(BACKEND_ENV, "").strip().lower() or "auto"
    if raw not in ("auto", *BACKENDS):
        raise ValueError(f"{BACKEND_ENV}={raw!r}: want auto|ours|flashinfer")
    return raw


def choose_backends(times: dict, max_m: int) -> list:
    """times {backend: {M: us}} at timed M points (<= OXIDE_MAX_M) ->
    [None, backend for M=1..max_m]: for M <= OXIDE_MAX_M the faster one at
    the nearest timed M >= M (ties -> ours); for M > OXIDE_MAX_M always
    flashinfer (oxide/helion cap at OXIDE_MAX_M=64)."""
    pts = sorted(times["ours"])
    pick = {m: min(BACKENDS, key=lambda b: times[b][m]) for m in pts}
    oxide_cap = min(max_m, OXIDE_MAX_M)
    choice = [None] + [pick[next(p for p in pts if p >= m)] for m in range(1, oxide_cap + 1)]
    if max_m > OXIDE_MAX_M:
        choice.extend(["flashinfer"] * (max_m - OXIDE_MAX_M))
    return choice


def backend_line(n: int, k: int, times: dict, choice: list) -> str:
    pts = ", ".join(f"M={m}: flashinfer {times['flashinfer'][m]:.1f} us vs ours "
                    f"{times['ours'][m]:.1f} us -> {choice[m]}" for m in sorted(times["ours"]))
    served = {b: sum(c == b for c in choice[1:]) for b in BACKENDS}
    max_m = len(choice) - 1
    tail = (f"; M={OXIDE_MAX_M + 1}..{max_m}: flashinfer only"
            if max_m > OXIDE_MAX_M else "")
    return (f"BACKEND {pts} (N={n} K={k}, cold L2; M=1..{max_m}: "
            f"flashinfer {served['flashinfer']}, ours {served['ours']}{tail})")


def select_backends(n: int, k: int, max_m: int, time_fn, mode: str | None = None) -> list:
    """[None, backend per M=1..max_m]: forced by mode / BACKEND_ENV, or
    (auto) the faster one from time_fn(ms) -> {backend: {M: us}} (cold L2;
    the device timer, mocked on CPU) for M <= OXIDE_MAX_M, and flashinfer
    for M > OXIDE_MAX_M."""
    from suffix_hybrid.kernels.nvfp4_linear import autoroute_ms
    mode = mode or backend_env()
    if mode == "ours" and max_m > OXIDE_MAX_M:
        raise ValueError(
            f"{BACKEND_ENV}=ours supports M<={OXIDE_MAX_M}, got max_m={max_m}")
    if mode != "auto":
        _log(f"BACKEND N={n} K={k}: {mode} for M=1..{max_m} ({BACKEND_ENV}={mode})")
        return [None] + [mode] * max_m
    times = time_fn(autoroute_ms(min(max_m, OXIDE_MAX_M)))
    choice = choose_backends(times, max_m)
    _log(backend_line(n, k, times, choice))
    return choice


def eligible(n: int, k: int, dtype: str) -> str | None:
    """Why an lm_head shard [n, k] cannot use our kernel, or None."""
    if dtype != "torch.bfloat16":
        return f"dtype {dtype} (bf16 only)"
    if n % 32 or k % 64:
        return f"N={n} % 32 or K={k} % 64"
    return None


def _current_model_tag() -> str | None:
    """Return vLLM's active compilation model tag (e.g. 'backbone',
    'eagle_head'), or None when vLLM is unavailable."""
    try:
        from vllm.compilation import backends
    except Exception:
        return None
    getter = getattr(backends, "get_model_tag", None)
    if callable(getter):
        try:
            return getter()
        except Exception:
            return None
    return getattr(backends, "model_tag", None)


def _model_head_dtype():
    """Return vLLM's configured `model_config.head_dtype`, or None."""
    try:
        from vllm.config import get_current_vllm_config_or_none
        cfg = get_current_vllm_config_or_none()
    except Exception:
        try:
            from vllm.config import get_current_vllm_config
            cfg = get_current_vllm_config()
        except Exception:
            return None
    mc = getattr(cfg, "model_config", None) if cfg is not None else None
    return getattr(mc, "head_dtype", None) if mc is not None else None


def _has_active_lora_extra_vocab(layer) -> bool:
    """True if ``layer`` is a LoRA embedding wrapper (e.g.
    ``VocabParallelEmbeddingWithLoRA``) or carries active extra vocab rows."""
    if hasattr(layer, "base_layer") or "LoRA" in type(layer).__name__:
        return True
    if getattr(layer, "num_added_embeddings", 0) > 0:
        return True
    if getattr(layer, "num_added_embeddings_per_partition", 0) > 0:
        return True
    if getattr(layer, "added_vocab_size", 0) > 0:
        return True
    return False


def exact_rows(w, top, x2, out_dtype=None):
    """[M, R] bf16 (or ``out_dtype``) = x2 . w[top] with fp32 products and sum.
    Deliberately no torch.bmm: cuBLAS keeps a per-(handle, stream) workspace
    that torch.cuda.empty_cache() frees, and a CUDA graph captured at load
    still points at it. vLLM empties the cache after load, so at TP1 (the
    262144 x 5376 head: its freed segment goes back to the driver) the first
    replay faults with an illegal address (gemma-4-31b, 2026-10-23); where the
    block is shared with live allocations the stale pointer is silently reused.
    Chunks over rows in blocks of EXACT_ROWS_CHUNK_M (16) to avoid materializing
    a 189 MB [M, R, K] FP32 temporary at M=240 while preserving exact FP32
    accumulation; with SUFFIX_NVFP4_LMHEAD_TRITON_RESCORE=1 on CUDA, launches a
    single zero-temp fused Triton kernel."""
    import torch

    dst = w.dtype if out_dtype is None else out_dtype
    m = top.shape[0]
    if top.numel() == 0:
        return torch.empty(top.shape, dtype=dst, device=w.device)
    if triton_rescore_on() and w.is_cuda and x2.is_cuda and top.is_cuda:
        if not _HAS_TRITON:
            raise RuntimeError(f"{MARKER} {TRITON_RESCORE_ENV}=1 requires Triton")
        if w.stride(-1) == 1 and x2.stride(-1) == 1:
            return _exact_rows_triton(w, top, x2, dst)
    if m <= EXACT_ROWS_CHUNK_M:
        acc = (w[top].float() * x2.float().unsqueeze(1)).sum(-1)
        return acc if acc.dtype == dst else acc.to(dst)
    out = torch.empty(top.shape, dtype=dst, device=w.device)
    for i in range(0, m, EXACT_ROWS_CHUNK_M):
        j = min(i + EXACT_ROWS_CHUNK_M, m)
        acc = (w[top[i:j]].float() * x2[i:j].float().unsqueeze(1)).sum(-1)
        out[i:j] = acc if acc.dtype == dst else acc.to(dst)
    return out


def logits_nvfp4(x2, w, g_w: float, quant, gemm, out_dtype=None, out_f32=None):
    """The hot path with its two device ops injected (vLLM scaled_fp4_quant,
    our GEMM; CPU twins in tests). x2 bf16 [M, K], w the bf16 head [N, K]
    -> bf16 (or fp32 when ``out_dtype=torch.float32``) [M, N]: NVFP4 screen
    over the vocab in bf16, then the RESCORE best candidates per row recomputed
    exactly from the bf16 rows (M*RESCORE*K*2 B, ~0.6 MB/row) and scattered
    back, so greedy / top-k picks see stock logits; only the tail keeps W4A4
    noise (rel ~0.13). When ``out_dtype=torch.float32``, exact top-R values
    stay in fp32 and are scattered into ``out_f32`` after copying the screen."""
    import torch
    amax = x2.abs().amax().float().clamp_min(1e-12)
    xq, xsf = quant(x2, FP4_RANGE / amax)
    out = gemm(xq, xsf, 1.0 / g_w)  # = acc / g_w (bf16)
    out.mul_(amax / FP4_RANGE)  # * 1/g_x, on device
    top = out.topk(min(RESCORE, out.shape[-1]), dim=-1).indices  # [M, R]
    if out_dtype is None or out_dtype == out.dtype:
        exact = exact_rows(w, top, x2)  # [M, R] bf16
        return out.scatter_(1, top, exact)
    if out_dtype != torch.float32:
        raise ValueError(f"{MARKER} unsupported out_dtype={out_dtype!r} (want bf16 or float32)")
    exact = exact_rows(w, top, x2, out_dtype=torch.float32)  # [M, R] fp32
    dst = out_f32 if out_f32 is not None else torch.empty(
        out.shape, dtype=torch.float32, device=out.device)
    dst.copy_(out)
    return dst.scatter_(1, top, exact)


def replay(st, x2, out_dtype=None):
    """Graph hot path: x2 [M, K] -> view of the static out rows [M, N].
    When M maps to a larger high-M bucket ``cap_m > M``, zeroes ``gx[M:cap_m]``
    before replay so dynamic activation ``amax`` is unaffected by stale rows."""
    import torch
    m = x2.shape[0]
    gm = st.get("graph_m")
    cap_m = gm[m] if gm is not None else m
    st["gx"][:m].copy_(x2)
    if cap_m > m:
        st["gx"][m:cap_m].zero_()
    if out_dtype == torch.float32:
        st["graphs_f32"][m].replay()
        return st["gout_f32"][:m]
    st["graphs"][m].replay()
    return st["gout"][:m]


def greedy_ok(ref, got) -> bool:
    """Every row's argmax under ``got`` is the stock argmax, or a near-tie
    of it (within bf16 resolution of the row max: accumulation order may
    legitimately flip exact bf16 ties)."""
    import torch
    ref = ref.float()
    pick = ref.gather(-1, got.float().argmax(-1, keepdim=True)).squeeze(-1)
    best = ref.max(-1).values
    return bool(torch.all(pick >= best - best.abs().clamp_min(1.0) * 2.0 ** -7))


# ---------------------------------------------------------------------------
# exact reference on sampled rows (numpy; shared by the load oracle + tests)
# ---------------------------------------------------------------------------
def sf_index(rows, nkb: int):
    """Flat byte offsets [len(rows), nkb] of rows' scales in a 128x4-swizzled
    scale buffer (vLLM swizzle_blockscale)."""
    rows = np.asarray(rows, dtype=np.int64)[:, None]
    kb = np.arange(nkb, dtype=np.int64)[None, :]
    return sf_offset(rows, kb, -(-nkb // 4) * 4)


def ref_logits(xq, xsf_bits, wq_rows, wsf_bits_rows, g_x: float, g_w: float):
    """fp32 [M, R] = dequant(x) @ dequant(W[rows]).T / (g_x * g_w); scales
    given as raw e4m3 bits in row-major [rows, K/16]."""
    a = dequant(np.asarray(xq), e4m3_bits_to_f32(np.asarray(xsf_bits)))
    b = dequant(np.asarray(wq_rows), e4m3_bits_to_f32(np.asarray(wsf_bits_rows)))
    return (a @ b.T / (np.float32(g_x) * np.float32(g_w))).astype(np.float32)


def fidelity(ref, got) -> dict:
    """Stock-vs-NVFP4 logits: relative error, cosine, top-1 (greedy) agreement."""
    import torch
    ref, got = ref.float(), got.float()
    return dict(rel=float((got - ref).norm() / ref.norm().clamp_min(1e-30)),
                cos=float(torch.nn.functional.cosine_similarity(
                    got.flatten(), ref.flatten(), dim=0)),
                top1=float((got.argmax(-1) == ref.argmax(-1)).float().mean()))


# ---------------------------------------------------------------------------
# device side (SM120 + oxide bundle + vLLM)
# ---------------------------------------------------------------------------
def _device_ops(native):
    from unittest import mock

    import torch
    from vllm._custom_ops import scaled_fp4_quant
    from vllm.utils.flashinfer import has_flashinfer
    try:
        from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm_out
    except ImportError:  # vLLM 0.31.1 dropped the _out helper; the same FlashInfer call, into out
        def flashinfer_scaled_fp4_mm_out(a, b, block_scale_a, block_scale_b, alpha, out, out_dtype,
                                         use_8x4_sf_layout, backend):
            from flashinfer import mm_fp4

            if backend in ("cutlass", "cudnn"):
                block_scale_a, block_scale_b = block_scale_a.view(torch.uint8), block_scale_b.view(torch.uint8)
            mm_fp4(a, b, block_scale_a, block_scale_b, alpha, out_dtype or out.dtype, out=out,
                   block_size=16, use_8x4_sf_layout=use_8x4_sf_layout, backend=backend)
            return out

    from suffix_hybrid.kernels.nvfp4_gemm import _graph_us
    from suffix_hybrid.kernels.nvfp4_linear import AUTOROUTE_REPS

    from suffix_hybrid.helion_kernels import backend as helion_backend
    from suffix_hybrid.kernels.nvfp4_linear import HELION_ENV
    hb = helion_backend(HELION_ENV)
    hx = None
    if hb != "oxide":
        from suffix_hybrid.helion_kernels import nvfp4_gemm as hx

    def prepare(w):
        """bf16 [N, K] -> dict(wq, wsf, g_w, launch, partial, hx). Load time only."""
        n, k = w.shape
        amax = float(torch.linalg.vector_norm(w, float("inf")).float())  # no |W| copy
        g_w = FP4_RANGE / max(amax, 1e-12)
        wq, wsf = scaled_fp4_quant(
            w, torch.tensor(g_w, dtype=torch.float32, device=w.device),
            is_sf_swizzled_layout=True)
        max_m = max_m_env()
        if backend_env() == "ours":
            max_m = min(max_m, OXIDE_MAX_M)
        oxide_max_m = min(max_m, OXIDE_MAX_M)
        # (splits, flags) per M <= OXIDE_MAX_M, fixed at load (no planning in the hot path)
        launch = [(0, 0)] + [(pl["splits"], pl["flags"]) for pl in
                             (plan(n, k, m, prequant=True)
                              for m in range(1, oxide_max_m + 1))]
        # per M <= OXIDE_MAX_M: the Helion kernel (helion_kernels.nvfp4_gemm.prepare) or None = oxide
        hxp = hx.prepare(n, k, True, oxide_max_m, hb) if hx is not None else None
        if hxp is not None:
            _log(f"HELION {n}x{k} ({HELION_ENV}={hb}): {hx.describe(hxp)}")
        default_backend = ([None] + ["ours"] * oxide_max_m
                           + ["flashinfer"] * max(0, max_m - oxide_max_m))
        return dict(hx=hxp, n=n, k=k, w=w, wq=wq, wsf=wsf, g_w=g_w, max_m=max_m,
                    splits=launch[oxide_max_m][0], launch=launch,
                    backend=default_backend,  # select() sets it
                    alpha_w=torch.full((1,), 1.0 / g_w, dtype=torch.float32, device=w.device),
                    partial=torch.empty(max(1, partial_elems(n, k, oxide_max_m),
                                            hx.partial_elems(n, [hxp]) if hxp else 0),
                                        dtype=torch.float32, device=w.device),
                    counters=torch.zeros(-(-n // 32), dtype=torch.int32, device=w.device))

    def quant(x2, g):
        return scaled_fp4_quant(x2, g, is_sf_swizzled_layout=True)

    def run(st, x2, out=None, backend=None, out_dtype=None, out_f32=None):
        dev = x2.device
        backend = backend or st["backend"][x2.shape[0]]

        def gemm(xq, xsf, alpha):
            m = xq.shape[0]
            o = out if out is not None else torch.empty(
                m, st["n"], dtype=torch.bfloat16, device=dev)
            if backend == "flashinfer":  # vLLM ModelOpt NVFP4 linear's GEMM, into o
                return flashinfer_scaled_fp4_mm_out(
                    xq, st["wq"].t(), xsf, st["wsf"].t(), st["alpha_w"], out=o,
                    out_dtype=torch.bfloat16, use_8x4_sf_layout=False, backend="cutlass")
            if m > OXIDE_MAX_M:
                raise RuntimeError(
                    f"{MARKER} backend={backend!r} cannot run M={m} (> {OXIDE_MAX_M}); "
                    f"M > {OXIDE_MAX_M} requires flashinfer")
            splits, flags = st["launch"][m]
            ops = hx if st.get("hx") and st["hx"][m] else native  # same call
            ops.nvfp4_gemm_q_cuda(xq, xsf, st["wq"], st["wsf"], st["partial"], o,
                                  alpha, splits,
                                  torch.cuda.current_stream(dev).cuda_stream,
                                  flags, st["counters"])
            return o
        return logits_nvfp4(x2, st["w"], st["g_w"], quant, gemm,
                            out_dtype=out_dtype, out_f32=out_f32)

    def capture(st, out_dtype=None):
        """Capture CUDA graphs of run() for M in graph_capture_ms(graph_max_m)
        (dense 1..min(graph_max_m, 64) plus HIGH_M_GRAPH_BUCKETS up to
        graph_max_m = min(max_m, graph_max_m_env())) over static gx / gout
        (and gout_f32 for out_dtype=torch.float32; shared pool), then run a
        bit-identity check graph vs eager (fatal). M > graph_max_m runs eager
        (or directly inside vLLM's own CUDA graph capture) on FlashInfer.
        Load time only."""
        want_f32 = out_dtype == torch.float32
        if out_dtype is not None and out_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"{MARKER} capture: unsupported out_dtype={out_dtype!r}")
        dev = st["w"].device
        graph_max_m = min(st["max_m"], graph_max_m_env())
        cap_ms = graph_capture_ms(graph_max_m)
        cur = torch.cuda.current_stream(dev)
        gx = st.get("gx")
        if gx is None:
            gx = torch.zeros(graph_max_m, st["k"], dtype=torch.bfloat16, device=dev)
        gout = st.get("gout")
        if gout is None:
            gout = torch.empty(graph_max_m, st["n"], dtype=torch.bfloat16, device=dev)
        gout_f32 = st.get("gout_f32")
        if want_f32 and gout_f32 is None:
            gout_f32 = torch.empty(graph_max_m, st["n"], dtype=torch.float32, device=dev)
        pool = st.get("graph_pool") or torch.cuda.graph_pool_handle()
        s, captured = torch.cuda.Stream(dev), {}
        s.wait_stream(cur)
        # torch.cuda.graph() runs gc.collect() + empty_cache() per capture;
        # skip them for our small captures (vLLM's capture does the same)
        with torch.cuda.stream(s), mock.patch("gc.collect", lambda *a: 0), \
                mock.patch("torch.cuda.empty_cache", lambda: None):
            for m in cap_ms:
                if want_f32:
                    run(st, gx[:m], gout[:m], out_dtype=torch.float32,
                        out_f32=gout_f32[:m])
                else:
                    run(st, gx[:m], gout[:m])  # warm-up (topk / Triton workspaces)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=s):
                    if want_f32:
                        run(st, gx[:m], gout[:m], out_dtype=torch.float32,
                            out_f32=gout_f32[:m])
                    else:
                        run(st, gx[:m], gout[:m])
                captured[m] = g
        cur.wait_stream(s)
        graphs = [None]
        graph_m = [0]
        for m in range(1, graph_max_m + 1):
            b = graph_bucket_for_m(m, graph_max_m)
            graphs.append(captured[b])
            graph_m.append(b)
        if want_f32:
            st.update(gx=gx, gout=gout, gout_f32=gout_f32, graph_pool=pool,
                      graph_m=graph_m, graphs_f32=graphs)
        else:
            st.update(gx=gx, gout=gout, graph_pool=pool,
                      graph_m=graph_m, graphs=graphs)
        tag = " [fp32]" if want_f32 else ""
        check_ms = sorted(
            {m for m in ORACLE_MS if m <= graph_max_m and m in captured}
            | ({graph_max_m} if graph_max_m > GRAPH_MAX_M else set())
        )
        gen = torch.Generator(device=dev).manual_seed(1)
        for m in check_ms:
            x = torch.randn(m, st["k"], generator=gen, device=dev, dtype=torch.bfloat16)
            want = run(st, x, out_dtype=out_dtype)
            if not torch.equal(replay(st, x, out_dtype=out_dtype), want):
                raise RuntimeError(f"{MARKER} GRAPH CHECK FAIL{tag} N={st['n']} K={st['k']} "
                                   f"M={m}: graph replay != eager (set {GRAPH_ENV}=0)")
        # Verify bucket padding zero-fill (adversarial stale rows in gx[m:cap_m])
        pad_m = GRAPH_MAX_M + 1
        if pad_m < graph_max_m and graph_m[pad_m] > pad_m:
            cap_m = graph_m[pad_m]
            x = torch.randn(pad_m, st["k"], generator=gen, device=dev, dtype=torch.bfloat16)
            st["gx"][pad_m:cap_m].fill_(1e4)
            got_pad = replay(st, x, out_dtype=out_dtype).clone()
            x_pad = torch.zeros(cap_m, st["k"], device=dev, dtype=torch.bfloat16)
            x_pad[:pad_m].copy_(x)
            want_pad = run(st, x_pad, out_dtype=out_dtype)[:pad_m]
            if not torch.equal(got_pad, want_pad):
                raise RuntimeError(f"{MARKER} GRAPH CHECK FAIL{tag} N={st['n']} K={st['k']} "
                                   f"M={pad_m} (bucket {cap_m}): padded replay != zero-padded eager")
        # vLLM empties the allocator cache after load: replay again afterwards so a
        # graph that depends on cache-owned memory dies here, not mid-warmup
        torch.cuda.empty_cache()
        for m in check_ms:
            x = torch.randn(m, st["k"], generator=gen, device=dev, dtype=torch.bfloat16)
            if not torch.equal(replay(st, x, out_dtype=out_dtype),
                               run(st, x, out_dtype=out_dtype)):
                raise RuntimeError(f"{MARKER} GRAPH CHECK FAIL{tag} N={st['n']} K={st['k']} "
                                   f"M={m}: graph replay != eager after empty_cache")
        torch.cuda.synchronize(dev)

    def select(st, mode=None):
        """st["backend"] per M (select_backends): FlashInfer autotuned first
        at the timed M points (<= 64) plus high-M points (80..256 up to max_m),
        then cold-L2 timing of the whole hot path per backend for M <= 64
        (M > 64 always uses FlashInfer). Load time."""
        from suffix_hybrid.kernels.nvfp4_linear import autoroute_ms
        n, k, dev = st["n"], st["k"], st["w"].device
        mode = mode or backend_env()
        if mode != "ours" and not has_flashinfer():
            if mode == "flashinfer":
                raise RuntimeError(f"{BACKEND_ENV}=flashinfer but FlashInfer is not installed")
            mode = "ours"
            st["max_m"] = min(st["max_m"], OXIDE_MAX_M)
            _log(f"BACKEND: FlashInfer not installed -> ours (M<={st['max_m']})")
        if mode == "ours" and st["max_m"] > OXIDE_MAX_M:
            st["max_m"] = OXIDE_MAX_M
        max_m = st["max_m"]
        oxide_max_m = min(max_m, OXIDE_MAX_M)
        gen = torch.Generator(device=dev).manual_seed(n + k)
        if st.get("hx"):  # compile every Helion bucket (once per shape) before any capture
            for m in hx.warm_ms(oxide_max_m):
                run(st, torch.randn(m, k, generator=gen, device=dev, dtype=torch.bfloat16),
                    backend="ours")
        xs = {m: torch.randn(m, k, generator=gen, device=dev, dtype=torch.bfloat16)
              for m in autoroute_ms(oxide_max_m)}
        if mode != "ours":
            fi_extra = sorted(
                set(flashinfer_tune_ms(max_m))
                | set(high_m_graph_buckets(min(max_m, graph_max_m_env())))
            )
            try:
                from flashinfer.autotuner import autotune
                with autotune(True):
                    for x in xs.values():
                        run(st, x, backend="flashinfer")
                    for m in fi_extra:
                        run(st, torch.randn(m, k, generator=gen, device=dev,
                                            dtype=torch.bfloat16),
                            backend="flashinfer")
                torch.cuda.synchronize(dev)
            except ImportError:
                pass

        def time_fn(ms):
            l2 = int(getattr(torch.cuda.get_device_properties(dev), "L2_cache_size", 0)
                     or 128 << 20)
            buf = torch.zeros(max(2 * l2, 256 << 20) // 4, dtype=torch.float32, device=dev)
            flush = lambda: buf.sum()  # reads: clean lines, no write-back in the window
            times = {b: {m: _graph_us(lambda s, b=b, x=xs[m]: run(st, x, backend=b),
                                      dev, AUTOROUTE_REPS, flush) for m in ms}
                     for b in BACKENDS}
            del buf
            torch.cuda.empty_cache()
            return times

        st["backend"] = select_backends(n, k, max_m, time_fn, mode)

    return prepare, quant, run, capture, select


def load_oracle(st, run, quant, stock, n_rows=256, seed=0, max_m=None) -> dict:
    """FATAL checks: (1) the NVFP4 screen vs the exact quantized reference on
    n_rows sampled vocab rows that were NOT re-scored (<= PLUMB_REL); (2)
    greedy agreement with the stock bf16 head on every row (``greedy_ok``).
    Logged: rel / cos / top-1 vs stock (rel is the tail's W4A4 noise).
    ``stock(x)`` -> bf16 logits [M, N]."""
    import torch
    n, k = st["n"], st["k"]
    dev = st["wq"].device
    cap = st.get("max_m", MAX_M) if max_m is None else max_m
    rows = np.linspace(0, n - 1, min(n_rows, n)).astype(np.int64)
    idx = torch.from_numpy(sf_index(rows, k // 16).reshape(-1)).to(dev)
    wsf_rows = st["wsf"].view(torch.uint8).reshape(-1)[idx].view(len(rows), -1).cpu().numpy()
    wq_rows = st["wq"][torch.from_numpy(rows).to(dev)].cpu().numpy()
    gen = torch.Generator(device=dev).manual_seed(seed)
    res = {"plumb_rel": 0.0}
    for m in (m for m in ORACLE_MS if m <= cap):
        x = torch.randn(m, k, generator=gen, device=dev, dtype=torch.bfloat16)
        got = run(st, x)
        amax = float(x.abs().amax().float())
        g_x = FP4_RANGE / amax
        xq, xsf = quant(x, torch.tensor(g_x, dtype=torch.float32, device=dev))
        xsf_bits = xsf.view(torch.uint8).reshape(-1)[
            torch.from_numpy(sf_index(np.arange(m), k // 16).reshape(-1)).to(dev)
        ].view(m, -1).cpu().numpy()
        ref = torch.from_numpy(ref_logits(xq.cpu().numpy(), xsf_bits, wq_rows, wsf_rows,
                                          g_x, st["g_w"]))
        sub = got.float()[:, torch.from_numpy(rows).to(dev)].cpu()
        top = got.float().topk(min(RESCORE, n), dim=-1).indices.cpu().numpy()
        # screen-only cells, per input row (a [1, R] mask broke M > 1: gemma
        # dev pods 2026-09-28 "mask [1, 256] ... indexed tensor [4, 256]")
        keep = torch.from_numpy(np.stack([~np.isin(rows, top[i]) for i in range(m)]))
        rel = float((sub - ref)[keep].norm() / ref[keep].norm().clamp_min(1e-30))
        want = stock(x)
        if not rel <= PLUMB_REL or not torch.isfinite(got).all():
            raise RuntimeError(f"{MARKER} LOAD ORACLE FAIL N={n} K={k} M={m}: "
                               f"rel_vs_exact={rel:.3e} (> {PLUMB_REL})")
        if not greedy_ok(want, got):
            raise RuntimeError(f"{MARKER} LOAD ORACLE FAIL N={n} K={k} M={m}: greedy "
                               "argmax differs from the stock bf16 head")
        res["plumb_rel"] = max(res["plumb_rel"], rel)
        res[f"m{m}"] = fidelity(want, got)
    return res


def _make_head_cls(native):
    import torch
    from vllm.model_executor.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        UnquantizedEmbeddingMethod,
    )
    from suffix_hybrid import oxide_kernels

    prepare, quant, run, capture, select = _device_ops(native)

    class SuffixNvFp4LMHeadMethod(UnquantizedEmbeddingMethod):
        """Stock bf16 head + NVFP4 copy for M <= max M decode rows."""
        supports_pre_processed_weights = False  # IPC weight cache: fail loud

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def tie_weights(self, layer, embed_tokens):
            return self.inner.tie_weights(layer, embed_tokens)

        def process_weights_after_loading(self, layer):
            self.inner.process_weights_after_loading(layer)
            layer._sfx_lmhead = None
            if _current_model_tag() == "eagle_head":
                _log("skipping eagle_head placeholder lm_head")
                return
            if _has_active_lora_extra_vocab(layer):
                _state["stock"] += 1
                _log(f"lm_head stays bf16: active LoRA extra vocab ({type(layer).__name__})")
                return
            w = layer.weight
            n, k = w.shape
            why = eligible(n, k, str(w.dtype)) or (None if w.is_cuda else "not on CUDA")
            if why is not None:
                _state["stock"] += 1
                _log(f"lm_head N={n} K={k} stays bf16: {why}")
                return
            oxide_kernels.ensure_loaded(FAMILY, w.device.index, params=PARAMS)
            st = prepare(w)
            if (n, k) not in _state["backend"]:  # timed once per shape
                select(st)
                _state["backend"][(n, k)] = st["backend"]
            st["backend"] = _state["backend"][(n, k)]
            st["max_m"] = len(st["backend"]) - 1
            for b in sorted(set(st["backend"][1:])):
                key = (n, k, st["g_w"], b)
                if key in _state["oracle"]:
                    continue
                b_max_m = min(st["max_m"], OXIDE_MAX_M) if b == "ours" else st["max_m"]
                r = load_oracle(st, lambda s, x, b=b: run(s, x, backend=b), quant,
                                lambda x: self.inner.apply(layer, x), max_m=b_max_m)
                torch.cuda.synchronize(w.device)
                _state["oracle"][key] = r
                fid = " ".join(f"M={m[1:]}:rel={v['rel']:.3f},cos={v['cos']:.5f},"
                               f"top1={v['top1']:.2f}" for m, v in r.items() if m != "plumb_rel")
                _log(f"LOAD ORACLE PASS [{b}] N={n} K={k} splits={st['splits']} "
                     f"rel_vs_exact={r['plumb_rel']:.2e}; vs bf16 (random x) {fid}")
            if graph_on():
                capture(st)
                gm = len(st["graphs"]) - 1
                n_cap = len(graph_capture_ms(gm))
                buckets_note = (f" ({n_cap} graphs, buckets {','.join(map(str, high_m_graph_buckets(gm)))})"
                                if gm > GRAPH_MAX_M else "")
                extra = (f" (M={gm + 1}..{st['max_m']} eager/in-graph flashinfer)"
                         if st["max_m"] > gm else "")
                _log(f"GRAPHS N={n} K={k}: M=1..{gm} captured{buckets_note}, "
                     f"bit-identical to eager{extra}")
                if _model_head_dtype() == torch.float32:
                    capture(st, out_dtype=torch.float32)
                    _log(f"GRAPHS [fp32] N={n} K={k}: M=1..{gm} captured{buckets_note}, "
                         f"bit-identical to eager{extra}")
            layer._sfx_lmhead = st
            _state["heads"] += 1

        def _fallback_fp32(self, layer, x, bias):
            flat = x.reshape(-1, x.shape[-1])
            if x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and layer.weight.dtype == x.dtype:
                out = torch.mm(flat, layer.weight.t(), out_dtype=torch.float32)
                if bias is not None:
                    out = out + bias.to(torch.float32)
                return out.reshape(*x.shape[:-1], -1)
            return torch.nn.functional.linear(
                x.float(),
                layer.weight.float(),
                bias.float() if bias is not None else None,
            )

        def apply(self, layer, x, bias=None, out_dtype=None):
            st = getattr(layer, "_sfx_lmhead", None)
            rows = x.numel() // x.shape[-1] if x.numel() else 0
            want_f32 = out_dtype == torch.float32
            dtype_ok = out_dtype is None or out_dtype in (torch.bfloat16, torch.float32)
            shape_ok = (st is not None and (
                not hasattr(layer, "weight")
                or tuple(layer.weight.shape) == (st["n"], st["k"])
            ))
            if (st is None or bias is not None or x.dtype != torch.bfloat16
                    or not dtype_ok or not shape_ok
                    or _has_active_lora_extra_vocab(layer)
                    or not 1 <= rows <= st["max_m"]):
                if want_f32:
                    return self._fallback_fp32(layer, x, bias)
                return self.inner.apply(layer, x, bias)
            x2 = x.reshape(rows, st["k"])
            graph_key = "graphs_f32" if want_f32 else "graphs"
            if (graph_key in st and rows < len(st[graph_key])
                    and not torch.cuda.is_current_stream_capturing()):
                out = replay(st, x2, out_dtype=out_dtype)
            else:  # gate off, M > GRAPH_MAX_M, fp32 graphs not captured, or inside a foreign capture
                out = run(st, x2, out_dtype=out_dtype)
            if not _state["active"]:
                _state["active"] = True
                _log(summary())
            return out.view(*x.shape[:-1], st["n"])

    class SuffixNvFp4ParallelLMHead(ParallelLMHead):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            qm = type(self.quant_method).__name__
            if qm in ("UnquantizedEmbeddingMethod", "UnquantizedLinearMethod"):
                self.quant_method = SuffixNvFp4LMHeadMethod(self.quant_method)
            else:  # a checkpoint-quantized head: not ours to replace
                _log(f"lm_head keeps {qm} (checkpoint-quantized)")

    return SuffixNvFp4ParallelLMHead


def _make_logits_processor_cls():
    import torch
    from vllm.model_executor.layers.logits_processor import LogitsProcessor

    class SuffixNvFp4LogitsProcessor(LogitsProcessor):
        """Route ``head_dtype=float32`` decode projections through the NVFP4
        screen + exact fp32 top-R rescore on ``ParallelLMHead``."""

        def _apply_head(self, lm_head, hidden_states, embedding_bias):
            st = getattr(lm_head, "_sfx_lmhead", None)
            rows = (hidden_states.numel() // hidden_states.shape[-1]
                    if hidden_states.numel() else 0)
            if (
                self.head_dtype == torch.float32
                and st is not None
                and not _has_active_lora_extra_vocab(lm_head)
                and embedding_bias is None
                and hidden_states.dtype == torch.bfloat16
                and 1 <= rows <= st["max_m"]
                and (not hasattr(lm_head, "weight")
                     or tuple(lm_head.weight.shape) == (st["n"], st["k"]))
            ):
                return lm_head.quant_method.apply(
                    lm_head, hidden_states, bias=None, out_dtype=torch.float32
                )
            return super()._apply_head(lm_head, hidden_states, embedding_bias)

    return SuffixNvFp4LogitsProcessor


def _first_forward_check(module, args):
    """Engagement check at the first module call after load (before graph
    capture): gate on but no head converted -> fail startup, loud."""
    h = _state.pop("hook", None)
    if h is not None:
        h.remove()
    if _state["checked"]:
        return
    _state["checked"] = True
    if _state["heads"] == 0:
        msg = (f"{MARKER} NVFP4 lm_head NOT ENGAGED with {GATE}=1: 0 heads converted "
               f"({_state['stock']} stayed bf16) — see the lines above")
        _log(msg)
        raise RuntimeError(msg)
    _log(f"SELECTION: {_state['heads']} lm_head(s) on NVFP4, {_state['stock']} bf16")


def register():
    """vllm.general_plugins entry point. No-op unless SUFFIX_NVFP4_LMHEAD=1."""
    if not gate_on():
        return None
    if _state["armed"]:
        return _state
    import torch
    from suffix_hybrid import oxide_kernels
    from vllm.model_executor.custom_op import PluggableLayer, op_registry_oot

    native = oxide_kernels.native()
    max_m = max_m_env()  # malformed env: fail at startup
    req_graph_max_m = graph_max_m_env()  # malformed env: fail at startup
    mode = backend_env()
    if mode == "ours":
        raw_max_m = os.environ.get(MAX_M_ENV, "").strip()
        if raw_max_m and max_m > OXIDE_MAX_M:
            raise ValueError(
                f"{BACKEND_ENV}=ours supports M<={OXIDE_MAX_M}, "
                f"cannot combine with {MAX_M_ENV}={max_m}")
        max_m = min(max_m, OXIDE_MAX_M)
    from suffix_hybrid.helion_kernels import backend as helion_backend
    from suffix_hybrid.kernels.nvfp4_linear import HELION_ENV
    hb = helion_backend(HELION_ENV)
    for fn in ("nvfp4_gemm_q_cuda",):
        if not hasattr(native, fn):
            raise RuntimeError(f"{GATE}=1 but _native lacks {fn} (oxide-kernels build)")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 12:
        raise RuntimeError(f"{GATE}=1: the NVFP4 GEMM cubin is sm_120a SASS (cc 12.x only)")
    if not any(k["name"] == FAMILY for k in oxide_kernels.manifest()["kernels"]):
        raise RuntimeError(f"{GATE}=1 but the oxide manifest has no {FAMILY!r} cubin")
    if "ParallelLMHead" in op_registry_oot:
        raise RuntimeError(f"{GATE}=1: ParallelLMHead already OOT-replaced by "
                           f"{op_registry_oot['ParallelLMHead']}")
    if "LogitsProcessor" in op_registry_oot:
        raise RuntimeError(f"{GATE}=1: LogitsProcessor already OOT-replaced by "
                           f"{op_registry_oot['LogitsProcessor']}")
    PluggableLayer.register_oot(_make_head_cls(native), name="ParallelLMHead")
    PluggableLayer.register_oot(_make_logits_processor_cls(), name="LogitsProcessor")
    _state["hook"] = torch.nn.modules.module.register_module_forward_pre_hook(
        _first_forward_check)
    _state["armed"] = True
    graph_max_m = min(max_m, req_graph_max_m)
    if graph_max_m > GRAPH_MAX_M:
        b_str = ",".join(map(str, high_m_graph_buckets(graph_max_m)))
        tail = (f", eager/in-graph flashinfer M={graph_max_m + 1}..{max_m}"
                if max_m > graph_max_m else "")
        graph_note = f", graphs M<={graph_max_m} (1..{GRAPH_MAX_M} + buckets {b_str}){tail}"
    elif max_m > graph_max_m:
        graph_note = (f", graphs M<={graph_max_m}, eager/in-graph flashinfer "
                      f"M={graph_max_m + 1}..{max_m}")
    else:
        graph_note = ""
    _log(f"armed: ParallelLMHead + LogitsProcessor OOT-registered (M<={max_m} -> "
         f"NVFP4 decode GEMM{graph_note}, bf16/fp32 head_dtype, else stock; {HELION_ENV}={hb})")
    return _state


def summary() -> str:
    picks = {f"{n}x{k}": "/".join(f"{b}:{c[1:].count(b)}M" for b in BACKENDS if b in c)
             for (n, k), c in _state["backend"].items()}
    return (f"NVFP4 lm_head ACTIVE: {_state['heads']} head(s) on NVFP4 ({picks}), "
            f"{_state['stock']} stay bf16")


# ---------------------------------------------------------------------------
# in-pod CLI (no model): synthetic heads at our three shapes
# ---------------------------------------------------------------------------
def _synthetic(n, k, dev, seed=0):
    import torch
    g = torch.Generator(device=dev).manual_seed(seed)
    return (torch.randn(n, k, generator=g, device=dev) * 0.02).to(torch.bfloat16)


def main(argv=None) -> int:
    import torch
    from suffix_hybrid import oxide_kernels
    mode = (argv or sys.argv[1:] or ["oracle"])[0]
    try:
        native = oxide_kernels.native()
        if torch.cuda.get_device_capability()[0] != 12:
            raise RuntimeError("sm_120a SASS needs cc 12.x")
        oxide_kernels.ensure_loaded(FAMILY, params=PARAMS)
        prepare, quant, run, capture, select = _device_ops(native)
        dev = torch.device("cuda", torch.cuda.current_device())
        for name, (n, k) in SHAPES.items():
            w = _synthetic(n, k, dev)
            st = prepare(w)
            select(st)  # logs the cold-L2 BACKEND line (auto)
            for b in BACKENDS if mode in ("oracle", "both") else ():  # both, chosen or not
                b_max_m = min(st["max_m"], OXIDE_MAX_M) if b == "ours" else st["max_m"]
                r = load_oracle(st, lambda s, x, b=b: run(s, x, backend=b), quant,
                                lambda x: x @ w.t(), max_m=b_max_m)
                _log(f"ORACLE [{b}] {name} N={n} K={k}: rel_vs_exact={r['plumb_rel']:.2e} "
                     + " ".join(f"{m}={v}" for m, v in r.items() if m != "plumb_rel"))
            if mode in ("bench", "both"):
                bench_ms = sorted({m for m in (1, 4, 16, 64, 80, 128, 160, 256)
                                   if m <= st["max_m"]} | {st["max_m"]})
                for m in bench_ms:
                    x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
                    t = [_graph_us(lambda: x @ w.t(), dev), _graph_us(lambda: run(st, x), dev)]
                    roof = [n * k * 2 / 1.79e6, n * k * 0.5625 / 1.79e6]
                    _log(f"bench {name} M={m} N={n} K={k}: bf16 {t[0]:.1f} us "
                         f"(roofline {roof[0]:.1f}), nvfp4 {t[1]:.1f} us (roofline "
                         f"{roof[1]:.1f}), saved {t[0] - t[1]:.1f} us/step")
        if mode in ("oracle", "both"):
            _log(f"NVFP4-LMHEAD ORACLE PASS ({len(SHAPES)} shapes)")
        return 0
    except Exception as exc:
        _log(f"NVFP4-LMHEAD {mode.upper()} FAIL: {type(exc).__name__}: {exc}")
        return 1


def _graph_us(fn, dev, iters=100):
    import torch
    s = torch.cuda.Stream(dev)
    s.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.stream(s):
        fn()
        torch.cuda.synchronize(dev)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s):
            fn()
    torch.cuda.current_stream(dev).wait_stream(s)
    g.replay()
    torch.cuda.synchronize(dev)
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    torch.cuda.synchronize(dev)
    return e0.elapsed_time(e1) * 1000.0 / iters


if __name__ == "__main__":
    sys.exit(main())
