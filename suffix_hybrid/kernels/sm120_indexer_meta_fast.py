# SPDX-License-Identifier: Apache-2.0
"""SM120 fast DSA indexer metadata builder (``SUFFIX_SM120_INDEXER_META_FAST=1``).

Hooks ``vllm.v1.attention.backends.mla.indexer`` (``DeepseekV32IndexerMetadataBuilder``)
on SM120 GPUs (cc 12.x) to eliminate three per-step decode metadata overheads:

1. **Skip dead ``get_paged_mqa_logits_metadata``** in both ``build()`` and
   ``update_draft_decode_metadata()`` ONLY when the active MQA-logits backend
   is verified not to read ``schedule_metadata`` (``SUFFIX_ML5_INDEXER=1``,
   ``ml5_dsa_indexer.is_active()``, or the non-vendor ``deep_gemm`` SM120
   Triton fallback). Fails closed (refuses to skip with a loud log line and
   executes stock ``get_paged_mqa_logits_metadata``) whenever stock/vendored
   DeepGEMM would consume ``schedule_metadata``.
2. **Native grouped decode (``_supports_native_decode``)** when
   ``SUFFIX_ML5_INDEXER=1`` (or ``ml5_dsa_indexer.is_active()``): returns
   ``True`` for ``next_n in (1, 2, 4, 5)`` so ``build()`` never flattens or
   copies ``[B, 8192]`` ``block_table`` rows into ``expanded_block_table_buffer``.
3. **1-launch Triton pure-decode metadata kernel**
   (``_fused_indexer_decode_meta_kernel``, ``grid=(1,)``): on the common
   uniform pure-decode path (``num_prefills == 0``, ``dcp_world_size == 1``,
   ``compress_ratio == 1``, ``not use_pcp``, ``num_tokens == num_reqs * max_query_len``),
   writes ``decode_lens_buffer[:B]``, ``per_req_decode_lens_buffer[:B]``, and
   ``decode_seq_lens_buffer[:B*G]`` (clamped ``>= 0``, preserving exact view
   addresses for CUDA graphs) in a single Triton launch without ``torch.diff``
   or ``.item()`` host syncs. Ragged, padded-0, DCP, PCP, compressed, or
   prefill/mixed batches fall cleanly through to the verified original ``build()``.

Gate: ``SUFFIX_SM120_INDEXER_META_FAST=1`` (default OFF; SM120-only; inert with
one log line off-SM120; fail-closed on anchor drift).
"""
from __future__ import annotations

import __future__
import ast
import importlib
import linecache
import os
import sys
import textwrap
from pathlib import Path
from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only host (unit tests, AST inspection)
    triton = None
    tl = None


GATE_ENV = "SUFFIX_SM120_INDEXER_META_FAST"
TARGET_MODULE = "vllm.v1.attention.backends.mla.indexer"
MARKER = "[suffix sm120-indexer-meta-fast]"
MARKER_ATTR = "__suffix_sm120_indexer_meta_fast_installed__"
NATIVE_DECODE_NEXT_NS = (1, 2, 4, 5)
_BLOCK_B = 256
_BLOCK_T = 256

_LOGGED_KEYS: set[str] = set()


class PatchDriftError(RuntimeError):
    """Target indexer module does not match the pinned anchors: fail closed."""


def _jit(fn=None, **kwargs):
    """Wrap as ``@triton.jit`` when Triton is installed; no-op on CPU test hosts."""
    if triton is not None:
        return triton.jit(fn, **kwargs) if fn is not None else triton.jit(**kwargs)
    if fn is not None:
        return fn
    return lambda f: f


def _log(msg: str) -> None:
    print(f"{MARKER} {msg}", file=sys.stderr, flush=True)


def _log_once(key: str, msg: str) -> None:
    if key not in _LOGGED_KEYS:
        _LOGGED_KEYS.add(key)
        _log(msg)


def is_enabled() -> bool:
    """True iff ``SUFFIX_SM120_INDEXER_META_FAST=1``."""
    return os.environ.get(GATE_ENV, "").strip() == "1"


def is_sm120(capability: tuple[int, int] | None = None) -> bool:
    if capability is None:
        try:
            if not torch.cuda.is_available():
                return False
            capability = tuple(torch.cuda.get_device_capability())
        except Exception:
            return False
    return capability[0] == 12


# ---------------------------------------------------------------------------
# Schedule-metadata consumer verification (fail closed!)
# ---------------------------------------------------------------------------
def _ml5_indexer_enabled() -> bool:
    if os.environ.get("SUFFIX_ML5_INDEXER", "").strip() == "1":
        return True
    mod = sys.modules.get("suffix_hybrid.kernels.ml5_dsa_indexer")
    if mod is not None and callable(getattr(mod, "is_active", None)):
        return bool(mod.is_active())
    return False


def can_skip_schedule_metadata(deep_gemm_mod: Any = None) -> tuple[bool, str]:
    """Verify whether ``get_paged_mqa_logits_metadata`` is provably dead.

    Returns ``(True, reason)`` ONLY when either:
      1. ``SUFFIX_ML5_INDEXER=1`` or ``ml5_dsa_indexer.is_active()`` is True
         (our native H=4 Triton indexer ignores ``schedule_metadata`` and fails
         closed on any H != 4); OR
      2. The SM120 ``deep_gemm`` shim is loaded with its non-vendor Triton
         fallback active (``__suffix_shim__``, ``_use_fallback``, and NOT
         ``_fallback.vendor_paged_ok()``).

    Returns ``(False, reason)`` whenever stock/vendored DeepGEMM MQA-logits
    would actually consume ``schedule_metadata``.
    """
    if _ml5_indexer_enabled():
        return True, "ml5_dsa_indexer"

    dg = deep_gemm_mod if deep_gemm_mod is not None else sys.modules.get("deep_gemm")
    if (
        dg is not None
        and getattr(dg, "__suffix_shim__", False)
        and getattr(dg, "_use_fallback", False)
    ):
        fb = getattr(dg, "_fallback", None)
        if fb is not None:
            vendor_ok_fn = getattr(fb, "vendor_paged_ok", None)
            if callable(vendor_ok_fn):
                try:
                    if not vendor_ok_fn():
                        return True, "deep_gemm_sm120_triton_fallback"
                except Exception:
                    return False, "deep_gemm_vendor_probe_failed"
                return False, "deep_gemm_vendor_paged_active"
            return True, "deep_gemm_sm120_fallback"

    return False, "stock_deep_gemm_consumes_schedule_metadata"


def _need_schedule_metadata(deep_gemm_mod: Any = None) -> bool:
    """Return False to skip dead metadata, or True (fail-closed, loud log) to compute it."""
    can_skip, reason = can_skip_schedule_metadata(deep_gemm_mod)
    if can_skip:
        _log_once(
            f"skip:{reason}",
            f"skipping dead get_paged_mqa_logits_metadata (verified unused: {reason}).",
        )
        return False
    _log_once(
        f"refuse:{reason}",
        f"REFUSING to skip get_paged_mqa_logits_metadata ({reason}): "
        "running stock DeepGEMM schedule metadata.",
    )
    return True


# ---------------------------------------------------------------------------
# 1-launch Triton pure-decode metadata kernel (grid=(1,)) + exact reference
# ---------------------------------------------------------------------------
@_jit(do_not_specialize=["num_decodes"])
def _fused_indexer_decode_meta_kernel(
    seq_lens_ptr,
    decode_lens_out_ptr,
    per_req_decode_lens_out_ptr,
    decode_seq_lens_out_ptr,
    num_decodes,
    decode_len,
    BLOCK_B: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Single-CTA (``grid=(1,)``) fused uniform pure-decode metadata writer.

    Writes in-place into the builder's pre-allocated CUDA-graph buffers:
      * ``decode_lens_out[:B] = G``
      * ``per_req_decode_lens_out[:B] = G``
      * ``decode_seq_lens_out[:B * G]`` (viewed ``[B, G]``) where
        ``[b, j] = max(seq_lens[b] - G + j + 1, 0)``.
    """
    g_i32 = decode_len.to(tl.int32)
    g_vec = tl.full((BLOCK_B,), 0, dtype=tl.int32) + g_i32

    for b_base in tl.range(0, num_decodes, BLOCK_B):
        b_offs = b_base + tl.arange(0, BLOCK_B)
        b_mask = b_offs < num_decodes
        tl.store(decode_lens_out_ptr + b_offs, g_vec, mask=b_mask)
        tl.store(per_req_decode_lens_out_ptr + b_offs, g_vec, mask=b_mask)

    total_tokens = num_decodes * decode_len
    for t_base in tl.range(0, total_tokens, BLOCK_T):
        t_offs = t_base + tl.arange(0, BLOCK_T)
        t_mask = t_offs < total_tokens
        req_id = t_offs // decode_len
        local_j = t_offs % decode_len
        sl = tl.load(seq_lens_ptr + req_id, mask=t_mask, other=0).to(tl.int32)
        eff = tl.maximum(sl - g_i32 + local_j.to(tl.int32) + 1, 0)
        tl.store(decode_seq_lens_out_ptr + t_offs, eff, mask=t_mask)


def _indexer_decode_meta_reference(
    seq_lens: torch.Tensor,
    num_decodes: int,
    decode_len: int,
    *,
    decode_lens_out: torch.Tensor | None = None,
    per_req_decode_lens_out: torch.Tensor | None = None,
    decode_seq_lens_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact pure-PyTorch oracle matching ``_fused_indexer_decode_meta_kernel``.

    Writes in-place into the supplied output buffers (preserving CUDA-graph view
    addresses) and returns ``(decode_lens[:B], per_req_decode_lens[:B],
    decode_seq_lens[:B * G].view(B, G))``.
    """
    b = int(num_decodes)
    g = int(decode_len)
    if b < 0 or g <= 0:
        raise ValueError(f"{MARKER} invalid num_decodes={b}, decode_len={g}")
    dev = seq_lens.device
    if decode_lens_out is None:
        decode_lens_out = torch.empty((b,), dtype=torch.int32, device=dev)
    if per_req_decode_lens_out is None:
        per_req_decode_lens_out = torch.empty((b,), dtype=torch.int32, device=dev)
    if decode_seq_lens_out is None:
        decode_seq_lens_out = torch.empty((b * g,), dtype=torch.int32, device=dev)

    if decode_lens_out.numel() < b or per_req_decode_lens_out.numel() < b:
        raise ValueError(
            f"{MARKER} decode_lens buffers too small for B={b}"
        )
    if decode_seq_lens_out.numel() < b * g:
        raise ValueError(
            f"{MARKER} decode_seq_lens_out ({decode_seq_lens_out.numel()}) < B*G={b * g}"
        )

    dl_view = decode_lens_out[:b]
    pr_view = per_req_decode_lens_out[:b]
    sl_view = decode_seq_lens_out[: b * g].view(b, g)

    if b > 0:
        dl_view.fill_(g)
        pr_view.fill_(g)
        offsets = torch.arange(g, dtype=torch.int32, device=dev)
        vals = (
            seq_lens[:b].to(torch.int32).unsqueeze(1) - g + 1 + offsets
        ).clamp_(min=0)
        sl_view.copy_(vals)

    return dl_view, pr_view, sl_view


def _run_fused_decode_meta(
    seq_lens: torch.Tensor,
    decode_lens_buffer: torch.Tensor,
    per_req_decode_lens_buffer: torch.Tensor,
    decode_seq_lens_buffer: torch.Tensor,
    num_decodes: int,
    decode_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dispatch the 1-launch Triton kernel on CUDA, or the exact oracle on CPU tests."""
    b = int(num_decodes)
    g = int(decode_len)
    if b * g > decode_seq_lens_buffer.numel():
        raise RuntimeError(
            f"{MARKER} decode_seq_lens_buffer ({decode_seq_lens_buffer.numel()}) "
            f"smaller than B*G={b * g}"
        )
    if b > decode_lens_buffer.numel() or b > per_req_decode_lens_buffer.numel():
        raise RuntimeError(
            f"{MARKER} decode_lens buffer smaller than B={b}"
        )

    if seq_lens.is_cuda:
        if triton is None:
            raise RuntimeError(f"{MARKER} CUDA tensor passed but Triton is unavailable")
        if seq_lens.dtype != torch.int32:
            raise RuntimeError(
                f"{MARKER} expected int32 seq_lens, got {seq_lens.dtype}"
            )
        if not seq_lens.is_contiguous():
            seq_lens = seq_lens.contiguous()
        _fused_indexer_decode_meta_kernel[(1,)](
            seq_lens,
            decode_lens_buffer,
            per_req_decode_lens_buffer,
            decode_seq_lens_buffer,
            b,
            g,
            BLOCK_B=_BLOCK_B,
            BLOCK_T=_BLOCK_T,
            num_warps=4,
        )
        return (
            decode_lens_buffer[:b],
            per_req_decode_lens_buffer[:b],
            decode_seq_lens_buffer[: b * g].view(b, g),
        )

    return _indexer_decode_meta_reference(
        seq_lens,
        b,
        g,
        decode_lens_out=decode_lens_buffer,
        per_req_decode_lens_out=per_req_decode_lens_buffer,
        decode_seq_lens_out=decode_seq_lens_buffer,
    )


# ---------------------------------------------------------------------------
# Pinned source anchors (verified against vllm_39983a5e7 indexer_backend.py)
# ---------------------------------------------------------------------------
BUILD_SCHED_META_OLD = (
    "            if current_platform.is_cuda() and has_deep_gemm():\n"
    "                metadata = get_paged_mqa_logits_metadata(\n"
)
BUILD_SCHED_META_NEW = (
    "            if current_platform.is_cuda() and has_deep_gemm() and _suffix_need_schedule_metadata():\n"
    "                metadata = get_paged_mqa_logits_metadata(\n"
)

UPDATE_SCHED_META_VARIANTS = (
    (
        "        if current_platform.is_cuda() and has_deep_gemm():\n"
        "            # One slot per SM: drafts decode one token, so no KV multicast.\n"
        "            schedule_metadata = get_paged_mqa_logits_metadata(\n",
        "        if current_platform.is_cuda() and has_deep_gemm() and _suffix_need_schedule_metadata():\n"
        "            # One slot per SM: drafts decode one token, so no KV multicast.\n"
        "            schedule_metadata = get_paged_mqa_logits_metadata(\n",
    ),
    (
        "        if current_platform.is_cuda() and has_deep_gemm():\n"
        "            schedule_metadata = get_paged_mqa_logits_metadata(\n",
        "        if current_platform.is_cuda() and has_deep_gemm() and _suffix_need_schedule_metadata():\n"
        "            schedule_metadata = get_paged_mqa_logits_metadata(\n",
    ),
)
UPDATE_SCHED_META_OLD, UPDATE_SCHED_META_NEW = UPDATE_SCHED_META_VARIANTS[1]

INDEXER_ANCHORS = (
    ("supports_native_decode_def", "def _supports_native_decode(next_n: int) -> bool:\n"),
    ("use_flattening_def", "def _use_flattening(vllm_config: VllmConfig) -> bool:\n"),
    ("builder_cls", "class DeepseekV32IndexerMetadataBuilder(AttentionMetadataBuilder):\n"),
    ("decode_lens_buf", "        self.decode_lens_buffer = torch.zeros(\n"),
    ("per_req_decode_lens_buf", "        self.per_req_decode_lens_buffer = torch.zeros(\n"),
    ("decode_seq_lens_buf", "        self.decode_seq_lens_buffer = torch.zeros(\n"),
    ("sched_meta_buf", "        self.scheduler_metadata_buffer = torch.empty(\n"),
    ("build_sched_meta", BUILD_SCHED_META_OLD),
)

_REQUIRED_MODULE_ATTRS = (
    "_supports_native_decode",
    "_use_flattening",
    "DeepseekV32IndexerMetadataBuilder",
    "DeepseekV32IndexerMetadata",
    "DeepSeekV32IndexerDecodeMetadata",
    "get_paged_mqa_logits_metadata",
    "has_deep_gemm",
    "current_platform",
)


def check_indexer_source(src: str) -> dict[str, str]:
    """Verify all pinned anchors in ``indexer.py`` and return rewritten method sources.

    Returns ``{"build": <dedented src>, "update_draft_decode_metadata": <dedented src>}``.
    Raises ``PatchDriftError`` on any missing, duplicated, or relocated anchor.
    """
    bad = [
        f"{name}: expected 1, found {src.count(anchor)}"
        for name, anchor in INDEXER_ANCHORS
        if src.count(anchor) != 1
    ]
    matched_update = [
        (old, new) for old, new in UPDATE_SCHED_META_VARIANTS if src.count(old) == 1
    ]
    if len(matched_update) != 1:
        counts = [src.count(old) for old, _ in UPDATE_SCHED_META_VARIANTS]
        bad.append(f"update_sched_meta: expected 1 matching variant, found counts={counts}")
    if bad:
        raise PatchDriftError(
            "indexer.py does not match pinned anchors: " + "; ".join(bad)
        )
    update_old, update_new = matched_update[0]

    tree = ast.parse(src)
    cls = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef)
            and n.name == "DeepseekV32IndexerMetadataBuilder"
        ),
        None,
    )
    if cls is None:
        raise PatchDriftError("DeepseekV32IndexerMetadataBuilder AST node missing")

    lines = src.splitlines(keepends=True)
    methods = {
        n.name: "".join(lines[n.lineno - 1 : n.end_lineno])
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
    }

    build_src = methods.get("build") or ""
    update_src = methods.get("update_draft_decode_metadata") or ""
    if build_src.count(BUILD_SCHED_META_OLD) != 1:
        raise PatchDriftError(
            "build_sched_meta anchor not inside DeepseekV32IndexerMetadataBuilder.build"
        )
    if update_src.count(update_old) != 1:
        raise PatchDriftError(
            "update_sched_meta anchor not inside "
            "DeepseekV32IndexerMetadataBuilder.update_draft_decode_metadata"
        )

    rewritten = {
        "build": textwrap.dedent(
            build_src.replace(BUILD_SCHED_META_OLD, BUILD_SCHED_META_NEW)
        ),
        "update_draft_decode_metadata": textwrap.dedent(
            update_src.replace(update_old, update_new)
        ),
    }
    for name, body in rewritten.items():
        compile(body, f"<sm120-indexer-meta-fast:{name}>", "exec")
    return rewritten


def _compile_method(indexer_mod, src_path: Path, name: str, method_src: str):
    fname = f"{src_path}.sm120-indexer-meta-fast-{name}.py"
    linecache.cache[fname] = (
        len(method_src),
        None,
        method_src.splitlines(True),
        fname,
    )
    ns: dict[str, Any] = {}
    exec(
        compile(
            method_src,
            fname,
            "exec",
            __future__.annotations.compiler_flag,
            dont_inherit=True,
        ),
        indexer_mod.__dict__,
        ns,
    )
    fn = ns[name]
    fn.__qualname__ = f"DeepseekV32IndexerMetadataBuilder.{name}"
    return fn


# ---------------------------------------------------------------------------
# apply() and sys.meta_path post-import hook
# ---------------------------------------------------------------------------
def apply(indexer_mod=None) -> bool:
    """Install the SM120 fast indexer metadata hook.

    Returns ``True`` if active, ``False`` if gate is off or host is not SM120.
    Fails closed (``PatchDriftError``) on anchor drift when enabled on SM120.
    """
    if not is_enabled():
        return False
    if not is_sm120():
        _log(
            f"present but inert: {GATE_ENV}=1 but this is not an SM120 (cc 12.x) GPU."
        )
        return False

    if indexer_mod is None:
        indexer_mod = importlib.import_module(TARGET_MODULE)

    if getattr(indexer_mod, MARKER_ATTR, False):
        return True

    missing = [a for a in _REQUIRED_MODULE_ATTRS if not hasattr(indexer_mod, a)]
    if missing:
        raise PatchDriftError(
            f"{getattr(indexer_mod, '__name__', indexer_mod)} missing required "
            f"attributes: {', '.join(missing)}"
        )

    src_file = getattr(indexer_mod, "__file__", None)
    if not src_file or not Path(src_file).is_file():
        raise PatchDriftError(
            f"{getattr(indexer_mod, '__name__', indexer_mod)} has no readable "
            f"__file__ ({src_file!r}); refusing to patch without anchor verification"
        )
    src_path = Path(src_file)
    rewritten = check_indexer_source(src_path.read_text())

    # 1. Native grouped decode for next_n in (1, 2, 4, 5) when ML5 indexer is active.
    orig_supports_native = indexer_mod._supports_native_decode

    def _suffix_supports_native_decode(next_n: int) -> bool:
        if _ml5_indexer_enabled() and next_n in NATIVE_DECODE_NEXT_NS:
            return True
        return orig_supports_native(next_n)

    _suffix_supports_native_decode.__wrapped__ = orig_supports_native
    indexer_mod._supports_native_decode = _suffix_supports_native_decode

    # 2. Guarded schedule_metadata helper + rewritten fallback build / update_draft.
    indexer_mod._suffix_need_schedule_metadata = _need_schedule_metadata
    orig_build_guarded = _compile_method(
        indexer_mod, src_path, "build", rewritten["build"]
    )
    update_draft_guarded = _compile_method(
        indexer_mod,
        src_path,
        "update_draft_decode_metadata",
        rewritten["update_draft_decode_metadata"],
    )

    builder_cls = indexer_mod.DeepseekV32IndexerMetadataBuilder
    decode_meta_cls = indexer_mod.DeepSeekV32IndexerDecodeMetadata
    indexer_meta_cls = indexer_mod.DeepseekV32IndexerMetadata

    # 3. 1-launch Triton pure-decode fast path in build().
    def _fast_build(
        self,
        common_prefix_len: int,
        common_attn_metadata,
        fast_build: bool = False,
    ):
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len

        if (
            num_reqs > 0
            and num_tokens > 0
            and max_query_len > 0
            and num_tokens == num_reqs * max_query_len
            and max_query_len <= self.decode_threshold
            and self.dcp_world_size == 1
            and self.compress_ratio == 1
            and not self.use_pcp
            and common_attn_metadata.dcp_local_seq_lens is None
            and not self.use_flattening
            and not self.supports_varlen
            and (
                max_query_len <= 1
                or indexer_mod._supports_native_decode(max_query_len)
            )
        ):
            decode_lens, per_req_decode_lens, seq_lens_2d = _run_fused_decode_meta(
                common_attn_metadata.seq_lens,
                self.decode_lens_buffer,
                self.per_req_decode_lens_buffer,
                self.decode_seq_lens_buffer,
                num_reqs,
                max_query_len,
            )

            schedule_metadata = self.scheduler_metadata_buffer
            if (
                indexer_mod.current_platform.is_cuda()
                and indexer_mod.has_deep_gemm()
                and _need_schedule_metadata()
            ):
                num_sms = getattr(self, "num_sms", None)
                if num_sms is None:
                    num_sms = indexer_mod.get_num_sms()
                metadata = indexer_mod.get_paged_mqa_logits_metadata(
                    seq_lens_2d,
                    self.kv_cache_spec.num_states,
                    num_sms,
                    indices=None,
                )
                schedule_metadata = self.scheduler_metadata_buffer[: metadata.shape[0]]
                schedule_metadata[:] = metadata

            decode_kwargs = dict(
                block_table=common_attn_metadata.block_table_tensor[:num_reqs, ...],
                seq_lens=seq_lens_2d,
                decode_lens=decode_lens,
                requires_padding=False,
                schedule_metadata=schedule_metadata,
                indices=None,
                global_seq_lens=None,
                per_req_decode_lens=per_req_decode_lens,
                decode_is_uniform=True,
                write_max_decode_len=max_query_len,
            )
            if hasattr(decode_meta_cls, "__dataclass_fields__") and "query_start_loc" in decode_meta_cls.__dataclass_fields__:
                decode_kwargs["query_start_loc"] = common_attn_metadata.query_start_loc[: num_reqs + 1]
            decode_metadata = decode_meta_cls(**decode_kwargs)

            return indexer_meta_cls(
                seq_lens=common_attn_metadata.seq_lens,
                max_seq_len=common_attn_metadata.max_seq_len,
                slot_mapping=common_attn_metadata.slot_mapping,
                num_decodes=num_reqs,
                num_decode_tokens=num_tokens,
                num_prefills=0,
                num_prefill_tokens=0,
                prefill=None,
                decode=decode_metadata,
                block_table=common_attn_metadata.block_table_tensor,
            )

        return orig_build_guarded(
            self, common_prefix_len, common_attn_metadata, fast_build=fast_build
        )

    _fast_build.__qualname__ = "DeepseekV32IndexerMetadataBuilder.build"
    _fast_build.__wrapped__ = builder_cls.build
    update_draft_guarded.__wrapped__ = builder_cls.update_draft_decode_metadata
    builder_cls.build = _fast_build
    builder_cls.update_draft_decode_metadata = update_draft_guarded
    setattr(indexer_mod, MARKER_ATTR, True)

    can_skip, skip_reason = can_skip_schedule_metadata()
    _log(
        "ACTIVE on SM120: 1-launch fused pure-decode metadata kernel + "
        f"native_decode next_n={NATIVE_DECODE_NEXT_NS} (ml5_indexer={_ml5_indexer_enabled()}) + "
        f"schedule_metadata_skip={can_skip} ({skip_reason})."
    )
    return True


def _hook_callback(module) -> None:
    try:
        applied = apply(module)
    except Exception as exc:
        raise SystemExit(
            f"{MARKER} enabled but installation FAILED: {exc}"
        ) from exc
    if not applied and is_sm120():
        raise SystemExit(
            f"{MARKER} hook fired but apply() declined on SM120 "
            "with the gate on (armed-but-inert guard)."
        )


def install_post_import_hook() -> bool:
    """Arm ``_PostImportFinder`` on ``vllm.v1.attention.backends.mla.indexer``."""
    if not is_enabled():
        return False
    try:
        from nvfp4_kv_patch import _PostImportFinder
    except ImportError:
        from sm120.nvfp4_kv_patch import _PostImportFinder

    if any(
        isinstance(f, _PostImportFinder) and f.target == TARGET_MODULE and f.armed
        for f in sys.meta_path
    ):
        return True
    mod = sys.modules.get(TARGET_MODULE)
    if mod is not None:
        _hook_callback(mod)
        return True
    sys.meta_path.insert(0, _PostImportFinder(TARGET_MODULE, _hook_callback))
    _log(f"armed at sys.meta_path[0]: will patch {TARGET_MODULE} on first import.")
    return True
