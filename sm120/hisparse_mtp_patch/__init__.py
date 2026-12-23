# SPDX-License-Identifier: Apache-2.0
"""SM120 HiSparse + MTP: multi-token (spec-verify) decode on the hot buffer.

Gate: ``SUFFIX_SM120_HISPARSE_MTP=1`` AND compute capability family 12.
Set but not SM120: inert with one log line. Enabled on SM120: fail closed.

Why (vLLM 0.30.0)
-----------------
With HiSparse on, ``SparseMLACommonMetadataBuilder._init_reorder_batch_
threshold`` (sparse_mla_attention.py:258-263) forces reorder threshold 1 and
turns spec-as-decode OFF unless the builder sets
``hisparse_supports_multi_token_decode`` — only the SM100 TRTLLM builder
(flashinfer_mla_sparse.py:276) and FlashMLA (flashmla_sparse.py:288) do. SM120
uses the plain ``FlashInferMLASparseMetadataBuilder``, so every MTP verify
step (k+1 tokens) is classified prefill and host-backed requests re-stage the
whole context per layer per step (flashinfer_mla_sparse_sm120.py:142-175).

Nothing below the flag is SM100-specific: the SM120 impl already routes
decode tokens through ``HiSparseMLAIndexGroup.convert_decode_logical_to_
physical_topk`` (index_group.py:263-360, which resolves q_len>1 step by
step into (k+2)*top-k hot rows) and feeds the FlashInfer SM120 kernel ONE
ROW PER TOKEN (q.unsqueeze(1), per-token top-k row; exactly what the SM100
TRTLLM impl does too, flashinfer_mla_sparse.py:686-690). So the flag is the
whole fix; no kernel change.

What the rewrite does (target: vllm.model_executor.layers.attention.
sparse_mla_attention — deliberately NOT flashinfer_mla_sparse*.py /
backend.py / index_group.py, which the nvfp4_ds_mla draft rewrites; the
two patches share no file and compose in any order):
  1. helper block after ``logger = init_logger(__name__)``;
  2. HiSparse branch of ``_init_reorder_batch_threshold``: keep spec-as-decode
     when the builder is exactly ``flashinfer_mla_sparse.
     FlashInferMLASparseMetadataBuilder`` (on SM120 only the SM120 backend
     uses it; SM90's builder is a subclass and is excluded);
  3. ``build()``: count + log (once) real multi-token decode batches —
     marker ``[suffix sm120-hisparse-mtp] HISPARSE-MTP-DECODE``.
  4./5. ``build()``: build the prefill metadata (host staging plan) under
     HiSparse even with no MLA prefill backend; see below.

HiSparse prefill staging plan on SM120 (rev 2026-09-26.1; upstream bug)
-----------------------------------------------------------------------
Silicon (patched child, k=3): target_1 and pressure_0..3 pass, then target_2
(same prompt again -> prefix-cache hit on pages spilled to host) dies in
``index_group.py:368 stage_prefill_rows: assert staging_plan is not None``.
Not a decode/prefill split disagreement: ``FlashInferMLASparseSM120Impl.
supports_dense_mha_prefill = False`` (flashinfer_mla_sparse_sm120.py:36) ->
``MLAAttention.prefill_backend = None`` (mla_attention.py:600-607) -> builder
``_prefill_backend = None`` (sparse_mla_attention.py:250-252) -> ``build()``
skips the whole prefill section (sparse_mla_attention.py:374), so
``attn_metadata.prefill`` is None and there is never a
``host_staging_plan`` (built only inside that section, :387-403). The SM120
forward stages prefill rows whenever a prefill is not all-resident
(flashinfer_mla_sparse_sm120.py:142-165): the first prefill whose context
touches a host-spilled page crashes (stock too, masked there by the
capacity crash). Rewrites 4+5 enter the section when HiSparse is on and
skip only ``prepare_metadata`` without a backend. Safe: with HiSparse
``_use_sparse_mha`` returns False first (mla_attention.py:1187-1188), so
the prefill metadata is read only by index_group's staging.

Swap-row capacity off-by-one (rev .2; upstream, not SM120-specific)
------------------------------------------------------------------
Silicon (stock child, HiSparse on, k=3, max_num_seqs=1): ``ValueError: HiSparse
swap rows exceed the configured speculative decode capacity: stop=5,
capacity=4``. The index group's physical-top-k workspace has
``max_rows + 1`` rows (index_group.py:465-476, +1 = ragged-decode sink row) and
``convert_logical_to_physical_topk`` sends every batch with ``num_tokens <=
workspace.shape[0]`` (index_group.py:236) to ``swap_in``; the runtime's shared
swap state has only ``_get_max_swap_rows == max_rows`` rows (runtime.py:61-67,
643). A pure-prefill, all-resident batch of exactly ``max_num_seqs*(1+k)+1``
tokens therefore overflows ``_step_rows`` (runtime.py:869-879). Rewrite 4
(target ``vllm.v1.hisparse.runtime``, touched by no other patch; only the
function, not the module, is re-executed so already-imported classes keep
their identity): ``_get_max_swap_rows`` returns ``max_rows + 1``. Safe: that
branch only runs with every context page resident, and resident rows bypass
the hot LRU region (hisparse_kernels.cu resolve_residency, resident_row >= 0),
so only the shared swap arrays grow (4 x topk int32 rows per index group).
"""

import importlib
import importlib.util
import os
import sys
from pathlib import Path

PATCH_NAME = "sm120-hisparse-mtp"
PATCH_REVISION = "2026-10-11.3"
TARGET_MODULE = "vllm.model_executor.layers.attention.sparse_mla_attention"
# Modules that subclass the target's builder: once imported they hold the
# pre-rewrite base class, so a late apply() could not reach them.
DEPENDENT_MODULE = "vllm.v1.attention.backends.mla.flashinfer_mla_sparse"
RUNTIME_MODULE = "vllm.v1.hisparse.runtime"
PINNED_VLLM = "0.30.0"
# vLLM 0.31.1 nightlies (validated on 0.31.1rc1.dev273+g2eb491e18) fix three of the
# 0.30.0 bugs upstream; there the patch steps aside per anchor (see ALTERNATIVES,
# NATIVE_SWAP_ROWS, patch_nostage_source) instead of double-patching.
SUPPORTED_VLLM = (PINNED_VLLM, "0.31.1")
GATE_ENV = "SUFFIX_SM120_HISPARSE_MTP"
MARKER_ATTR = "__suffix_hisparse_mtp_revision__"
HELPER_TAG = "suffix sm120 hisparse-mtp patch"


class PatchDriftError(RuntimeError):
    """Installed sources do not match the pinned anchor text: refuse to patch."""


def gate_enabled() -> bool:
    return os.environ.get(GATE_ENV, "").strip() == "1"


def is_sm120(capability=None) -> bool:
    if capability is None:
        try:
            import torch

            if not torch.cuda.is_available():
                return False
            capability = tuple(torch.cuda.get_device_capability())
        except Exception:
            return False
    return capability[0] == 12


_HELPER = f'''

# --- {HELPER_TAG} (rev {PATCH_REVISION}) ---
_SUFFIX_HISPARSE_MTP_STATS = {{"multi_token_decode_builds": 0,
                               "max_decode_query_len": 0}}


def _suffix_sm120_hisparse_mtp(builder) -> bool:
    cls = type(builder)
    return (cls.__name__ == "FlashInferMLASparseMetadataBuilder"
            and cls.__module__ == "{DEPENDENT_MODULE}")


def _suffix_hisparse_mtp_mark(num_decodes, num_decode_tokens, decode_max_query_len):
    stats = _SUFFIX_HISPARSE_MTP_STATS
    stats["multi_token_decode_builds"] += 1
    stats["max_decode_query_len"] = max(
        stats["max_decode_query_len"], int(decode_max_query_len))
    if stats["multi_token_decode_builds"] == 1:
        logger.info(
            "[suffix {PATCH_NAME}] HISPARSE-MTP-DECODE first multi-token "
            "decode batch: num_decodes=%d num_decode_tokens=%d "
            "decode_max_query_len=%d", num_decodes, num_decode_tokens,
            decode_max_query_len)
# --- end {HELPER_TAG} ---
'''

# (name, exact old text, new text, expected occurrence count in the pin)
EDITS = [
    (
        "helper_block",
        "logger = init_logger(__name__)\n",
        "logger = init_logger(__name__)\n" + _HELPER,
        1,
    ),
    (
        "hisparse_spec_as_decode",
        "        if self.vllm_config.attention_config.hisparse_config is not None:\n"
        "            reorder_batch_threshold = 1\n"
        "            if not self.hisparse_supports_multi_token_decode:\n"
        "                supports_spec_as_decode = False\n",
        "        if self.vllm_config.attention_config.hisparse_config is not None:\n"
        "            reorder_batch_threshold = 1\n"
        "            self._suffix_hisparse_mtp = _suffix_sm120_hisparse_mtp(self)\n"
        "            if self._suffix_hisparse_mtp:\n"
        "                logger.info_once(\n"
        f'                    "[suffix {PATCH_NAME}] HiSparse spec-as-decode "\n'
        '                    "enabled for %s (multi-token hot-buffer decode)",\n'
        "                    type(self).__name__,\n"
        "                )\n"
        "            if not (\n"
        "                self.hisparse_supports_multi_token_decode\n"
        "                or self._suffix_hisparse_mtp\n"
        "            ):\n"
        "                supports_spec_as_decode = False\n",
        1,
    ),
    (
        "build_marker",
        "        prefill_max_seq_len = 0\n"
        "        prefill: SparseMLAPrefillMetadata | None = None\n",
        "        if (\n"
        "            num_decodes\n"
        "            and decode_max_query_len > 1\n"
        '            and getattr(self, "_suffix_hisparse_mtp", False)\n'
        "        ):\n"
        "            _suffix_hisparse_mtp_mark(\n"
        "                num_decodes, num_decode_tokens, decode_max_query_len\n"
        "            )\n"
        "        prefill_max_seq_len = 0\n"
        "        prefill: SparseMLAPrefillMetadata | None = None\n",
        1,
    ),
    (
        "hisparse_prefill_without_backend",
        "        if num_prefills > 0 and self._prefill_backend is not None:\n",
        f"        # {HELPER_TAG}: SM120 has no MLA prefill backend, but HiSparse\n"
        "        # stage_prefill_rows still needs prefill.host_staging_plan.\n"
        "        if num_prefills > 0 and (\n"
        "            self._prefill_backend is not None\n"
        "            or self.vllm_config.attention_config.hisparse_config is not None\n"
        "        ):\n",
        1,
    ),
    (
        "prepare_metadata_guard",
        "            self._prefill_backend.prepare_metadata(prefill)\n",
        "            if self._prefill_backend is not None:\n"
        "                self._prefill_backend.prepare_metadata(prefill)\n",
        1,
    ),
]


# 0.31.1 nightly: the HiSparse branch no longer turns spec-as-decode off
# (sparse_mla_attention.py:253-265) and the SM120 builder asks for it
# (flashinfer_mla_sparse.py:275-277): only the build_marker attribute is set.
ALTERNATIVES = {
    "hisparse_spec_as_decode": (
        "        if self.vllm_config.attention_config.hisparse_config is not None:\n"
        "            reorder_batch_threshold = 1\n"
        "        super()._init_reorder_batch_threshold(\n",
        "        if self.vllm_config.attention_config.hisparse_config is not None:\n"
        "            reorder_batch_threshold = 1\n"
        "            self._suffix_hisparse_mtp = _suffix_sm120_hisparse_mtp(self)\n"
        "        super()._init_reorder_batch_threshold(\n",
    ),
}


# runtime.py: the function is replaced (anchor = its whole stock text); the
# call-site anchor proves every consumer looks it up at call time.
RUNTIME_OLD = (
    "def _get_max_swap_rows(vllm_config: VllmConfig) -> int:\n"
    "    max_query_len = _get_max_decode_query_len(vllm_config)\n"
    "    scheduler_config = vllm_config.scheduler_config\n"
    "    return min(\n"
    "        scheduler_config.max_num_batched_tokens,\n"
    "        scheduler_config.max_num_seqs * max_query_len,\n"
    "    )\n"
)
RUNTIME_CALL_SITE = "    max_swap_rows = _get_max_swap_rows(vllm_config)\n"
# 0.31.1 nightly: same function on the shared max_decode_query_len, and the index
# group sends every batch above max_swap_rows to _convert_once (index_group.py:236),
# so the all-resident prefill no longer overflows the swap rows: stays stock.
NATIVE_SWAP_ROWS = RUNTIME_OLD.replace("_get_max_decode_query_len(", "max_decode_query_len(")
NATIVE_SWAP_DISPATCH = "        if num_tokens > cache.runtime.max_swap_rows:\n"
INDEX_GROUP_MODULE = "vllm.v1.attention.backends.mla.index_group"
RUNTIME_NEW = (
    f"# --- {HELPER_TAG} (rev {PATCH_REVISION}): swap rows == index-group\n"
    "# workspace rows (max_rows + 1, index_group.py:465), so the all-resident\n"
    "# prefill branch (index_group.py:236) never overflows _step_rows.\n"
    + RUNTIME_OLD.replace("    )\n", "    ) + 1\n")
)

# Shared (TP>1) host pool registration (rev .3; upstream, not SM120-specific).
# Stock (runtime.py:360-373) has every local TP rank cudaHostRegister the SAME
# 25+ GB shmem region at the same moment and reports a failure as
# "cudaError.???" (torch's cudart enum binds only `success`: EVERY nonzero
# code prints ???). Driver 580 pins with FOLL_LONGTERM (os-mlock.c), which
# must migrate any unpinnable page; N ranks pinning the same pages at once
# race that migration (extra refs -> migrate_pages fails -> -ENOMEM ->
# NV_ERR_INVALID_ADDRESS). Rewrite: register one TP rank at a time (tp
# barrier between turns; every rank calls barrier world_size times even after
# a failure, so nobody hangs), retry each range, log the numeric code plus
# RLIMIT_MEMLOCK / cgroup memory, and hold no slice of the mmap across a
# failure (stock's live `tensor` made region.cleanup() hit "BufferError:
# cannot close exported pointers exist"). Private (TP=1) path unchanged.
POOL_DEF = "def allocate_hisparse_host_pools(\n"
POOL_CALL_SITE = "            _, _, self.shared_region = allocate_hisparse_host_pools(\n"
POOL_OLD = '''\
    try:
        for start, end in _hisparse_registration_ranges(
            tensor_sizes, num_blocks, host_block_stride
        ):
            tensor = region.base_tensor[start:end]
            pin_tensor(tensor)
            region.pinned_addresses.append(tensor.data_ptr())
            region.is_pinned = True
        pools = [
            region.create_next_canonical_view(size).view(-1) for size in tensor_sizes
        ]
    except Exception:
        region.cleanup()
        raise
    return pools, [], region
'''
POOL_NEW = '''\
    group = get_tp_group()
    failure = None
    try:
        ranges = _hisparse_registration_ranges(
            tensor_sizes, num_blocks, host_block_stride
        )
    except Exception as exc:
        failure, ranges = exc, ()
    try:
        for turn in range(group.world_size):
            if turn == group.rank_in_group and failure is None:
                try:
                    for start, end in ranges:
                        _suffix_pin_range(region, start, end)
                except Exception as exc:
                    failure = exc
            group.barrier()  # a raise here (dead peer) still cleans up below
        if failure is not None:
            raise failure
        pools = [
            region.create_next_canonical_view(size).view(-1) for size in tensor_sizes
        ]
    except Exception:
        region.cleanup()
        raise
    return pools, [], region
'''
POOL_HELPER = f'''
# --- {HELPER_TAG} (rev {PATCH_REVISION}): serialized shared-pool pinning ---
_SUFFIX_CUDA_ERRORS = {{1: "cudaErrorInvalidValue", 2: "cudaErrorMemoryAllocation",
                       712: "cudaErrorHostMemoryAlreadyRegistered",
                       801: "cudaErrorNotSupported"}}


def _suffix_host_mem_facts() -> str:
    import resource

    facts = [f"RLIMIT_MEMLOCK={{resource.getrlimit(resource.RLIMIT_MEMLOCK)}}"]
    for name in ("memory.current", "memory.max", "memory.peak"):
        try:
            with open(f"/sys/fs/cgroup/{{name}}") as f:
                facts.append(f"cgroup {{name}}={{f.read().strip()}}")
        except OSError:
            pass
    return ", ".join(facts)


def _suffix_pin_range(region, start, end, attempts=3, cudart=None):
    cudart = torch.cuda.cudart() if cudart is None else cudart
    tensor = region.base_tensor[start:end]
    ptr, nbytes = tensor.data_ptr(), tensor.nbytes
    del tensor  # hold no mmap export across a failure (cleanup closes it)
    for attempt in range(1, attempts + 1):
        code = int(cudart.cudaHostRegister(ptr, nbytes, 0).value)
        if code == 0:
            region.pinned_addresses.append(ptr)
            region.is_pinned = True
            return
        cudart.cudaGetLastError()  # a failed register leaves the error pending
        logger.warning(
            "[suffix {PATCH_NAME}] cudaHostRegister(%#x, %.2f GiB) failed: "
            "code=%d %s (attempt %d/%d; %s)", ptr, nbytes / 2**30, code,
            _SUFFIX_CUDA_ERRORS.get(code, "?"), attempt, attempts,
            _suffix_host_mem_facts())
        if attempt < attempts:
            time.sleep(2.0 * attempt)
    raise RuntimeError(
        f"cudaHostRegister failed: code={{code}} "
        f"{{_SUFFIX_CUDA_ERRORS.get(code, '?')}} for the HiSparse shared host "
        f"pool range [{{start}}, {{end}}) ({{nbytes / 2**30:.2f}} GiB); "
        + _suffix_host_mem_facts())
# --- end {HELPER_TAG} ---

'''


# Minimal host pool for the profiling KV init (rev .5; upstream, not SM120-
# specific). profile_cudagraph_memory -> _init_minimal_kv_cache_for_profiling
# (gpu/cudagraph_utils.py:963-987) shrinks only the GPU pool
# (num_gpu_blocks_override = min_blocks); the HiSparse host pool is sized from
# host_pool_gib alone (layout.py:235), so every boot creates, pre-faults and
# (TP>1: per rank) pins the FULL host pool twice: profiling, teardown, real
# init. Prod GLM TP=8 died in the profiling one. The wrapper caps
# host_num_blocks at the profiling min_blocks while that frame is on the stack
# (no frame = stock sizing: scheduler, real init). The profiling graphs are
# discarded and address host blocks through fresh zeroed block tables, the
# same bound the min_blocks GPU pool already relies on.
LAYOUT_MODULE = "vllm.v1.hisparse.layout"
LAYOUT_CALL_SITE = (
    "    hisparse_layout = create_hisparse_layout(vllm_config, kv_cache_groups, "
    "host_budget)\n")
PROFILING_FN = "_init_minimal_kv_cache_for_profiling"


def _in_profiling_kv_init() -> bool:
    frame = sys._getframe(1)
    while frame is not None:
        if frame.f_code.co_name == PROFILING_FN:
            return True
        frame = frame.f_back
    return False


def install_profiling_host_pool(layout) -> None:
    """Wrap layout.create_hisparse_layout; get_hisparse_kv_cache_config looks
    it up in the module globals at call time (LAYOUT_CALL_SITE)."""
    import dataclasses

    orig = layout.create_hisparse_layout
    if hasattr(orig, "__wrapped__"):
        return

    def create_hisparse_layout(vllm_config, groups, host_budget):
        out = orig(vllm_config, groups, host_budget)
        blocks = vllm_config.cache_config.num_gpu_blocks_override
        if blocks and blocks < out.host_num_blocks and _in_profiling_kv_init():
            print(f"[suffix {PATCH_NAME}] profiling KV init: HiSparse host pool "
                  f"{blocks} blocks ({blocks * out.host_block_stride / 2**30:.3f} "
                  f"GiB) instead of {out.host_num_blocks} "
                  f"({out.host_num_blocks * out.host_block_stride / 2**30:.2f} GiB)",
                  file=sys.stderr, flush=True)
            out = dataclasses.replace(out, host_num_blocks=blocks)
        return out

    create_hisparse_layout.__wrapped__ = orig
    layout.create_hisparse_layout = create_hisparse_layout


def check_layout_source(src: str) -> None:
    n = src.count(LAYOUT_CALL_SITE)
    if n != 1:
        raise PatchDriftError(
            "hisparse/layout.py does not match the pinned anchor text (expected "
            f"vLLM {PINNED_VLLM}): layout_call_site: expected 1, found {n}")


def patch_runtime_source(src: str, index_group_src: str | None = None) -> str:
    """Pure check of runtime.py; returns the replacement functions' source
    (_get_max_swap_rows unless upstream fixed it, pinning helpers,
    allocate_hisparse_host_pools). index_group_src proves the upstream fix."""
    native = src.count(RUNTIME_OLD) == 0 and src.count(NATIVE_SWAP_ROWS) == 1
    anchors = (() if native else (("swap_rows_def", RUNTIME_OLD),
                                  ("swap_rows_call", RUNTIME_CALL_SITE))) + (
        ("pool_def", POOL_DEF), ("pool_register_loop", POOL_OLD),
        ("pool_call_site", POOL_CALL_SITE))
    bad = [f"{n}: expected 1, found {src.count(t)}"
           for n, t in anchors if src.count(t) != 1]
    if native and (index_group_src or "").count(NATIVE_SWAP_DISPATCH) != 1:
        bad.append("swap_rows: upstream form but index_group.py lacks the max_swap_rows dispatch")
    if not bad and not (src.index(POOL_DEF) < src.index(POOL_OLD)
                        and "\ndef " not in src[src.index(POOL_DEF) + 1:
                                                src.index(POOL_OLD)]):
        bad.append("pool_register_loop is not the tail of allocate_hisparse_host_pools")
    if HELPER_TAG in src:
        bad.append("already carries the rewrite on disk")
    if bad:
        raise PatchDriftError(
            "hisparse/runtime.py does not match the pinned anchor text "
            f"(expected vLLM {PINNED_VLLM}): " + "; ".join(bad))
    pool = src[src.index(POOL_DEF):src.index(POOL_OLD) + len(POOL_OLD)]
    # runtime.py is PEP 563 (lazy annotations); keep the rewrite that way.
    new = ("from __future__ import annotations\n" + ("" if native else RUNTIME_NEW)
           + POOL_HELPER + pool.replace(POOL_OLD, POOL_NEW))
    compile(new, f"<{PATCH_NAME}:runtime>", "exec")
    return new


# --- Follower prefetch under MTP (SUFFIX_SM120_HISPARSE_PREFETCH=1, perf) ---
# Stock: _resolve_and_stage_group (runtime.py:994) stages the followers' rows
# on the copy stream only when resident.decode_batch, i.e.
# is_hisparse_decode_batch (runtime.py:40-46: max_query_len == 1). Every MTP
# verify batch (q_len 1+k, decode via this patch) fails that, so each IndexShare
# follower re-stages per step in swap_in (_stage_this_layer: copy stream waits
# for ALL prior compute, compute then waits for the copy = critical path).
# is_hisparse_decode_batch itself stays: write_target (runtime.py:1117) caps
# decode KV writes at max_num_seqs rows and would drop MTP KV.
# Rewrite (methods of HiSparseRuntime, rebound on the live class):
#   begin_forward  resets a per-runtime "prefetched through row" mark;
#   _resolve_and_stage_group  also prefetches followers for a pure decode batch
#     (0 < num_actual_tokens == num_decode_tokens) and marks them through
#     shared_rows.stop;
#   swap_in  a follower whose rows are covered by the mark does not re-stage
#     (the leader recorded its _layer_ready_event after the last prefetched
#     step on the same in-order copy stream, so waiting on it covers them).
# Values are unchanged: the swap copies the same host rows into the same hot
# slots the follower would have staged itself (the leader's residency result
# for the step is fixed; the buffer holds every step's union, runtime.py:124).
# Only applied together with SUFFIX_SM120_HISPARSE_MTP=1 (without it no verify
# batch is a decode batch, so there is nothing to prefetch).
PREFETCH_ENV = "SUFFIX_SM120_HISPARSE_PREFETCH"
PREFETCH_STATS = "_SUFFIX_HISPARSE_PREFETCH_STATS"
PREFETCH_EDITS = [
    (
        "begin_forward",
        "    def begin_forward(self) -> None:\n"
        "        self._swap_step = 0\n",
        "    def begin_forward(self) -> None:\n"
        "        self._swap_step = 0\n"
        "        self._suffix_prefetched_through = 0\n",
    ),
    (
        "_resolve_and_stage_group",
        "            runtimes = [self]\n"
        "            if resident.decode_batch:\n"
        "                runtimes.extend(group.followers)\n",
        "            runtimes = [self]\n"
        "            if resident.decode_batch or (\n"
        "                0 < resident.num_actual_tokens == resident.num_decode_tokens\n"
        "            ):\n"
        "                runtimes.extend(group.followers)\n"
        "                for follower in group.followers:\n"
        "                    follower._suffix_prefetched_through = shared_rows.stop\n"
        f"                {PREFETCH_STATS}['follower_prefetched'] += len(group.followers)\n",
    ),
    (
        "swap_in",
        "        if not self._swap_staged:\n"
        "            self._stage_this_layer(shared_rows)\n",
        "        if not self._swap_staged:\n"
        "            if shared_rows.stop <= self._suffix_prefetched_through:\n"
        "                self._swap_staged = True  # leader prefetched these rows\n"
        "            else:\n"
        "                self._stage_this_layer(shared_rows)\n"
        "                if not self.is_group_leader:\n"
        f"                    {PREFETCH_STATS}['follower_staged'] += 1\n",
    ),
]


def prefetch_gate_enabled() -> bool:
    return os.environ.get(PREFETCH_ENV, "").strip() == "1"


def patch_prefetch_source(src: str) -> dict:
    """Pure check of runtime.py; returns {method name: rewritten source}
    (dedented, compilable). Every hunk must occur once, inside its method."""
    import ast
    import textwrap

    bad = [f"{n}: expected 1, found {src.count(old)}"
           for n, old, _new in PREFETCH_EDITS if src.count(old) != 1]
    if bad:
        raise PatchDriftError(
            "hisparse/runtime.py does not match the pinned prefetch anchors "
            f"(expected vLLM {PINNED_VLLM}): " + "; ".join(bad))
    cls = next((n for n in ast.parse(src).body
                if isinstance(n, ast.ClassDef) and n.name == "HiSparseRuntime"), None)
    lines = src.splitlines(keepends=True)
    methods = {n.name: "".join(lines[n.lineno - 1:n.end_lineno])
               for n in (cls.body if cls else []) if isinstance(n, ast.FunctionDef)}
    out = {}
    for name, old, new in PREFETCH_EDITS:
        body = methods.get(name) or ""
        if body.count(old) != 1:
            raise PatchDriftError(
                f"prefetch anchor {name}: not inside HiSparseRuntime.{name}")
        out[name] = textwrap.dedent(body.replace(old, new))
        compile(out[name], f"<{PATCH_NAME}:prefetch>", "exec")
    return out


def install_prefetch(runtime, methods: dict, rt_path: Path) -> None:
    """Bind the rewritten methods on the live HiSparseRuntime class (its
    instances and importers keep the class identity)."""
    import __future__
    import linecache

    cls = runtime.HiSparseRuntime
    runtime.__dict__[PREFETCH_STATS] = {"follower_prefetched": 0,
                                         "follower_staged": 0}
    cls._suffix_prefetched_through = 0
    for name, src in methods.items():
        fname = f"{rt_path}.{PATCH_NAME}-prefetch-{name}.py"
        linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
        ns: dict = {}
        exec(compile(src, fname, "exec", __future__.annotations.compiler_flag,
                     dont_inherit=True), runtime.__dict__, ns)
        ns[name].__qualname__ = f"HiSparseRuntime.{name}"
        setattr(cls, name, ns[name])


MIXED_ENV = "SUFFIX_SM120_HISPARSE_MIXED"
CONNECTOR_MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector"
# all_context_pages_resident is only read for the prefill slice; stock computes
# it over EVERY scheduled request, so one decode with an evicted page forced the
# prefill onto the host-staging path. Narrow it to the requests the backend will
# treat as prefills (query > 1 + spec lookahead = the decode threshold).
MIXED_OLD = "            self.coordinator.all_context_pages_resident(scheduled_requests),\n"
MIXED_NEW = (
    "            self.coordinator.all_context_pages_resident(tuple(  # " + HELPER_TAG + "\n"
    "                r for r in scheduled_requests\n"
    "                if r[2] > 1 + self.draft_kv_lookahead)),\n")


def mixed_gate_enabled() -> bool:
    return os.environ.get(MIXED_ENV, "").strip() == "1"


def patch_connector_method(src: str) -> str:
    """HiSparseConnectorScheduler.build_connector_meta with the narrowed
    residency flag (dedented, compilable)."""
    import ast
    import textwrap

    if src.count(MIXED_OLD) != 1:
        raise PatchDriftError(
            f"hisparse/connector.py residency anchor: expected 1, found "
            f"{src.count(MIXED_OLD)} (expected vLLM {PINNED_VLLM})")
    cls = next((n for n in ast.parse(src).body if isinstance(n, ast.ClassDef)
                and n.name == "HiSparseConnectorScheduler"), None)
    fn = next((n for n in (cls.body if cls else []) if isinstance(n, ast.FunctionDef)
               and n.name == "build_connector_meta"), None)
    if fn is None:
        raise PatchDriftError("HiSparseConnectorScheduler.build_connector_meta missing")
    body = "".join(src.splitlines(keepends=True)[fn.lineno - 1:fn.end_lineno])
    if body.count(MIXED_OLD) != 1:
        raise PatchDriftError("residency anchor not inside build_connector_meta")
    out = textwrap.dedent(body.replace(MIXED_OLD, MIXED_NEW))
    compile(out, f"<{PATCH_NAME}:mixed>", "exec")
    return out


def install_connector_method(connector, method_src: str, path: Path) -> None:
    import __future__
    import linecache

    fname = f"{path}.{PATCH_NAME}-mixed-build_connector_meta.py"
    linecache.cache[fname] = (len(method_src), None, method_src.splitlines(True), fname)
    ns: dict = {}
    exec(compile(method_src, fname, "exec", __future__.annotations.compiler_flag,
                 dont_inherit=True), connector.__dict__, ns)
    ns["build_connector_meta"].__qualname__ = "HiSparseConnectorScheduler.build_connector_meta"
    connector.HiSparseConnectorScheduler.build_connector_meta = ns["build_connector_meta"]


# --- No prefill mirror staging (SUFFIX_SM120_HISPARSE_NO_MIRROR_STAGING=1) ---
# initialize_hisparse_runtime_buffers (runtime.py:1211-1230) allocates
# [layers, ceil(max_num_batched_tokens/bs), bs, row] of GPU memory (~228 MB/rank
# on prod GLM) as HiSparseCacheHandle.mirror_staging_cache. In the whole 0.30.0
# tree that tensor has exactly one consumer, mirror_write_target (runtime.py:
# 1130), whose one caller (MLAAttention.update_kv_cache, mla_attention.py:785)
# only WRITES the new KV rows into it (do_kv_cache_update). Nothing ever reads
# it back: the host mirror DMAs from the resident cache (worker.py
# _enqueue_row_dma: source = resident_caches), spills too (_enqueue_transfers),
# restores go host -> resident. And worker.start_step sets
# mirror_from_resident = True on every handle every step (worker.py:413), so
# even that write is skipped in steady state. Rewrite: allocate nothing and
# make mirror_write_target return None (skip the dead write in the few forwards
# that precede the first start_step). Values unchanged on every path.
NOSTAGE_ENV = "SUFFIX_SM120_HISPARSE_NO_MIRROR_STAGING"
BINDING_MODULE = "vllm.v1.hisparse.binding"
NOSTAGE_ALLOC_OLD = (
    "    staging_blocks = (\n"
    "        max_num_batched_tokens + resident.block_size - 1\n"
    "    ) // resident.block_size\n"
    "    mirror_staging_caches = torch.empty(\n"
    "        (\n"
    "            len(cache_handles),\n"
    "            staging_blocks,\n"
    "            resident.block_size,\n"
    "            resident.cache.shape[-1],\n"
    "        ),\n"
    "        dtype=resident.cache.dtype,\n"
    "        device=device,\n"
    "    )\n"
    "    mirror_staging_slots = torch.arange(\n"
    "        max_num_batched_tokens, dtype=torch.int64, device=device\n"
    "    )\n"
    "    for layer_index, cache_handle in enumerate(cache_handles):\n"
    "        cache_handle.runtime.request_state_indices = request_state_indices\n"
    "        cache_handle.mirror_staging_cache = mirror_staging_caches[layer_index]\n"
    "        cache_handle.mirror_staging_slots = mirror_staging_slots\n"
)
NOSTAGE_ALLOC_NEW = (
    f"    # {HELPER_TAG}: no prefill mirror staging (write-only buffer)\n"
    "    for cache_handle in cache_handles:\n"
    "        cache_handle.runtime.request_state_indices = request_state_indices\n"
    "        cache_handle.mirror_staging_cache = None\n"
    "        cache_handle.mirror_staging_slots = None\n"
)
NOSTAGE_MIRROR_OLD = (
    "    def mirror_write_target(\n"
    "        self, num_rows: int\n"
    "    ) -> tuple[torch.Tensor, torch.Tensor] | None:\n"
    "        if (\n"
    "            not self.host_mirror_required\n"
    "            or self.decode_batch\n"
    "            or self.mirror_from_resident\n"
    "        ):\n"
    "            return None\n"
    "        cache = self.mirror_staging_cache\n"
    "        slots = self.mirror_staging_slots\n"
)
NOSTAGE_MIRROR_NEW = (
    "def mirror_write_target(self, num_rows):\n"
    f"    # {HELPER_TAG}: the staging copy is never read; the host mirror DMAs\n"
    "    # from the resident cache.\n"
    "    return None\n"
)


def nostage_gate_enabled() -> bool:
    return os.environ.get(NOSTAGE_ENV, "").strip() == "1"


def patch_nostage_source(src: str) -> str | None:
    """runtime.py: initialize_hisparse_runtime_buffers without the staging
    allocation (dedented, compilable). Both anchors must sit in their def.
    None: upstream dropped the buffer (0.31.1 nightly), nothing to rewrite."""
    import ast
    import textwrap

    if "mirror_staging" not in src and "mirror_write_target" not in src:
        return None

    defs = {n.name: n for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.FunctionDef)}
    lines = src.splitlines(keepends=True)

    def body(name):
        n = defs.get(name)
        return "".join(lines[n.lineno - 1:n.end_lineno]) if n else ""

    bad = [f"{n}: expected 1, found {src.count(old)}"
           for n, old in (("staging_alloc", NOSTAGE_ALLOC_OLD),
                          ("mirror_write_target", NOSTAGE_MIRROR_OLD))
           if src.count(old) != 1]
    fn = body("initialize_hisparse_runtime_buffers")
    if not bad and fn.count(NOSTAGE_ALLOC_OLD) != 1:
        bad.append("staging_alloc not inside initialize_hisparse_runtime_buffers")
    if not bad and body("mirror_write_target").count(NOSTAGE_MIRROR_OLD) != 1:
        bad.append("mirror_write_target moved")
    if bad:
        raise PatchDriftError(
            "hisparse/runtime.py does not match the pinned mirror-staging anchors "
            f"(expected vLLM {PINNED_VLLM}): " + "; ".join(bad))
    out = textwrap.dedent(fn.replace(NOSTAGE_ALLOC_OLD, NOSTAGE_ALLOC_NEW))
    compile(out, f"<{PATCH_NAME}:nostage>", "exec")
    return out


def install_nostage(runtime, fn_src: str, rt_path: Path) -> None:
    """Replace the function in runtime (and in binding, which imported it by
    name, if already loaded) and rebind HiSparseCacheHandle.mirror_write_target."""
    import __future__
    import linecache

    old = runtime.initialize_hisparse_runtime_buffers
    binding = sys.modules.get(BINDING_MODULE)
    if binding is not None and binding.initialize_hisparse_runtime_buffers is not old:
        raise PatchDriftError(f"{BINDING_MODULE}.initialize_hisparse_runtime_buffers "
                              "is not runtime's function")
    ns: dict = {}
    for tag, src in (("init", fn_src), ("mirror", NOSTAGE_MIRROR_NEW)):
        fname = f"{rt_path}.{PATCH_NAME}-nostage-{tag}.py"
        linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
        exec(compile(src, fname, "exec", __future__.annotations.compiler_flag,
                     dont_inherit=True), runtime.__dict__, ns)
    ns["mirror_write_target"].__qualname__ = "HiSparseCacheHandle.mirror_write_target"
    runtime.HiSparseCacheHandle.mirror_write_target = ns["mirror_write_target"]
    runtime.initialize_hisparse_runtime_buffers = ns["initialize_hisparse_runtime_buffers"]
    if binding is not None:
        binding.initialize_hisparse_runtime_buffers = ns["initialize_hisparse_runtime_buffers"]


# --- Split residency resolution (0.31.1 nightly, MTP k > 3 on SM120) ---
# The nightly resolves all of a request's verify rows in ONE block whose shared
# memory holds the union hash of every row's top-k (runtime.py:165-189,
# hisparse_kernels.cu:276-293 and 1218-1237): 4*(2*(q*top_k+1) +
# 3*ceil(hot/32) + 7) + 2*hot bytes. SM120 allows 101,376 B per block, so GLM's
# MTP k=5 (q=6, hot=14336) needs 132,388 B and HiSparseRuntime refuses to start;
# k<=3 fits. 0.30.0 has no union resolver (nothing to do there).
# Fix: the leader resolves each request's rows in passes of r rows (the most
# whose union fits; k=5 -> r=4, 2 passes). Pass p keeps the request id only on
# rows at positions [p*r, (p+1)*r) of their request (the last pass also takes
# any rows beyond, e.g. all-resident prefill rows: no host rows, union 0) and
# sets -1 elsewhere, which the kernel already handles as padding (writes -1 /
# zero counts, touches no request state). The kernel gets max_union_rows=r*top_k.
# Correct: the hot buffer holds every pass's union at once (device_buffer_size
# >= q*top_k, runtime.py:118-128). Kernel phase 5 leaves a pass's union at the
# MRU end of the request's LRU and phase 3 evicts oldest-first, so a later pass
# (<= r*top_k misses) only takes slots no earlier pass of this step resolved
# (at least hot - (p+1)*r*top_k >= r*top_k of those exist). Positions shared
# with an earlier pass are hits (dgi is written in phase 3). Pass p >= 1 writes
# its own _SharedTopKState (the -1 rows would clobber pass 0's outputs); its
# rows are merged into pass 0's outputs, and _swap_rows copies every pass's
# misses. Fixed-shape tensor ops only: CUDA-graph safe.
SPLIT_GATE_ENV = "SUFFIX_SM120_HISPARSE_SPLIT"
SPLIT_MARKER_ATTR = "__suffix_hisparse_split_installed__"
SPLIT_STATS = "_SUFFIX_HISPARSE_SPLIT"


def split_gate_enabled() -> bool:
    return os.environ.get(SPLIT_GATE_ENV, "").strip() == "1"
SPLIT_ANCHORS = (
    ("smem_formula",
     "    required = 4 * (2 * (config.max_union_rows + 1) + 3 * num_chunks + 7) + 2 * hot_size\n"),
    ("init_check", "            _check_residency_shared_memory(self.device, config)\n"),
    ("init_union", "        self.max_union_rows = config.max_union_rows\n"),
    ("resolve_shared", "        shared = group.shared_topk\n"),
    ("resolve_union_arg", "            self.max_union_rows,\n"),
    ("swap_shared", "        shared = self.index_group.shared_topk\n"),
    ("swap_in_result",
     "        physical_topk_indices = group.shared_topk.physical_topk_indices[shared_rows]\n"),
)


def residency_smem_bytes(union_rows: int, hot_size: int) -> int:
    """hisparse_resolve_residency's dynamic shared memory (runtime.py:174)."""
    return 4 * (2 * (union_rows + 1) + 3 * -(-hot_size // 32) + 7) + 2 * hot_size


def residency_pass_rows(rows: int, top_k: int, hot_size: int, available: int) -> int:
    """Rows per resolution pass: `rows` when the whole union fits (upstream, one
    pass), else the most that fit; 0 when not even one row's top-k fits."""
    return next((r for r in range(rows, 0, -1)
                 if residency_smem_bytes(r * top_k, hot_size) <= available), 0)


def check_split_source(src: str) -> bool:
    """runtime.py: True = nightly union resolver (install the split), False =
    no such resolver (0.30.0). Drifted anchors raise."""
    if "def _check_residency_shared_memory(" not in src:
        return False
    bad = [f"{n}: expected 1, found {src.count(t)}"
           for n, t in SPLIT_ANCHORS if src.count(t) != 1]
    if bad:
        raise PatchDriftError("hisparse/runtime.py does not match the residency-split "
                              "anchors: " + "; ".join(bad))
    return True


def residency_passes(ids, row_indices, pass_rows: int, passes: int):
    """Pass of each launch row: its position inside its request's contiguous run
    of rows (padding runs are -1 everywhere) // pass_rows, capped at passes-1."""
    import torch

    start = torch.ones_like(ids, dtype=torch.bool)
    start[1:] = ids[1:] != ids[:-1]
    first = torch.where(start, row_indices, torch.zeros_like(row_indices)).cummax(0).values
    return torch.div(row_indices - first, pass_rows, rounding_mode="floor").clamp_(max=passes - 1)


def enable_split(runtime, rt, pass_rows: int, rows: int, top_k: int) -> int:
    """Resolve rt's index group in passes of pass_rows (per-pass outputs + ids);
    returns the pass count. Also used by split_oracle to force a split."""
    import torch

    group = rt.index_group
    passes = -(-rows // pass_rows)
    cap = group.shared_topk.physical_topk_indices.shape[0]
    group._suffix_pass_rows = pass_rows
    group._suffix_states = [runtime._SharedTopKState(rt.device, cap, top_k)
                            for _ in range(passes - 1)]
    group._suffix_ids = torch.empty((passes, cap), dtype=torch.int32, device=rt.device)
    group._suffix_row_indices = torch.arange(cap, dtype=torch.int32, device=rt.device)
    rt.max_union_rows = pass_rows * top_k
    return passes


def prepare_runtime(rt_src: str, ig_src) -> tuple:
    """(helper source to exec, split needed, own-resolver methods or None).
    The own resolver rewrites methods of the STOCK HiSparseRuntime source:
    rt_new holds only our replacement helpers, not the class."""
    from . import own_resolver

    rt_new = patch_runtime_source(rt_src, ig_src)
    split = check_split_source(rt_src)
    own = own_resolver.patch_source(rt_src) if split and own_resolver.gate_enabled() else None
    return rt_new, split, own


def install_split(runtime, auto: bool = True) -> None:
    """Replace the stock shared-memory check and wrap HiSparseRuntime.__init__ /
    _launch_residency_kernel (or _resolve_residency) / _swap_rows on the live
    class (see the block comment).
    auto=False (own-resolver oracle): only the pass wrappers, inert until
    enable_split() is called on a runtime."""
    import torch

    if getattr(runtime, SPLIT_MARKER_ATTR, False):
        return

    cls = runtime.HiSparseRuntime
    if hasattr(cls, "_launch_residency_kernel"):
        resolve_name = "_launch_residency_kernel"
    elif hasattr(cls, "_resolve_residency"):
        resolve_name = "_resolve_residency"
    else:
        raise PatchDriftError(
            "HiSparseRuntime has neither '_launch_residency_kernel' nor "
            "'_resolve_residency'; cannot install residency split"
        )
    orig_init, orig_resolve, orig_swap = cls.__init__, getattr(cls, resolve_name), cls._swap_rows
    stats = runtime.__dict__.setdefault(SPLIT_STATS, {"split_groups": 0, "pass_rows": 0, "passes": 1})

    def available(device) -> int:
        index = device.index if device.index is not None else torch.accelerator.current_device_index()
        return runtime.get_max_shared_memory_bytes(index)

    def check(device, config) -> None:
        rows = config.max_union_rows // config.top_k
        if not residency_pass_rows(rows, config.top_k, config.device_buffer_size, available(device)):
            raise ValueError(
                "HiSparse residency resolution needs "
                f"{residency_smem_bytes(config.top_k, config.device_buffer_size)} B of shared "
                f"memory per block even for one row (device_buffer_size="
                f"{config.device_buffer_size}), but the device allows {available(device)} B.")

    def __init__(self, config, *a, **kw):
        orig_init(self, config, *a, **kw)
        if self.device.type != "cuda" or not self.is_group_leader:
            return
        rows = config.max_union_rows // config.top_k
        r = residency_pass_rows(rows, config.top_k, config.device_buffer_size, available(self.device))
        if r >= rows:
            return  # the whole union fits: upstream single pass
        passes = enable_split(runtime, self, r, rows, config.top_k)
        if not stats["split_groups"]:
            print(f"[suffix {PATCH_NAME}] SPLIT residency: {rows} verify rows/request -> "
                  f"{passes} passes of {r} (union {residency_smem_bytes(r * config.top_k, config.device_buffer_size)}"
                  f" B <= {available(self.device)} B shared memory)", file=sys.stderr, flush=True)
        stats.update(split_groups=stats["split_groups"] + 1, pass_rows=r, passes=passes)

    def _resolve_residency(self, **kw):
        group = self.index_group
        r = getattr(group, "_suffix_pass_rows", 0)
        if not r:
            return orig_resolve(self, **kw)
        n = kw["topk_indices"].shape[0]
        ids, rows_sl = kw["req_id_per_token"][:n], kw["shared_rows"]
        row_indices = getattr(group, "_suffix_row_indices", None)
        if row_indices is None:
            row_indices = group.row_indices
        pass_of = residency_passes(ids, row_indices[:n], r, len(group._suffix_states) + 1)
        shared = group.shared_topk
        out = kw.get("attention_indices_out")
        out = shared.physical_topk_indices[rows_sl] if out is None else out
        counts = kw.get("valid_counts_out")
        counts = shared.valid_topk_counts[rows_sl] if counts is None else counts
        for p in range(len(group._suffix_states) + 1):
            ids_p = group._suffix_ids[p, :n]
            ids_p.copy_(ids)
            ids_p.masked_fill_(pass_of != p, -1)
            if p == 0:
                orig_resolve(self, **{**kw, "req_id_per_token": ids_p})
                continue
            state = group._suffix_states[p - 1]
            group.shared_topk = state  # orig_resolve writes this pass into its own state
            try:
                orig_resolve(self, **{**kw, "req_id_per_token": ids_p,
                                      "attention_indices_out": None, "valid_counts_out": None})
            finally:
                group.shared_topk = shared
            mine = pass_of == p
            out.copy_(torch.where(mine[:, None], state.physical_topk_indices[rows_sl], out))
            if kw.get("return_valid_counts"):
                counts.copy_(torch.where(mine, state.valid_topk_counts[rows_sl], counts))

    def _swap_rows(self, shared_rows):
        orig_swap(self, shared_rows)
        group = self.index_group
        shared = group.shared_topk
        for state in getattr(group, "_suffix_states", ()):
            group.shared_topk = state
            try:
                orig_swap(self, shared_rows)
            finally:
                group.shared_topk = shared

    wrappers = [(resolve_name, _resolve_residency), ("_swap_rows", _swap_rows)]
    if auto:
        runtime._check_residency_shared_memory = check
        wrappers.append(("__init__", __init__))
    for name, fn in wrappers:
        fn.__qualname__ = f"HiSparseRuntime.{name}"
        setattr(cls, name, fn)
    setattr(runtime, SPLIT_MARKER_ATTR, True)


def apply_split(runtime=None) -> bool:
    """Standalone SM120 HiSparse residency-split patch (``SUFFIX_SM120_HISPARSE_SPLIT=1``).

    True = split patch active; False = cleanly inert (gate off / not SM120).
    Verifies all 7 ``SPLIT_ANCHORS`` via ``check_split_source(src)`` (no
    ``SUPPORTED_VLLM`` version hardcode) and fails closed (``PatchDriftError``)
    on anchor drift or missing union resolver.
    """
    if not split_gate_enabled():
        return False
    if not is_sm120():
        print(
            f"[suffix sm120-hisparse-split] present but inert: {SPLIT_GATE_ENV}=1 "
            "but this is not an SM120 (cc 12.x) GPU.",
            file=sys.stderr,
            flush=True,
        )
        return False
    if runtime is None:
        runtime = importlib.import_module(RUNTIME_MODULE)
    if getattr(runtime, SPLIT_MARKER_ATTR, False):
        return True
    rt_file = getattr(runtime, "__file__", None)
    if not rt_file or not Path(rt_file).is_file():
        raise PatchDriftError(
            f"{RUNTIME_MODULE} has no readable __file__ ({rt_file!r}); "
            "refusing to install residency split without anchor verification"
        )
    src = Path(rt_file).read_text()
    if not check_split_source(src):
        raise PatchDriftError(
            "hisparse/runtime.py has no _check_residency_shared_memory union "
            "resolver; cannot apply standalone residency split"
        )
    install_split(runtime, auto=True)
    setattr(runtime, SPLIT_MARKER_ATTR, True)
    print(
        f"[suffix sm120-hisparse-split] ACTIVE on SM120: residency resolution "
        f"split into shared-memory-sized passes when needed (rev {PATCH_REVISION}).",
        file=sys.stderr,
        flush=True,
    )
    return True


def _split_hook_callback(module) -> None:
    try:
        applied = apply_split(module)
    except Exception as exc:
        raise SystemExit(
            f"[suffix sm120-hisparse-split] enabled but installation FAILED: {exc}"
        ) from exc
    if not applied and is_sm120():
        raise SystemExit(
            "[suffix sm120-hisparse-split] hook fired but apply_split() declined "
            "on SM120 with the gate on (armed-but-inert guard)."
        )


def install_split_post_import_hook() -> bool:
    """sitecustomize entry for standalone ``SUFFIX_SM120_HISPARSE_SPLIT=1``.

    Arms ``_PostImportFinder`` on ``vllm.v1.hisparse.runtime`` (applies
    immediately if already imported). Stdlib-only at arm time.
    """
    if not split_gate_enabled():
        return False
    try:
        from nvfp4_kv_patch import _PostImportFinder
    except ImportError:
        from sm120.nvfp4_kv_patch import _PostImportFinder

    if any(
        isinstance(f, _PostImportFinder) and f.target == RUNTIME_MODULE and f.armed
        for f in sys.meta_path
    ):
        return True
    mod = sys.modules.get(RUNTIME_MODULE)
    if mod is not None:
        _split_hook_callback(mod)
        return True
    sys.meta_path.insert(0, _PostImportFinder(RUNTIME_MODULE, _split_hook_callback))
    print(
        f"[suffix sm120-hisparse-split] armed at sys.meta_path[0]: will patch "
        f"{RUNTIME_MODULE} on first import.",
        file=sys.stderr,
        flush=True,
    )
    return True


STC_MODULE = "vllm.v1.core.single_type_kv_cache_manager"
# Engine-fatal race (glm_stack_mixed_oracle 2026-09-27, "Cannot get 224 free
# blocks from the pool"): KVCacheManager.allocate_slots checks free blocks from
# get_num_blocks_to_allocate, THEN allocate_new_computed_blocks may call
# require_hot (any local prefix hit), and allocate_new_blocks takes a whole hot
# region the check never counted (it only counted never-seen requests). Count
# it in the check instead: worst case a request waits a pass for admission.
HOT_EDITS = [
    ("get_num_blocks_to_allocate",
     "        resumes_host_prefix = (\n"
     "            num_local_computed_tokens > 0 and request_id not in self.num_cached_block\n"
     "        )\n",
     "        # " + HELPER_TAG + ": add_local_computed_blocks require_hot()s on ANY\n"
     "        # local prefix hit (also a resumed/preempted request already in\n"
     "        # num_cached_block) -- count exactly what the allocation will take.\n"
     "        resumes_host_prefix = num_local_computed_tokens > 0\n"),
]

COORD_MODULE = "vllm.v1.hisparse.coordinator"
# Second uncounted consumer (same "Cannot get 224 free blocks" crash, still on
# rev .2): HiSparseCoordinator._adopt_copies block_pool.touch()es cached GPU
# copies of a host prefix during allocate_new_computed_blocks -- AFTER the
# free-block check. A FREE (ref_cnt == 0) copy leaves the free queue uncounted.
# Adopt only copies already in use; a free one stays in the pool and that page
# is read from host through the (counted) hot region.
ADOPT_OLD = (
    "                if manager.adopt_resident_page(request_id, host_idx, block):\n"
    "                    manager.block_pool.touch([block])\n")
ADOPT_NEW = (
    "                if block.ref_cnt == 0:  # " + HELPER_TAG + ": uncounted by admission\n"
    "                    continue\n"
    "                if manager.adopt_resident_page(request_id, host_idx, block):\n"
    "                    manager.block_pool.touch([block])\n")


def patch_adopt_method(src: str) -> str:
    import ast
    import textwrap

    cls = next((n for n in ast.parse(src).body if isinstance(n, ast.ClassDef)
                and n.name == "HiSparseCoordinator"), None)
    fn = next((n for n in (cls.body if cls else []) if isinstance(n, ast.FunctionDef)
               and n.name == "_adopt_copies"), None)
    if fn is None:
        raise PatchDriftError("HiSparseCoordinator._adopt_copies missing (expected vLLM " + PINNED_VLLM + ")")
    body = "".join(src.splitlines(keepends=True)[fn.lineno - 1:fn.end_lineno])
    if body.count(ADOPT_OLD) != 1:
        raise PatchDriftError(f"_adopt_copies anchor: expected 1, found {body.count(ADOPT_OLD)}")
    out = textwrap.dedent(body.replace(ADOPT_OLD, ADOPT_NEW))
    compile(out, f"<{PATCH_NAME}:adopt>", "exec")
    return out


def install_adopt_method(coord, method_src: str, path: Path) -> None:
    import __future__
    import linecache

    fname = f"{path}.{PATCH_NAME}-adopt.py"
    linecache.cache[fname] = (len(method_src), None, method_src.splitlines(True), fname)
    ns: dict = {}
    exec(compile(method_src, fname, "exec", __future__.annotations.compiler_flag,
                 dont_inherit=True), coord.__dict__, ns)
    ns["_adopt_copies"].__qualname__ = "HiSparseCoordinator._adopt_copies"
    coord.HiSparseCoordinator._adopt_copies = ns["_adopt_copies"]


def patch_hot_methods(src: str) -> dict:
    """HiSparseHotManager methods with the counted-allocation guard."""
    import ast
    import textwrap

    cls = next((n for n in ast.parse(src).body if isinstance(n, ast.ClassDef)
                and n.name == "HiSparseHotManager"), None)
    if cls is None:
        raise PatchDriftError("HiSparseHotManager missing (expected vLLM " + PINNED_VLLM + ")")
    lines = src.splitlines(keepends=True)
    methods = {n.name: "".join(lines[n.lineno - 1:n.end_lineno])
               for n in cls.body if isinstance(n, ast.FunctionDef)}
    out = {}
    for name, old, new in HOT_EDITS:
        body = methods.get(name) or ""
        if body.count(old) != 1:
            raise PatchDriftError(f"hot-manager anchor {name}: expected 1, found {body.count(old)}")
        out[name] = textwrap.dedent(body.replace(old, new))
        compile(out[name], f"<{PATCH_NAME}:hot>", "exec")
    return out


def install_hot_methods(stc, methods: dict, path: Path) -> None:
    import __future__
    import linecache

    cls = stc.HiSparseHotManager
    for name, src in methods.items():
        fname = f"{path}.{PATCH_NAME}-hot-{name}.py"
        linecache.cache[fname] = (len(src), None, src.splitlines(True), fname)
        ns: dict = {}
        exec(compile(src, fname, "exec", __future__.annotations.compiler_flag,
                     dont_inherit=True), stc.__dict__, ns)
        ns[name].__qualname__ = f"HiSparseHotManager.{name}"
        setattr(cls, name, ns[name])


def patch_source(src: str) -> tuple[str, list[str]]:
    """Pure transform of sparse_mla_attention.py. Every anchor is
    count-verified BEFORE any replacement (all failures reported at once);
    an anchor with an upstream ALTERNATIVE uses it when only that one matches."""
    edits = []
    for n, old, new, c in EDITS:
        if src.count(old) != c and n in ALTERNATIVES and src.count(ALTERNATIVES[n][0]) == 1:
            n, (old, new), c = f"{n}(upstream)", ALTERNATIVES[n], 1
        edits.append((n, old, new, c))
    bad = [f"{n}: expected {c}, found {src.count(old)}"
           for n, old, _new, c in edits if src.count(old) != c]
    if bad:
        raise PatchDriftError(
            "sparse_mla_attention.py does not match the pinned anchor text "
            f"(expected vLLM {SUPPORTED_VLLM}): " + "; ".join(bad))
    out = src
    for n, old, new, c in edits:
        if out.count(old) != c:
            raise PatchDriftError(f"internal error: anchor {n} overlaps")
        out = out.replace(old, new)
    compile(out, f"<{PATCH_NAME}>", "exec")  # syntax gate
    return out, [n for n, *_ in edits]


def exec_patched_source(module, new_src: str, src_path: Path) -> None:
    """exec into the live module under a linecache-registered name (the
    target defines @triton.jit kernels, which read source via inspect)."""
    import linecache

    fname = f"{src_path}.{PATCH_NAME}-{PATCH_REVISION}.py"
    linecache.cache[fname] = (
        len(new_src), None, new_src.splitlines(keepends=True), fname)
    exec(compile(new_src, fname, "exec"), module.__dict__)


def apply(module=None) -> bool:
    """True = patch active; False = cleanly inert (gate off / not SM120).
    Raises on any inconsistency while enabled on SM120."""
    if not gate_enabled():
        return False
    if not is_sm120():
        print(f"[suffix {PATCH_NAME}] present but inert: {GATE_ENV}=1 but "
              "this is not an SM120 (cc 12.x) GPU.", file=sys.stderr, flush=True)
        return False
    if module is None:
        module = importlib.import_module(TARGET_MODULE)
    if getattr(module, MARKER_ATTR, None) == PATCH_REVISION:
        return True
    import vllm

    ver = getattr(vllm, "__version__", "")
    if not ver.startswith(SUPPORTED_VLLM):
        raise PatchDriftError(f"vllm {ver!r} != pinned {' / '.join(SUPPORTED_VLLM)}")
    src_path = Path(module.__file__)
    src = src_path.read_text()
    if HELPER_TAG in src:
        raise PatchDriftError(f"{src_path} already carries the rewrite on disk")
    new_src, applied = patch_source(src)
    runtime = importlib.import_module(RUNTIME_MODULE)
    rt_path = Path(runtime.__file__)
    rt_src = rt_path.read_text()
    ig_src = None
    if rt_src.count(NATIVE_SWAP_ROWS) == 1:  # upstream swap rows: prove the index_group dispatch
        ig_src = Path(importlib.util.find_spec(INDEX_GROUP_MODULE).origin).read_text()
    rt_new, split, own = prepare_runtime(rt_src, ig_src)
    from . import own_resolver
    prefetch = patch_prefetch_source(rt_src) if prefetch_gate_enabled() else None
    nostage = patch_nostage_source(rt_src) if nostage_gate_enabled() else None
    layout = importlib.import_module(LAYOUT_MODULE)
    check_layout_source(Path(layout.__file__).read_text())
    stc = importlib.import_module(STC_MODULE)
    hot = patch_hot_methods(Path(stc.__file__).read_text())
    coord = importlib.import_module(COORD_MODULE)
    adopt = patch_adopt_method(Path(coord.__file__).read_text())
    mixed = None
    if mixed_gate_enabled():
        connector = importlib.import_module(CONNECTOR_MODULE)
        mixed = patch_connector_method(Path(connector.__file__).read_text())
    # Every file verified before any changes (fail closed, all or nothing).
    exec_patched_source(runtime, rt_new, rt_path)
    if own is not None:
        own_resolver.install(runtime, own, rt_path)
    elif split:
        install_split(runtime)
    if prefetch is not None:
        install_prefetch(runtime, prefetch, rt_path)
    if nostage is not None:
        install_nostage(runtime, nostage, rt_path)
    install_profiling_host_pool(layout)
    install_hot_methods(stc, hot, Path(stc.__file__))
    install_adopt_method(coord, adopt, Path(coord.__file__))
    if mixed is not None:
        install_connector_method(connector, mixed, Path(connector.__file__))
    exec_patched_source(module, new_src, src_path)
    setattr(module, MARKER_ATTR, PATCH_REVISION)
    upstream = ig_src is not None  # 0.31.1 nightly: three fixes are upstream
    print(f"[suffix {PATCH_NAME}] ACTIVE on SM120: "
          + ("upstream multi-token hot-buffer decode + swap rows "
             if upstream else "HiSparse spec-verify tokens -> multi-token hot-buffer "
                              "decode + swap rows = max_rows+1 ")
          + "+ prefill staging plan w/o prefill backend "
          "+ serialized shared host-pool pinning "
          "+ minimal profiling host pool "
          "+ counted hot-region allocation + in-use-only copy adoption "
          + ("+ follower prefetch for multi-token decode "
             if prefetch is not None else "")
          + ("+ prefill-only residency flag (mixed batches) "
             if mixed is not None else "")
          + ("+ no prefill mirror staging buffer "
             if nostage is not None else "")
          + ("(no mirror staging buffer upstream) "
             if upstream and nostage_gate_enabled() else "")
          + ("+ own single-pass residency resolver + parallel written-slot invalidation "
             f"({own_resolver.GATE_ENV}) " if own is not None else
             "+ residency resolution split into shared-memory-sized passes when "
             "needed " if split else "")
          + f"(rev {PATCH_REVISION}; {', '.join(applied)}; vllm {ver}).",
          file=sys.stderr, flush=True)
    return True


def _hook_callback(module) -> None:
    try:
        applied = apply(module)
    except Exception as exc:
        raise SystemExit(
            f"[suffix {PATCH_NAME}] enabled but installation FAILED: {exc}"
        ) from exc
    if not applied and is_sm120():
        raise SystemExit(f"[suffix {PATCH_NAME}] hook fired but apply() declined "
                         "on SM120 with the gate on (armed-but-inert guard).")


def install_post_import_hook() -> bool:
    """sitecustomize entry (stdlib only). Reuses the nvfp4_kv_patch
    front-inserted sys.meta_path finder (its crash-1 lesson applies)."""
    if not gate_enabled():
        return False
    from nvfp4_kv_patch import _PostImportFinder

    if any(isinstance(f, _PostImportFinder) and f.target == TARGET_MODULE
           and f.armed for f in sys.meta_path):
        return True
    mod = sys.modules.get(TARGET_MODULE)
    if mod is not None:
        if DEPENDENT_MODULE in sys.modules:
            raise SystemExit(
                f"[suffix {PATCH_NAME}] {DEPENDENT_MODULE} was imported before "
                "the hook armed; its builder holds the unpatched base class.")
        _hook_callback(mod)
        return True
    sys.meta_path.insert(0, _PostImportFinder(TARGET_MODULE, _hook_callback))
    print(f"[suffix {PATCH_NAME}] armed at sys.meta_path[0]: will patch "
          f"{TARGET_MODULE} on first import.", file=sys.stderr, flush=True)
    return True
