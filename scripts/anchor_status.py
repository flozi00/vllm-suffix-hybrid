"""Anchor status for the keys the mi350p-qwen-flash preset turns on.

Run from the repo root: python scripts/anchor_status.py /tmp/vllm-0.34.0
(any vLLM sdist tree; get one with `pip download vllm==<ver> --no-deps --no-binary :all:`).

Status per patch: OK (anchor found) / HOOK (no text anchor, import hook) /
NOFILE (module not in the sdist, boot-time check) / MISSING (real drift).
"""
import sys
from pathlib import Path

from suffix_hybrid.rocm_patches import PATCHES  # noqa: E402

PRESET_KEYS = [
    "SUFFIX_ROCM_AITER_PAD", "SUFFIX_ROCM_AITER_FLYDSL_PAD", "SUFFIX_ROCM_AITER_FLYDSL_ZBUF",
    "SUFFIX_ROCM_AFP4_CONFIGS", "SUFFIX_MXFP4_LMHEAD", "SUFFIX_ROCM_QSA_TOPK_ROWS",
    "SUFFIX_ROCM_QSA_MQA", "SUFFIX_ROCM_QSA_SPARSE_SKIP", "SUFFIX_ROCM_QSA_DENSE",
    "SUFFIX_ROCM_QK_FUSED", "SUFFIX_ROCM_QSA_NOSPEC", "SUFFIX_ROCM_GDN_MTP",
    "SUFFIX_ROCM_GDN_ASYNC_IDX", "SUFFIX_ROCM_GDN_DEFER", "SUFFIX_ROCM_GDN_MIXED",
    "SUFFIX_ROCM_GDN_DEFER_MFMA", "SUFFIX_ROCM_HC_FUSE", "SUFFIX_ROCM_HC_DOWN",
    "SUFFIX_ROCM_HC_BIG", "SUFFIX_ROCM_ACT_QUANT_FUSE", "SUFFIX_ROCM_MOE_ROUTE",
    "SUFFIX_ROCM_HC_WQ",
]

root = Path(sys.argv[1])
tally = {}
for key in PRESET_KEYS:
    if key not in PATCHES:
        print(f"{'NOPATCH':8} {key}")
        tally["NOPATCH"] = tally.get("NOPATCH", 0) + 1
        continue
    v = PATCHES[key]
    group = (v,) if hasattr(v, "target") else tuple(v)
    statuses = []
    for p in group:
        path = root / (p.target.replace(".", "/") + ".py")
        if not p.old:
            statuses.append("HOOK")
        elif not path.exists():
            statuses.append("NOFILE")
        elif p.old in path.read_text():
            statuses.append("OK")
        else:
            statuses.append("MISSING")
    worst = "MISSING" if "MISSING" in statuses else (
        "NOFILE" if "NOFILE" in statuses else ("OK" if "OK" in statuses else "HOOK"))
    tally[worst] = tally.get(worst, 0) + 1
    print(f"{worst:8} {key:34} {','.join(statuses)}")

print("\ntally:", tally)