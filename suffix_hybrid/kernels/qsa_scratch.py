# SPDX-License-Identifier: Apache-2.0
"""Scratch-memory budget for the QSA split partials (no torch, no triton, no vLLM).

The QSA attention kernels write one partial per (split, token, query head) and
merge them afterwards. Those partials are float32 and sized by the WHOLE batch,
so a long prefill multiplies tokens x splits: at 64k tokens and 64 splits that is
32 GiB of scratch. On 2026-11-28 an 8k-token prefill at c8 asked for 5.79 GiB,
the allocation failed, and the EngineCore died — vLLM restarted the container
(112 s of engine init) and every request in that window failed.

Splits are a latency knob, never a correctness one: `splits == 1` writes straight
into the output and allocates nothing. So the split count shrinks until the
scratch fits the budget, instead of the allocation deciding whether the engine
survives.
"""

# 512 MiB: the partials are scratch, never a reason to OOM. A c1 chat step
# (512 tokens x 16 heads x 128 dim = 4 MiB per split) keeps all 64 splits; a
# 64k-token batch drops to 1.
PARTIALS_BUDGET_BYTES = 512 << 20


def fit_splits(splits, tokens, heads, head_dim, budget=PARTIALS_BUDGET_BYTES):
    """Largest power-of-two split count <= `splits` whose float32 partials fit `budget`."""
    per_split = max(1, tokens * heads * head_dim) * 4
    while splits > 1 and splits * per_split > budget:
        splits //= 2
    return splits
