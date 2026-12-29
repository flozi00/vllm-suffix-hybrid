# SPDX-License-Identifier: Apache-2.0
"""K1 + K3 oracle, layout, AST, and hook tests for ML5 SM120 fused kernels:
  - suffix_hybrid/kernels/ml5_gdp.py
  - suffix_hybrid/kernels/ml5_clamped_relu2_mxfp8.py
"""
from __future__ import annotations

import ast
import inspect
import pathlib
import sys
import types

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from suffix_hybrid.kernels import ml5_clamped_relu2_mxfp8 as relu2_mod  # noqa: E402
from suffix_hybrid.kernels import ml5_gdp as gdp_mod  # noqa: E402

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
GDP_PATH = REPO_ROOT / "suffix_hybrid" / "kernels" / "ml5_gdp.py"
RELU2_PATH = REPO_ROOT / "suffix_hybrid" / "kernels" / "ml5_clamped_relu2_mxfp8.py"


# ===========================================================================
# Independent nemochonk_vllm oracle references (transcribed directly from
# nemochonk_vllm/model/{gdp.py,mlp.py,wide_residual.py})
# ===========================================================================
def _nemochonk_compute_log_decay(
    a_log: torch.Tensor,
    decay: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float | None,
) -> torch.Tensor:
    """Exact transcription of nemochonk_vllm/model/gdp.py:compute_log_decay."""
    log_decay = -a_log.float().exp() * F.softplus(decay.float() + dt_bias.float())
    if lower_bound is not None:
        log_decay = log_decay.clamp_min(lower_bound)
    return log_decay


def _nemochonk_expand_householder_updates(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact transcription of nemochonk_vllm/model/gdp.py:_expand_householder_updates."""
    num_tokens, _, num_householder, _ = k.shape
    expanded_q = q.new_zeros(num_tokens, num_householder, *q.shape[1:])
    expanded_q[:, -1] = q
    expanded_g = g.new_zeros(num_tokens, num_householder, g.shape[1])
    expanded_g[:, 0] = g
    return (
        expanded_q.flatten(0, 1).unsqueeze(0),
        k.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        v.transpose(1, 2).flatten(0, 1).unsqueeze(0),
        expanded_g.flatten(0, 1).unsqueeze(0),
        beta.transpose(1, 2).flatten(0, 1).unsqueeze(0),
    )


def _nemochonk_gdp_expanded_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    decay: torch.Tensor,
    beta_logits: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    decay_lower_bound: float | None,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor | None = None,
    *,
    gate: torch.Tensor | None = None,
    norm_w: torch.Tensor | None = None,
    norm_eps: float = 1e-6,
    null_block_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact nemochonk_vllm Householder-expanded reference matching gdp.py's
    _expand_householder_updates + fused_recurrent_gated_delta_rule + o_norm
    (RMSNormGated(group_size=64, norm_before_gate=False, activation="silu"))."""
    T, H, K = q.shape
    nh = k.shape[2]
    V = v.shape[3]
    B, W = state_indices.shape
    assert T == B * W

    state = ssm_state.clone()
    g = _nemochonk_compute_log_decay(a_log, decay, dt_bias, decay_lower_bound)
    beta = beta_logits.float().sigmoid()
    eq, ek, ev, eg, ebeta = _nemochonk_expand_householder_updates(q, k, v, g, beta)
    # Remove leading batch-1 packing dim: [T*nh, H, ...]
    eq = eq[0].float()
    ek = ek[0].float()
    ev = ev[0].float()
    eg = eg[0].float()
    ebeta = ebeta[0].float()

    exp_indices = state_indices.repeat_interleave(nh, dim=1)  # [B, W*nh]
    exp_accepted = None if num_accepted_tokens is None else num_accepted_tokens * nh
    scale = K ** -0.5

    exp_out = torch.zeros((T * nh, H, V), dtype=torch.float32, device=q.device)
    for b in range(B):
        init_col = 0 if exp_accepted is None else int(exp_accepted[b].item()) - 1
        read_slot = int(exp_indices[b, init_col].item())
        if read_slot == null_block_id or read_slot < 0:
            continue
        S = state[read_slot].float().clone()  # [H, V, K]
        for s in range(W * nh):
            step = b * W * nh + s
            q_s = eq[step]
            k_s = ek[step]
            v_s = ev[step]
            g_s = eg[step]
            b_s = ebeta[step]

            # use_qk_l2norm_in_kernel=True (FLA eps=1e-6)
            q_s = q_s / torch.sqrt((q_s * q_s).sum(dim=-1, keepdim=True) + 1e-6) * scale
            k_s = k_s / torch.sqrt((k_s * k_s).sum(dim=-1, keepdim=True) + 1e-6)

            S = S * torch.exp(g_s)[:, None, None]
            s_k = (S * k_s[:, None, :]).sum(dim=-1)
            dv = (v_s - s_k) * b_s[:, None]
            S = S + dv[:, :, None] * k_s[:, None, :]

            dst_slot = int(exp_indices[b, s].item())
            if dst_slot != null_block_id and dst_slot >= 0:
                state[dst_slot] = S.to(state.dtype)

            exp_out[step] = (S * q_s[:, None, :]).sum(dim=-1)

    o = exp_out.unflatten(0, (T, nh))[:, -1]  # [T, H, V]
    if gate is not None and norm_w is not None:
        # RMSNormGated(group_size=64, norm_before_gate=False, activation="silu")
        z = gate.reshape(T, H, V).float()
        y = o * F.silu(z)
        rstd = torch.rsqrt(y.pow(2).mean(dim=-1, keepdim=True) + norm_eps)
        nw = norm_w.reshape(H, V).float()
        out = (y * rstd * nw).to(q.dtype)
    else:
        out = o.to(q.dtype)
    return out, state


def _wide_residual_mxfp8_scalar_reference(
    x: torch.Tensor, clamp_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent reference combining nemochonk_vllm/model/mlp.py activation +
    nemochonk_vllm/model/wide_residual.py UE8M0 bit arithmetic & F8_128x4 swizzle."""
    M, D = x.shape
    assert D % 32 == 0
    n_groups = D // 32
    n_groups_4 = (n_groups + 3) // 4
    num_scales = ((M + 127) // 128) * 128 * n_groups_4 * 4
    if M == 0:
        return (
            torch.empty((0, D), dtype=torch.float8_e4m3fn),
            torch.empty((0,), dtype=torch.uint8),
        )

    # mlp.py: relu(clamp_scale * tanh(x / clamp_scale))^2 -> bf16
    xf = x.float()
    clamped = clamp_scale * torch.tanh(xf * float(torch.tensor(1.0 / clamp_scale, dtype=torch.float32).item()))
    relu = torch.clamp(clamped, min=0.0)
    out_bf16 = (relu * relu).to(torch.bfloat16)

    # wide_residual.py _rms_norm_store exact bit formula
    yf = out_bf16.to(torch.float32).reshape(M, n_groups, 32)
    bits = (yf.abs().amax(dim=-1) * (1.0 / 448.0)).contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    mantissa = bits & 0x7FFFFF
    round_up = (mantissa != 0) & ((exponent != 0) | (mantissa > 0x400000))
    e8m0 = torch.minimum(exponent + round_up.to(torch.int32), torch.tensor(254, dtype=torch.int32))
    inv_scale = torch.where(
        e8m0 == 0,
        torch.zeros_like(e8m0, dtype=torch.float32),
        ((254 - e8m0) << 23).to(torch.int32).view(torch.float32),
    )
    q = torch.clamp(yf * inv_scale.unsqueeze(-1), min=-448.0, max=448.0).to(
        torch.float8_e4m3fn
    ).reshape(M, D)

    scales = torch.zeros((num_scales,), dtype=torch.uint8)
    for r in range(M):
        r_div_128 = r // 128
        r_mod_32 = r % 32
        r_blk_32 = (r % 128) // 32
        for g in range(n_groups):
            sf_off = (
                (g % 4)
                + (g // 4) * 512
                + r_mod_32 * 16
                + r_blk_32 * 4
                + r_div_128 * 512 * n_groups_4
            )
            scales[sf_off] = e8m0[r, g].to(torch.uint8)
    return q, scales


# ===========================================================================
# Part A: ML5 GDP K3 Oracle Tests
# ===========================================================================
def _make_gdp_inputs(
    B: int,
    W: int,
    H: int,
    *,
    num_accepted: list[int] | None = None,
    null_rows: tuple[int, ...] = (),
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    page_pad: int = 0,
    update_major_beta: bool = False,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    T = B * W
    K, V, nh = 128, 64, 3

    # Build packed qkv_gate view to test realistic strided slices from gdp.py
    q_dim = H * K
    k_dim = H * nh * K
    v_dim = H * nh * V
    g_dim = H * V
    qkv_gate = torch.randn(T, q_dim + k_dim + v_dim + g_dim, generator=gen).to(dtype)
    mixed_qkv, gate = qkv_gate.split([q_dim + k_dim + v_dim, g_dim], dim=-1)
    q_s, k_s, v_s = mixed_qkv.split([q_dim, k_dim, v_dim], dim=-1)
    q = q_s.view(T, H, K)
    k = k_s.view(T, H, nh, K)
    v = v_s.view(T, H, nh, V)

    decay_beta = torch.randn(T, H * (1 + nh), generator=gen).to(dtype)
    decay = decay_beta[:, :H]
    if update_major_beta:
        # Exact gdn_decode_prep._split_decay_beta layout: strides (H*(1+nh), 1, H)
        beta_logits = decay_beta[:, H:].view(T, nh, H).transpose(1, 2)
    else:
        # Exact gdp.py:_beta_logits layout: strides (H*(1+nh), nh, 1)
        beta_logits = decay_beta[:, H:].unflatten(-1, (H, nh))

    a_log = (torch.rand(H, generator=gen) * 2.0 - 1.0).float()
    dt_bias = torch.randn(H, generator=gen).float()
    norm_w = (1.0 + 0.1 * torch.randn(H * V, generator=gen)).to(dtype)

    num_slots = B * W + 4
    base_state = (0.15 * torch.randn(num_slots, H, V, K, generator=gen)).float()
    # Put a large sentinel in NULL_BLOCK_ID=0 to verify padding rows never touch it!
    base_state[0].fill_(12345.0)
    if page_pad > 0:
        page = H * V * K + page_pad
        raw = torch.zeros(num_slots * page, dtype=torch.float32)
        state = raw.as_strided((num_slots, H, V, K), (page, V * K, K, 1))
        state.copy_(base_state)
    else:
        state = base_state

    si = torch.zeros((B, W), dtype=torch.int32)
    next_slot = 1
    for b in range(B):
        if b in null_rows:
            si[b, :] = 0  # NULL_BLOCK_ID
        else:
            for t in range(W):
                si[b, t] = next_slot
                next_slot += 1

    acc = None if num_accepted is None else torch.tensor(num_accepted, dtype=torch.int32)
    return dict(
        q=q,
        k=k,
        v=v,
        decay=decay,
        beta_logits=beta_logits,
        a_log=a_log,
        dt_bias=dt_bias,
        ssm_state=state,
        state_indices=si,
        num_accepted_tokens=acc,
        gate=gate,
        norm_w=norm_w,
    )


@pytest.mark.parametrize("H", [24, 12])
@pytest.mark.parametrize("decay_lower_bound", [None, -5.0])
@pytest.mark.parametrize("fuse_norm", [False, True])
def test_ml5_gdp_reference_decode_w1_matches_expanded_oracle(
    H: int, decay_lower_bound: float | None, fuse_norm: bool
):
    inp = _make_gdp_inputs(
        B=4,
        W=1,
        H=H,
        null_rows=(2,),
        dtype=torch.float32,
        seed=100 + H + (1 if decay_lower_bound is not None else 0),
        page_pad=256,
        update_major_beta=True,
    )
    # Push one head past softplus threshold=20 and one past decay_lower_bound=-5.0
    inp["decay"][0, 0] = 25.0
    inp["decay"][1, 0] = -30.0

    kw = (
        dict(gate=inp["gate"], norm_w=inp["norm_w"], norm_eps=1e-5)
        if fuse_norm
        else {}
    )
    ref_out, ref_state = _nemochonk_gdp_expanded_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["decay"],
        inp["beta_logits"],
        inp["a_log"],
        inp["dt_bias"],
        decay_lower_bound,
        inp["ssm_state"],
        inp["state_indices"],
        None,
        **kw,
    )
    got_out, got_state = gdp_mod.ml5_gdp_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["decay"],
        inp["beta_logits"],
        inp["a_log"],
        inp["dt_bias"],
        decay_lower_bound,
        inp["ssm_state"].clone(),
        inp["state_indices"],
        None,
        **kw,
    )

    assert (got_out - ref_out).abs().max().item() < 1e-5
    assert (got_state - ref_state).abs().max().item() < 1e-5
    # Padding row b=2 must output exact zeros and never touch NULL_BLOCK_ID=0
    assert torch.all(got_out[2] == 0.0)
    assert torch.all(got_state[0] == 12345.0)


@pytest.mark.parametrize("H", [24, 12])
@pytest.mark.parametrize("num_accepted_val", [1, 2, 3, 4])
@pytest.mark.parametrize("decay_lower_bound", [None, -5.0])
def test_ml5_gdp_reference_mtp_w4_matches_expanded_oracle(
    H: int, num_accepted_val: int, decay_lower_bound: float | None
):
    B, W = 3, 4
    inp = _make_gdp_inputs(
        B=B,
        W=W,
        H=H,
        num_accepted=[num_accepted_val, ((num_accepted_val) % 4) + 1, 1],
        null_rows=(2,),
        dtype=torch.float32,
        seed=200 + H * 10 + num_accepted_val,
        page_pad=128,
        update_major_beta=(num_accepted_val % 2 == 0),
    )

    for fuse_norm in (False, True):
        kw = (
            dict(gate=inp["gate"], norm_w=inp["norm_w"], norm_eps=1e-6)
            if fuse_norm
            else {}
        )
        ref_out, ref_state = _nemochonk_gdp_expanded_reference(
            inp["q"],
            inp["k"],
            inp["v"],
            inp["decay"],
            inp["beta_logits"],
            inp["a_log"],
            inp["dt_bias"],
            decay_lower_bound,
            inp["ssm_state"],
            inp["state_indices"],
            inp["num_accepted_tokens"],
            **kw,
        )
        got_out, got_state = gdp_mod.ml5_gdp_reference(
            inp["q"],
            inp["k"],
            inp["v"],
            inp["decay"],
            inp["beta_logits"],
            inp["a_log"],
            inp["dt_bias"],
            decay_lower_bound,
            inp["ssm_state"].clone(),
            inp["state_indices"],
            inp["num_accepted_tokens"],
            **kw,
        )

        max_out = (got_out - ref_out).abs().max().item()
        max_state = (got_state - ref_state).abs().max().item()
        assert max_out < 1e-5, f"output mismatch {max_out}"
        assert max_state < 1e-5, f"state mismatch {max_state}"
        # Null sequence b=2 spans tokens [8, 9, 10, 11]
        assert torch.all(got_out[8:12] == 0.0)
        assert torch.all(got_state[0] == 12345.0)


def test_ml5_gdp_reference_bf16_mixed_num_accepted_and_lower_bound_active():
    """Verify BF16 activations + FP32 state across all num_accepted in {1,2,3,4}
    and confirm decay_lower_bound=-5.0 actively clamps extreme negative log-decays."""
    inp = _make_gdp_inputs(
        B=5,
        W=4,
        H=12,
        num_accepted=[1, 2, 3, 4, 2],
        null_rows=(4,),
        dtype=torch.bfloat16,
        seed=777,
    )
    # Force huge positive decay logit so unclamped log_decay << -5.0
    inp["decay"].fill_(50.0)
    inp["a_log"].fill_(1.0)

    out_clamped, st_clamped = gdp_mod.ml5_gdp_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["decay"],
        inp["beta_logits"],
        inp["a_log"],
        inp["dt_bias"],
        -5.0,
        inp["ssm_state"].clone(),
        inp["state_indices"],
        inp["num_accepted_tokens"],
        gate=inp["gate"],
        norm_w=inp["norm_w"],
        norm_eps=1e-6,
    )
    ref_clamped, ref_st_clamped = _nemochonk_gdp_expanded_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["decay"],
        inp["beta_logits"],
        inp["a_log"],
        inp["dt_bias"],
        -5.0,
        inp["ssm_state"],
        inp["state_indices"],
        inp["num_accepted_tokens"],
        gate=inp["gate"],
        norm_w=inp["norm_w"],
        norm_eps=1e-6,
    )
    out_unclamped, _ = gdp_mod.ml5_gdp_reference(
        inp["q"],
        inp["k"],
        inp["v"],
        inp["decay"],
        inp["beta_logits"],
        inp["a_log"],
        inp["dt_bias"],
        None,
        inp["ssm_state"].clone(),
        inp["state_indices"],
        inp["num_accepted_tokens"],
        gate=inp["gate"],
        norm_w=inp["norm_w"],
        norm_eps=1e-6,
    )
    assert out_clamped.dtype == torch.bfloat16
    assert (out_clamped.float() - ref_clamped.float()).abs().max().item() < 1e-5
    assert (st_clamped - ref_st_clamped).abs().max().item() < 1e-5
    # Clamping MUST actually change the result compared to unclamped
    assert (out_clamped.float() - out_unclamped.float()).abs().max().item() > 1e-3
    assert torch.all(out_clamped[16:20] == 0.0)
    assert torch.all(st_clamped[0] == 12345.0)


# ===========================================================================
# Part B: ML5 Clamped-ReLU^2 + MXFP8 K3 Oracle & F8_128x4 Swizzle Tests
# ===========================================================================
@pytest.mark.parametrize("M", [1, 4, 17, 128, 129])
@pytest.mark.parametrize("D", [2048, 4096, 6144, 12288])
def test_clamped_relu2_mxfp8_reference_exact_bit_parity_and_swizzle(M: int, D: int):
    gen = torch.Generator(device="cpu").manual_seed(M * 100003 + D)
    # Mix negative, small, normal, and saturating values
    x = (torch.randn(M, D, generator=gen) * 4.0).to(torch.bfloat16)
    # Force an all-negative 32-element block so amax == 0 -> e8m0 == 0 is tested
    x[0, :32] = -3.0
    # Force saturating positive block
    x[-1, -32:] = 50.0
    clamp_scale = 8.0

    got_q, got_s = relu2_mod.clamped_relu2_mxfp8_reference(x, clamp_scale)
    ref_q, ref_s = _wide_residual_mxfp8_scalar_reference(x, clamp_scale)

    assert got_q.shape == (M, D) and got_q.dtype == torch.float8_e4m3fn
    expected_bytes = ((M + 127) // 128) * 128 * (D // 32)
    assert got_s.shape == (expected_bytes,) and got_s.dtype == torch.uint8

    # Exact bit-for-bit parity on both FP8 data and swizzled UE8M0 scale bytes!
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(got_s, ref_s)

    # Verify all-negative group produced exact zero scale & data
    assert got_s[0].item() == 0
    assert torch.all(got_q[0, :32].view(torch.uint8) == 0)

    # Verify EVERY padding row M <= row < ceil128(M) has zeroed scales
    padded_m = ((M + 127) // 128) * 128
    n_groups = D // 32
    n_groups_4 = n_groups // 4
    if padded_m > M:
        pad_rows = torch.arange(M, padded_m, dtype=torch.int64)[:, None]
        groups = torch.arange(n_groups, dtype=torch.int64)[None, :]
        pad_offs = (
            (groups % 4)
            + (groups // 4) * 512
            + (pad_rows % 32) * 16
            + ((pad_rows % 128) // 32) * 4
            + (pad_rows // 128) * 512 * n_groups_4
        )
        assert torch.all(got_s[pad_offs] == 0)


def test_clamped_relu2_mxfp8_edge_cases_and_dequant_accuracy():
    # M = 0 empty batch
    q0, s0 = relu2_mod.clamped_relu2_mxfp8_reference(
        torch.empty((0, 2048), dtype=torch.bfloat16), 8.0
    )
    assert q0.shape == (0, 2048) and s0.shape == (0,)

    # Non-128-multiple width (D = 288 -> 9 groups, padded to 12) + row-strided input
    raw = (torch.randn(5, 320) * 3.0).to(torch.bfloat16)
    x = raw[:, :288]  # stride(0) == 320, stride(1) == 1
    got_q, got_s = relu2_mod.clamped_relu2_mxfp8_reference(x, 6.0)
    ref_q, ref_s = _wide_residual_mxfp8_scalar_reference(x, 6.0)
    assert got_s.shape == (128 * 12,)
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(got_s, ref_s)

    # Adversarial values: exact powers of 2, tiny positive values, large positive values
    x_adv = torch.zeros((2, 128), dtype=torch.bfloat16)
    x_adv[0, 0] = 1.0  # normal
    x_adv[0, 32] = 1e-20  # tiny -> squaring gives 0 in bf16 -> e8m0=0
    x_adv[0, 64] = 1e-18  # tiny -> squaring gives tiny subnormal -> checks mantissa boundary
    x_adv[0, 96] = 100.0  # saturates tanh -> clamp_scale^2
    x_adv[1, :] = -1.0  # all negative
    q_adv, s_adv = relu2_mod.clamped_relu2_mxfp8_reference(x_adv, 4.0)
    rq_adv, rs_adv = _wide_residual_mxfp8_scalar_reference(x_adv, 4.0)
    assert torch.equal(q_adv.view(torch.uint8), rq_adv.view(torch.uint8))
    assert torch.equal(s_adv, rs_adv)

    # Check dequantization matches bf16 clamped-relu2 within FP8 E4M3 relative precision (<= 10%)
    x_val = (torch.randn(17, 256) * 2.5).to(torch.bfloat16)
    qv, sv = relu2_mod.clamped_relu2_mxfp8_reference(x_val, 5.0)
    # Unswizzle scales and dequantize
    rows = torch.arange(17, dtype=torch.int64)[:, None]
    groups = torch.arange(8, dtype=torch.int64)[None, :]
    offs = (
        (groups % 4)
        + (groups // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (rows // 128) * 512 * 2
    )
    e8m0 = sv[offs].to(torch.int32)
    scale_f32 = torch.where(e8m0 == 0, torch.zeros_like(e8m0, dtype=torch.float32), (e8m0 << 23).view(torch.float32))
    dequant = (qv.float().reshape(17, 8, 32) * scale_f32.unsqueeze(-1)).reshape(17, 256)
    expected = torch.clamp(5.0 * torch.tanh(x_val.float() / 5.0), min=0.0).square().to(torch.bfloat16).float()
    rel = (dequant - expected).abs() / expected.abs().clamp_min(1e-3)
    assert rel.max().item() < 0.09


# ===========================================================================
# Part C: Triton Kernel AST & Syntax Validity Checks
# ===========================================================================
def test_triton_kernels_ast_and_structure_valid():
    for path, expected_kernels in (
        (GDP_PATH, {"_ml5_gdp_splitv_kernel", "_ml5_gdp_fused_norm_kernel"}),
        (RELU2_PATH, {"_clamped_relu2_mxfp8_quant_kernel"}),
    ):
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        fn_map = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        assert expected_kernels.issubset(fn_map.keys())
        for kname in expected_kernels:
            fn = fn_map[kname]
            # Must be decorated with _triton_jit / triton.jit
            assert len(fn.decorator_list) >= 1, f"{kname} missing JIT decorator"
            # Must never contain Python host syncs or .item() inside Triton kernel
            ksrc = ast.unparse(fn)
            assert ".item(" not in ksrc
            assert ".cpu(" not in ksrc
            assert "synchronize(" not in ksrc
            # Must use 64-bit program_id indexing to avoid int32 state overflow
            assert "tl.int64" in ksrc
            # Must not use Python short-circuit `or` on scalar tensors
            for sub in ast.walk(fn):
                if isinstance(sub, ast.BoolOp):
                    raise AssertionError(
                        f"{kname} uses Python BoolOp ({ast.unparse(sub)}); use bitwise & / | in Triton"
                    )


# ===========================================================================
# Part D: Hook Install, Unlock, Routing, and Fail-Closed Behavior Tests
# ===========================================================================
@pytest.fixture
def clean_gdp_state(monkeypatch):
    monkeypatch.delenv(gdp_mod.GATE_ENV, raising=False)
    monkeypatch.setattr(
        gdp_mod,
        "_STATE",
        {"installed": False, "patched": False, "sm120_checked": False, "launch_logged": False},
    )
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.delitem(sys.modules, gdp_mod.TARGET_MODULE, raising=False)
    return monkeypatch


@pytest.fixture
def clean_relu2_state(monkeypatch):
    monkeypatch.delenv(relu2_mod.GATE_ENV, raising=False)
    monkeypatch.setattr(
        relu2_mod,
        "_STATE",
        {
            "installed": False,
            "patched": False,
            "sm120_checked": False,
            "op_registered": False,
            "launch_logged": False,
        },
    )
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    monkeypatch.delitem(sys.modules, relu2_mod.TARGET_MODULE, raising=False)
    return monkeypatch


def _make_fake_gdp_module():
    mod = types.ModuleType(gdp_mod.TARGET_MODULE)
    mod.NULL_BLOCK_ID = 0
    mod.MAX_NUM_LOGITS = 128

    class CUDAGraphMode:
        NONE = 0
        PIECEWISE = 1
        FULL = 2

    class BaseLayerWithLoRA:
        pass

    mod.CUDAGraphMode = CUDAGraphMode
    mod.BaseLayerWithLoRA = BaseLayerWithLoRA
    mod.envs = types.SimpleNamespace(VLLM_BATCH_INVARIANT=False)
    mod._fwd_ctx = types.SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL)
    mod.get_forward_context = lambda: mod._fwd_ctx
    mod.orig_decode_calls = []

    class MistralGDPAttention:
        def __init__(self, *, K=128, V=64, nh=3, H=24, HV=24, num_spec=3, ssm_dtype=torch.float32):
            self.prefix = "layers.0.self_attn"
            self.head_k_dim = K
            self.head_v_dim = V
            self.num_householder = nh
            self.local_k_heads = H
            self.local_v_heads = HV
            self.num_spec = num_spec
            self.conv_kernel_size = 4
            self.cake_windows = set()  # Empty on SM120!
            self.w_decay_beta = object()
            self.A_log = torch.zeros(HV, dtype=torch.float32)
            self.dt_bias = torch.zeros(HV, dtype=torch.float32)
            self.decay_lower_bound = None
            self._ssm_dtype = ssm_dtype
            self.kv_cache = [None, torch.zeros(8, HV, V, K, dtype=ssm_dtype)]

        def get_state_dtype(self):
            return torch.bfloat16, self._ssm_dtype

        def _metadata(self):
            return None

        def _split_qkv(self, mixed_qkv):
            T = mixed_qkv.shape[0]
            H, K, V, nh = self.local_k_heads, self.head_k_dim, self.head_v_dim, self.num_householder
            q, k, v = mixed_qkv.split([H * K, H * nh * K, H * nh * V], dim=-1)
            return q.view(T, H, K), k.view(T, H, nh, K), v.view(T, H, nh, V)

        def _use_fused_decode_prep(self, metadata=None):
            return False

        def _decode(
            self,
            mixed_qkv,
            decay,
            beta_logits,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            output,
        ):
            mod.orig_decode_calls.append(mixed_qkv.shape[0])

    mod.MistralGDPAttention = MistralGDPAttention
    return mod


def test_gdp_hook_gate_off_and_install_log(clean_gdp_state, capsys):
    # Gate OFF -> inert
    assert gdp_mod.install() is False
    assert not any(
        isinstance(f, gdp_mod._PostImportFinder) for f in sys.meta_path
    )

    # Gate ON -> arms meta_path finder and logs once
    clean_gdp_state.setenv(gdp_mod.GATE_ENV, "1")
    assert gdp_mod.install() is True
    assert any(
        isinstance(f, gdp_mod._PostImportFinder) and f.target == gdp_mod.TARGET_MODULE
        for f in sys.meta_path
    )
    err = capsys.readouterr().err
    assert "[suffix ml5-gdp] installed" in err

    # Second install() does not duplicate log
    assert gdp_mod.install() is True
    assert capsys.readouterr().err == ""


def test_gdp_hook_unlocks_prep_dispatches_and_fails_closed(clean_gdp_state):
    mod = _make_fake_gdp_module()
    clean_gdp_state.setitem(sys.modules, gdp_mod.TARGET_MODULE, mod)
    clean_gdp_state.setenv(gdp_mod.GATE_ENV, "1")
    assert gdp_mod.install() is True

    # 1. Fail closed on non-SM120 (e.g. SM100)
    clean_gdp_state.setattr(torch.cuda, "is_available", lambda: True)
    clean_gdp_state.setattr(torch.cuda, "get_device_capability", lambda: (10, 0))
    layer = mod.MistralGDPAttention()
    md = types.SimpleNamespace(num_prefills=0, num_decodes=0, num_spec_decodes=2)
    with pytest.raises(RuntimeError, match="SM120-only"):
        layer._use_fused_decode_prep(md)

    # 2. On SM120: unlocks _use_fused_decode_prep even though cake_windows is empty!
    clean_gdp_state.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    assert layer.cake_windows == set()
    assert layer._use_fused_decode_prep(md) is True

    # Piecewise CUDA graph stays unfused (matching gdp.py)
    mod._fwd_ctx.cudagraph_runtime_mode = mod.CUDAGraphMode.PIECEWISE
    assert layer._use_fused_decode_prep(md) is False
    mod._fwd_ctx.cudagraph_runtime_mode = mod.CUDAGraphMode.FULL

    # 3. Unsupported layer dims/dtype fail closed loudly
    bad_layer = mod.MistralGDPAttention(K=64)
    with pytest.raises(RuntimeError, match="head_k_dim=64"):
        bad_layer._use_fused_decode_prep(md)
    bad_dtype_layer = mod.MistralGDPAttention(ssm_dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="ssm_dtype"):
        bad_dtype_layer._use_fused_decode_prep(md)

    # 4. _decode dispatches full windows to ml5_gdp_decode and ragged windows to orig_decode
    dispatched = []
    clean_gdp_state.setattr(
        gdp_mod, "ml5_gdp_decode", lambda *args, **kwargs: dispatched.append(args[0].shape)
    )
    H, K, V, nh = 24, 128, 64, 3
    mixed_qkv = torch.zeros(4, H * K + H * nh * K + H * nh * V, dtype=torch.bfloat16)
    decay = torch.zeros(4, H, dtype=torch.bfloat16)
    beta_logits = torch.zeros(4, H, nh, dtype=torch.bfloat16)
    si = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32)
    qsl = torch.tensor([0, 4], dtype=torch.int32)
    acc = torch.tensor([1], dtype=torch.int32)
    out = torch.zeros(4, H, V, dtype=torch.bfloat16)
    layer._decode(mixed_qkv, decay, beta_logits, si, qsl, acc, out)
    assert dispatched == [(4, 24, 128)]
    assert mod.orig_decode_calls == []

    # Ragged window (T=3 < B*W=4) routes to orig_decode
    layer._decode(mixed_qkv[:3], decay[:3], beta_logits[:3], si, qsl, acc, out[:3])
    assert mod.orig_decode_calls == [3]


def test_gdp_hook_anchor_drift_fails_closed(clean_gdp_state):
    bad_mod = types.ModuleType(gdp_mod.TARGET_MODULE)
    with pytest.raises(RuntimeError, match="anchor drift"):
        gdp_mod.apply_to_module(bad_mod)

    class DriftedGDP:
        def _use_fused_decode_prep(self, metadata=None, extra=None):
            return False

        def _decode(self, mixed_qkv):
            pass

    bad_mod.MistralGDPAttention = DriftedGDP
    with pytest.raises(RuntimeError, match="anchor drift"):
        gdp_mod.apply_to_module(bad_mod)


def _make_fake_mlp_module():
    mod = types.ModuleType(relu2_mod.TARGET_MODULE)
    mod.kMxfp8Dynamic = "kMxfp8Dynamic"
    mod.stock_calls = []
    mod.row_parallel_inputs = []

    class QA:
        def __init__(self, data, scale, orig_dtype, orig_shape, quant_key):
            self.data = data
            self.scale = scale
            self.orig_dtype = orig_dtype
            self.orig_shape = orig_shape
            self.quant_key = quant_key

    mod.QuantizedActivation = QA
    mod.get_input_quant_key = lambda lin: getattr(lin, "quant_key", None)

    def call_row_parallel(linear, x):
        mod.row_parallel_inputs.append(x)
        if isinstance(x, QA):
            return x.data.to(torch.bfloat16), None
        return x, None

    mod.call_row_parallel = call_row_parallel

    class ClampedReLU2FeedForward:
        def __init__(self, *, clamp_scale=8.0, quant_key="kMxfp8Dynamic"):
            self.clamp_scale = clamp_scale
            self.w1 = lambda h: (h, None)
            self.w2 = types.SimpleNamespace(quant_key=quant_key)

        def forward(self, hidden_states):
            mod.stock_calls.append(hidden_states.shape)
            x, _ = self.w1(hidden_states)
            x, _ = call_row_parallel(self.w2, x)
            return x

    mod.ClampedReLU2FeedForward = ClampedReLU2FeedForward
    return mod


def test_relu2_hook_install_dispatch_and_fail_closed(clean_relu2_state, capsys):
    # Gate OFF -> inert
    assert relu2_mod.install() is False

    # Anchor drift -> fail closed loudly
    bad_mod = types.ModuleType(relu2_mod.TARGET_MODULE)
    with pytest.raises(RuntimeError, match="anchor drift"):
        relu2_mod.apply_to_module(bad_mod)

    class DriftedFFN:
        def forward(self, x, extra):
            return x

    bad_mod.ClampedReLU2FeedForward = DriftedFFN
    bad_mod.call_row_parallel = lambda l, x: (x, None)
    with pytest.raises(RuntimeError, match="anchor drift"):
        relu2_mod.apply_to_module(bad_mod)

    # Valid module + gate ON
    mod = _make_fake_mlp_module()
    clean_relu2_state.setitem(sys.modules, relu2_mod.TARGET_MODULE, mod)
    clean_relu2_state.setenv(relu2_mod.GATE_ENV, "1")
    assert relu2_mod.install() is True
    assert "[suffix ml5-clamped-relu2-mxfp8] installed" in capsys.readouterr().err

    # Non-MXFP8 w2 cleanly uses stock forward (even without CUDA)
    bf16_ffn = mod.ClampedReLU2FeedForward(quant_key=None)
    x = torch.randn(4, 2048, dtype=torch.bfloat16)
    bf16_ffn.forward(x)
    assert mod.stock_calls == [(4, 2048)]

    # MXFP8 w2 fails closed on non-SM120
    mxfp8_ffn = mod.ClampedReLU2FeedForward(quant_key=mod.kMxfp8Dynamic)
    clean_relu2_state.setattr(torch.cuda, "is_available", lambda: True)
    clean_relu2_state.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    with pytest.raises(RuntimeError, match="SM120-only"):
        mxfp8_ffn.forward(x)

    # On SM120: dispatches to clamped_relu2_mxfp8 and passes QuantizedActivation to call_row_parallel
    clean_relu2_state.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    clean_relu2_state.setattr(
        relu2_mod, "clamped_relu2_mxfp8", relu2_mod.clamped_relu2_mxfp8_reference
    )
    out = mxfp8_ffn.forward(x)
    assert out.shape == (4, 2048)
    qa = mod.row_parallel_inputs[-1]
    assert isinstance(qa, mod.QuantizedActivation)
    assert qa.quant_key == mod.kMxfp8Dynamic
    assert qa.orig_dtype == torch.bfloat16
    assert qa.orig_shape == (4, 2048)
    assert qa.data.dtype == torch.float8_e4m3fn
    assert qa.scale.dtype == torch.uint8
    assert qa.scale.shape == (128 * (2048 // 32),)

    # Misaligned width on MXFP8 w2 fails closed loudly
    with pytest.raises(RuntimeError, match="unexpected w1 output"):
        mxfp8_ffn.forward(torch.randn(4, 30, dtype=torch.bfloat16))


def test_relu2_hook_hoists_helpers_and_batch_invariant(clean_relu2_state):
    """Helpers and VLLM_BATCH_INVARIANT are resolved once at install time,
    never per forward call (Dynamo / CUDA-graph capture safety)."""
    mod = _make_fake_mlp_module()
    clean_relu2_state.setitem(sys.modules, relu2_mod.TARGET_MODULE, mod)
    clean_relu2_state.setenv(relu2_mod.GATE_ENV, "1")

    calls = {"helpers": 0, "batch_invariant": 0}
    orig_resolve = relu2_mod._resolve_quant_helpers
    orig_batch = relu2_mod._is_batch_invariant

    def _resolve(m):
        calls["helpers"] += 1
        return orig_resolve(m)

    def _batch():
        calls["batch_invariant"] += 1
        return orig_batch()

    clean_relu2_state.setattr(relu2_mod, "_resolve_quant_helpers", _resolve)
    clean_relu2_state.setattr(relu2_mod, "_is_batch_invariant", _batch)

    assert relu2_mod.install() is True
    assert calls == {"helpers": 1, "batch_invariant": 1}

    clean_relu2_state.setattr(torch.cuda, "is_available", lambda: True)
    clean_relu2_state.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))
    clean_relu2_state.setattr(
        relu2_mod, "clamped_relu2_mxfp8", relu2_mod.clamped_relu2_mxfp8_reference
    )
    ffn = mod.ClampedReLU2FeedForward(quant_key=mod.kMxfp8Dynamic)
    x = torch.randn(4, 2048, dtype=torch.bfloat16)
    out1 = ffn.forward(x)
    out2 = ffn.forward(x)
    assert out1.shape == out2.shape == (4, 2048)
    # No per-call helper resolution or env lookup happened during forward.
    assert calls == {"helpers": 1, "batch_invariant": 1}

    # Full K3 bit-parity of the QuantizedActivation produced by the hook.
    q_ref, s_ref = relu2_mod.clamped_relu2_mxfp8_reference(x, ffn.clamp_scale)
    qa = mod.row_parallel_inputs[-1]
    assert isinstance(qa, mod.QuantizedActivation)
    assert torch.equal(qa.data.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(qa.scale, s_ref)


def test_relu2_hook_batch_invariant_bypass_is_cached(clean_relu2_state):
    mod = _make_fake_mlp_module()
    clean_relu2_state.setitem(sys.modules, relu2_mod.TARGET_MODULE, mod)
    clean_relu2_state.setenv(relu2_mod.GATE_ENV, "1")

    calls = {"batch_invariant": 0}

    def _batch():
        calls["batch_invariant"] += 1
        return True

    clean_relu2_state.setattr(relu2_mod, "_is_batch_invariant", _batch)
    assert relu2_mod.install() is True
    assert calls["batch_invariant"] == 1

    ffn = mod.ClampedReLU2FeedForward(quant_key=mod.kMxfp8Dynamic)
    x = torch.randn(4, 2048, dtype=torch.bfloat16)
    ffn.forward(x)
    assert mod.stock_calls == [(4, 2048)]
    assert not isinstance(mod.row_parallel_inputs[-1], mod.QuantizedActivation)
    assert calls["batch_invariant"] == 1


def test_gdp_launcher_grid_selection_and_contract_validation(clean_gdp_state):
    """Verify B*H <= 96 routes to _ml5_gdp_splitv_kernel with grid=(B,H,4),
    and B*H > 96 routes to _ml5_gdp_fused_norm_kernel with grid=(B,H)."""
    clean_gdp_state.setattr(gdp_mod, "_HAS_TRITON", True)
    clean_gdp_state.setattr(torch.cuda, "is_available", lambda: True)
    clean_gdp_state.setattr(torch.cuda, "get_device_capability", lambda: (12, 0))

    launches = []

    class _FakeKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            def _call(*args, **kwargs):
                launches.append((self.name, grid, kwargs))
            return _call

    clean_gdp_state.setattr(gdp_mod, "_ml5_gdp_splitv_kernel", _FakeKernel("splitv"))
    clean_gdp_state.setattr(gdp_mod, "_ml5_gdp_fused_norm_kernel", _FakeKernel("fused_norm"))

    # Case 1: B=4, H=24 -> B*H = 96 <= 96 -> splitv grid=(4, 24, 4)
    inp1 = _make_gdp_inputs(B=4, W=1, H=24, dtype=torch.bfloat16, seed=1)
    out1 = torch.empty(4, 24, 64, dtype=torch.bfloat16)
    gdp_mod.ml5_gdp_decode(
        inp1["q"], inp1["k"], inp1["v"], inp1["decay"], inp1["beta_logits"],
        inp1["a_log"], inp1["dt_bias"], None, inp1["ssm_state"],
        inp1["state_indices"], None, out1,
    )
    assert launches[-1][0] == "splitv"
    assert launches[-1][1] == (4, 24, 4)
    assert launches[-1][2]["BV"] == 16
    assert launches[-1][2]["W"] == 1

    # Case 2: B=5, H=24 -> B*H = 120 > 96 -> fused_norm grid=(5, 24), FUSE_NORM=False
    inp2 = _make_gdp_inputs(B=5, W=4, H=24, num_accepted=[1, 2, 3, 4, 2], dtype=torch.bfloat16, seed=2)
    out2 = torch.empty(20, 24, 64, dtype=torch.bfloat16)
    gdp_mod.ml5_gdp_decode(
        inp2["q"], inp2["k"], inp2["v"], inp2["decay"], inp2["beta_logits"],
        inp2["a_log"], inp2["dt_bias"], -5.0, inp2["ssm_state"],
        inp2["state_indices"], inp2["num_accepted_tokens"], out2,
    )
    assert launches[-1][0] == "fused_norm"
    assert launches[-1][1] == (5, 24)
    assert launches[-1][2]["BV"] == 64
    assert launches[-1][2]["W"] == 4
    assert launches[-1][2]["FUSE_NORM"] is False
    assert launches[-1][2]["HAS_LOWER_BOUND"] is True
    assert launches[-1][2]["HAS_NUM_ACCEPTED"] is True

    # Case 3: B=5, H=24 with gate + norm_w -> fused_norm FUSE_NORM=True
    gdp_mod.ml5_gdp_decode(
        inp2["q"], inp2["k"], inp2["v"], inp2["decay"], inp2["beta_logits"],
        inp2["a_log"], inp2["dt_bias"], None, inp2["ssm_state"],
        inp2["state_indices"], inp2["num_accepted_tokens"], out2,
        gate=inp2["gate"], norm_w=inp2["norm_w"], norm_eps=1e-5,
    )
    assert launches[-1][0] == "fused_norm"
    assert launches[-1][1] == (5, 24)
    assert launches[-1][2]["FUSE_NORM"] is True

    # Case 4: Contract violations fail closed loudly
    with pytest.raises(ValueError, match="float32 ssm_state"):
        gdp_mod.ml5_gdp_decode(
            inp1["q"], inp1["k"], inp1["v"], inp1["decay"], inp1["beta_logits"],
            inp1["a_log"], inp1["dt_bias"], None, inp1["ssm_state"].to(torch.bfloat16),
            inp1["state_indices"], None, out1,
        )

