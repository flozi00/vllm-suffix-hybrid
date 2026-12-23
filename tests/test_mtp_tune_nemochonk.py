# SPDX-License-Identifier: Apache-2.0
"""CPU unit & parity tests for MistralLarge5MTPFunctional (NemoChonk MTP).

Covers:
  (a) Exact forward parity (< 1e-5) between toy MistralLarge5MTP serving
      forward + compute_logits and MistralLarge5MTPFunctional.step +
      logits_local (shortcut_moe=True/False, megatron/eagle norms, dense MLP,
      with/without soft_cap, multi-layer, float/FP8/MXFP4 experts, TP=1 & TP=2).
  (b) Zero-init LoRA bitwise no-op parity and DEFAULT_TARGETS attachment.
  (c) Non-zero LoRA parity between serving quant_method.apply proxy and
      MistralLarge5MTPFunctional.step(..., params=...).
  (d) Exact backward gradient checks (finite-difference vs autograd on LoRA A/B
      across eagle_linear, qkv_proj, o_proj, latent MoE & dense MLP; plus
      FrozenExperts clamped_relu2_no_mul float & MXFP4 vs autograd reference;
      plus multi-process gloo TP=2 vs TP=1 exact loss/replay/gradient match).
  (e) End-to-end depth1_loss + Trainer.micro_step loss decrease + chain_replay
      + in-place LoRA.load_ pointer stability (CUDA-graph contract) + Tuner.
  (f) Fail-closed checks on unsupported norms, configs, and Marlin int32 MXFP4.
"""
from __future__ import annotations

import functools
import os
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from suffix_hybrid.kernels.fp8_moe import block_quant
from suffix_hybrid.mtp_tune import Config, DEFAULT_TARGETS
from suffix_hybrid.mtp_tune import lora as L
from suffix_hybrid.mtp_tune.capture import wrap_propose
from suffix_hybrid.mtp_tune.gate import Gate
from suffix_hybrid.mtp_tune.scheduler import Tuner
from suffix_hybrid.mtp_tune import train as M
from suffix_hybrid.mtp_tune.train import (
    FrozenExperts,
    MistralLarge5MTPFunctional,
    Trainer,
    WindowAttention,
    _shard_eagle_inputs,
    build_functional,
    chain_replay,
    clamped_relu2,
    collate,
    depth1_loss,
    expert_weights,
    experts_handle,
    is_mtp_mxfp4_layer,
    patch_mxfp4_moe_method,
    rms_norm,
    rms_norm_residual,
)

# Shrunk NemoChonk MTP dimensions (multiples of 32 for MXFP4 / 128 for FP8).
H = 64
HEADS = 4
KVH = 1
D = 16
VD = 16
LATENT = 32
E = 4
TOPK = 2
MOE_I = 32
SHARED_I = 64
DENSE_I = 64
V = 64
VPAD = 8
LAYER_OFFSET = 42
CLAMP_SCALE = 7.0
K = 3

_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float32)


def pack_mxfp4_2d(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a 2D float tensor [N, K] into packed MXFP4 uint8 [N, K/2] +
    E8M0 uint8 scales [N, K/32] (low nibble = even k, high nibble = odd k)."""
    n, k = w.shape
    assert k % 32 == 0
    wf = w.float().reshape(n, k // 32, 32)
    amax = wf.abs().amax(dim=-1).clamp_min(1e-30)
    # Power-of-two E8M0 scale so max(abs(wf) / scale) <= 6.0
    exp = torch.ceil(torch.log2(amax / 6.0)).clamp(-126, 126).to(torch.int32)
    scale = torch.exp2(exp.float())
    e8m0 = (exp + 127).to(torch.uint8)
    scaled = wf / scale[:, :, None]
    sign = (scaled < 0).to(torch.uint8)
    mag = scaled.abs()
    idx = (mag[..., None] - _E2M1).abs().argmin(dim=-1).to(torch.uint8)
    nib = (sign << 3) | idx
    nib = nib.reshape(n, k // 2, 2)
    packed = nib[..., 0] | (nib[..., 1] << 4)
    return packed.contiguous(), e8m0.contiguous()


# ---------------------------------------------------------------------------
# Toy MistralLarge5MTP matching nemochonk_vllm/model/{mtp,sparse_mqa,moe,mlp}.py
# ---------------------------------------------------------------------------
class UnquantizedLinearMethod:
    def apply(self, layer, x, bias=None):
        return F.linear(x, layer.weight, bias)


class ToyRMSNorm(nn.Module):
    def __init__(self, n: int, g: torch.Generator, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(1.0 + 0.1 * torch.randn(n, generator=g), requires_grad=False)
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None):
        if residual is None:
            return rms_norm(x, self.weight, self.variance_epsilon)
        return rms_norm_residual(x, residual, self.weight, self.variance_epsilon)


class ToyLinear(nn.Module):
    def __init__(self, w: torch.Tensor, kind: str = "rep", tp_rank: int = 0,
                 tp_size: int = 1, group=None, gather: bool = False,
                 reduce: bool = True, force_fp32_compute: bool = False):
        super().__init__()
        self.tp_size, self.tp_rank, self.group = (
            (tp_size, tp_rank, group) if kind != "rep" else (1, 0, None))
        self.bias, self.skip_bias_add = None, False
        self.force_fp32_compute = force_fp32_compute
        if kind == "col":
            self.gather_output = gather
        elif kind == "row":
            self.input_is_parallel, self.reduce_results = True, reduce
        self.output_size_per_partition, self.input_size_per_partition = w.shape
        self.weight = nn.Parameter(w.clone(), requires_grad=False)
        self.quant_method = UnquantizedLinearMethod()

    def forward(self, x: torch.Tensor):
        if self.force_fp32_compute:
            y = F.linear(x.float(), self.weight.float(), self.bias)
            return y, None
        y = self.quant_method.apply(self, x, None)
        if self.tp_size > 1 and hasattr(self, "gather_output") and self.gather_output:
            y = self.group.all_gather(y, dim=-1)
        if self.tp_size > 1 and hasattr(self, "input_is_parallel") and self.reduce_results:
            y = self.group.all_reduce(y)
        return y, None


class ToyEagleInputProjection(ToyLinear):
    """Mirrors MistralLarge5MTPInputProjection(RowParallelLinear)."""

    def forward(self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
        if getattr(self, "input_is_parallel", False) and self.tp_size > 1:
            proj_in = _shard_eagle_inputs(inputs_embeds, hidden_states, self.tp_rank, self.tp_size)
        else:
            proj_in = torch.cat((inputs_embeds, hidden_states), dim=-1)
        out, _ = super().forward(proj_in)
        return out


class ToySparseMQAAttention(nn.Module):
    """Mirrors MistralSparseMQAAttention (NoPE, dense causal in serving toy)."""

    def __init__(self, hidden_size, total_heads, total_kv_heads, head_dim, v_head_dim,
                 g, tp_rank, tp_size, group):
        super().__init__()
        self.tp_rank, self.tp_size, self.group = tp_rank, tp_size, group
        self.head_dim = head_dim
        self.v_head_dim = v_head_dim
        self.scaling = head_dim ** -0.5

        assert total_heads % tp_size == 0
        self.num_heads = total_heads // tp_size
        if total_kv_heads >= tp_size:
            assert total_kv_heads % tp_size == 0
            self.num_kv_heads = total_kv_heads // tp_size
            kv_replicas = 1
            kv_idx = torch.arange(tp_rank * self.num_kv_heads, (tp_rank + 1) * self.num_kv_heads)
        else:
            assert tp_size % total_kv_heads == 0
            self.num_kv_heads = 1
            kv_replicas = tp_size // total_kv_heads
            kv_idx = torch.tensor([tp_rank // kv_replicas])

        self.q_size = self.num_heads * head_dim
        self.kv_size = self.num_kv_heads * head_dim
        self.v_size = self.num_kv_heads * v_head_dim

        q_full = torch.randn(total_heads * head_dim, hidden_size, generator=g) * 0.08
        k_full = torch.randn(total_kv_heads * head_dim, hidden_size, generator=g) * 0.08
        v_full = torch.randn(total_kv_heads * v_head_dim, hidden_size, generator=g) * 0.08
        w_qkv_full = torch.cat([q_full, k_full, v_full], dim=0)

        h_start = tp_rank * self.num_heads
        q_rows = torch.arange(h_start * head_dim, (h_start + self.num_heads) * head_dim)
        k_base = total_heads * head_dim
        k_rows = torch.cat([k_base + torch.arange(i * head_dim, (i + 1) * head_dim)
                            for i in kv_idx.tolist()])
        v_base = k_base + total_kv_heads * head_dim
        v_rows = torch.cat([v_base + torch.arange(i * v_head_dim, (i + 1) * v_head_dim)
                            for i in kv_idx.tolist()])
        qkv_rows = torch.cat([q_rows, k_rows, v_rows])

        self.qkv_proj = ToyLinear(w_qkv_full[qkv_rows], "col", tp_rank, tp_size, group)
        self.qkv_proj.shard_idx = qkv_rows
        self.qkv_proj.num_heads = self.num_heads
        self.qkv_proj.num_kv_heads = self.num_kv_heads
        self.qkv_proj.head_size = head_dim
        self.qkv_proj.v_head_size = v_head_dim
        self.qkv_proj.num_kv_head_replicas = kv_replicas

        o_full = torch.randn(hidden_size, total_heads * v_head_dim, generator=g) * 0.08
        o_cols = torch.arange(h_start * v_head_dim, (h_start + self.num_heads) * v_head_dim)
        self.o_proj = ToyLinear(o_full[:, o_cols], "row", tp_rank, tp_size, group)
        self.o_proj.shard_idx = o_cols

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Serving reference over a single contiguous window [T, H].
        t = hidden_states.shape[0]
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.v_size], dim=-1)
        q = q.reshape(t, self.num_heads, self.head_dim).float()
        k = k.reshape(t, self.num_kv_heads, self.head_dim).float()
        v = v.reshape(t, self.num_kv_heads, self.v_head_dim).float()
        rep = self.num_heads // self.num_kv_heads
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) * self.scaling
        causal = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~causal, float("-inf"))
        p = torch.softmax(s, dim=-1)
        o = torch.einsum("hqk,khd->qhd", p, v).to(hidden_states.dtype).reshape(t, self.num_heads * self.v_head_dim)
        out, _ = self.o_proj(o)
        return out


class ToyClampedReLU2FeedForward(nn.Module):
    """Mirrors nemochonk_vllm/model/mlp.py::ClampedReLU2FeedForward."""

    def __init__(self, hidden_size, intermediate_size, clamp_scale, g, tp_rank, tp_size, group,
                 reduce_results=True):
        super().__init__()
        self.clamp_scale = clamp_scale
        assert intermediate_size % tp_size == 0
        part = intermediate_size // tp_size
        sl = torch.arange(tp_rank * part, (tp_rank + 1) * part)
        w1_full = torch.randn(intermediate_size, hidden_size, generator=g) * 0.08
        w2_full = torch.randn(hidden_size, intermediate_size, generator=g) * 0.08
        self.w1 = ToyLinear(w1_full[sl], "col", tp_rank, tp_size, group)
        self.w1.shard_idx = sl
        self.w2 = ToyLinear(w2_full[:, sl], "row", tp_rank, tp_size, group, reduce=reduce_results)
        self.w2.shard_idx = sl

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.w1(x)
        h = clamped_relu2(h, self.clamp_scale)
        out, _ = self.w2(h)
        return out


class ToyRoutedExperts(nn.Module):
    """Mirrors vLLM RoutedExperts for non-gated clamped_relu2_no_mul."""

    def __init__(self, num_experts, top_k, latent_size, inter_size, clamp_scale,
                 scoring_func, routed_scale, bias_space, renormalize, router_biases,
                 g, tp_rank, tp_size, group, quant="float"):
        super().__init__()
        self.top_k = top_k
        self.renormalize = renormalize
        self.scoring_func = scoring_func
        self.routed_scaling_factor = routed_scale
        self.activation = "clamped_relu2_no_mul"
        self.activation_clamped_relu2_limit = clamp_scale
        self.group = group
        self.tp_size = tp_size
        self.bias_space = bias_space
        self.router_biases = router_biases
        if scoring_func == "sigmoid":
            self.custom_routing_function = functools.partial(
                lambda *a, **kw: None,
                router_biases=router_biases,
                routed_scale=routed_scale,
                bias_space=bias_space,
            )

        assert num_experts % tp_size == 0
        el = torch.arange(tp_rank * num_experts // tp_size, (tp_rank + 1) * num_experts // tp_size)
        w1_all = [torch.randn(inter_size, latent_size, generator=g) * 0.08 for _ in range(num_experts)]
        w2_all = [torch.randn(latent_size, inter_size, generator=g) * 0.08 for _ in range(num_experts)]

        if quant == "float":
            self.w13_weight = nn.Parameter(torch.stack(w1_all)[el], requires_grad=False)
            self.w2_weight = nn.Parameter(torch.stack(w2_all)[el], requires_grad=False)
        elif quant == "mxfp4":
            q1, s1, q2, s2 = [], [], [], []
            for a, b in zip(w1_all, w2_all):
                qa, sa = pack_mxfp4_2d(a)
                qb, sb = pack_mxfp4_2d(b)
                q1.append(qa); s1.append(sa); q2.append(qb); s2.append(sb)
            self.w13_weight = nn.Parameter(torch.stack(q1)[el], requires_grad=False)
            self.w13_weight_scale = nn.Parameter(torch.stack(s1)[el], requires_grad=False)
            self.w2_weight = nn.Parameter(torch.stack(q2)[el], requires_grad=False)
            self.w2_weight_scale = nn.Parameter(torch.stack(s2)[el], requires_grad=False)
        elif quant == "fp8":
            q1, s1, q2, s2 = [], [], [], []
            for a, b in zip(w1_all, w2_all):
                qa, sa = block_quant(a)
                qb, sb = block_quant(b)
                q1.append(qa); s1.append(sa); q2.append(qb); s2.append(sb)
            self.w13_weight = nn.Parameter(torch.stack(q1)[el], requires_grad=False)
            self.w13_weight_scale_inv = nn.Parameter(torch.stack(s1)[el], requires_grad=False)
            self.w2_weight = nn.Parameter(torch.stack(q2)[el], requires_grad=False)
            self.w2_weight_scale_inv = nn.Parameter(torch.stack(s2)[el], requires_grad=False)
        else:
            raise ValueError(quant)

        emap = torch.full((num_experts,), -1, dtype=torch.long)
        emap[el] = torch.arange(len(el))
        self.expert_map = emap if tp_size > 1 else None
        self._quant = quant

    def forward(self, hidden_states: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
        logits = router_logits.float()
        scores = torch.sigmoid(logits) if self.scoring_func == "sigmoid" else torch.softmax(logits, dim=-1)
        if self.router_biases is not None:
            bias = self.router_biases.float()
            keys = (logits + bias) if self.bias_space == "logit" else (scores + bias)
        else:
            keys = scores
        topk_ids = torch.topk(keys, k=self.top_k, dim=-1).indices
        topk_w = scores.gather(-1, topk_ids)
        if self.renormalize:
            topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True)
        topk_w = topk_w * self.routed_scaling_factor

        handle = experts_handle(self)
        if handle["kind"] == "fp8":
            handle = dict(handle, act_qdq=False)
        local = topk_ids if self.expert_map is None else self.expert_map[topk_ids]
        out = torch.zeros_like(hidden_states, dtype=torch.float32)
        xf = hidden_states.float()
        for t in range(hidden_states.shape[0]):
            for j in range(self.top_k):
                e = int(local[t, j])
                if e < 0:
                    continue
                w1, w2 = expert_weights(handle, e)
                u = xf[t] @ w1.T
                h = clamped_relu2(u, self.activation_clamped_relu2_limit)
                out[t] += topk_w[t, j] * (h @ w2.T)
        out = out.to(hidden_states.dtype)
        if self.tp_size > 1:
            out = self.group.all_reduce(out)
        return out


class ToyMistralLatentMoE(nn.Module):
    """Mirrors nemochonk_vllm/model/moe.py::MistralLatentMoE."""

    def __init__(self, cfg, g, tp_rank, tp_size, group, has_shortcut=True, expert_quant="float"):
        super().__init__()
        hs = cfg.hidden_size
        ls = cfg.moe_latent_size
        self.shortcut_wide_residual = None
        self.shortcut_norm = ToyRMSNorm(hs, g, cfg.rms_norm_eps) if has_shortcut else None
        self.gate = ToyLinear(
            torch.randn(cfg.n_routed_experts, hs, generator=g) * 0.25,
            "rep", force_fp32_compute=True)
        self.router_biases = (
            nn.Parameter(torch.randn(cfg.n_routed_experts, generator=g) * 0.1, requires_grad=False)
            if getattr(cfg, "use_load_balancing_bias", True) else None)
        self.routed_expert_down_proj = ToyLinear(torch.randn(ls, hs, generator=g) * 0.08, "rep")
        self.routed_expert_norm = ToyRMSNorm(ls, g, cfg.rms_norm_eps)
        self.routed_expert_up_proj = ToyLinear(torch.randn(hs, ls, generator=g) * 0.08, "rep")
        self.experts = ToyRoutedExperts(
            cfg.n_routed_experts, cfg.num_experts_per_tok, ls, cfg.moe_intermediate_size,
            cfg.activation_tanh_clamp_scale, cfg.scoring_func, cfg.routed_scaling_factor,
            cfg.router_bias_space, cfg.norm_topk_prob, self.router_biases,
            g, tp_rank, tp_size, group, quant=expert_quant)
        self.shared_experts = ToyClampedReLU2FeedForward(
            hs, cfg.moe_intermediate_size * cfg.n_shared_experts,
            cfg.activation_tanh_clamp_scale, g, tp_rank, tp_size, group)

    def forward(self, ffn_input, router_input, down_proj_input):
        router_logits, _ = self.gate(router_input)
        routed_in, _ = self.routed_expert_down_proj(down_proj_input)
        routed_out = self.experts(routed_in, router_logits)
        routed_out = self.routed_expert_norm(routed_out)
        routed_out, _ = self.routed_expert_up_proj(routed_out)
        shared_out = self.shared_experts(ffn_input)
        return routed_out, shared_out


class ToyMistralLarge5MTPDecoderLayer(nn.Module):
    """Mirrors nemochonk_vllm/model/mtp.py::MistralLarge5MTPDecoderLayer."""

    def __init__(self, cfg, is_moe, g, tp_rank, tp_size, group, expert_quant="float"):
        super().__init__()
        self.input_layernorm = ToyRMSNorm(cfg.hidden_size, g, cfg.rms_norm_eps)
        self.post_attention_layernorm = ToyRMSNorm(cfg.hidden_size, g, cfg.rms_norm_eps)
        self.self_attn = ToySparseMQAAttention(
            cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads,
            cfg.head_dim, cfg.v_head_dim, g, tp_rank, tp_size, group)
        self.has_shortcut = bool(getattr(cfg, "latent_moe_shortcut", False))
        if is_moe:
            self.mlp = ToyMistralLatentMoE(
                cfg, g, tp_rank, tp_size, group,
                has_shortcut=self.has_shortcut, expert_quant=expert_quant)
        else:
            self.mlp = ToyClampedReLU2FeedForward(
                cfg.hidden_size, cfg.intermediate_size, cfg.activation_tanh_clamp_scale,
                g, tp_rank, tp_size, group)

    def forward(self, hidden_states, residual):
        if residual is None:
            residual = hidden_states
            normed_attn = self.input_layernorm(hidden_states)
        else:
            normed_attn, residual = self.input_layernorm(hidden_states, residual)
        shortcut_in = residual if self.has_shortcut else None
        attn_out = self.self_attn(normed_attn)
        normed_ffn, residual = self.post_attention_layernorm(attn_out, residual)
        if isinstance(self.mlp, ToyMistralLatentMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm is not None
                routed_in = self.mlp.shortcut_norm(shortcut_in)
            else:
                routed_in = normed_ffn
            routed_out, shared_out = self.mlp(normed_ffn, routed_in, routed_in)
            ffn_out = routed_out + shared_out
        else:
            ffn_out = self.mlp(normed_ffn)
        return ffn_out, residual


class ToyLogitsProcessor:
    def __init__(self, soft_cap=None, scale=1.0):
        self.soft_cap = soft_cap
        self.scale = scale

    def __call__(self, lm_head, hidden_states, vstart, vend):
        y = lm_head.quant_method.apply(lm_head, hidden_states, None)
        if self.soft_cap is not None:
            y = (self.soft_cap * torch.tanh(y.float() / self.soft_cap)).to(y.dtype)
        n_org = vend - vstart
        if y.shape[-1] > n_org:
            y = torch.cat([y[..., :n_org], torch.full_like(y[..., n_org:], float("-inf"))], -1)
        return y


class ToyMistralLarge5MTPModel(nn.Module):
    def __init__(self, cfg, layer_offset, g, tp_rank, tp_size, group, expert_quant="float"):
        super().__init__()
        self.config = cfg
        self.layer_offset = layer_offset
        hs = cfg.hidden_size
        emb_full = torch.randn(cfg.vocab_size, hs, generator=g) * 0.5
        vs = torch.arange(tp_rank * cfg.vocab_size // tp_size,
                          (tp_rank + 1) * cfg.vocab_size // tp_size)
        self._emb_local = emb_full[vs].clone()
        self._vstart = int(vs[0])
        self._vlen = len(vs)
        self._group = group
        self._tp_size = tp_size

        if cfg.mtp_norm_strategy == "megatron":
            self.norm_e = ToyRMSNorm(hs, g, cfg.rms_norm_eps)
            self.norm_h = ToyRMSNorm(hs, g, cfg.rms_norm_eps)
        elif cfg.mtp_norm_strategy == "eagle":
            self.norm_e = None
            self.norm_h = None
        else:
            raise ValueError(cfg.mtp_norm_strategy)

        eagle_full = torch.randn(hs, 2 * hs, generator=g) * 0.08
        shard = (2 * hs) // tp_size
        ecols = torch.arange(tp_rank * shard, (tp_rank + 1) * shard)
        self.eagle_linear = ToyEagleInputProjection(
            eagle_full[:, ecols], "row", tp_rank, tp_size, group)
        self.eagle_linear.shard_idx = ecols

        self.layers = nn.ModuleDict({
            str(layer_offset + i): ToyMistralLarge5MTPDecoderLayer(
                cfg, cfg.ffn_layer_types[i] == "moe", g, tp_rank, tp_size, group,
                expert_quant=expert_quant)
            for i in range(cfg.num_hidden_layers)
        })
        self.norm = ToyRMSNorm(hs, g, cfg.rms_norm_eps)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        loc = input_ids.long() - self._vstart
        hit = (loc >= 0) & (loc < self._vlen)
        out = self._emb_local[loc.clamp(0, self._vlen - 1)] * hit[:, None]
        return self._group.all_reduce(out) if self._tp_size > 1 else out

    def forward(self, input_ids, positions, hidden_states, inputs_embeds=None):
        del positions
        if inputs_embeds is None:
            inputs_embeds = self.embed_input_ids(input_ids)
        if self.norm_e is not None:
            inputs_embeds = self.norm_e(inputs_embeds)
            hidden_states = self.norm_h(hidden_states)
        x = self.eagle_linear(inputs_embeds, hidden_states)
        residual = None
        for i in range(self.config.num_hidden_layers):
            x, residual = self.layers[str(self.layer_offset + i)](x, residual)
        if residual is not None:
            x, _ = self.norm(x, residual)
        else:
            x = self.norm(x)
        return x


class ToyMistralLarge5MTP(nn.Module):
    def __init__(self, *, tp_rank=0, tp_size=1, group=None, seed=0,
                 norm_strategy="megatron", shortcut_moe=True,
                 ffn_layer_types=None, soft_cap=30.0, scoring_func="sigmoid",
                 bias_space="logit", use_bias=True, routed_scale=1.5,
                 expert_quant="float", hidden_size=H, latent_size=LATENT,
                 moe_inter=MOE_I, dense_inter=DENSE_I):
        super().__init__()
        if ffn_layer_types is None:
            ffn_layer_types = ["moe"]
        g = torch.Generator().manual_seed(seed)
        cfg = SimpleNamespace(
            hidden_size=hidden_size,
            vocab_size=V,
            rms_norm_eps=1e-6,
            num_hidden_layers=len(ffn_layer_types),
            num_attention_heads=HEADS,
            num_key_value_heads=KVH,
            head_dim=D,
            v_head_dim=VD,
            moe_latent_size=latent_size,
            n_routed_experts=E,
            num_experts_per_tok=TOPK,
            moe_intermediate_size=moe_inter,
            n_shared_experts=2,
            intermediate_size=dense_inter,
            activation_tanh_clamp_scale=CLAMP_SCALE,
            hidden_act="clamped_relu2",
            num_residual_streams=1,
            mtp_norm_strategy=norm_strategy,
            latent_moe_shortcut=shortcut_moe,
            ffn_layer_types=list(ffn_layer_types),
            scoring_func=scoring_func,
            routed_scaling_factor=routed_scale,
            router_bias_space=bias_space,
            use_load_balancing_bias=use_bias,
            norm_topk_prob=True,
            softmax_tanh_gating=soft_cap,
        )
        self.config = cfg
        self.layer_offset = LAYER_OFFSET
        self.model = ToyMistralLarge5MTPModel(
            cfg, LAYER_OFFSET, g, tp_rank, tp_size, group, expert_quant=expert_quant)
        vs = torch.arange(tp_rank * V // tp_size, (tp_rank + 1) * V // tp_size)
        head_full = torch.randn(V, hidden_size, generator=g) * 0.2
        head_local = torch.cat([head_full[vs], torch.zeros(VPAD, hidden_size)])
        self.lm_head = ToyLinear(head_local, "rep")
        self.lm_head.shard_indices = SimpleNamespace(
            org_vocab_start_index=int(vs[0]), org_vocab_end_index=int(vs[-1]) + 1)
        self.logits_processor = ToyLogitsProcessor(soft_cap=soft_cap)

    def forward(self, input_ids, positions, hidden_states, inputs_embeds=None):
        return self.model(input_ids, positions, hidden_states, inputs_embeds)

    def compute_logits(self, hidden_states):
        si = self.lm_head.shard_indices
        return self.logits_processor(
            self.lm_head, hidden_states, si.org_vocab_start_index, si.org_vocab_end_index)


def _hidden_table(hidden_size=H, seed=7):
    return torch.randn(V, hidden_size, generator=torch.Generator().manual_seed(seed))


# ---------------------------------------------------------------------------
# (a) Exact forward parity (< 1e-5)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kw", [
    dict(norm_strategy="megatron", shortcut_moe=True, ffn_layer_types=["moe"], soft_cap=30.0,
         scoring_func="sigmoid", bias_space="logit"),
    dict(norm_strategy="megatron", shortcut_moe=True, ffn_layer_types=["moe"], soft_cap=15.0,
         scoring_func="sigmoid", bias_space="score"),
    dict(norm_strategy="eagle", shortcut_moe=False, ffn_layer_types=["moe"], soft_cap=None,
         scoring_func="sigmoid", bias_space="logit", use_bias=False),
    dict(norm_strategy="megatron", shortcut_moe=True, ffn_layer_types=["moe"], soft_cap=20.0,
         scoring_func="softmax", bias_space="score"),
    dict(norm_strategy="megatron", shortcut_moe=False, ffn_layer_types=["dense"], soft_cap=30.0),
    dict(norm_strategy="eagle", shortcut_moe=True, ffn_layer_types=["dense"], soft_cap=None),
    dict(norm_strategy="megatron", shortcut_moe=True, ffn_layer_types=["moe", "dense"], soft_cap=25.0),
    dict(norm_strategy="megatron", shortcut_moe=True, ffn_layer_types=["moe"], soft_cap=30.0,
         expert_quant="mxfp4"),
])
def test_forward_parity_serving_vs_functional(kw):
    m = ToyMistralLarge5MTP(seed=11, **kw)
    fam = build_functional(m)
    assert isinstance(fam, MistralLarge5MTPFunctional)

    g = torch.Generator().manual_seed(23)
    t = 12
    tok = torch.randint(0, V, (t,), generator=g)
    pos = torch.arange(t) + 100
    h = torch.randn(t, m.config.hidden_size, generator=g) * 0.5

    with torch.no_grad():
        ref_h = m(tok, pos, h)
        ref_logits = m.compute_logits(ref_h)
        got_h, got_next = fam.step(h, tok, pos, WindowAttention(1, t))
        got_logits = fam.logits_local(got_h)

    assert torch.equal(got_h, got_next)
    assert (ref_h - got_h).abs().max().item() < 1e-5
    # Compare non-padding columns (padding columns are -inf in both)
    assert (ref_logits[:, :V] - got_logits[:, :V]).abs().max().item() < 1e-5
    assert torch.isneginf(got_logits[:, V:]).all()


def test_forward_parity_fp8_routed_experts():
    # FP8 128x128 block scales need latent_size & moe_inter multiples of 128.
    m = ToyMistralLarge5MTP(
        seed=13, norm_strategy="megatron", shortcut_moe=True, ffn_layer_types=["moe"],
        soft_cap=30.0, expert_quant="fp8", hidden_size=128, latent_size=128, moe_inter=128)
    fam = build_functional(m)
    # Disable act_qdq for exact comparison against float-activation serving reference.
    fam._layer_meta[str(LAYER_OFFSET)]["experts"]["act_qdq"] = False

    g = torch.Generator().manual_seed(29)
    t = 8
    tok = torch.randint(0, V, (t,), generator=g)
    pos = torch.arange(t)
    h = torch.randn(t, 128, generator=g) * 0.5
    with torch.no_grad():
        ref_h = m(tok, pos, h)
        got_h, _ = fam.step(h, tok, pos, WindowAttention(1, t))
    assert (ref_h - got_h).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# (b) Zero-init LoRA bitwise no-op + DEFAULT_TARGETS check
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ffn_type,want_suffixes", [
    ("moe", {
        "model.eagle_linear",
        f"model.layers.{LAYER_OFFSET}.self_attn.qkv_proj",
        f"model.layers.{LAYER_OFFSET}.self_attn.o_proj",
        f"model.layers.{LAYER_OFFSET}.mlp.routed_expert_down_proj",
        f"model.layers.{LAYER_OFFSET}.mlp.routed_expert_up_proj",
        f"model.layers.{LAYER_OFFSET}.mlp.shared_experts.w1",
        f"model.layers.{LAYER_OFFSET}.mlp.shared_experts.w2",
    }),
    ("dense", {
        "model.eagle_linear",
        f"model.layers.{LAYER_OFFSET}.self_attn.qkv_proj",
        f"model.layers.{LAYER_OFFSET}.self_attn.o_proj",
        f"model.layers.{LAYER_OFFSET}.mlp.w1",
        f"model.layers.{LAYER_OFFSET}.mlp.w2",
    }),
])
def test_zero_init_lora_is_bitwise_noop_and_targets_match(ffn_type, want_suffixes):
    m_ref = ToyMistralLarge5MTP(seed=3, ffn_layer_types=[ffn_type], shortcut_moe=(ffn_type == "moe"))
    m = ToyMistralLarge5MTP(seed=3, ffn_layer_types=[ffn_type], shortcut_moe=(ffn_type == "moe"))
    loras = L.attach_all(m, DEFAULT_TARGETS, rank=8, alpha=16.0)
    assert set(loras.keys()) == want_suffixes
    for lo in loras.values():
        assert lo.B.abs().sum() == 0 and lo.A.abs().sum() > 0

    g = torch.Generator().manual_seed(5)
    t = 10
    tok = torch.randint(0, V, (t,), generator=g)
    pos = torch.arange(t)
    h = torch.randn(t, H, generator=g)

    with torch.no_grad():
        assert torch.equal(m(tok, pos, h), m_ref(tok, pos, h))
        fam_ref = build_functional(m_ref)
        fam = build_functional(m)
        a_h, _ = fam_ref.step(h, tok, pos, WindowAttention(1, t))
        b_h, _ = fam.step(h, tok, pos, WindowAttention(1, t))
        assert torch.equal(a_h, b_h)
        assert torch.equal(fam_ref.logits_local(a_h), fam.logits_local(b_h))


# ---------------------------------------------------------------------------
# (c) Non-zero LoRA parity: serving quant_method.apply proxy vs functional
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("ffn_type", ["moe", "dense"])
def test_nonzero_lora_parity_serving_vs_functional(ffn_type):
    m = ToyMistralLarge5MTP(seed=17, ffn_layer_types=[ffn_type], shortcut_moe=(ffn_type == "moe"),
                            soft_cap=20.0)
    loras = L.attach_all(m, DEFAULT_TARGETS, rank=4, alpha=8.0)
    fam = build_functional(m)

    g = torch.Generator().manual_seed(41)
    params = {}
    for name, lo in loras.items():
        a = torch.randn_like(lo.A, generator=g) * 0.15
        b = torch.randn_like(lo.B, generator=g) * 0.15
        lo.load_(a, b)
        params[name] = (a.clone(), b.clone())

    t = 10
    tok = torch.randint(0, V, (t,), generator=g)
    pos = torch.arange(t)
    h = torch.randn(t, H, generator=g) * 0.5
    with torch.no_grad():
        srv_h = m(tok, pos, h)
        srv_logits = m.compute_logits(srv_h)
        fn_h, _ = fam.step(h, tok, pos, WindowAttention(1, t), params=params)
        fn_logits = fam.logits_local(fn_h)
        # Verify LoRA actually changed the output (not trivially zero)
        zero_params = {n: (a, torch.zeros_like(b)) for n, (a, b) in params.items()}
        base_h, _ = fam.step(h, tok, pos, WindowAttention(1, t), params=zero_params)
        assert (fn_h - base_h).abs().max().item() > 1e-3

    assert (srv_h - fn_h).abs().max().item() < 1e-5
    assert (srv_logits[:, :V] - fn_logits[:, :V]).abs().max().item() < 1e-5


# ---------------------------------------------------------------------------
# (d) Backward gradient checks: FrozenExperts + finite-difference on LoRA A/B
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("quant", ["float", "mxfp4"])
def test_frozen_experts_clamped_relu2_backward_matches_autograd(quant):
    m = ToyMistralLarge5MTP(seed=19, ffn_layer_types=["moe"], expert_quant=quant)
    ex = m.model.layers[str(LAYER_OFFSET)].mlp.experts
    handle = experts_handle(ex)
    assert handle["kind"] == quant and handle["activation"] == "clamped_relu2_no_mul"

    torch.manual_seed(2)
    x = torch.randn(7, LATENT, requires_grad=True)
    tw = torch.rand(7, TOPK, requires_grad=True)
    ids = torch.randint(0, E, (7, TOPK))
    ids[0, 1] = -1  # off-rank pair contributes 0
    dy = torch.randn(7, LATENT)

    y = FrozenExperts.apply(x, tw, ids, handle)
    (y * dy).sum().backward()

    xr = x.detach().clone().requires_grad_(True)
    twr = tw.detach().clone().requires_grad_(True)
    ref = torch.zeros(7, LATENT)
    for t in range(7):
        for k in range(TOPK):
            e = int(ids[t, k])
            if e < 0:
                continue
            w1, w2 = expert_weights(handle, e)
            h_act = clamped_relu2(xr[t] @ w1.T, CLAMP_SCALE)
            ref[t] = ref[t] + twr[t, k] * (h_act @ w2.T)
    (ref * dy).sum().backward()

    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, xr.grad, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(tw.grad, twr.grad, rtol=1e-4, atol=1e-5)
    assert tw.grad[0, 1] == 0


@pytest.mark.parametrize("ffn_type", ["moe", "dense"])
def test_lora_autograd_matches_finite_difference(ffn_type):
    # Use fp32 + small non-zero LoRA, verify central difference on sampled entries
    # of both A and B across every adapted linear (eagle_linear, qkv_proj, o_proj, mlp).
    m = ToyMistralLarge5MTP(seed=31, ffn_layer_types=[ffn_type], shortcut_moe=(ffn_type == "moe"),
                            soft_cap=20.0)
    loras = L.attach_all(m, DEFAULT_TARGETS, rank=2, alpha=4.0)
    fam = build_functional(m)

    g = torch.Generator().manual_seed(37)
    b, t = 1, 6
    tok = torch.randint(0, V, (b, t), generator=g)
    batch = dict(
        h=torch.randn(b, t, H, generator=g) * 0.3,
        tok=tok,
        pos=torch.arange(t).unsqueeze(0),
        anchor=torch.ones(b, t, dtype=torch.bool),
        lens=torch.tensor([t]),
    )
    params = {
        n: ((torch.randn_like(lo.A, generator=g) * 0.1).requires_grad_(True),
            (torch.randn_like(lo.B, generator=g) * 0.1).requires_grad_(True))
        for n, lo in loras.items()
    }
    loss, n_anc = depth1_loss(fam, batch, params)
    assert n_anc == t - 2
    loss.backward()

    eps = 1e-3
    for name, (pa, pb) in params.items():
        for fac_idx, p in enumerate((pa, pb)):
            assert p.grad is not None and p.grad.abs().sum() > 0, f"zero grad on {name}[{fac_idx}]"
            # Check 3 deterministic entries per factor
            flat = p.detach().reshape(-1)
            gflat = p.grad.detach().reshape(-1)
            for idx in (0, flat.numel() // 2, flat.numel() - 1):
                orig = float(flat[idx])
                with torch.no_grad():
                    flat[idx] = orig + eps
                    lp, _ = depth1_loss(fam, batch, params)
                    flat[idx] = orig - eps
                    lm, _ = depth1_loss(fam, batch, params)
                    flat[idx] = orig
                fd = (float(lp) - float(lm)) / (2.0 * eps)
                ag = float(gflat[idx])
                assert abs(fd - ag) <= max(2e-3, 3e-2 * max(abs(fd), abs(ag))), (
                    f"{name}[{fac_idx}][{idx}]: autograd={ag:.6f} vs fd={fd:.6f}")


# ---------------------------------------------------------------------------
# (a + c + d) Simulated / Gloo TP=2 vs TP=1 parity (forward, LoRA, loss, grads)
# ---------------------------------------------------------------------------
class GlooGroup:
    def __init__(self):
        import torch.distributed as dist
        self.d = dist
        self.world_size, self.rank_in_group = dist.get_world_size(), dist.get_rank()

    def all_reduce(self, x):
        y = x.clone()
        self.d.all_reduce(y)
        return y

    def all_gather(self, x, dim=-1):
        parts = [torch.empty_like(x) for _ in range(self.world_size)]
        self.d.all_gather(parts, x.contiguous())
        return torch.cat(parts, dim)

    def broadcast_tensor_dict(self, d=None, src=0):
        obj = [d]
        self.d.broadcast_object_list(obj, src)
        return obj[0]


def _tp_batch():
    g = torch.Generator().manual_seed(55)
    b, t = 2, 10
    tok = torch.randint(0, V, (b, t), generator=g)
    return dict(
        h=_hidden_table()[tok] * 0.25 + 0.05 * torch.randn(b, t, H, generator=g),
        tok=tok,
        pos=torch.arange(t).repeat(b, 1) + 20,
        anchor=torch.ones(b, t, dtype=torch.bool),
        lens=torch.tensor([t, t - 2]),
    )


def _tp_run(rank, world, group):
    m = ToyMistralLarge5MTP(
        tp_rank=rank, tp_size=world, group=group, seed=9,
        norm_strategy="megatron", shortcut_moe=True, ffn_layer_types=["moe"],
        soft_cap=25.0, expert_quant="mxfp4")
    loras = L.attach_all(m, DEFAULT_TARGETS, rank=4, alpha=8.0, tp_rank=rank)
    fam = build_functional(m, group)

    # Check MQA qkv_proj marked replicated KV columns when world > 1
    qkv_name = f"model.layers.{LAYER_OFFSET}.self_attn.qkv_proj"
    if world > 1:
        assert loras[qkv_name].rep_b_from == (HEADS // world) * D
    else:
        assert loras[qkv_name].rep_b_from is None

    # Build deterministic sharded non-zero LoRA params matching one conceptual TP=1 adapter
    params = {}
    for name, lo in loras.items():
        lin = m.get_submodule(name)
        g = torch.Generator().manual_seed(100 + len(name) + sum(ord(c) for c in name))
        if name == qkv_name:
            kf = H
            nf = HEADS * D + KVH * D + KVH * VD
        else:
            kf = lo.A.shape[0] * (world if lo.kind == "row" else 1)
            nf = lo.B.shape[1] * (world if lo.kind == "col" else 1)
        a_full = torch.randn(kf, 4, generator=g) * 0.1
        b_full = torch.randn(4, nf, generator=g) * 0.1
        a = a_full[lin.shard_idx] if hasattr(lin, "input_is_parallel") else a_full
        b = b_full[:, lin.shard_idx] if hasattr(lin, "gather_output") else b_full
        lo.load_(a, b)
        params[name] = (a.clone().requires_grad_(True), b.clone().requires_grad_(True))

    batch = _tp_batch()
    # Serving vs functional parity on window 0 with non-zero LoRA at this TP rank
    with torch.no_grad():
        srv_h = m(batch["tok"][0], batch["pos"][0], batch["h"][0])
        fn_h, _ = fam.step(batch["h"][0], batch["tok"][0], batch["pos"][0],
                           WindowAttention(1, batch["tok"].shape[1]), params=params)
        srv_err = float((srv_h - fn_h).abs().max())

    loss, _ = depth1_loss(fam, batch, params)
    loss.backward()
    L.allreduce_lora_grads(loras, params, fam.g)
    with torch.no_grad():
        rep = chain_replay(fam, batch, params, K)

    grads = {}
    for name, lo in loras.items():
        lin = m.get_submodule(name)
        grads[name] = dict(
            kind=lo.kind,
            rep_b_from=lo.rep_b_from,
            idx=getattr(lin, "shard_idx", None),
            A=params[name][0].grad,
            B=params[name][1].grad,
        )
    return dict(
        srv_err=srv_err,
        srv_h=srv_h,
        loss=float(loss.detach()),
        correct=rep["correct"],
        pred1=rep["pred1"],
        grads=grads,
    )


def _tp_child(rank, world, path):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"file://{path}/pg", rank=rank, world_size=world)
    try:
        torch.save(_tp_run(rank, world, GlooGroup()), f"{path}/r{rank}.pt")
    finally:
        dist.destroy_process_group()


def test_tp2_matches_tp1(tmp_path, monkeypatch):
    import torch.multiprocessing as mp
    for key in [k for k in os.environ if k.startswith("SUFFIX_")]:
        monkeypatch.delenv(key)
    ref = _tp_run(0, 1, None)
    assert ref["srv_err"] < 1e-5

    mp.spawn(_tp_child, args=(2, str(tmp_path)), nprocs=2, join=True)
    ranks = [torch.load(tmp_path / f"r{r}.pt", weights_only=False) for r in range(2)]
    for r in ranks:
        assert r["srv_err"] < 1e-5
        torch.testing.assert_close(r["srv_h"], ref["srv_h"], rtol=1e-4, atol=1e-5)
        assert abs(r["loss"] - ref["loss"]) < 1e-4 * max(1.0, abs(ref["loss"]))
        assert torch.equal(r["pred1"], ref["pred1"]) and torch.equal(r["correct"], ref["correct"])

    for name, g in ref["grads"].items():
        parts = [r["grads"][name] for r in ranks]
        kind = parts[0]["kind"]
        for fac in "AB":
            full = g[fac]
            sharded = (kind == "col" and fac == "B") or (kind == "row" and fac == "A")
            for p in parts:
                if sharded:
                    got = p[fac]
                    want = full[:, p["idx"]] if fac == "B" else full[p["idx"]]
                else:
                    got, want = p[fac], full
                torch.testing.assert_close(got, want, rtol=2e-4, atol=2e-6,
                                           msg=f"{name}.{fac} ({kind})")
        if kind in ("col", "row"):
            rep_fac = "A" if kind == "col" else "B"
            assert torch.equal(parts[0][rep_fac], parts[1][rep_fac])
        if parts[0]["rep_b_from"] is not None:
            s = parts[0]["rep_b_from"]
            assert torch.equal(parts[0]["B"][:, s:], parts[1]["B"][:, s:])


# ---------------------------------------------------------------------------
# (e) End-to-end training, chain_replay, promotion & CUDA-graph pointer contract
# ---------------------------------------------------------------------------
def _make_seq(n, seed, active=10):
    perm = list(range(active))
    random.Random(42).shuffle(perm)
    rng = random.Random(seed)
    x = [rng.randrange(active)]
    for _ in range(n - 1):
        x.append(perm[x[-1]] if rng.random() < 0.96 else rng.randrange(active))
    return x


def test_trainer_loss_decreases_chain_replay_and_inplace_pointer_stability():
    torch.manual_seed(0)
    m = ToyMistralLarge5MTP(seed=61, norm_strategy="megatron", shortcut_moe=True,
                            ffn_layer_types=["moe"], soft_cap=30.0)
    loras = L.attach_all(m, DEFAULT_TARGETS, rank=8, alpha=16.0)
    fam = build_functional(m)
    trainer = Trainer(fam, loras, lr=5e-3, accum=1)

    table = _hidden_table(seed=9)
    windows = []
    for i in range(4):
        seq = torch.tensor(_make_seq(24, seed=100 + i), dtype=torch.long)
        windows.append(dict(
            h=table[seq],
            tok=seq,
            pos=torch.arange(len(seq)),
            anchor=torch.arange(len(seq)) >= 4,
        ))
    batch = collate(windows, torch.device("cpu"), torch.float32)

    # Record initial pointers and captured closures (CUDA-graph contract)
    ptrs = {n: (lo.A.data_ptr(), lo.B.data_ptr()) for n, lo in loras.items()}
    eagle = m.model.eagle_linear
    captured_apply = eagle.quant_method.apply
    x_probe = torch.randn(3, 2 * H)
    base_probe = captured_apply(eagle, x_probe)

    live0 = {n: (lo.A, lo.B) for n, lo in loras.items()}
    rep_before = chain_replay(fam, batch, live0, K)
    acc_before = float(torch.cumprod(rep_before["correct"].long(), 0).sum(0)[rep_before["full"]].float().mean())

    losses = []
    for _ in range(40):
        lv, _ = trainer.micro_step(batch)
        losses.append(lv)
    assert losses[-1] < losses[0] * 0.5, f"loss did not drop enough: {losses[0]:.4f} -> {losses[-1]:.4f}"

    cand = trainer.serving_params()
    rep_after = chain_replay(fam, batch, cand, K)
    acc_after = float(torch.cumprod(rep_after["correct"].long(), 0).sum(0)[rep_after["full"]].float().mean())
    assert acc_after > acc_before + 0.5, f"acc did not improve: {acc_before:.3f} -> {acc_after:.3f}"

    # Promote in place: data_ptr MUST remain identical and captured closure sees new weights
    Gate(K).promote(loras, cand)
    for n, lo in loras.items():
        assert (lo.A.data_ptr(), lo.B.data_ptr()) == ptrs[n]
    expect_probe = base_probe + (x_probe @ cand["model.eagle_linear"][0]) @ cand["model.eagle_linear"][1] * loras["model.eagle_linear"].scale
    torch.testing.assert_close(captured_apply(eagle, x_probe), expect_probe, rtol=1e-5, atol=1e-5)


def test_tuner_end_to_end_capture_and_step():
    m = ToyMistralLarge5MTP(seed=71, ffn_layer_types=["moe"], shortcut_moe=True)
    cfg = Config(
        rate=1.0, window=16, ctx=4, mem_gib=0.02, heldout_pct=25, rank=8,
        targets=DEFAULT_TARGETS, lr=3e-3, accum=1, max_windows=2, eval_every=10,
        eval_windows=8, min_eval_windows=2, min_train_windows=2, margin=0.05,
        min_anchors=20, log_s=1e9, lang=False, rollback_file="", step_ms=1e9,
    )
    tuner = Tuner(m, K, H, cfg, dtype=torch.float32)

    def native_propose(input_batch, attn_metadata, slot_mappings, last_hidden_states,
                       aux_hidden_states, num_sampled, num_rejected, last_sampled,
                       next_prefill_tokens, temperature, seeds, dp_sync=None,
                       dummy_run=False, skip_attn_for_dummy_run=False,
                       mm_inputs=None, is_profile=False):
        n = input_batch.num_reqs
        return torch.zeros(n, K, dtype=torch.long)

    prop = wrap_propose(native_propose, tuner.store)
    table = _hidden_table(seed=12)
    for i in range(12):
        seq = _make_seq(40, seed=200 + i)
        tok = torch.tensor(seq, dtype=torch.long)
        ib = SimpleNamespace(
            req_ids=[f"r{i}"], num_reqs=1, query_start_loc_np=np.array([0, len(seq)]),
            num_computed_tokens_np=np.array([0]), prefill_len_np=np.array([6]),
            input_ids=tok.int(), positions=torch.arange(len(seq)))
        prop(ib, None, None, table[tok], None, torch.ones(1, dtype=torch.long),
             torch.zeros(1, dtype=torch.long), None, None, None, None)
    # Flush departure
    empty = SimpleNamespace(
        req_ids=[], num_reqs=0, query_start_loc_np=np.array([0]),
        num_computed_tokens_np=np.array([]), prefill_len_np=np.array([]),
        input_ids=torch.zeros(0, dtype=torch.int32), positions=torch.zeros(0, dtype=torch.long))
    prop(empty, None, None, torch.zeros(0, H), None, torch.zeros(0), torch.zeros(0, dtype=torch.long),
         None, None, None, None)

    assert len(tuner.store.alive_windows(False)) >= 2
    res = tuner.step()
    assert res["worked"] and not res.get("disabled")
    assert tuner.trainer.steps == 1


# ---------------------------------------------------------------------------
# (f) Fail-closed checks on unsupported norms / configs / quant formats
# ---------------------------------------------------------------------------
def test_fail_closed_on_unsupported_configs_and_modules():
    # 1. Unknown norm_strategy
    m = ToyMistralLarge5MTP(seed=1)
    m.model.config.mtp_norm_strategy = "layernorm"
    with pytest.raises(NotImplementedError, match="norm_strategy"):
        build_functional(m)

    # 2. Inconsistent eagle strategy with norm_e still present
    m = ToyMistralLarge5MTP(seed=1, norm_strategy="megatron")
    m.model.config.mtp_norm_strategy = "eagle"
    with pytest.raises(ValueError, match="norm_e=norm_h=None"):
        build_functional(m)

    # 3. GemmaRMSNorm instead of standard RMSNorm
    class GemmaRMSNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(H))
            self.variance_epsilon = 1e-6

    m = ToyMistralLarge5MTP(seed=1)
    m.model.norm = GemmaRMSNorm()
    with pytest.raises(NotImplementedError, match="GemmaRMSNorm"):
        build_functional(m)

    # 4. Unsupported hidden_act
    m = ToyMistralLarge5MTP(seed=1)
    m.model.config.hidden_act = "silu"
    with pytest.raises(NotImplementedError, match="hidden_act"):
        build_functional(m)

    # 5. Marlin-repacked int32 MXFP4 routed experts must fail closed loudly
    m = ToyMistralLarge5MTP(seed=1, ffn_layer_types=["moe"])
    ex = m.model.layers[str(LAYER_OFFSET)].mlp.experts
    ex.w13_weight = nn.Parameter(torch.zeros(E, MOE_I, LATENT // 8, dtype=torch.int32), requires_grad=False)
    ex.w2_weight = nn.Parameter(torch.zeros(E, LATENT, MOE_I // 8, dtype=torch.int32), requires_grad=False)
    with pytest.raises(NotImplementedError, match="Marlin"):
        build_functional(m)

    # 6. Unexpected rotary_emb on NoPE SparseMQA
    m = ToyMistralLarge5MTP(seed=1)
    m.model.layers[str(LAYER_OFFSET)].self_attn.rotary_emb = SimpleNamespace(rotary_dim=8)
    with pytest.raises(NotImplementedError, match="rotary_emb"):
        build_functional(m)

    # 7. shortcut_wide_residual present in MTP MoE
    m = ToyMistralLarge5MTP(seed=1, ffn_layer_types=["moe"])
    m.model.layers[str(LAYER_OFFSET)].mlp.shortcut_wide_residual = nn.Module()
    with pytest.raises(NotImplementedError, match="shortcut_wide_residual"):
        build_functional(m)

    # 8. Unsupported scoring_func / bias_space
    m = ToyMistralLarge5MTP(seed=1, ffn_layer_types=["moe"])
    m.model.layers[str(LAYER_OFFSET)].mlp.experts.scoring_func = "entmax"
    with pytest.raises(NotImplementedError, match="scoring_func"):
        build_functional(m)

    # 9. Negative soft_cap or non-1.0 logits_processor scale
    m = ToyMistralLarge5MTP(seed=1, soft_cap=-5.0)
    with pytest.raises(ValueError, match="soft_cap"):
        build_functional(m)
    m = ToyMistralLarge5MTP(seed=1)
    m.logits_processor.scale = 2.0
    with pytest.raises(NotImplementedError, match="scale"):
        build_functional(m)

    # 10. Missing layer key in ModuleDict
    m = ToyMistralLarge5MTP(seed=1)
    m.model.layer_offset = LAYER_OFFSET + 1
    with pytest.raises(ValueError, match="layers keys"):
        build_functional(m)


def test_bfloat16_and_mxfp8_dense_linear_step_and_backward():
    """Verify BF16 model + MXFP8 dense linear (eagle_linear) + MXFP4 routed experts
    train cleanly without dtype mismatches or silent failures."""
    m = ToyMistralLarge5MTP(
        seed=81, norm_strategy="megatron", shortcut_moe=True,
        ffn_layer_types=["moe"], soft_cap=30.0, expert_quant="mxfp4")
    # Cast float parameters & embedding to bfloat16 (matching prod Nemochonk)
    for p in m.parameters():
        if p.dtype == torch.float32:
            p.data = p.data.to(torch.bfloat16)
    m.model._emb_local = m.model._emb_local.to(torch.bfloat16)
    # Keep router_biases in fp32 (as in MistralLatentMoE)
    moe = m.model.layers[str(LAYER_OFFSET)].mlp
    moe.router_biases.data = moe.router_biases.data.float()

    # Replace eagle_linear with an MXFP8 weight + E8M0 per-32 scale linear
    eagle = m.model.eagle_linear
    wf = eagle.weight.float()
    n, k = wf.shape
    blocks = wf.reshape(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1).clamp_min(1e-30)
    exp = torch.ceil(torch.log2(amax / 448.0)).clamp(-126, 126).to(torch.int32)
    scale = torch.exp2(exp.float())
    e8m0 = (exp + 127).to(torch.uint8)
    q = (blocks / scale[:, :, None]).clamp(-448.0, 448.0).reshape(n, k).to(torch.float8_e4m3fn)

    class ToyMxfp8Method:
        def apply(self, layer, x, bias=None):
            sc = torch.exp2(layer.weight_scale.view(torch.uint8).float() - 127.0)
            w = (layer.weight.float().reshape(n, k // 32, 32) * sc[:, :, None]).reshape(n, k)
            return F.linear(x, w.to(x.dtype), bias)

    eagle.weight = nn.Parameter(q, requires_grad=False)
    eagle.weight_scale = nn.Parameter(e8m0, requires_grad=False)
    eagle.quant_method = ToyMxfp8Method()

    loras = L.attach_all(m, DEFAULT_TARGETS, rank=4, alpha=8.0)
    assert loras["model.eagle_linear"].A.dtype == torch.bfloat16
    fam = build_functional(m)
    trainer = Trainer(fam, loras, lr=1e-3, accum=1)

    g = torch.Generator().manual_seed(99)
    b, t = 1, 8
    tok = torch.randint(0, V, (b, t), generator=g)
    batch = dict(
        h=torch.randn(b, t, H, generator=g).to(torch.bfloat16) * 0.5,
        tok=tok,
        pos=torch.arange(t).unsqueeze(0),
        anchor=torch.ones(b, t, dtype=torch.bool),
        lens=torch.tensor([t]),
    )
    lv, _ = trainer.micro_step(batch)
    assert np.isfinite(lv) and trainer.steps == 1
    assert all(torch.isfinite(a).all() and torch.isfinite(b_).all()
               for a, b_ in trainer.params.values())


# ---------------------------------------------------------------------------
# (g) SM120 Marlin-repacked MXFP4 pre-repack CPU snapshot
# ---------------------------------------------------------------------------
def test_marlin_mxfp4_snapshot_parity_and_non_mtp_exclusion(monkeypatch):
    """Pre-Marlin CPU uint8 snapshot captures ONLY MTP RoutedExperts (>= target
    num_hidden_layers), skips all main-model layers, and gives exact forward &
    backward parity after Marlin repacks w13/w2 to torch.int32."""
    monkeypatch.setattr(M, "_TARGET_NUM_LAYERS", None)

    class FakeMxfp4MoEMethod:
        def process_weights_after_loading(self, layer):
            # Simulate SM120 Marlin repacking uint8 MXFP4 -> int32 tiles + permuted scales.
            e, n13, half_h = layer.w13_weight.shape
            _, n2, half_i = layer.w2_weight.shape
            layer.w13_weight = nn.Parameter(
                torch.zeros(e, half_h // 4, n13, dtype=torch.int32), requires_grad=False)
            layer.w2_weight = nn.Parameter(
                torch.zeros(e, half_i // 4, n2, dtype=torch.int32), requires_grad=False)
            layer.w13_weight_scale = nn.Parameter(
                layer.w13_weight_scale.reshape(e, -1).clone(), requires_grad=False)
            layer.w2_weight_scale = nn.Parameter(
                layer.w2_weight_scale.reshape(e, -1).clone(), requires_grad=False)

    patch_mxfp4_moe_method(FakeMxfp4MoEMethod, target_num_layers=LAYER_OFFSET)
    # Patching a second time is idempotent.
    patch_mxfp4_moe_method(FakeMxfp4MoEMethod, target_num_layers=LAYER_OFFSET)
    qm = FakeMxfp4MoEMethod()

    # 1. Non-MTP main-model layers (0..LAYER_OFFSET-1, text & multimodal prefixes)
    #    MUST NOT be snapshotted (zero extra CPU RAM on the 72 trunk layers).
    for prefix in (
        "model.layers.0.mlp.experts",
        f"model.layers.{LAYER_OFFSET - 1}.mlp.experts",
        f"language_model.model.layers.{LAYER_OFFSET - 1}.mlp.experts",
    ):
        main_ex = ToyMistralLarge5MTP(seed=91, ffn_layer_types=["moe"], expert_quant="mxfp4") \
            .model.layers[str(LAYER_OFFSET)].mlp.experts
        main_ex.layer_name = prefix
        assert not is_mtp_mxfp4_layer(main_ex)
        qm.process_weights_after_loading(main_ex)
        assert main_ex.w13_weight.dtype == torch.int32
        assert not hasattr(main_ex, "_mtp_raw_mxfp4")

    # 2. MTP layer (index == LAYER_OFFSET, including draft_model.* prefix) IS snapshotted.
    m_ref = ToyMistralLarge5MTP(seed=93, ffn_layer_types=["moe"], shortcut_moe=True,
                                soft_cap=25.0, expert_quant="mxfp4")
    m_marlin = ToyMistralLarge5MTP(seed=93, ffn_layer_types=["moe"], shortcut_moe=True,
                                   soft_cap=25.0, expert_quant="mxfp4")
    mtp_ex = m_marlin.model.layers[str(LAYER_OFFSET)].mlp.experts
    mtp_ex.layer_name = f"model.layers.{LAYER_OFFSET}.mlp.experts"
    assert is_mtp_mxfp4_layer(mtp_ex)
    assert is_mtp_mxfp4_layer(SimpleNamespace(layer_name=f"draft_model.model.layers.{LAYER_OFFSET}.mlp.experts"))

    qm.process_weights_after_loading(mtp_ex)
    assert mtp_ex.w13_weight.dtype == torch.int32 and mtp_ex.w2_weight.dtype == torch.int32
    raw = getattr(mtp_ex, "_mtp_raw_mxfp4", None)
    assert raw is not None
    assert all(raw[k].device.type == "cpu" and raw[k].dtype == torch.uint8
               for k in ("w13", "w13_s", "w2", "w2_s"))
    # Verify snapshot tensors are independent copies, detached from repacked params.
    orig_snap = {k: v.clone() for k, v in raw.items()}
    # Calling process_weights_after_loading again must not clobber the snapshot.
    qm.process_weights_after_loading(mtp_ex)
    for k in ("w13", "w13_s", "w2", "w2_s"):
        assert torch.equal(mtp_ex._mtp_raw_mxfp4[k], orig_snap[k])

    # 3. Exact forward & backward parity: post-Marlin (int32 + snapshot) == pre-Marlin (uint8).
    loras_ref = L.attach_all(m_ref, DEFAULT_TARGETS, rank=4, alpha=8.0)
    loras_mar = L.attach_all(m_marlin, DEFAULT_TARGETS, rank=4, alpha=8.0)
    fam_ref = build_functional(m_ref)
    fam_mar = build_functional(m_marlin)

    g = torch.Generator().manual_seed(97)
    params_ref, params_mar = {}, {}
    for name, lo in loras_ref.items():
        a = torch.randn_like(lo.A, generator=g) * 0.1
        b = torch.randn_like(lo.B, generator=g) * 0.1
        params_ref[name] = (a.clone().requires_grad_(True), b.clone().requires_grad_(True))
        params_mar[name] = (a.clone().requires_grad_(True), b.clone().requires_grad_(True))

    b_sz, t = 2, 10
    tok = torch.randint(0, V, (b_sz, t), generator=g)
    batch = dict(
        h=torch.randn(b_sz, t, H, generator=g) * 0.4,
        tok=tok,
        pos=torch.arange(t).repeat(b_sz, 1),
        anchor=torch.ones(b_sz, t, dtype=torch.bool),
        lens=torch.tensor([t, t - 2]),
    )
    loss_ref, _ = depth1_loss(fam_ref, batch, params_ref)
    loss_mar, _ = depth1_loss(fam_mar, batch, params_mar)
    torch.testing.assert_close(loss_mar, loss_ref, rtol=1e-6, atol=1e-6)

    loss_ref.backward()
    loss_mar.backward()
    for name in loras_ref:
        torch.testing.assert_close(params_mar[name][0].grad, params_ref[name][0].grad,
                                   rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(params_mar[name][1].grad, params_ref[name][1].grad,
                                   rtol=1e-5, atol=1e-6)

    with torch.no_grad():
        rep_ref = chain_replay(fam_ref, batch, params_ref, K)
        rep_mar = chain_replay(fam_mar, batch, params_mar, K)
        assert torch.equal(rep_mar["pred1"], rep_ref["pred1"])
        assert torch.equal(rep_mar["correct"], rep_ref["correct"])

    # End-to-end Trainer micro_step on the Marlin-repacked int32 MTP model
    trainer = Trainer(fam_mar, loras_mar, lr=2e-3, accum=1)
    lv, _ = trainer.micro_step(batch)
    assert np.isfinite(lv) and trainer.steps == 1

    # 4. Fail-closed checks: int32 without snapshot OR corrupt snapshot MUST fail loud.
    delattr(mtp_ex, "_mtp_raw_mxfp4")
    with pytest.raises(NotImplementedError, match="_mtp_raw_mxfp4"):
        build_functional(m_marlin)

    mtp_ex._mtp_raw_mxfp4 = dict(w13=torch.zeros(E, MOE_I, LATENT // 2, dtype=torch.int32),
                                 w13_s=orig_snap["w13_s"], w2=orig_snap["w2"], w2_s=orig_snap["w2_s"])
    with pytest.raises(NotImplementedError, match="unsupported MXFP4"):
        build_functional(m_marlin)

    mtp_ex._mtp_raw_mxfp4 = "corrupt"
    with pytest.raises(ValueError, match="invalid _mtp_raw_mxfp4"):
        build_functional(m_marlin)


def test_sm120_gate_linear_fp32_weight_with_bf16_activations():
    """Regression for SM120 silicon bug: vLLM GateLinear uses _GateLinearMethod
    (subclass of UnquantizedLinearMethod) with float32 weights and NO
    force_fp32_compute attribute while receiving bfloat16 activations."""
    class _GateLinearMethod(UnquantizedLinearMethod):
        pass

    m = ToyMistralLarge5MTP(seed=131, norm_strategy="megatron", shortcut_moe=True,
                            ffn_layer_types=["moe"], soft_cap=30.0, expert_quant="mxfp4")
    # Convert model to bfloat16 EXCEPT mlp.gate which keeps float32 weights +
    # _GateLinearMethod + out_dtype=torch.float32 (exact SM120 GateLinear layout).
    m = m.to(torch.bfloat16)
    gate = m.model.layers[str(LAYER_OFFSET)].mlp.gate
    gate.weight = nn.Parameter(gate.weight.detach().float())
    gate.quant_method = _GateLinearMethod()
    gate.out_dtype = torch.float32
    if hasattr(gate, "force_fp32_compute"):
        delattr(gate, "force_fp32_compute")
    # Router biases also remain float32 on SM120.
    mlp = m.model.layers[str(LAYER_OFFSET)].mlp
    if getattr(mlp, "router_biases", None) is not None:
        mlp.router_biases = nn.Parameter(mlp.router_biases.detach().float())

    loras = L.attach_all(m, DEFAULT_TARGETS, rank=4, alpha=8.0)
    fam = build_functional(m)
    trainer = Trainer(fam, loras, lr=1e-3, accum=1)

    g = torch.Generator().manual_seed(77)
    b_sz, t = 2, 10
    batch = dict(
        h=torch.randn(b_sz, t, H, generator=g, dtype=torch.bfloat16) * 0.4,
        tok=torch.randint(0, V, (b_sz, t), generator=g),
        pos=torch.arange(t).repeat(b_sz, 1),
        anchor=torch.ones(b_sz, t, dtype=torch.bool),
        lens=torch.tensor([t, t - 2]),
    )
    lv, _ = trainer.micro_step(batch)
    assert np.isfinite(lv) and trainer.steps == 1
    with torch.no_grad():
        rep = chain_replay(fam, batch, trainer.serving_params(), K)
    assert rep["pred1"].shape == (b_sz, t)


def test_trainer_nan_guard_preserves_params_and_padded_vocab_ce_finite():
    """Regression for SM120 silicon bug: non-finite loss/grad must skip
    opt.step() cleanly instead of poisoning AdamW params with NaN forever,
    and padded vocab columns (-inf) must never produce NaN grads for off-rank
    targets."""
    from suffix_hybrid.mtp_tune.train import vocab_parallel_ce

    # 1. Padded vocab (-inf tail) with off-rank targets must have finite grads.
    base = torch.randn(6, 12, requires_grad=True)
    padded = torch.cat([base, torch.full((6, 4), float("-inf"))], dim=-1)
    # Target indices >= 12 simulate off-rank targets on rank 0
    targets = torch.tensor([0, 3, 11, 12, 15, 20])
    ce = vocab_parallel_ce(padded, targets, 0, 12, L.SingleGroup())
    assert torch.isfinite(ce).all()
    ce.sum().backward()
    assert torch.isfinite(base.grad).all()

    # 2. Non-finite batch hidden states skip opt.step() without poisoning params.
    m = ToyMistralLarge5MTP(seed=141, norm_strategy="megatron", shortcut_moe=True,
                            ffn_layer_types=["moe"], soft_cap=30.0)
    loras = L.attach_all(m, DEFAULT_TARGETS, rank=4, alpha=8.0)
    fam = build_functional(m)
    trainer = Trainer(fam, loras, lr=1e-3, accum=1)

    g = torch.Generator().manual_seed(88)
    b_sz, t = 2, 10
    good_batch = dict(
        h=torch.randn(b_sz, t, H, generator=g) * 0.4,
        tok=torch.randint(0, V, (b_sz, t), generator=g),
        pos=torch.arange(t).repeat(b_sz, 1),
        anchor=torch.ones(b_sz, t, dtype=torch.bool),
        lens=torch.tensor([t, t - 2]),
    )
    lv1, _ = trainer.micro_step(good_batch)
    assert np.isfinite(lv1) and trainer.steps == 1 and trainer.skip_nan == 0

    bad_batch = dict(good_batch, h=good_batch["h"].clone())
    bad_batch["h"][0, 0, 0] = float("nan")
    lv_bad, _ = trainer.micro_step(bad_batch)
    assert not np.isfinite(lv_bad)
    assert trainer.steps == 1 and trainer.skip_nan == 1 and trainer.consec_nan == 1
    assert np.isfinite(trainer.loss_ewma)
    for a, b in trainer.params.values():
        assert torch.isfinite(a).all() and torch.isfinite(b).all()

    # Subsequent finite step recovers cleanly and resets consec_nan.
    lv2, _ = trainer.micro_step(good_batch)
    assert np.isfinite(lv2) and trainer.steps == 2 and trainer.consec_nan == 0




