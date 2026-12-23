# SPDX-License-Identifier: Apache-2.0
"""Training-mode functional replay of the MTP layer + the adapter trainer.

Why a functional replay: the live vLLM modules run custom kernels (fused
norms, Triton HC glue, fused MoE, paged sparse attention) that have no
autograd and read the paged KV cache. The replay below re-states the MTP
layer forward in plain torch over a WINDOW of captured positions, calling
the live frozen weights through two autograd Functions:

* ``FrozenLinear``: forward = the layer's own ``quant_method.apply`` (exact
  serving numerics for bf16 / FP8 / NVFP4 / custom kernels); backward = dx
  only, from the EFFECTIVE weight probed through the same apply in K-chunks
  (``apply(layer, I[k0:k1])`` = W_eff^T rows). No dW, no persistent copy.
  Exact for bf16 and FP8 (identity rows quantize exactly); W4A4 NVFP4 has a
  per-input-column scale error <= one e4m3 ulp (~6 %) in the GRADIENT only.
* ``FrozenExperts``: routed experts from per-expert DEQUANTIZED tiles
  (FP8 128x128 block via kernels.fp8_moe.expert_w, or float), forward and
  backward (dx + d topk_weights), one expert resident at a time: no BF16
  shadow of the expert bank. FP8 activation quant (x, h) is emulated in the
  forward (fp8_moe.qdq) and straight-through in the backward.

Attention is dense causal over the window (``WindowAttention``); window
positions carry their TRUE absolute positions (RoPE exact). Context before
the window is not visible (serving sees the whole prefix through the KV
cache) and QSA/DSA top-k sparsity is not applied (exact while the index
top-k >= visible keys). Both are fidelity gaps measured on silicon by the
depth-1 parity metric (replay argmax vs the draft the server produced).

Draft chain (gate replay, depths 1..k): depth j at anchor p is the query
at position p+j-1 with input (next_hidden of depth j-1 at p, x_{p+j}); it
attends depth-1 keys at positions <= p plus its own chain keys (depths
2..j) at anchor p only - exactly the KV a serving draft step sees.
Teacher forcing with the TRUE tokens equals the served chain on every
accepted prefix, so ``accepted length = #leading correct depths``.

Families: ``Qwen4ExpFunctional`` (vllm/models/qwen4_exp/nvidia/mtp.py
@ v0.30.0: residual_linear_shared input fusion, HyperConnection gated
residual, QSA gated attention, Qwen3Next MoE + gated shared expert, HC
final mixer), ``MistralLarge5MTPFunctional`` (nemochonk_vllm/model/mtp.py:
norm_e/norm_h, eagle_linear row-parallel input fusion, NoPE SparseMQA,
shortcut latent MoE / ClampedReLU2 dense FFN, logits soft-cap). GLM-5.3
(GlmMoeDsaForCausalLM -> deepseek_v32/nvidia/mtp.py: enorm/hnorm/eh_proj,
MLA + DSA indexer, grouped sigmoid routing) is not implemented yet:
``build_functional`` raises and tuning stays off.
"""
from __future__ import annotations

import contextlib
import functools
import math
import re
import sys
import time

import torch
import torch.nn.functional as F

from suffix_hybrid.mtp_tune.lora import (
    SingleGroup, allreduce_lora_grads, base_apply, copy_to_tp, gather_from_tp,
    in_out, reduce_from_tp, tp_kind)

PROBE_CHUNK = 512


# ---------------------------------------------------------------------------
# frozen ops
# ---------------------------------------------------------------------------
class FrozenLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        ctx.k = x.shape[-1]
        ctx.in_dtype = x.dtype
        w = dense_weight(layer, ctx.k)
        x_in = x.to(w.dtype) if (w is not None and w.dtype != x.dtype) else x
        with torch.no_grad():
            return base_apply(layer, x_in)

    @staticmethod
    def backward(ctx, dy):
        if not ctx.needs_input_grad[0]:
            return None, None
        k = ctx.k
        w = dense_weight(ctx.layer, k)
        if w is not None:   # plain float weight (bf16 head, unquantized): no probe
            with torch.no_grad():
                return (dy @ w[:dy.shape[-1]].to(dy.dtype)).to(ctx.in_dtype), None
        rows = nvfp4_rows(ctx.layer, k) or mxfp8_rows(ctx.layer, k)
        if rows is not None and nvfp4_verified(ctx.layer, k, rows, ctx.in_dtype):
            n, step = dy.shape[-1], max(1, (1 << 24) // k)
            dx = torch.zeros(*dy.shape[:-1], k, dtype=torch.float32, device=dy.device)
            with torch.no_grad():
                for r0 in range(0, n, step):
                    r1 = min(n, r0 + step)
                    dx += (dy[..., r0:r1].to(ctx.in_dtype) @ rows(r0, r1).to(ctx.in_dtype)).float()
            return dx.to(ctx.in_dtype), None
        dx = dy.new_empty(*dy.shape[:-1], k, dtype=ctx.in_dtype)
        with torch.no_grad():
            for k0 in range(0, k, PROBE_CHUNK):
                k1 = min(k, k0 + PROBE_CHUNK)
                eye = torch.zeros(k1 - k0, k, dtype=ctx.in_dtype, device=dy.device)
                eye[:, k0:k1].fill_diagonal_(1.0)
                wt = base_apply(ctx.layer, eye)          # [c, N] = W_eff^T rows
                dx[..., k0:k1] = (dy @ wt.to(dy.dtype).T).to(ctx.in_dtype)
        return dx, None


def dense_weight(layer, k):
    """The layer's weight when it is a plain float [>=N, K] matrix the GEMM
    reads as is (unquantized linears, the bf16 lm_head our NVFP4 head keeps
    resident); None for packed / quantized weights (-> probe)."""
    w = getattr(layer, "weight", None)
    qm = getattr(layer, "quant_method", None)
    if hasattr(qm, "_inner"):
        qm = qm._inner
    qm_cls = getattr(type(qm), "_sft_base", type(qm)) if qm is not None else None
    ok_qm = (any(c.__name__.startswith(("Unquantized", "SuffixNvFp4LMHead"))
                 for c in qm_cls.__mro__)
             if qm_cls is not None else isinstance(layer, torch.nn.Linear))
    if (w is None or w.dim() != 2 or not w.dtype.is_floating_point or w.element_size() < 2
            or int(w.shape[1]) != k or not ok_qm):
        return None
    return w


def nvfp4_rows(layer, k):
    """fn(r0, r1) -> effective weight rows [r1 - r0, K] f32 of a vLLM NVFP4
    linear (packed e2m1 [N, K/2] low nibble = even k, 128x4-swizzled e4m3
    block scales, y = alpha * deq(quant(x * input_global_scale_inv)) @
    deq(w)^T -> W_eff = deq(w) * alpha * input_global_scale_inv); None when
    the layer does not carry that layout. Trusted only after
    ``nvfp4_verified`` (other backends repack, e.g. Marlin)."""
    w, sf = getattr(layer, "weight", None), getattr(layer, "weight_scale", None)
    alpha, gx = getattr(layer, "alpha", None), getattr(layer, "input_global_scale_inv", None)
    n = getattr(layer, "output_size_per_partition", None)
    if (w is None or sf is None or alpha is None or gx is None or n is None
            or w.dtype != torch.uint8 or w.dim() != 2 or 2 * int(w.shape[1]) != k):
        return None
    from suffix_hybrid.kernels.nvfp4_gemm import E2M1, unswizzle_sf
    sfu = unswizzle_sf(sf, int(n), k // 16)
    nib = torch.tensor([*E2M1.tolist(), *(-E2M1).tolist()], dtype=torch.float32)
    # byte -> (low, high) e2m1 pair in one gather; e2m1 x e4m3 products are
    # exact in bf16 (<= 6 significant bits), only the global factor rounds
    lut = torch.stack([nib.repeat(16), nib.repeat_interleave(16)], -1).to(torch.bfloat16).to(w.device)
    factor = float(alpha) * float(gx)

    def rows(r0, r1):
        v = lut[w[r0:r1].int()].view(r1 - r0, k // 16, 16)
        s = sfu[r0:r1].contiguous().view(torch.float8_e4m3fn).to(torch.bfloat16)
        return (v * s[..., None]).reshape(r1 - r0, k) * factor
    return rows


def mxfp8_rows(layer, k):
    """fn(r0, r1) -> bf16 weight rows [r1 - r0, K] of an MXFP8 (e4m3 weight
    [N, K], one UE8M0 scale per 32 along K, 128x4-swizzled after load:
    FlashInfer CUTLASS MXFP8) linear; exact (e4m3 x 2^e fits bf16). None
    when the layer does not carry that layout; trusted only after the probe
    check (``nvfp4_verified`` compares with the layer's own kernel)."""
    w, sf = getattr(layer, "weight", None), getattr(layer, "weight_scale", None)
    n = getattr(layer, "output_size_per_partition", None)
    if (w is None or sf is None or n is None or w.dtype != torch.float8_e4m3fn or w.dim() != 2
            or int(w.shape[1]) != k or k % 32 or sf.element_size() != 1):
        return None
    from suffix_hybrid.kernels.nvfp4_gemm import unswizzle_sf
    nb = k // 32
    if sf.dim() == 2 and tuple(sf.shape) == (int(w.shape[0]), nb):
        su = sf.view(torch.uint8)                     # not swizzled (other backends)
    else:
        su = unswizzle_sf(sf, int(w.shape[0]), nb)
    scale = torch.exp2(su.float() - 127.0)            # [N, K/32]

    def rows(r0, r1):
        return (w[r0:r1].float().view(r1 - r0, nb, 32) * scale[r0:r1, :, None]).reshape(r1 - r0, k).to(torch.bfloat16)
    return rows


_NVFP4_OK: dict = {}


def nvfp4_verified(layer, k, rows, dtype, cols=64):
    """Once per layer: dequantized W_eff[:, :cols] vs the probe through the
    layer's own kernel. The probe's identity rows quantize with one uniform
    e4m3 scale error (<= ~6 %); a wrong layout is uncorrelated (~100 %)."""
    key = id(layer)
    if key not in _NVFP4_OK:
        c = min(k, cols)
        with torch.no_grad():
            eye = torch.zeros(c, k, dtype=dtype, device=layer.weight.device)
            eye[:, :c].fill_diagonal_(1.0)
            probe = base_apply(layer, eye).float()            # [c, N]
            n = probe.shape[-1]
            deq = torch.cat([rows(r0, min(n, r0 + 4096))[:, :c] for r0 in range(0, n, 4096)]).T
            err = float((probe - deq).norm() / probe.norm().clamp_min(1e-30))
        _NVFP4_OK[key] = err < 0.15
    return _NVFP4_OK[key]


_MXFP4_LUT_CACHE: dict = {}
_MTP_EXPERTS_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$")
_TARGET_NUM_LAYERS: int | None = None


def _mxfp4_lut(device):
    lut = _MXFP4_LUT_CACHE.get(device)
    if lut is None:
        nib = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                           dtype=torch.float32, device=device)
        lut = torch.stack([nib.repeat(16), nib.repeat_interleave(16)], -1).contiguous()
        _MXFP4_LUT_CACHE[device] = lut
    return lut


def _deq_mxfp4_2d(w_e, s_e, device=None):
    """Dequantize packed MXFP4 [N, K/2] uint8 + E8M0 [N, K/32] scales -> [N, K] f32.
    When `device` differs from `w_e.device` (e.g. CPU snapshot -> CUDA), stages
    only this single expert onto `device` so zero GPU VRAM is held persistently."""
    if device is not None and w_e.device != device:
        w_e = w_e.to(device, non_blocking=True)
        s_e = s_e.to(device, non_blocking=True)
    n, half_k = w_e.shape
    k = half_k * 2
    vals = _mxfp4_lut(w_e.device)[w_e.int()].reshape(n, k // 32, 32)
    sc = torch.exp2(s_e.view(torch.uint8).float() - 127.0)
    return (vals * sc[:, :, None]).reshape(n, k)


def _validate_mxfp4_tensors(w13, s13, w2, s2, non_gated=None):
    """Validate canonical packed MXFP4 routed-expert tensors before Marlin/backend
    repacking. Raises NotImplementedError on any dtype/shape mismatch."""
    if (w13 is None or w2 is None or s13 is None or s2 is None
            or w13.dtype != torch.uint8 or w2.dtype != torch.uint8
            or w13.dim() != 3 or w2.dim() != 3):
        raise NotImplementedError(
            f"unsupported MXFP4 expert tensors: w13={None if w13 is None else (w13.dtype, tuple(w13.shape))} "
            f"w2={None if w2 is None else (w2.dtype, tuple(w2.shape))}")
    e, n13, half_h = w13.shape
    e2, n2, half_i = w2.shape
    h, i_dim = 2 * half_h, 2 * half_i
    valid_n13 = ((i_dim,) if non_gated is True
                 else (2 * i_dim,) if non_gated is False
                 else (i_dim, 2 * i_dim))
    if (e != e2 or n2 != h or n13 not in valid_n13 or h % 32 or i_dim % 32
            or s13.element_size() != 1 or s2.element_size() != 1
            or tuple(s13.shape) != (e, n13, h // 32)
            or tuple(s2.shape) != (e, h, i_dim // 32)):
        raise NotImplementedError(
            f"unsupported MXFP4 expert layout: w13={tuple(w13.shape)} "
            f"s13={tuple(s13.shape)} w2={tuple(w2.shape)} s2={tuple(s2.shape)}")


def is_mtp_mxfp4_layer(layer, target_num_layers=None) -> bool:
    """True iff `layer` is an MTP draft RoutedExperts (layer_idx >= target
    num_hidden_layers), never one of the main target model's layers."""
    if getattr(layer, "_mtp_tune_is_mtp", False):
        return True
    name = getattr(layer, "layer_name", None) or getattr(layer, "prefix", None) or ""
    m = _MTP_EXPERTS_RE.search(str(name))
    if m is None:
        return False
    layer_idx = int(m.group(1))
    n_target = target_num_layers if target_num_layers is not None else _TARGET_NUM_LAYERS
    if n_target is None:
        try:
            from vllm.config import get_current_vllm_config
            mc = getattr(get_current_vllm_config(), "model_config", None)
            if mc is not None:
                htc = getattr(mc, "hf_text_config", None) or getattr(mc, "hf_config", None)
                if "mtp" in str(getattr(htc, "model_type", "")).lower():
                    return True
                if hasattr(mc, "get_total_num_hidden_layers"):
                    n_target = int(mc.get_total_num_hidden_layers())
                elif hasattr(htc, "num_hidden_layers"):
                    n_target = int(htc.num_hidden_layers)
        except Exception:
            pass
    if n_target is None:
        return False
    return layer_idx >= int(n_target)


def snapshot_mxfp4_experts(layer) -> bool:
    """Save a compact CPU uint8 snapshot of a raw packed MXFP4 MTP RoutedExperts
    layer right before Marlin/backend process_weights_after_loading repacks it."""
    if getattr(layer, "_mtp_raw_mxfp4", None) is not None:
        return True
    w13 = getattr(layer, "w13_weight", None)
    s13 = getattr(layer, "w13_weight_scale", None)
    w2 = getattr(layer, "w2_weight", None)
    s2 = getattr(layer, "w2_weight_scale", None)
    _validate_mxfp4_tensors(w13, s13, w2, s2, non_gated=None)
    layer._mtp_raw_mxfp4 = dict(
        w13=w13.detach().to("cpu", dtype=torch.uint8, copy=True).contiguous(),
        w13_s=s13.detach().view(torch.uint8).to("cpu", copy=True).contiguous(),
        w2=w2.detach().to("cpu", dtype=torch.uint8, copy=True).contiguous(),
        w2_s=s2.detach().view(torch.uint8).to("cpu", copy=True).contiguous(),
    )
    return True


def patch_mxfp4_moe_method(mxfp4_cls, target_num_layers=None):
    """Wrap `mxfp4_cls.process_weights_after_loading` idempotently so MTP
    RoutedExperts layers save their pre-Marlin uint8 MXFP4 weights to CPU."""
    global _TARGET_NUM_LAYERS
    if target_num_layers is not None:
        _TARGET_NUM_LAYERS = int(target_num_layers)
    orig = mxfp4_cls.process_weights_after_loading
    if getattr(orig, "_mtp_tune_mxfp4_snapshot", False):
        return mxfp4_cls

    @functools.wraps(orig)
    def process_weights_after_loading(self, layer, *args, **kwargs):
        if is_mtp_mxfp4_layer(layer):
            try:
                snapshot_mxfp4_experts(layer)
            except Exception as exc:  # noqa: BLE001 - fail closed later in experts_handle
                print(f"[suffix mtp-tune] MXFP4 pre-repack snapshot skipped on "
                      f"{getattr(layer, 'layer_name', type(layer).__name__)}: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return orig(self, layer, *args, **kwargs)

    process_weights_after_loading._mtp_tune_mxfp4_snapshot = True
    mxfp4_cls.process_weights_after_loading = process_weights_after_loading
    return mxfp4_cls


def install_mxfp4_snapshot_hook(target_num_layers=None) -> bool:
    """Install the pre-Marlin MXFP4 snapshot hook on vLLM's Mxfp4MoEMethod."""
    global _TARGET_NUM_LAYERS
    if target_num_layers is not None:
        _TARGET_NUM_LAYERS = int(target_num_layers)
    try:
        from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod
    except Exception:
        return False
    patch_mxfp4_moe_method(Mxfp4MoEMethod, target_num_layers=target_num_layers)
    return True


def expert_weights(handle, e, device=None):
    """(w13, w2) f32 effective weights of local expert e.
    For gated SwiGLU: w13 [2I, H] as [gate; up], w2 [H, I].
    For non-gated clamped_relu2_no_mul: w13 [I, H], w2 [H, I]."""
    kind = handle["kind"]
    if kind == "nvfp4":
        # serving: g1[e] * (qdq(x, a1g) @ deq(w13)^T), qdq(x, a1g) ~ x * a1g;
        # vLLM's FlashInfer layout stores w13 as [up; gate]
        from suffix_hybrid.kernels.nvfp4_moe import _expert_w
        w13 = _expert_w(handle["w13"], handle["w13_sf"], e) * (handle["g1"][e] * handle["a1g"])
        i = w13.shape[0] // 2
        w2 = _expert_w(handle["w2"], handle["w2_sf"], e) * (handle["g2"][e] * handle["a2g"])
        return torch.cat([w13[i:], w13[:i]]), w2
    if kind == "mxfp4":
        return (_deq_mxfp4_2d(handle["w13"][e], handle["w13_s"][e], device=device),
                _deq_mxfp4_2d(handle["w2"][e], handle["w2_s"][e], device=device))
    if kind == "fp8":
        from suffix_hybrid.kernels.fp8_moe import expert_w
        return (expert_w(handle["w13"], handle["w13_s"], e),
                expert_w(handle["w2"], handle["w2_s"], e))
    w13, w2 = handle["w13"][e].float(), handle["w2"][e].float()
    if device is not None and w13.device != device:
        w13, w2 = w13.to(device, non_blocking=True), w2.to(device, non_blocking=True)
    return w13, w2


def _qdq(x, handle, stage):
    if handle["kind"] == "nvfp4":   # serving quantizes x and h to NVFP4
        from suffix_hybrid.kernels.nvfp4_moe import qdq
        g = handle["a1g"] if stage == "x" else handle["a2g"]
        return qdq(x, g) / g
    if handle["kind"] != "fp8" or not handle.get("act_qdq", True):
        return x
    from suffix_hybrid.kernels.fp8_moe import qdq
    return qdq(x, handle.get("ue8m0", False), stage)


def _groups(ids, e_count):
    """{local expert: flat pair indices}; ids < 0 or >= e_count are off-rank."""
    flat = ids.reshape(-1)
    out = {}
    for e in torch.unique(flat).tolist():
        if 0 <= e < e_count:
            out[e] = (flat == e).nonzero().squeeze(1)
    return out


@contextlib.contextmanager
def _tf32():
    """fp32 expert GEMMs on tensor cores (TF32: 10-bit mantissa; the dequantized
    NVFP4 / FP8 operands carry <= 7 significant bits before the global scale)."""
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


class FrozenExperts(torch.autograd.Function):
    """Routed experts forward/backward (dx + dtw, no dW):
    - activation='silu' (default): y[t] = sum_k tw[t,k] * W2_e (silu(g) * u),
      [g; u] = W13_e x[t]
    - activation='clamped_relu2_no_mul': y[t] = sum_k tw[t,k] * W2_e
      (relu(L * tanh(u / L))^2), u = W1_e x[t]
    e = ids[t,k] (local id; off-rank pairs contribute 0)."""

    @staticmethod
    def _expert(handle, e, xe):
        """(w13, w2, act_cache, h, y)."""
        w13, w2 = expert_weights(handle, e, device=xe.device)
        act = handle.get("activation", "silu")
        if act == "clamped_relu2_no_mul":
            lim = float(handle["limit"])
            u = _qdq(xe, handle, "x") @ w13.T
            t = torch.tanh(u / lim)
            h = torch.where(u > 0, (lim * t).square(), torch.zeros_like(u))
            return w13, w2, (u, t), h, _qdq(h, handle, "h") @ w2.T
        if act != "silu":
            raise NotImplementedError(f"Unsupported FrozenExperts activation {act!r}")
        gu = _qdq(xe, handle, "x") @ w13.T
        i = gu.shape[-1] // 2
        g, u = gu[:, :i], gu[:, i:]
        lim = handle.get("limit")
        if lim:
            g, u = g.clamp(max=lim), u.clamp(-lim, lim)
        h = F.silu(g) * u
        return w13, w2, (g, u), h, _qdq(h, handle, "h") @ w2.T

    @staticmethod
    @_tf32()
    def forward(ctx, x, tw, ids, handle):
        ctx.handle = handle
        ctx.save_for_backward(x, tw, ids)
        m, topk = ids.shape
        xf = x.float()
        out = torch.zeros(m, x.shape[-1], dtype=torch.float32, device=x.device)
        with torch.no_grad():
            for e, pairs in _groups(ids, handle["w13"].shape[0]).items():
                y = FrozenExperts._expert(handle, e, xf[pairs // topk])[-1]
                out.index_add_(0, pairs // topk, y * tw.reshape(-1)[pairs, None].float())
        return out.to(x.dtype)

    @staticmethod
    @_tf32()
    def backward(ctx, dy):
        x, tw, ids = ctx.saved_tensors
        handle = ctx.handle
        act = handle.get("activation", "silu")
        m, topk = ids.shape
        xf, dyf = x.float(), dy.float()
        dx = torch.zeros_like(xf)
        dtw = torch.zeros(m * topk, dtype=torch.float32, device=x.device)
        with torch.no_grad():
            for e, pairs in _groups(ids, handle["w13"].shape[0]).items():
                rows = pairs // topk
                w13, w2, cache, h, y = FrozenExperts._expert(handle, e, xf[rows])
                d = dyf[rows]
                dtw[pairs] = (d * y).sum(-1)
                dh = (d * tw.reshape(-1)[pairs, None].float()) @ w2
                if act == "clamped_relu2_no_mul":
                    u, t = cache
                    lim = float(handle["limit"])
                    dh_du = torch.where(u > 0, 2.0 * lim * t * (1.0 - t * t), torch.zeros_like(u))
                    dx.index_add_(0, rows, (dh * dh_du) @ w13)
                else:
                    g, u = cache
                    sg = torch.sigmoid(g)
                    dg = dh * u * (sg * (1 + g * (1 - sg)))
                    du = dh * g * sg
                    lim = handle.get("limit")
                    if lim:   # clamped values pass no gradient (g == L / |u| == L: at the clamp)
                        dg = dg * (g < lim)
                        du = du * (u.abs() < lim)
                    dx.index_add_(0, rows, torch.cat([dg, du], -1) @ w13)
        return dx.to(x.dtype), dtw.view_as(tw).to(tw.dtype), None, None


def experts_handle(experts, *, activation=None, limit=None):
    """Frozen routed-experts handle from a vLLM FusedMoE layer (or a test
    fake with the same attribute surface)."""
    # vLLM >= 0.30: MoERunner holds the experts module at .routed_experts
    experts = getattr(experts, "routed_experts", experts)
    if getattr(experts, "enable_eplb", False):
        raise NotImplementedError("EPLB redundant experts not supported")
    if getattr(experts, "w13_bias", None) is not None or getattr(experts, "w2_bias", None) is not None:
        raise NotImplementedError("routed expert biases are not supported")
    raw_act = activation if activation is not None else getattr(experts, "activation", "silu")
    act = getattr(raw_act, "value", raw_act)
    if act not in ("silu", "clamped_relu2_no_mul"):
        raise NotImplementedError(f"routed expert activation {act!r} not supported")
    if act == "clamped_relu2_no_mul":
        if limit is None:
            limit = getattr(experts, "activation_clamped_relu2_limit", None)
        if limit is None:
            mc = getattr(experts, "moe_config", None)
            limit = getattr(mc, "activation_clamped_relu2_limit", None)
        if limit is None or float(limit) <= 0:
            raise ValueError(f"clamped_relu2_no_mul requires positive limit, got {limit!r}")
        limit = float(limit)
    extra = dict(activation=act)
    if limit is not None:
        extra["limit"] = float(limit)
    non_gated = act == "clamped_relu2_no_mul"

    raw_mxfp4 = getattr(experts, "_mtp_raw_mxfp4", None)
    if raw_mxfp4 is not None:
        if not isinstance(raw_mxfp4, dict):
            raise ValueError(f"invalid _mtp_raw_mxfp4 snapshot type {type(raw_mxfp4).__name__}")
        rw13, rs13 = raw_mxfp4.get("w13"), raw_mxfp4.get("w13_s")
        rw2, rs2 = raw_mxfp4.get("w2"), raw_mxfp4.get("w2_s")
        _validate_mxfp4_tensors(rw13, rs13, rw2, rs2, non_gated=non_gated)
        return dict(kind="mxfp4", w13=rw13, w13_s=rs13, w2=rw2, w2_s=rs2, **extra)

    w13, w2 = experts.w13_weight, experts.w2_weight
    qc = getattr(getattr(experts, "quant_method", None), "moe_quant_config", None)
    if w13.dtype == torch.uint8 and getattr(qc, "quant_dtype", None) == "nvfp4":
        if non_gated:
            raise NotImplementedError("NVFP4 non-gated routed experts not supported")
        return dict(kind="nvfp4", w13=w13, w13_sf=qc.w1_scale, w2=w2, w2_sf=qc.w2_scale,
                    g1=qc.g1_alphas.float(), g2=qc.g2_alphas.float(),
                    a1g=float(qc.a1_gscale.reshape(-1)[0]), a2g=float(qc.a2_gscale.reshape(-1)[0]),
                    **extra)
    if w13.dtype == torch.int32:
        raise NotImplementedError(
            "routed expert dtype torch.int32 (Marlin-repacked MXFP4) has no "
            "_mtp_raw_mxfp4 snapshot; cannot dequantize for functional replay")
    if w13.dtype == torch.uint8:
        s13 = getattr(experts, "w13_weight_scale", None)
        s2 = getattr(experts, "w2_weight_scale", None)
        _validate_mxfp4_tensors(w13, s13, w2, s2, non_gated=non_gated)
        return dict(kind="mxfp4", w13=w13, w13_s=s13, w2=w2, w2_s=s2, **extra)
    if w13.dtype.is_floating_point and w13.element_size() >= 2:
        if (w13.dim() != 3 or w2.dim() != 3 or w13.shape[0] != w2.shape[0]
                or w13.shape[2] != w2.shape[1]
                or w13.shape[1] != (w2.shape[2] if non_gated else 2 * w2.shape[2])):
            raise ValueError(
                f"float expert shape mismatch for {act}: w13={tuple(w13.shape)}, w2={tuple(w2.shape)}")
        return dict(kind="float", w13=w13, w2=w2, **extra)
    if w13.dtype == torch.float8_e4m3fn:
        s13 = getattr(experts, "w13_weight_scale_inv", None)
        s2 = getattr(experts, "w2_weight_scale_inv", None)
        e, n13, h = w13.shape
        want_n13 = w2.shape[2] if non_gated else 2 * w2.shape[2]
        if w2.shape[0] != e or w2.shape[1] != h or n13 != want_n13:
            raise ValueError(
                f"FP8 expert shape mismatch for {act}: w13={tuple(w13.shape)}, w2={tuple(w2.shape)}")
        shape13 = (e, n13 // 128, h // 128)
        shape2 = (e, w2.shape[1] // 128, w2.shape[2] // 128)
        if s13 is None or tuple(s13.shape) != shape13 or s13.dtype != torch.float32:
            from suffix_hybrid.kernels import fp8_moe
            info, sc = fp8_moe.layer_info(experts, {})
            if sc is None or sc[0] is None or sc[1] is None:
                raise NotImplementedError(f"FP8 expert scales unresolvable: {info.get('scales')}")
            s13, s2 = sc
        if tuple(s2.shape) != shape2:
            raise NotImplementedError(f"FP8 w2 scale shape {tuple(s2.shape)} != {shape2}")
        ue8m0 = False
        try:
            from suffix_hybrid.kernels.fp8_moe import e8m0_used
            ue8m0 = e8m0_used()
        except Exception:
            pass
        return dict(kind="fp8", w13=w13, w13_s=s13, w2=w2, w2_s=s2, ue8m0=ue8m0,
                    act_qdq=True, **extra)
    raise NotImplementedError(f"routed expert dtype {w13.dtype} not supported")


# ---------------------------------------------------------------------------
# functional primitives
# ---------------------------------------------------------------------------
def gemma_rms(x, w, eps, groups=1):
    """GemmaRMSNorm (x * rsqrt(mean x^2 + eps) * (1 + w)), per group."""
    shp = x.shape
    xf = x.float().reshape(*shp[:-1], groups, shp[-1] // groups)
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y.reshape(shp) * (1.0 + w.float())).to(x.dtype)


def rms_norm(x, w, eps):
    """Standard RMSNorm: (x * rsqrt(mean(x^2) + eps) * w)."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype)


def rms_norm_residual(x, residual, w, eps):
    """Fused residual add + standard RMSNorm matching vLLM RMSNorm(x, residual)."""
    res_f = x.float() + residual.float()
    res = res_f.to(x.dtype)
    y = res_f * torch.rsqrt(res_f.square().mean(-1, keepdim=True) + eps)
    return (y * w.float()).to(x.dtype), res


def clamped_relu2(x, clamp_scale):
    """relu(clamp_scale * tanh(x.float() / clamp_scale))^2."""
    s = float(clamp_scale)
    c = s * torch.tanh(x.float() / s)
    return F.relu(c).square().to(x.dtype)


def _check_rms_norm(mod, label):
    if mod is None:
        raise ValueError(f"missing RMSNorm {label}")
    if "gemma" in type(mod).__name__.lower():
        raise NotImplementedError(f"{label} uses unsupported norm {type(mod).__name__}")
    w = getattr(mod, "weight", None)
    eps = getattr(mod, "variance_epsilon", None)
    if w is None or w.dim() != 1 or eps is None or float(eps) <= 0:
        raise ValueError(f"{label} ({type(mod).__name__}) is not a valid RMSNorm")
    return float(eps)


def _shard_eagle_inputs(inputs_embeds, hidden_states, tp_rank, tp_size):
    """Slice `[inputs_embeds, hidden_states]` for this TP rank without a full cat."""
    hidden_size = inputs_embeds.shape[-1]
    total_size = 2 * hidden_size
    if total_size % tp_size != 0:
        raise ValueError(f"2 * hidden_size ({total_size}) not divisible by tp_size ({tp_size})")
    shard_size = total_size // tp_size
    start = tp_rank * shard_size
    end = start + shard_size
    if end <= hidden_size:
        return inputs_embeds[..., start:end]
    if start >= hidden_size:
        return hidden_states[..., start - hidden_size:end - hidden_size]
    return torch.cat(
        (inputs_embeds[..., start:], hidden_states[..., :end - hidden_size]), dim=-1)


def rope_neox(x, cos_sin, rotary_dim):
    """x [N, heads, D]; cos_sin [N, rotary_dim] = (cos | sin) halves."""
    half = rotary_dim // 2
    cos, sin = cos_sin[:, None, :half].float(), cos_sin[:, None, half:].float()
    rot, rest = x[..., :rotary_dim].float(), x[..., rotary_dim:]
    x1, x2 = rot[..., :half], rot[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1)
    return torch.cat([out.to(x.dtype), rest], -1)


class WindowAttention:
    """Batched window attention for depth 1 and the draft chain.

    Rows are [B, T] flattened to N = B*T. Depth 1: causal within each
    window. Depth j >= 2 (row p = anchor p): depth-1 keys at rows <= p plus
    this anchor's own chain keys of depths 2..j. Windows are right-padded,
    so causal masking alone keeps padding out of every real row.
    """

    def __init__(self, b, t):
        self.b, self.t, self.kv = b, t, []

    def __call__(self, q, k, v, scale):
        b, t = self.b, self.t
        q = q.reshape(b, t, q.shape[-2], q.shape[-1]).float()
        k = k.reshape(b, t, k.shape[-2], k.shape[-1]).float()
        v = v.reshape(b, t, v.shape[-2], v.shape[-1]).float()
        self.kv.append((k, v))
        rep = q.shape[2] // k.shape[2]
        k1, v1 = (z.repeat_interleave(rep, 2) for z in self.kv[0])
        s = torch.einsum("bqhd,bkhd->bhqk", q, k1) * scale
        causal = torch.ones(t, t, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~causal, float("-inf"))
        extra = [(ki.repeat_interleave(rep, 2), vi.repeat_interleave(rep, 2))
                 for ki, vi in self.kv[1:]]
        if extra:
            se = torch.stack([(q * ki).sum(-1) for ki, _ in extra], -1) * scale
            s = torch.cat([s, se.permute(0, 2, 1, 3)], -1)       # [b,h,q,t+E]
        p = torch.softmax(s, -1)
        o = torch.einsum("bhqk,bkhd->bqhd", p[..., :t], v1)
        for i, (_, vi) in enumerate(extra):
            o = o + p[..., t + i].permute(0, 2, 1)[..., None] * vi
        return o.reshape(b * t, o.shape[2], o.shape[3])


# ---------------------------------------------------------------------------
# vocab-parallel head
# ---------------------------------------------------------------------------
def _vocab_range(head, group):
    si = getattr(head, "shard_indices", None)
    if si is not None:
        return int(si.org_vocab_start_index), int(si.org_vocab_end_index)
    n = int(getattr(head, "num_embeddings_per_partition", head.weight.shape[0]))
    r = group.rank_in_group
    return r * n, (r + 1) * n


def vocab_parallel_ce(local, target, start, end, group):
    """CE over a vocab sharded by TP; local [N, V_local] (padding columns
    beyond end - start already -inf), target [N] global ids. Autograd-correct
    across ranks."""
    local = local.float()
    m = local.detach().max(-1, keepdim=True).values
    if group.world_size > 1:
        m = group.all_gather(m.contiguous(), dim=-1).max(-1, keepdim=True).values
    sumexp = reduce_from_tp((local - m).exp().sum(-1), group)
    idx = target - start
    n_org = max(0, end - start)
    hit = (idx >= 0) & (idx < n_org)   # never a padding column
    t = local.gather(-1, idx.clamp(0, max(0, n_org - 1))[:, None]).squeeze(-1)
    t = reduce_from_tp(torch.where(hit, t, torch.zeros_like(t)), group)
    return sumexp.log() + m.squeeze(-1) - t


def vocab_parallel_argmax(local, start, group):
    v, i = local.float().max(-1)
    if group.world_size == 1:
        return i + start
    both = group.all_gather(torch.stack([v, (i + start).float()], -1).contiguous(), dim=-1)
    both = both.view(*v.shape, group.world_size, 2)
    best = both[..., 0].argmax(-1, keepdim=True)
    return both[..., 1].gather(-1, best).squeeze(-1).long()


# ---------------------------------------------------------------------------
# shared functional base + MTP model families
# ---------------------------------------------------------------------------
class _MTPFunctionalBase:
    def __init__(self, model, group=None):
        self.m, self.mp = model, model.model
        self.g = group or SingleGroup()
        self._const = {}
        self.head = model.lm_head
        self.vstart, self.vend = _vocab_range(self.head, self.g)
        self.soft_cap = None

    # frozen small tensors: detached normal-tensor copies (vLLM params may be
    # inference tensors, which autograd refuses to save)
    def c(self, t):
        key = id(t)
        if key not in self._const:
            with torch.inference_mode(False):
                self._const[key] = t.detach().clone()
        return self._const[key]

    def lin(self, layer, x, params):
        lead = x.shape[:-1]
        x = x.reshape(-1, x.shape[-1])
        kind = tp_kind(layer)
        if kind == "col":
            x = copy_to_tp(x, self.g)
        y = FrozenLinear.apply(x, layer)
        lora = getattr(layer, "_mtp_lora", None)
        if lora is not None:
            ab = params.get(lora.name) if params is not None else None
            y = y + (lora.delta(x) if ab is None else lora.delta(x, *ab))
        bias = getattr(layer, "bias", None)
        skip = getattr(layer, "skip_bias_add", False)
        if kind == "row":
            if getattr(layer, "reduce_results", True):
                y = reduce_from_tp(y, self.g)
            if bias is not None and not skip:
                y = y + self.c(bias)
        else:
            if bias is not None and not skip:
                y = y + self.c(bias)
            if kind == "col" and getattr(layer, "gather_output", False):
                y = gather_from_tp(y, self.g)
        return y.reshape(*lead, y.shape[-1])

    def logits_local(self, x):
        # vocab-parallel head = column-parallel over the vocab: the replicated
        # hidden's grad is the SUM of every rank's vocab slice
        y = FrozenLinear.apply(copy_to_tp(x, self.g), self.head)
        if self.soft_cap is not None:
            sc = self.soft_cap
            y = (sc * torch.tanh(y.float() / sc)).to(y.dtype)
        n_org = self.vend - self.vstart
        if y.shape[-1] > n_org:     # vocab padding rows of the shard
            y = torch.cat([y[..., :n_org], torch.full_like(y[..., n_org:], float("-inf"))], -1)
        return y


# ---------------------------------------------------------------------------
# Qwen4Exp MTP (vllm/models/qwen4_exp/nvidia/mtp.py @ v0.30.0)
# ---------------------------------------------------------------------------
class Qwen4ExpFunctional(_MTPFunctionalBase):
    def __init__(self, model, group=None):
        super().__init__(model, group)
        self.eps = float(self.mp.pre_fc_norm_embedding.variance_epsilon)
        layer = self.mp.layers[0]
        self.experts = experts_handle(layer.mlp.experts)

    def hc_combine_and_mix(self, hc, res, block, inj, params):
        n, c, hs = res.shape[0], hc.hc_count, hc.hidden_size
        add = block.float()[:, None, :]
        if inj is not None:
            add = add * (2.0 * torch.sigmoid(inj.float() / c))[:, :, None]
        out = (res.float().view(n, c, hs) + add).to(res.dtype)
        w = self.c(hc.hc_norm.weight)
        y = gemma_rms(out, w.view(-1, hs) if w.numel() == c * hs else w, self.eps)
        y = y.reshape(n, c * hs)
        if hc.use_combine:
            d = self.lin(hc.input_mix_weight_down_block_inject, y, params)
            low, new_inj = d[:, :hc.lora_rank], d[:, hc.lora_rank:hc.lora_rank + c]
        else:
            low, new_inj = self.lin(hc.input_mix_weight_down, y, params), None
        gate = self.lin(hc.input_mix_weight_up, F.silu(low.float() / c).to(y.dtype), params)
        blk = (torch.sigmoid(gate.float()) * y.float()).view(n, c, hs).mean(1)
        return out.reshape(n, c * hs), blk.to(y.dtype), new_inj

    def attention(self, sa, x, pos, attn, params):
        n = x.shape[0]
        nh, nkv, d = sa.num_heads, sa.num_kv_heads, sa.head_dim
        qkv = self.lin(sa.qkv_proj, x, params)
        qg, k, v = qkv.split([2 * nh * d, nkv * d, nkv * d], -1)
        q, gate = qg.reshape(n, nh, 2 * d).chunk(2, -1)
        eps = float(sa.q_norm.variance_epsilon)
        q = gemma_rms(q, self.c(sa.q_norm.weight), eps)
        k = gemma_rms(k.reshape(n, nkv, d), self.c(sa.k_norm.weight), eps)
        re = sa.rotary_emb
        with torch.no_grad():
            cs = re.cos_sin_cache[pos.long()].to(q.device)
        q, k = rope_neox(q, cs, re.rotary_dim), rope_neox(k, cs, re.rotary_dim)
        o = attn(q, k, v.reshape(n, nkv, d), sa.scaling).to(x.dtype)
        o = o.reshape(n, nh * d) * torch.sigmoid(gate.reshape(n, nh * d).float()).to(x.dtype)
        return self.lin(sa.o_proj, o, params)

    def moe(self, mlp, x, params):
        ex = getattr(mlp.experts, "routed_experts", mlp.experts)   # vLLM >= 0.30 MoERunner
        logits = self.lin(mlp.gate, x, params).float()
        tw, ids = torch.softmax(logits, -1).topk(int(ex.top_k), -1)
        if getattr(ex, "renormalize", True):
            tw = tw / tw.sum(-1, keepdim=True)
        emap = getattr(ex, "expert_map", None)
        local = ids if emap is None else emap.to(ids.device)[ids]
        # x and tw are replicated but only this rank's experts see them: both
        # grads are partial sums over the EP/TP ranks
        partial = FrozenExperts.apply(copy_to_tp(x, self.g), copy_to_tp(tw.to(x.dtype), self.g),
                                      local, self.experts)
        full = None
        se = getattr(mlp, "shared_expert", None)
        if se is not None:
            gu = self.lin(se.gate_up_proj, x, params)
            g, u = gu.chunk(2, -1)
            sd = self.lin(se.down_proj, (F.silu(g.float()) * u.float()).to(x.dtype), params)
            gate = torch.sigmoid(self.lin(mlp.shared_expert_gate, x, params).float()).to(x.dtype)
            if tp_kind(se.down_proj) == "row" and not getattr(se.down_proj, "reduce_results", True):
                # vLLM gates the TP-PARTIAL down_proj output: the gate's grad
                # is a partial sum too
                partial = partial + copy_to_tp(gate, self.g) * sd
            else:
                full = gate * sd
        out = reduce_from_tp(partial, self.g)
        return out if full is None else out + full

    def step(self, h, tok, pos, attn, params=None):
        """One MTP forward over N rows -> (logit hidden [N,H], next hidden)."""
        mp = self.mp
        n, c, hs = h.shape[0], mp.hc_count, mp.hidden_size
        with torch.no_grad():
            e = mp.embed_input_ids(tok)
        e = gemma_rms(e, self.c(mp.pre_fc_norm_embedding.weight), self.eps)
        e = self.lin(mp.fc_embedding, e, params)
        hh = gemma_rms(h, self.c(mp.pre_fc_norm_hidden.weight), self.eps).view(n, c, hs)
        hh = self.lin(mp.fc_hidden, hh, params).reshape(n, c * hs)
        layer = mp.layers[0]
        hid, blk, inj = self.hc_combine_and_mix(layer.attn_hyper_connection, hh, e, None, params)
        a = self.attention(layer.self_attn, blk, pos, attn, params)
        hid, blk, inj = self.hc_combine_and_mix(layer.mlp_hyper_connection, hid, a, inj, params)
        mo = self.moe(layer.mlp, blk, params)
        multi, sample, _ = self.hc_combine_and_mix(mp.hyper_connection_mixer, hid, mo, inj, params)
        return sample, multi


# ---------------------------------------------------------------------------
# MistralLarge5 MTP (nemochonk_vllm/model/mtp.py: NemoChonk sequential MTP)
# ---------------------------------------------------------------------------
class MistralLarge5MTPFunctional(_MTPFunctionalBase):
    def __init__(self, model, group=None):
        super().__init__(model, group)
        mp = self.mp
        cfg = getattr(mp, "config", None) or getattr(model, "config", None)
        if cfg is None:
            raise ValueError("MistralLarge5MTP missing config")
        if int(getattr(cfg, "num_residual_streams", 1) or 1) != 1:
            raise NotImplementedError(
                f"MistralLarge5MTP expects num_residual_streams=1, got "
                f"{getattr(cfg, 'num_residual_streams', None)!r}")
        hidden_act = getattr(cfg, "hidden_act", "clamped_relu2")
        if hidden_act not in (None, "clamped_relu2"):
            raise NotImplementedError(f"Unsupported ML5 MTP hidden_act={hidden_act!r}")

        norm_strategy = getattr(cfg, "mtp_norm_strategy", "eagle")
        if norm_strategy not in ("eagle", "megatron"):
            raise NotImplementedError(f"Unsupported ML5 MTP norm_strategy={norm_strategy!r}")
        norm_e = getattr(mp, "norm_e", None)
        norm_h = getattr(mp, "norm_h", None)
        if norm_strategy == "megatron":
            self._norm_e_eps = _check_rms_norm(norm_e, "model.norm_e")
            self._norm_h_eps = _check_rms_norm(norm_h, "model.norm_h")
        else:
            if norm_e is not None or norm_h is not None:
                raise ValueError("mtp_norm_strategy='eagle' expects norm_e=norm_h=None")
            self._norm_e_eps = self._norm_h_eps = None

        self._norm_eps = _check_rms_norm(getattr(mp, "norm", None), "model.norm")
        if not hasattr(mp, "eagle_linear"):
            raise ValueError("MistralLarge5MTP missing model.eagle_linear")
        hidden_size = int(cfg.hidden_size)
        ek, en = in_out(mp.eagle_linear)
        etp = int(getattr(mp.eagle_linear, "tp_size", 1) or 1)
        if ek * etp != 2 * hidden_size or en != hidden_size:
            raise ValueError(
                f"eagle_linear partition ({ek}, {en}) @ tp={etp} incompatible with "
                f"hidden_size={hidden_size}")

        lp = getattr(model, "logits_processor", None)
        if lp is not None and float(getattr(lp, "scale", 1.0)) != 1.0:
            raise NotImplementedError(
                f"Unsupported logits_processor.scale={getattr(lp, 'scale', None)!r}")
        soft_cap = getattr(lp, "soft_cap", None) if lp is not None else None
        if soft_cap is None:
            soft_cap = getattr(cfg, "softmax_tanh_gating", None)
        if soft_cap is not None:
            sc = float(soft_cap)
            if sc < 0:
                raise ValueError(f"Invalid negative soft_cap={sc!r}")
            self.soft_cap = sc if sc > 0 else None

        self.layer_offset = int(mp.layer_offset)
        self.num_layers = int(cfg.num_hidden_layers)
        if self.num_layers < 1:
            raise ValueError(f"MistralLarge5MTP requires >= 1 layer, got {self.num_layers}")
        self.layer_keys = [str(self.layer_offset + i) for i in range(self.num_layers)]
        if len(mp.layers) != self.num_layers or any(k not in mp.layers for k in self.layer_keys):
            raise ValueError(
                f"MistralLarge5MTP layers keys {sorted(mp.layers.keys())} != {self.layer_keys}")

        self._layer_meta = {}
        for key in self.layer_keys:
            layer = mp.layers[key]
            in_eps = _check_rms_norm(getattr(layer, "input_layernorm", None),
                                     f"layers.{key}.input_layernorm")
            post_eps = _check_rms_norm(getattr(layer, "post_attention_layernorm", None),
                                       f"layers.{key}.post_attention_layernorm")
            sa = layer.self_attn
            if getattr(sa, "rotary_emb", None) is not None:
                raise NotImplementedError(f"layers.{key}.self_attn has rotary_emb (expected NoPE)")
            if getattr(sa, "q_norm", None) is not None or getattr(sa, "k_norm", None) is not None:
                raise NotImplementedError(f"layers.{key}.self_attn has q_norm/k_norm (unsupported)")
            nh, nkv, hd = int(sa.num_heads), int(sa.num_kv_heads), int(sa.head_dim)
            vhd = int(getattr(sa, "v_head_dim", hd))
            if nh % nkv != 0:
                raise ValueError(f"layers.{key}.self_attn num_heads={nh} not divisible by {nkv}")
            _, qkv_n = in_out(sa.qkv_proj)
            if nh * hd + nkv * hd + nkv * vhd != qkv_n:
                raise ValueError(
                    f"layers.{key}.self_attn qkv_proj out={qkv_n} != "
                    f"{nh * hd} + {nkv * hd} + {nkv * vhd}")

            mlp = layer.mlp
            if hasattr(mlp, "experts"):
                if getattr(mlp, "shortcut_wide_residual", None) is not None:
                    raise NotImplementedError(
                        f"layers.{key}.mlp has shortcut_wide_residual (unsupported in MTP)")
                has_shortcut = bool(getattr(layer, "has_shortcut", False))
                shortcut_norm = getattr(mlp, "shortcut_norm", None)
                if has_shortcut:
                    shortcut_eps = _check_rms_norm(shortcut_norm, f"layers.{key}.mlp.shortcut_norm")
                else:
                    if shortcut_norm is not None:
                        raise ValueError(
                            f"layers.{key} has_shortcut=False but mlp.shortcut_norm is set")
                    shortcut_eps = None
                routed_norm_eps = _check_rms_norm(
                    getattr(mlp, "routed_expert_norm", None),
                    f"layers.{key}.mlp.routed_expert_norm")
                se = mlp.shared_experts
                if float(se.clamp_scale) <= 0:
                    raise ValueError(f"layers.{key}.mlp.shared_experts invalid clamp_scale={se.clamp_scale!r}")
                if not getattr(se.w2, "reduce_results", True):
                    raise NotImplementedError(
                        f"layers.{key}.mlp.shared_experts.w2 reduce_results=False not supported")
                ex = getattr(mlp.experts, "routed_experts", mlp.experts)
                crf = getattr(ex, "custom_routing_function", None)
                if crf is None:
                    crf = getattr(getattr(ex, "router", None), "custom_routing_function", None)
                crf_kw = crf.keywords if isinstance(crf, functools.partial) else {}
                scoring_func = getattr(ex, "scoring_func", getattr(cfg, "scoring_func", "sigmoid"))
                routed_scale = float(crf_kw.get(
                    "routed_scale",
                    getattr(ex, "routed_scaling_factor", getattr(cfg, "routed_scaling_factor", 1.0))))
                bias_space = crf_kw.get("bias_space", getattr(cfg, "router_bias_space", "logit"))
                renormalize = bool(getattr(ex, "renormalize", getattr(cfg, "norm_topk_prob", True)))
                if scoring_func not in ("sigmoid", "softmax"):
                    raise NotImplementedError(
                        f"layers.{key}.mlp unsupported scoring_func={scoring_func!r}")
                if bias_space not in ("logit", "score"):
                    raise NotImplementedError(
                        f"layers.{key}.mlp unsupported router_bias_space={bias_space!r}")
                if scoring_func == "sigmoid" and not renormalize:
                    raise NotImplementedError(
                        f"layers.{key}.mlp sigmoid routing requires renormalize=True")
                if (scoring_func == "softmax"
                        and getattr(mlp, "router_biases", None) is not None
                        and bias_space != "score"):
                    raise ValueError(
                        f"layers.{key}.mlp softmax routing with router_biases requires bias_space='score'")
                clamp_scale = float(getattr(cfg, "activation_tanh_clamp_scale", se.clamp_scale))
                handle = experts_handle(mlp.experts, activation="clamped_relu2_no_mul",
                                        limit=clamp_scale)
                self._layer_meta[key] = dict(
                    in_eps=in_eps, post_eps=post_eps, is_moe=True, has_shortcut=has_shortcut,
                    shortcut_eps=shortcut_eps, routed_norm_eps=routed_norm_eps,
                    scoring_func=scoring_func, routed_scale=routed_scale,
                    bias_space=bias_space, renormalize=renormalize, experts=handle)
            elif hasattr(mlp, "w1") and hasattr(mlp, "w2") and hasattr(mlp, "clamp_scale"):
                if float(mlp.clamp_scale) <= 0:
                    raise ValueError(f"layers.{key}.mlp invalid clamp_scale={mlp.clamp_scale!r}")
                if not getattr(mlp.w2, "reduce_results", True):
                    raise NotImplementedError(
                        f"layers.{key}.mlp.w2 reduce_results=False not supported")
                self._layer_meta[key] = dict(
                    in_eps=in_eps, post_eps=post_eps, is_moe=False, has_shortcut=False)
            else:
                raise NotImplementedError(
                    f"layers.{key}.mlp ({type(mlp).__name__}) not supported by MistralLarge5MTPFunctional")

    @staticmethod
    def _layer_attn(attn, idx):
        cache = getattr(attn, "_per_layer", None)
        if cache is None:
            cache = {}
            attn._per_layer = cache
        if idx not in cache:
            cache[idx] = WindowAttention(attn.b, attn.t)
        return cache[idx]

    def attention(self, sa, x, attn, params):
        n = x.shape[0]
        nh, nkv, hd = int(sa.num_heads), int(sa.num_kv_heads), int(sa.head_dim)
        vhd = int(getattr(sa, "v_head_dim", hd))
        qkv = self.lin(sa.qkv_proj, x, params)
        q, k, v = qkv.split([nh * hd, nkv * hd, nkv * vhd], dim=-1)
        o = attn(q.reshape(n, nh, hd), k.reshape(n, nkv, hd), v.reshape(n, nkv, vhd),
                 float(sa.scaling)).to(x.dtype)
        return self.lin(sa.o_proj, o.reshape(n, nh * vhd), params)

    def dense_mlp(self, mlp, x, params):
        h = self.lin(mlp.w1, x, params)
        h = clamped_relu2(h, mlp.clamp_scale)
        return self.lin(mlp.w2, h, params)

    def moe(self, mlp, meta, ffn_input, routed_in, params):
        ex = getattr(mlp.experts, "routed_experts", mlp.experts)
        gate_w = dense_weight(mlp.gate, routed_in.shape[-1])
        if gate_w is not None and (
                gate_w.dtype == torch.float32
                or getattr(mlp.gate, "force_fp32_compute", False)
                or getattr(mlp.gate, "out_dtype", None) == torch.float32):
            bias = getattr(mlp.gate, "bias", None)
            logits = F.linear(
                routed_in.float(),
                self.c(gate_w).float(),
                None if bias is None else self.c(bias).float(),
            )
            lora = getattr(mlp.gate, "_mtp_lora", None)
            if lora is not None:
                ab = params.get(lora.name) if params is not None else None
                logits = logits + (
                    lora.delta(routed_in) if ab is None else lora.delta(routed_in, *ab)).float()
        else:
            logits = self.lin(mlp.gate, routed_in, params).float()
        scores = (torch.sigmoid(logits) if meta["scoring_func"] == "sigmoid"
                  else torch.softmax(logits, dim=-1))
        rb = getattr(mlp, "router_biases", None)
        if rb is not None:
            bf = self.c(rb).float()
            keys = (logits + bf) if meta["bias_space"] == "logit" else (scores + bf)
        else:
            keys = scores
        ids = torch.topk(keys.detach(), k=int(ex.top_k), dim=-1).indices
        tw = scores.gather(-1, ids)
        if meta["renormalize"]:
            tw = tw / tw.sum(dim=-1, keepdim=True)
        tw = tw * meta["routed_scale"]

        latent = self.lin(mlp.routed_expert_down_proj, routed_in, params)
        emap = getattr(ex, "expert_map", None)
        local = ids if emap is None else emap.to(ids.device)[ids]
        partial = FrozenExperts.apply(
            copy_to_tp(latent, self.g), copy_to_tp(tw, self.g), local, meta["experts"])
        routed_out = reduce_from_tp(partial, self.g)
        routed_out = rms_norm(
            routed_out, self.c(mlp.routed_expert_norm.weight), meta["routed_norm_eps"])
        routed_out = self.lin(mlp.routed_expert_up_proj, routed_out, params)
        shared_out = self.dense_mlp(mlp.shared_experts, ffn_input, params)
        return routed_out + shared_out

    def _layer(self, layer, key, hidden_states, residual, attn, params):
        meta = self._layer_meta[key]
        if residual is None:
            residual = hidden_states
            normed_attn = rms_norm(
                hidden_states, self.c(layer.input_layernorm.weight), meta["in_eps"])
        else:
            normed_attn, residual = rms_norm_residual(
                hidden_states, residual, self.c(layer.input_layernorm.weight), meta["in_eps"])
        shortcut_in = residual if meta["has_shortcut"] else None
        attn_out = self.attention(layer.self_attn, normed_attn, attn, params)
        normed_ffn, residual = rms_norm_residual(
            attn_out, residual, self.c(layer.post_attention_layernorm.weight), meta["post_eps"])
        if meta["is_moe"]:
            mlp = layer.mlp
            if meta["has_shortcut"]:
                routed_in = rms_norm(
                    shortcut_in, self.c(mlp.shortcut_norm.weight), meta["shortcut_eps"])
            else:
                routed_in = normed_ffn
            ffn_out = self.moe(mlp, meta, normed_ffn, routed_in, params)
        else:
            ffn_out = self.dense_mlp(layer.mlp, normed_ffn, params)
        return ffn_out, residual

    def step(self, h, tok, pos, attn, params=None):
        """One MTP forward over N rows -> (logit hidden [N,H], next hidden [N,H])."""
        del pos   # SparseMQA is NoPE
        mp = self.mp
        with torch.no_grad():
            e = mp.embed_input_ids(tok)
        if mp.norm_e is not None:
            e = rms_norm(e, self.c(mp.norm_e.weight), self._norm_e_eps)
            h = rms_norm(h, self.c(mp.norm_h.weight), self._norm_h_eps)
        if tp_kind(mp.eagle_linear) == "row":
            tp_rank = int(getattr(mp.eagle_linear, "tp_rank", self.g.rank_in_group))
            tp_size = int(getattr(mp.eagle_linear, "tp_size", self.g.world_size))
            proj_in = _shard_eagle_inputs(
                copy_to_tp(e, self.g), copy_to_tp(h, self.g), tp_rank, tp_size)
        else:
            proj_in = torch.cat((e, h), dim=-1)
        x = self.lin(mp.eagle_linear, proj_in, params)
        residual = None
        for idx, key in enumerate(self.layer_keys):
            layer_attn = attn if idx == 0 else self._layer_attn(attn, idx)
            x, residual = self._layer(mp.layers[key], key, x, residual, layer_attn, params)
        if residual is not None:
            x, _ = rms_norm_residual(x, residual, self.c(mp.norm.weight), self._norm_eps)
        else:
            x = rms_norm(x, self.c(mp.norm.weight), self._norm_eps)
        return x, x


def build_functional(model, group=None):
    mp = getattr(model, "model", None)
    if mp is not None and hasattr(mp, "hyper_connection_mixer") and hasattr(mp, "fc_hidden"):
        return Qwen4ExpFunctional(model, group)
    if mp is not None and hasattr(mp, "eagle_linear") and hasattr(mp, "layer_offset"):
        return MistralLarge5MTPFunctional(model, group)
    raise NotImplementedError(
        f"MTP functional replay not implemented for {type(model).__name__} "
        "(GLM-5.3 = DeepseekV32MTP: MLA + DSA, phase 2)")


# ---------------------------------------------------------------------------
# windows -> batch, forward passes
# ---------------------------------------------------------------------------
def collate(windows, device, dtype):
    """list of dict(h [L,Hd], tok [L], pos [L], anchor [L] bool) -> padded
    batch dict with lens [B]."""
    b, t = len(windows), max(int(w["tok"].shape[0]) for w in windows)
    hd = windows[0]["h"].shape[-1]
    h = torch.zeros(b, t, hd, dtype=dtype)
    tok = torch.zeros(b, t, dtype=torch.long)
    pos = torch.zeros(b, t, dtype=torch.long)
    anchor = torch.zeros(b, t, dtype=torch.bool)
    lens = torch.zeros(b, dtype=torch.long)
    for i, w in enumerate(windows):
        n = int(w["tok"].shape[0])
        h[i, :n] = w["h"].to(dtype)
        tok[i, :n] = w["tok"].long()
        pos[i, :n] = w["pos"].long()
        pos[i, n:] = pos[i, n - 1] + 1 + torch.arange(t - n)  # monotone padding
        anchor[i, :n] = w["anchor"]
        lens[i] = n
    return {k: v.to(device) for k, v in dict(h=h, tok=tok, pos=pos, anchor=anchor,
                                             lens=lens).items()}


def _shift(x, j):
    """x[:, p + j] at column p (zero padded)."""
    if j == 0:
        return x
    return torch.cat([x[:, j:], torch.zeros_like(x[:, :j])], 1)


def depth1_loss(fam, batch, params):
    """Teacher-forced MTP CE: input (h_p, x_{p+1}) -> label x_{p+2}."""
    b, t = batch["tok"].shape
    attn = WindowAttention(b, t)
    col = torch.arange(t, device=batch["tok"].device)[None]
    mask = batch["anchor"] & (col + 2 < batch["lens"][:, None])
    n = int(mask.sum())
    if n == 0:   # identical on every TP rank (same broadcast batch)
        return torch.zeros((), device=mask.device), 0
    sample, _ = fam.step(batch["h"].reshape(b * t, -1), _shift(batch["tok"], 1).reshape(-1),
                         batch["pos"].reshape(-1), attn, params)
    m = mask.reshape(-1)
    ce = vocab_parallel_ce(fam.logits_local(sample[m]), _shift(batch["tok"], 2).reshape(-1)[m],
                           fam.vstart, fam.vend, fam.g)
    return ce.mean(), n


@torch.no_grad()
def chain_replay(fam, batch, params, k):
    """Greedy draft chain replay. Returns dict(correct [k,B,T] bool,
    full [B,T] bool = anchors with labels for all k depths, pred1 [B,T])."""
    b, t = batch["tok"].shape
    attn = WindowAttention(b, t)
    col = torch.arange(t, device=batch["tok"].device)[None]
    h = batch["h"].reshape(b * t, -1)
    correct, pred1 = [], None
    for j in range(1, k + 1):
        sample, h = fam.step(h, _shift(batch["tok"], j).reshape(-1),
                             (batch["pos"] + (j - 1)).reshape(-1), attn, params)
        pred = vocab_parallel_argmax(fam.logits_local(sample), fam.vstart, fam.g).view(b, t)
        pred1 = pred if pred1 is None else pred1
        correct.append(pred == _shift(batch["tok"], j + 1))
    full = batch["anchor"] & (col + k + 1 < batch["lens"][:, None])
    return dict(correct=torch.stack(correct), full=full, pred1=pred1)


# ---------------------------------------------------------------------------
# trainer (candidate adapter only)
# ---------------------------------------------------------------------------
class Trainer:
    """AdamW over fp32 master copies of every adapter's (A, B); micro-steps
    accumulate `accum` backward passes per optimizer step; the micro-batch
    (windows per micro-step) adapts to hit `target_ms`."""

    def __init__(self, fam, loras, lr=1e-4, wd=0.0, accum=4, target_ms=50.0,
                 max_windows=8, offload=False, clip=1.0):
        self.fam, self.loras = fam, loras
        self.accum, self.target_ms, self.max_windows, self.clip = accum, target_ms, max_windows, clip
        with torch.inference_mode(False):
            self.params = {n: (l.A.detach().float().clone().requires_grad_(True),
                               l.B.detach().float().clone().requires_grad_(True))
                           for n, l in loras.items()}
        flat = [p for ab in self.params.values() for p in ab]
        self.opt = torch.optim.AdamW(flat, lr=lr, weight_decay=wd)
        self.offload = offload   # ponytail: states stay on the adapter device;
        # host offload only pays off for large ranks (tiny at r=16), add if needed
        self.micro, self.steps, self.windows_per_micro = 0, 0, 1
        self.skip_nan, self.consec_nan = 0, 0
        self._nan_logged = False
        self.ms_per_window = None
        self.loss_ewma = None

    def serving_params(self):
        """Candidate (A, B) cast to each live adapter's dtype (what a
        promotion would copy)."""
        return {n: (a.detach().to(self.loras[n].A.dtype), b.detach().to(self.loras[n].B.dtype))
                for n, (a, b) in self.params.items()}

    def _all_ranks_ok(self, local_ok: bool, device) -> bool:
        if self.fam.g.world_size <= 1:
            return local_ok
        flag = torch.tensor([0.0 if local_ok else 1.0], device=device)
        return float(self.fam.g.all_reduce(flag)[0]) == 0.0

    def micro_step(self, batch):
        t0 = time.perf_counter()
        dev = batch["tok"].device
        with torch.inference_mode(False), torch.enable_grad():
            loss, n = depth1_loss(self.fam, batch, self.params)
            loss_ok = self._all_ranks_ok(bool(torch.isfinite(loss).all()), dev)
            if not loss_ok:
                self.skip_nan += 1
                self.consec_nan += 1
                self.opt.zero_grad(set_to_none=True)
                if not self._nan_logged and self.fam.g.rank_in_group == 0:
                    self._nan_logged = True
                    print(f"[suffix mtp-tune] non-finite loss skipped "
                          f"(step={self.steps} micro={self.micro} lv={float(loss.detach())})",
                          file=sys.stderr, flush=True)
                return float("nan"), (time.perf_counter() - t0) * 1e3
            if n:
                (loss / self.accum).backward()
        self.micro += 1
        if self.micro % self.accum == 0:
            allreduce_lora_grads(self.loras, self.params, self.fam.g)
            bad = [
                f"{name}.{fac}"
                for name, (a, b) in self.params.items()
                for fac, p in (("A", a), ("B", b))
                if p.grad is not None and not bool(torch.isfinite(p.grad).all())
            ]
            grads_ok = self._all_ranks_ok(not bad, dev)
            if not grads_ok:
                self.skip_nan += 1
                self.consec_nan += 1
                if not self._nan_logged:
                    self._nan_logged = True
                    print(f"[suffix mtp-tune] non-finite grad skipped on rank "
                          f"{self.fam.g.rank_in_group} (step={self.steps} bad={bad[:6]})",
                          file=sys.stderr, flush=True)
                self.opt.zero_grad(set_to_none=True)
                return float("nan"), (time.perf_counter() - t0) * 1e3
            flat = [p for ab in self.params.values() for p in ab]
            torch.nn.utils.clip_grad_norm_(flat, self.clip)
            self.opt.step()
            self.opt.zero_grad(set_to_none=True)
            self.steps += 1
            self.consec_nan = 0
        lv = float(loss.detach())
        if math.isfinite(lv):
            self.loss_ewma = lv if self.loss_ewma is None else 0.9 * self.loss_ewma + 0.1 * lv
        return lv, (time.perf_counter() - t0) * 1e3

    def adapt(self, ms, n_windows):
        per = ms / max(n_windows, 1)
        self.ms_per_window = per if self.ms_per_window is None else 0.8 * self.ms_per_window + 0.2 * per
        self.windows_per_micro = max(1, min(self.max_windows,
                                            int(math.floor(self.target_ms / self.ms_per_window))))
