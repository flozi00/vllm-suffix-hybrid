"""Fused Triton activation for Mistral Large 5 MoE layers.

The upstream PR implements ``clamped_relu2_no_mul`` with eager PyTorch
(``limit * tanh(x.float() / limit)`` then ``relu(...).square()``). That
allocates an FP32 intermediate the size of the MoE activation buffer on every
layer. The dense FFN already ships a Triton kernel for the same math; this
module applies the same kernel to the MoE activation output in place.
"""

from __future__ import annotations

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _clamped_relu2_moe_kernel(
    x_ptr: tl.tensor,
    out_ptr: tl.tensor,
    num_elements: tl.tensor,
    clamp_scale: tl.tensor,
    inv_clamp_scale: tl.tensor,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    offsets = tl.program_id(0).to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_elements
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + offsets, mask=mask).to(tl.float32)
    clamped = clamp_scale * tldevice.tanh(x * inv_clamp_scale)
    relu = tl.maximum(0.0, clamped, tl.PropagateNan.ALL)
    tl.store(out_ptr + offsets, (relu * relu).to(out_ptr.dtype.element_ty), mask=mask)


def clamped_relu2_no_mul(
    output: torch.Tensor,
    input: torch.Tensor,
    limit: float,
) -> torch.Tensor:
    """Apply ``relu(limit * tanh(x / limit)) ** 2`` into ``output``."""
    if input.numel() == 0:
        return output
    if (
        input.shape != output.shape
        or not input.is_contiguous()
        or not output.is_contiguous()
        or input.dtype != output.dtype
        or input.device != output.device
    ):
        clamped = (limit * torch.tanh(input.float() / limit)).to(input.dtype)
        output.copy_(torch.nn.functional.relu(clamped).square())
        return output
    block_size = 1024
    _clamped_relu2_moe_kernel[(triton.cdiv(input.numel(), block_size),)](
        input,
        output,
        input.numel(),
        float(limit),
        1.0 / float(limit),
        BLOCK_SIZE=block_size,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=4,
    )
    return output
