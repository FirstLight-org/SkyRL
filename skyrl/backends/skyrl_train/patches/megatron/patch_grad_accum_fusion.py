"""megatron-core's ``gradient_accumulation_fusion`` without apex: ``fused_weight_gradient_mlp_cuda``'s entry points on
``aten.addmm.dtype_out`` (FP32 accumulation into ``main_grad``). A real apex is left in place."""

import sys
import types

import torch
from loguru import logger

_APPLIED = False


def wgrad_gemm_accum_fp32(input: torch.Tensor, d_output: torch.Tensor, main_grad: torch.Tensor) -> None:
    """``main_grad += d_output^T @ input`` (``input [T, in]``, ``d_output [T, out]``, FP32 ``main_grad [out, in]``)."""
    torch.ops.aten.addmm.dtype_out(main_grad, d_output.t(), input, torch.float32, out=main_grad)


def wgrad_gemm_accum_fp16(input: torch.Tensor, d_output: torch.Tensor, main_grad: torch.Tensor) -> None:
    """``main_grad += d_output^T @ input`` for a BF16 / FP16 ``main_grad``."""
    main_grad.addmm_(d_output.t(), input)


def apply_grad_accum_fusion_patch() -> None:
    global _APPLIED
    if _APPLIED:
        return
    _APPLIED = True
    from megatron.core.tensor_parallel import layers

    if layers._grad_accum_fusion_available:
        return
    shim = types.ModuleType("fused_weight_gradient_mlp_cuda")
    shim.__doc__ = __doc__
    shim.wgrad_gemm_accum_fp32 = wgrad_gemm_accum_fp32
    shim.wgrad_gemm_accum_fp16 = wgrad_gemm_accum_fp16
    sys.modules.setdefault("fused_weight_gradient_mlp_cuda", shim)
    layers.fused_weight_gradient_mlp_cuda = sys.modules["fused_weight_gradient_mlp_cuda"]
    layers._grad_accum_fusion_available = True
    logger.info("gradient_accumulation_fusion: apex not found; megatron-core linears accumulate with aten.addmm (FP32)")
