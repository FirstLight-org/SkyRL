"""``patch_grad_accum_fusion``: without apex, megatron-core's linears get ``fused_weight_gradient_mlp_cuda``'s two entry
points on ``aten.addmm.dtype_out`` (FP32 accumulation into ``main_grad``); a present apex is left alone."""

import sys

import pytest
import torch

from skyrl.backends.skyrl_train.patches.megatron import patch_grad_accum_fusion as gaf


@pytest.fixture
def fresh(monkeypatch):
    from megatron.core.tensor_parallel import layers

    monkeypatch.setattr(gaf, "_APPLIED", False)
    monkeypatch.setattr(layers, "_grad_accum_fusion_available", False)
    monkeypatch.delitem(sys.modules, "fused_weight_gradient_mlp_cuda", raising=False)
    if hasattr(layers, "fused_weight_gradient_mlp_cuda"):
        monkeypatch.setattr(layers, "fused_weight_gradient_mlp_cuda", None)
    return layers


def test_installs_the_shim_without_apex(fresh):
    gaf.apply_grad_accum_fusion_patch()
    assert fresh._grad_accum_fusion_available
    shim = fresh.fused_weight_gradient_mlp_cuda
    assert shim is sys.modules["fused_weight_gradient_mlp_cuda"]
    assert shim.wgrad_gemm_accum_fp32 is gaf.wgrad_gemm_accum_fp32
    assert shim.wgrad_gemm_accum_fp16 is gaf.wgrad_gemm_accum_fp16


def test_leaves_apex_in_place(fresh, monkeypatch):
    monkeypatch.setattr(fresh, "_grad_accum_fusion_available", True)
    gaf.apply_grad_accum_fusion_patch()
    assert "fused_weight_gradient_mlp_cuda" not in sys.modules


@pytest.mark.skipif(not torch.cuda.is_available(), reason="aten.addmm.dtype_out is a CUDA kernel")
def test_fp32_accumulation_into_main_grad():
    torch.manual_seed(0)
    x = torch.randn(64, 32, device="cuda").bfloat16()
    dy = torch.randn(64, 16, device="cuda").bfloat16()
    main_grad = torch.randn(16, 32, device="cuda")
    want = main_grad.double() + dy.double().t() @ x.double()
    gaf.wgrad_gemm_accum_fp32(x, dy, main_grad)
    assert main_grad.dtype == torch.float32
    assert torch.allclose(main_grad.double(), want, rtol=1e-5, atol=1e-5)
    g16 = torch.zeros(16, 32, device="cuda").bfloat16()
    gaf.wgrad_gemm_accum_fp16(x, dy, g16)
    assert torch.allclose(g16.double(), dy.double().t() @ x.double(), rtol=2e-2, atol=2e-2)
