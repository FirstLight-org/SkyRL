"""DDP buffers from host-staged parameters: same values, no second device copy. Needs one CUDA device."""

import os

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")


@pytest.fixture(scope="module")
def one_rank():
    import megatron.core.parallel_state as mpu

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 2000))
    torch.cuda.set_device(0)
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl", rank=0, world_size=1)
    mpu.initialize_model_parallel(1, 1)
    yield
    mpu.destroy_model_parallel()
    torch.distributed.destroy_process_group()


def _build(seed):
    from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
    from megatron.core.transformer import TransformerConfig

    torch.manual_seed(seed)
    # Two 1 GiB BF16 weights and a small FP32 one, so the buffer holds 2 GiB of parameters.
    module = torch.nn.Sequential(
        torch.nn.Linear(16384, 32768, bias=False), torch.nn.Linear(32768, 16384, bias=False)
    ).to(device="cuda", dtype=torch.bfloat16)
    module.register_parameter("scale", torch.nn.Parameter(torch.randn(4096, device="cuda")))
    reference = [p.detach().cpu().clone() for p in module.parameters()]
    config = TransformerConfig(num_layers=1, hidden_size=64, num_attention_heads=1, bf16=True)
    ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=True, grad_reduce_in_fp32=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    ddp = DistributedDataParallel(config, ddp_config, module)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    return ddp, module, reference, peak


def test_same_values_and_no_second_copy(one_rank):
    from skyrl.backends.skyrl_train.patches.megatron import patch_ddp_host_staged_params as patch

    if patch._APPLIED:
        pytest.skip("compares against unpatched megatron-core: run this file in its own process")
    ddp, module, reference, stock_peak = _build(0)
    stock = [p.detach().cpu().clone() for p in module.parameters()]
    del ddp, module
    torch.cuda.empty_cache()

    patch.apply_ddp_host_staged_params_patch()
    ddp, module, reference_patched, staged_peak = _build(0)
    params = list(module.parameters())
    assert all(p.is_cuda for p in params)
    for p, ref, ref_patched, s in zip(params, reference, reference_patched, stock, strict=True):
        assert torch.equal(ref, ref_patched)
        assert torch.equal(p.detach().cpu(), ref) and torch.equal(s, ref)
        assert p.main_grad.dtype == torch.float32 and p.main_grad.shape == p.shape
    # Every parameter lives in the buffer's param_data, as upstream lays it out.
    storages = {b.param_data.untyped_storage().data_ptr() for b in ddp.buffers}
    for p in params:
        assert p.data.untyped_storage().data_ptr() in storages

    param_bytes = sum(r.numel() * r.element_size() for r in reference)
    assert stock_peak - staged_peak >= 0.9 * param_bytes, (stock_peak, staged_peak, param_bytes)
