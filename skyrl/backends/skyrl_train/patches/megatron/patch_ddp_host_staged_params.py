"""Stage a DDP buffer's parameters on the host while megatron-core builds it, so they are never on the device twice.
Upstream copies the same bytes into ``param_data``: values, layout and dtype are unchanged."""

import functools

import torch
from loguru import logger

_APPLIED = False


def _stageable(param) -> bool:
    # Plain tensors only: quantized (TE float8/NVFP4) and grouped tensors remap their storage in place.
    return param.is_cuda and type(param.data) is torch.Tensor and param.data._base is None


def apply_ddp_host_staged_params_patch() -> None:
    global _APPLIED
    if _APPLIED:
        return
    from megatron.core.distributed import param_and_grad_buffer as pgb

    original = pgb._ParamAndGradBuffer.__init__

    @functools.wraps(original)
    def __init__(self, ddp_config, param_dtype, grad_dtype, params_with_names, *args, **kwargs):
        staged = []
        if ddp_config.use_distributed_optimizer:
            for param, _ in params_with_names:
                if _stageable(param):
                    staged.append((param, param.device))
            if staged:
                for param, _ in staged:
                    param.data = param.data.to("cpu")
                # The staged blocks go back to the driver, so param_data and grad_data can take their place.
                torch.cuda.empty_cache()
        try:
            original(self, ddp_config, param_dtype, grad_dtype, params_with_names, *args, **kwargs)
        finally:
            for param, device in staged:
                if not param.is_cuda:
                    param.data = param.data.to(device)
        if staged:
            nbytes = sum(p.numel() * p.element_size() for p, _ in staged)
            logger.info(f"DDP buffer built from host-staged parameters: {len(staged)} tensors, {nbytes / 2**30:.2f} GiB")

    pgb._ParamAndGradBuffer.__init__ = __init__
    _APPLIED = True
