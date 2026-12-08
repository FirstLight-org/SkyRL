"""Keep the load-time device tensors that vLLM's DeepSeek-V4.1 weight reload and decode graphs read valid across a
level-2 sleep. TODO: remove once vLLM keeps them on the host or rebuilds them on wake."""

from typing import Any

_PATCHED = False


def apply_mega_attn_host_perm_patch() -> bool:
    """Make the mega attention's ``wq_b`` / ``wo_a`` loaders permute by a host copy of ``perm``; True if installed."""
    global _PATCHED
    if _PATCHED:
        return False
    try:
        from vllm.models.deepseek_v41.nvidia import flash_mla_mega_attn
    except ImportError:
        return False
    device_perm_on_load = flash_mla_mega_attn.permute_on_load

    def permute_on_load(param, perm, dim: int) -> None:
        device_perm_on_load(param, perm.to("cpu", copy=True), dim)

    # The layer's __init__ looks the name up in its own module at call time.
    flash_mla_mega_attn.permute_on_load = permute_on_load
    _PATCHED = True
    return True


def clear_moe_permute_index_caches(model: Any) -> int:
    """Empty the MXFP4 permute-index caches, which hold garbage after a level-2 sleep; returns the caches cleared."""
    modules = getattr(model, "modules", None)
    if modules is None:
        return 0
    cleared = 0
    for module in modules():
        cache = getattr(getattr(module, "quant_method", None), "_cache_permute_indices", None)
        if isinstance(cache, dict) and cache:
            cache.clear()
            cleared += 1
    return cleared


#: Per-expert constants a MoE experts kernel object makes on the device in its ``__init__``.
MOE_KERNEL_CONSTANTS = ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")
_RECORDED = "_skyrl_graph_constants"


def _moe_experts(model: Any):
    """Each ``(quant_method, experts)`` under ``model`` whose experts kernel object has per-expert constants."""
    modules = getattr(model, "modules", None)
    if modules is None:
        return
    for module in modules():
        quant_method = getattr(module, "quant_method", None)
        impl = getattr(getattr(quant_method, "moe_kernel", None), "impl", None)
        experts = getattr(impl, "fused_experts", None)
        if experts is not None and any(hasattr(experts, attr) for attr in MOE_KERNEL_CONSTANTS):
            yield quant_method, experts


def record_moe_kernel_constants(model: Any) -> int:
    """Record, once per quant method, the load-time kernel constants the startup decode graphs read. Call before
    every weight sync; returns the quant methods recorded."""
    recorded = 0
    for quant_method, experts in _moe_experts(model):
        if not hasattr(quant_method, _RECORDED):
            setattr(
                quant_method,
                _RECORDED,
                {attr: getattr(experts, attr) for attr in MOE_KERNEL_CONSTANTS if hasattr(experts, attr)},
            )
            recorded += 1
    return recorded


def rebuild_moe_kernels_over_layer_params(model: Any) -> int:
    """Rebuild each MoE kernel over the layer's restored params, so no reload copy outlives the sleep pool. Call after
    the layerwise finalize and before ``rebind_moe_kernel_constants``; returns the layers rebuilt."""
    modules = getattr(model, "modules", None)
    if modules is None:
        return 0
    rebuilt = 0
    for module in modules():
        quant_method = getattr(module, "quant_method", None)
        build = getattr(quant_method, "_build_moe_kernel", None)
        if build is None or getattr(quant_method, "moe_kernel", None) is None:
            continue
        build(module)
        rebuilt += 1
    return rebuilt


def _layout(tensor: Any) -> Any:
    return None if tensor is None else (tuple(tensor.shape), tensor.dtype, tensor.device)


def rebind_moe_kernel_constants(model: Any) -> int:
    """Copy each rebuilt kernel's constants into the recorded tensors and point it at them, so graphs and eager read
    one tensor. Raises if they differ in presence, shape, dtype or device; returns the tensors rebound."""
    import torch

    rebound = 0
    with torch.no_grad():
        for quant_method, experts in _moe_experts(model):
            recorded = getattr(quant_method, _RECORDED, None)
            if recorded is None:
                raise RuntimeError(
                    f"{type(quant_method).__name__}: MoE kernel constants rebound without a record before the reload"
                )
            present = {attr for attr in MOE_KERNEL_CONSTANTS if hasattr(experts, attr)}
            if present != set(recorded):
                raise RuntimeError(
                    f"{type(experts).__name__}: per-expert constants {sorted(present)} after the reload, "
                    f"{sorted(recorded)} at load"
                )
            for attr, captured in recorded.items():
                fresh = getattr(experts, attr)
                if captured is None and fresh is None:
                    continue
                if _layout(captured) != _layout(fresh):
                    raise RuntimeError(
                        f"{type(experts).__name__}.{attr}: {_layout(fresh)} after the reload, {_layout(captured)} at load"
                    )
                if fresh is not captured:
                    captured.copy_(fresh)
                    setattr(experts, attr, captured)
                rebound += 1
    return rebound
