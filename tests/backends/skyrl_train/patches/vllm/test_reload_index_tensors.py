"""CPU tests for ``patch_reload_index_tensors``.

uv run --isolated --extra fsdp --extra dev pytest -m vllm tests/backends/skyrl_train/patches/vllm/test_reload_index_tensors.py
"""

import inspect
import types

import pytest

pytestmark = pytest.mark.vllm


@pytest.fixture
def patch():
    pytest.importorskip("vllm")
    from skyrl.backends.skyrl_train.patches.vllm import patch_reload_index_tensors

    return patch_reload_index_tensors


def test_mega_attn_loader_gathers_by_a_host_copy_of_the_load_time_perm(monkeypatch, patch):
    import torch
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    mega = pytest.importorskip("vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn")
    from vllm.models.deepseek_v41.common.ops.fused_layout import q_fused_permutation

    monkeypatch.setattr(patch, "_PATCHED", False)
    monkeypatch.setattr(mega, "permute_on_load", mega.permute_on_load)  # restored after the test
    assert patch.apply_mega_attn_host_perm_patch()
    assert not patch.apply_mega_attn_host_perm_patch()  # once per process

    perm = q_fused_permutation(2, 32)
    expected = perm.clone()
    weight = torch.nn.Parameter(torch.zeros(64, 4), requires_grad=False)
    weight.weight_loader = default_weight_loader
    mega.permute_on_load(weight, perm, dim=0)  # as DeepseekV4MegaAttnAttention.__init__ calls it
    perm.zero_()  # a level-2 sleep discards the weights pool the load-time perm lives in
    loaded = torch.arange(256, dtype=torch.float32).view(64, 4)
    weight.weight_loader(weight, loaded)  # a weight sync's reload
    assert torch.equal(weight.data, loaded[expected])


def test_moe_permute_index_caches_are_emptied_before_a_reload(patch):
    import torch

    cache = {("w2", torch.Size([8, 4]), 128, None, None): torch.arange(8)}
    experts = types.SimpleNamespace(quant_method=types.SimpleNamespace(_cache_permute_indices=cache))
    dense = types.SimpleNamespace(quant_method=types.SimpleNamespace())
    model = types.SimpleNamespace(modules=lambda: iter((dense, experts, types.SimpleNamespace())))
    assert patch.clear_moe_permute_index_caches(model) == 1
    assert cache == {}
    assert patch.clear_moe_permute_index_caches(types.SimpleNamespace()) == 0


def test_vllm_mxfp4_method_still_caches_device_permute_indices():
    # The cache the clear empties: if vLLM drops or renames it, this patch is stale.
    mxfp4 = pytest.importorskip("vllm.model_executor.layers.quantization.mxfp4")
    assert "self._cache_permute_indices" in inspect.getsource(mxfp4)


SWIGLU_LIMIT = 10.0


class _Experts:
    """Stands in for ``TrtLlmMxfp4ExpertsModular``: its ``__init__`` makes per-expert constants on the device."""

    def __init__(self, num_experts: int = 4):
        import torch

        self.gemm1_alpha = None
        self.gemm1_beta = None
        self.gemm1_clamp_limit = torch.tensor([SWIGLU_LIMIT] * num_experts, dtype=torch.float32)


class _Mxfp4Method:
    """Stands in for ``Mxfp4MoEMethod``: each kernel build's quant config holds the layer's current scale tensor."""

    def __init__(self):
        self._cache_permute_indices = {}
        self.moe_kernel = None

    def _build_moe_kernel(self, layer):
        self.moe_quant_config = types.SimpleNamespace(w1_scale=layer.w13_weight_scale)
        self.moe_kernel = types.SimpleNamespace(impl=types.SimpleNamespace(fused_experts=_Experts()))


def _model():
    import torch

    method = _Mxfp4Method()
    moe = types.SimpleNamespace(quant_method=method, w13_weight_scale=torch.arange(4.0))
    method._build_moe_kernel(moe)  # the load, inside the sleep pool
    layers = (types.SimpleNamespace(quant_method=types.SimpleNamespace()), moe)
    return types.SimpleNamespace(modules=lambda: iter(layers)), method


def _reload(model):
    """``finalize_layerwise_reload``: rebuild on a materialized copy, then copy it back into the load-time params."""
    for module in model.modules():
        if isinstance(module.quant_method, _Mxfp4Method):
            load_time = module.w13_weight_scale
            module.w13_weight_scale = load_time.clone()  # materialized outside the sleep pool
            module.quant_method._build_moe_kernel(module)
            load_time.copy_(module.w13_weight_scale)
            module.w13_weight_scale = load_time


def _mixin_engine(model, monkeypatch):
    from skyrl.backends.skyrl_train.weight_sync import weight_receivers

    class _VllmEngine:
        def start_weight_update(self):
            pass

        def finish_weight_update(self):
            _reload(self.model)

    class _Engine(weight_receivers.SkyrlReceiveLifecycleMixin, _VllmEngine):
        pass

    monkeypatch.setattr(weight_receivers, "skyrl_before_weight_update", lambda: None)
    monkeypatch.setattr(weight_receivers, "skyrl_after_weight_update", lambda: None)
    engine = _Engine()
    engine.model, engine.device = model, "cpu"
    engine.vllm_config = types.SimpleNamespace(lora_config=None)
    return engine


def _sharded_rdt_engine(model, monkeypatch):
    from vllm.model_executor.model_loader import reload

    from skyrl.backends.skyrl_train.weight_sync.sharded_rdt.sharded_rdt_engine import (
        SkyRLShardedRDTWeightTransferEngine,
    )

    monkeypatch.setattr(reload, "initialize_layerwise_reload", lambda model: None)
    monkeypatch.setattr(reload, "finalize_layerwise_reload", lambda model, model_config: _reload(model))
    engine = SkyRLShardedRDTWeightTransferEngine.__new__(SkyRLShardedRDTWeightTransferEngine)
    engine.model, engine.device, engine.model_config = model, "cpu", None
    engine.drain_pending = lambda: None
    return engine


@pytest.mark.parametrize("make_engine", [_mixin_engine, _sharded_rdt_engine], ids=["nccl_ipc", "sharded_rdt"])
def test_decode_graphs_read_the_rebuilt_moe_kernel_constants_across_level2_sleeps(patch, monkeypatch, make_engine):
    import torch

    model, method = _model()
    engine = make_engine(model, monkeypatch)
    graph_clamp = method.moe_kernel.impl.fused_experts.gemm1_clamp_limit  # the FULL decode graphs captured at startup
    for _ in range(2):
        graph_clamp.zero_()  # a level-2 sleep discards the weights pool the load-time tensor lives in
        engine.start_weight_update()
        engine.finish_weight_update()  # the reload builds a new experts object with fresh constants
        experts = method.moe_kernel.impl.fused_experts
        assert torch.equal(graph_clamp, torch.full((4,), SWIGLU_LIMIT))
        assert experts.gemm1_clamp_limit is graph_clamp  # eager and the graphs read one tensor
        assert experts.gemm1_alpha is None and experts.gemm1_beta is None


@pytest.mark.parametrize("make_engine", [_mixin_engine, _sharded_rdt_engine], ids=["nccl_ipc", "sharded_rdt"])
def test_reloaded_moe_kernel_holds_the_load_time_params_not_the_reload_copies(patch, monkeypatch, make_engine):
    model, method = _model()
    moe = list(model.modules())[1]
    load_time = moe.w13_weight_scale
    engine = make_engine(model, monkeypatch)
    for _ in range(2):
        engine.start_weight_update()
        engine.finish_weight_update()
        assert moe.w13_weight_scale is load_time
        # Nothing holds the reload's copy, so it and its allocator segment are free before the engine sleeps.
        assert method.moe_quant_config.w1_scale is load_time


def test_rebuild_skips_layers_without_a_built_moe_kernel(patch):
    model, _ = _model()
    unbuilt = _Mxfp4Method()  # e.g. a backend whose process_weights_after_loading builds no modular kernel
    layers = (*model.modules(), types.SimpleNamespace(quant_method=unbuilt), types.SimpleNamespace())
    model = types.SimpleNamespace(modules=lambda: iter(layers))
    assert patch.rebuild_moe_kernels_over_layer_params(model) == 1
    assert unbuilt.moe_kernel is None
    assert patch.rebuild_moe_kernels_over_layer_params(types.SimpleNamespace()) == 0


def test_moe_kernel_constants_are_recorded_once_per_quant_method(patch):
    model, method = _model()
    load_time = method.moe_kernel.impl.fused_experts.gemm1_clamp_limit
    assert patch.record_moe_kernel_constants(model) == 1
    _reload(model)
    assert patch.record_moe_kernel_constants(model) == 0  # a sync that failed before its rebind keeps the first record
    assert patch.rebind_moe_kernel_constants(model) == 1
    assert method.moe_kernel.impl.fused_experts.gemm1_clamp_limit is load_time
    assert patch.record_moe_kernel_constants(types.SimpleNamespace()) == 0
    assert patch.rebind_moe_kernel_constants(types.SimpleNamespace()) == 0


#: A rebuilt experts object whose constants differ from the recorded ones in shape, dtype or presence.
_MISMATCHES = {
    "shape": lambda experts, torch: setattr(experts, "gemm1_clamp_limit", torch.full((8,), SWIGLU_LIMIT)),
    "dtype": lambda experts, torch: setattr(
        experts, "gemm1_clamp_limit", torch.full((4,), SWIGLU_LIMIT, dtype=torch.bfloat16)
    ),
    "dropped": lambda experts, torch: setattr(experts, "gemm1_clamp_limit", None),
    "added": lambda experts, torch: setattr(experts, "gemm1_alpha", torch.ones(4)),
    "missing": lambda experts, torch: delattr(experts, "gemm1_beta"),
}


@pytest.mark.parametrize("mismatch", list(_MISMATCHES))
def test_rebind_refuses_constants_that_do_not_match_the_recorded_ones(patch, mismatch):
    import torch

    model, method = _model()
    patch.record_moe_kernel_constants(model)
    _reload(model)
    _MISMATCHES[mismatch](method.moe_kernel.impl.fused_experts, torch)
    with pytest.raises(RuntimeError, match="at load"):
        patch.rebind_moe_kernel_constants(model)


def test_rebind_refuses_a_reload_without_a_record(patch):
    model, _ = _model()
    with pytest.raises(RuntimeError, match="without a record"):
        patch.rebind_moe_kernel_constants(model)


def test_vllm_mxfp4_reload_still_rebuilds_the_experts_constants():
    # If vLLM stops rebuilding the experts object at reload, the record and rebind are stale.
    mxfp4 = pytest.importorskip("vllm.model_executor.layers.quantization.mxfp4")
    trtllm = pytest.importorskip("vllm.model_executor.layers.fused_moe.experts.trtllm_mxfp4_moe")
    assert "self.moe_kernel = make_mxfp4_moe_kernel(" in inspect.getsource(mxfp4.Mxfp4MoEMethod._build_moe_kernel)
    init = inspect.getsource(trtllm.TrtLlmMxfp4ExpertsBase.__init__)
    for attr in ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit"):
        assert f"self.{attr} = torch.tensor(" in init


def test_vllm_mxfp4_kernel_build_still_reads_the_layer_params():
    # If vLLM stops building the quant config from the layer's params, the rebuild is stale.
    mxfp4 = pytest.importorskip("vllm.model_executor.layers.quantization.mxfp4")
    assert "self.get_fused_moe_quant_config(layer)" in inspect.getsource(mxfp4.Mxfp4MoEMethod._build_moe_kernel)
    quant_config = inspect.getsource(mxfp4.Mxfp4MoEMethod.get_fused_moe_quant_config)
    assert "w1_scale = layer.w13_weight_scale" in quant_config
    assert "self._build_moe_kernel(layer)" in inspect.getsource(mxfp4.Mxfp4MoEMethod._setup_kernel)
