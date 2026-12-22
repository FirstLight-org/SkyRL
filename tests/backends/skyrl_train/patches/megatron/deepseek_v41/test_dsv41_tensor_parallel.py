"""DeepSeek-V4.1's tensor-parallel sharding maps (CPU): the attention's head / output-group split and the bridge's
mappings, checked against each other and against the unsharded output projection."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.megatron
pytest.importorskip("megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention")

from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.attention import (  # noqa: E402
    local_output_groups,
)

# DeepSeek-V4.1-Flash: 64 heads in 8 output groups.
FLASH = SimpleNamespace(num_attention_heads=64, output_projection_groups=8)


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
def test_output_groups_hold_the_ranks_heads(tp):
    heads, groups = FLASH.num_attention_heads, FLASH.output_projection_groups
    per_group = heads // groups
    covered = []
    for rank in range(tp):
        local = local_output_groups(FLASH, tp, rank)
        # wq_b's column split: rank r holds heads [r * H / tp, (r + 1) * H / tp).
        rank_heads = range(rank * heads // tp, (rank + 1) * heads // tp)
        group_heads = range(local.start * per_group, local.stop * per_group)
        assert group_heads == rank_heads
        # wo_b's row split: rank r reads columns [r * G * R / tp, (r + 1) * G * R / tp) of the grouped output.
        assert len(local) == groups // tp
        covered += list(local)
    assert covered == list(range(groups))


@pytest.mark.parametrize("tp", [3, 16])
def test_output_groups_must_divide(tp):
    with pytest.raises(ValueError, match="whole output groups"):
        local_output_groups(FLASH, tp, 0)


@pytest.mark.parametrize("tp", [2, 4])
def test_sharded_output_projection_sums_to_the_unsharded_one(tp):
    """Per-rank output through the local wo_a groups and wo_b columns, summed over ranks, equals the TP-1 projection."""
    torch.manual_seed(0)
    heads, groups, head_dim, rank_r, hidden, tokens = 16, 8, 6, 5, 7, 3
    config = SimpleNamespace(num_attention_heads=heads, output_projection_groups=groups)
    core = torch.randn(tokens, heads * head_dim, dtype=torch.float64)
    wo_a = torch.randn(groups * rank_r, heads * head_dim // groups, dtype=torch.float64)
    wo_b = torch.randn(hidden, groups * rank_r, dtype=torch.float64)

    def project(core_out, wo_a_rows, wo_b_cols, n_groups):
        grouped = torch.einsum(
            "...gd,grd->...gr", core_out.view(tokens, n_groups, -1), wo_a_rows.view(n_groups, rank_r, -1)
        )
        return grouped.reshape(tokens, -1) @ wo_b_cols.T

    full = project(core, wo_a, wo_b, groups)
    total = torch.zeros_like(full)
    for rank in range(tp):
        local = local_output_groups(config, tp, rank)
        core_local = core.chunk(tp, dim=-1)[rank]  # this rank's heads (wq_b column split)
        wo_a_local = wo_a.chunk(tp, dim=0)[rank]  # the bridge's ColumnParallelMapping split
        assert torch.equal(wo_a_local, wo_a[local.start * rank_r : local.stop * rank_r])
        wo_b_local = wo_b.chunk(tp, dim=1)[rank]  # RowParallelMapping split
        total += project(core_local, wo_a_local, wo_b_local, len(local))
    torch.testing.assert_close(total, full, rtol=1e-12, atol=1e-12)


def _attention_mappings(registry, layer=0):
    attn = f"decoder.layers.{2 * layer}.inner_layer.self_attention"
    names = {
        "wq_a": f"{attn}.linear_q_down_proj.weight",
        "wq_b": f"{attn}.linear_q_up_proj.weight",
        "wkv": f"{attn}.linear_kv_proj.weight",
        "wo_a": f"{attn}.linear_o_group_proj",
        "wo_b": f"{attn}.linear_proj.weight",
        "attn_sink": f"{attn}.core_attention.attn_sink",
    }
    return {key: registry.megatron_to_hf_lookup(name) for key, name in names.items()}


def test_bridge_splits_heads_and_replicates_the_kv_head():
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.conversion.param_mapping import (
        AutoMapping,
        ColumnParallelMapping,
        ReplicatedMapping,
    )

    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.bridge import (
        DeepSeekV41Bridge,
    )

    bridge = DeepSeekV41Bridge()
    bridge.hf_config = SimpleNamespace(
        num_hidden_layers=1,
        compress_ratios=[2],
        kv_source_layer_ids=[0],
        index_source_layer_ids=[0],
        engram_layer_ids=[],
    )
    mappings = _attention_mappings(bridge.mapping_registry())
    assert isinstance(mappings["wo_a"], ColumnParallelMapping)
    assert isinstance(mappings["attn_sink"], ColumnParallelMapping)
    # SharedKVLinear is a TELinear subclass AutoMapping does not know: the KV head is mapped as replicated.
    assert isinstance(mappings["wkv"], ReplicatedMapping)
    # wq_a (duplicated TELinear), wq_b (TEColumnParallelLinear) and wo_b (TERowParallelLinear) resolve by module type.
    for key in ("wq_a", "wq_b", "wo_b"):
        assert isinstance(mappings[key], AutoMapping)


# Named like megatron-core's TE linears: AutoMapping picks column / row parallelism by module type name.
class TEColumnParallelLinear(torch.nn.Module):
    def __init__(self, rows, cols):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(rows, cols, dtype=torch.bfloat16))


class TERowParallelLinear(TEColumnParallelLinear):
    pass


def _round_trip_rank(rank, tp, init_file):
    """One TP rank: load each attention tensor through the bridge's mapping, check the local shard, and check the
    export is the HF tensor byte for byte."""
    from unittest import mock

    import torch.distributed as dist

    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.bridge import (
        DeepSeekV41Bridge,
    )

    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=tp)
    try:
        heads, groups, head_dim, q_rank, o_rank, hidden = 16, 8, 4, 6, 3, 10
        config = SimpleNamespace(num_attention_heads=heads, output_projection_groups=groups)
        local = local_output_groups(config, tp, rank)
        rank_heads = slice(rank * heads // tp, (rank + 1) * heads // tp)
        rank_rows = slice(rank_heads.start * head_dim, rank_heads.stop * head_dim)
        group_rows = slice(local.start * o_rank, local.stop * o_rank)
        generator = torch.Generator().manual_seed(0)  # the same full tensors on every rank, for the checks

        def full(*shape, dtype=torch.bfloat16):
            return torch.randn(*shape, generator=generator).to(dtype)

        def holder(name, shape, dtype=torch.bfloat16):
            module = torch.nn.Module()
            module.register_parameter(name, torch.nn.Parameter(torch.empty(shape, dtype=dtype)))
            return module

        # key: (HF tensor, Megatron module holding this rank's shape, expected local shard)
        wq_b, wkv, wo_a = full(heads * head_dim, q_rank), full(head_dim, hidden), full(groups * o_rank, 2 * head_dim)
        wo_b, sink = full(hidden, groups * o_rank), full(heads, dtype=torch.float32)
        cases = {
            "wq_b": (wq_b, TEColumnParallelLinear(heads * head_dim // tp, q_rank), wq_b[rank_rows]),
            "wkv": (wkv, holder("weight", (head_dim, hidden)), wkv),
            "wo_a": (wo_a, holder("linear_o_group_proj", (len(local) * o_rank, 2 * head_dim)), wo_a[group_rows]),
            "wo_b": (wo_b, TERowParallelLinear(hidden, groups * o_rank // tp), wo_b[:, group_rows]),
            "attn_sink": (sink, holder("attn_sink", (heads // tp,), torch.float32), sink[rank_heads]),
        }

        bridge = DeepSeekV41Bridge()
        bridge.hf_config = SimpleNamespace(
            num_hidden_layers=1,
            compress_ratios=[2],
            kv_source_layer_ids=[0],
            index_source_layer_ids=[0],
            engram_layer_ids=[],
        )
        mappings = _attention_mappings(bridge.mapping_registry())
        # ReplicatedMapping moves the loaded weight to the current CUDA device; these modules live on the host.
        with mock.patch("torch.cuda.current_device", return_value=None):
            for key, (hf, module, expected) in cases.items():
                mapping = mappings[key]
                mapping.set_process_groups_from_pg_collection(SimpleNamespace(tp=dist.group.WORLD))
                loaded = mapping.hf_to_megatron(hf.clone(), module)  # every rank reads the checkpoint
                assert torch.equal(loaded, expected), key
                exported = mapping.megatron_to_hf(loaded, module)
                assert list(exported) == [mapping.hf_param], key
                hf_out = exported[mapping.hf_param]
                assert hf_out.dtype == hf.dtype and torch.equal(hf_out.view(torch.uint8), hf.view(torch.uint8)), key
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp", [2, 4])
def test_bridge_round_trip_over_tp(tp, tmp_path):
    """Bridge load / export over a real (gloo) TP group (``_round_trip_rank``)."""
    pytest.importorskip("megatron.bridge")
    import torch.multiprocessing as mp

    mp.start_processes(_round_trip_rank, args=(tp, str(tmp_path / "init")), nprocs=tp, join=True, start_method="fork")


def test_provider_validates_tp_and_runs_megatron_checks_at_tp1(monkeypatch):
    pytest.importorskip("megatron.bridge")
    from megatron.bridge.models.deepseek.deepseek_v4_hybrid_provider import (
        DeepSeekV4HybridModelProvider,
    )

    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.bridge import (
        DeepSeekV41HybridModelProvider,
    )

    seen = []
    monkeypatch.setattr(
        DeepSeekV4HybridModelProvider,
        "finalize",
        lambda self: seen.append((self.tensor_model_parallel_size, self.sequence_parallel)),
    )
    provider = DeepSeekV41HybridModelProvider(num_layers=2, hidden_size=64, num_attention_heads=64)
    provider.output_projection_groups = 8
    provider.expert_model_parallel_size = 4
    provider.tensor_model_parallel_size, provider.sequence_parallel = 4, True
    provider.finalize()
    assert seen == [(1, False)]
    assert (provider.tensor_model_parallel_size, provider.sequence_parallel) == (4, True)
    assert provider.expert_tensor_parallel_size == 1

    provider.tensor_model_parallel_size = 16  # 8 output groups
    with pytest.raises(ValueError, match="must divide both"):
        provider.finalize()
    provider.tensor_model_parallel_size, provider.sequence_parallel = 4, False
    with pytest.raises(ValueError, match="requires sequence parallelism"):
        provider.finalize()
    # GTP's weight-shard split is resolved against the TP size, which finalize masks.
    provider.sequence_parallel, provider.tensor_parallel_num_weight_shards = True, 8
    with pytest.raises(ValueError, match="GTP"):
        provider.finalize()
    provider.tensor_parallel_num_weight_shards = None
    provider.tensor_model_parallel_size, provider.sequence_parallel = 1, False
    provider.finalize()
    assert seen[-1] == (1, False)
