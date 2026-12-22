"""DeepSeek-V4.1 packed (THD) attention vs. padded rows on Blackwell's fused kernels: forward bitwise, grads close.

Run with:
uv run --isolated --extra dev --extra megatron pytest -s \
    tests/backends/skyrl_train/gpu/gpu_ci/patches/megatron/test_dsv41_packed_attention.py
"""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.megatron
pytest.importorskip("megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention")

from megatron.core.models.common.embeddings.rotary_pos_embedding import (  # noqa: E402
    RotaryEmbedding,
)
from megatron.core.packed_seq_params import PackedSeqParams  # noqa: E402

from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41 import (  # noqa: E402
    attention,
)

if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0):
    pytest.skip("FlashMLA sparse attention on Blackwell (sm100)", allow_module_level=True)

HEADS, HEAD_DIM, POS_DIM, HIDDEN, Q_LORA = 64, 512, 64, 256, 128
RATIOS = [0, 2, 1, 1, 1]  # same roles as the CPU test
# Crossing the window (128), the ratio-2 groups (odd lengths), the top-k (32) and the candidate blocks (4 x 16).
LENGTHS = [1, 127, 129, 300, 7, 64, 257]


class _Linear(torch.nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(out_features, in_features) * in_features**-0.5)

    def forward(self, x):
        return x @ self.weight.t(), None


class _RMSNorm(torch.nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(1 + 0.1 * torch.randn(hidden_size))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        return (y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight


class _Group:
    def size(self):
        return 1

    def rank(self):
        return 0


def _config():
    return SimpleNamespace(
        dsv4_version="v4.1",
        sequence_parallel=False,
        recompute_granularity=None,
        pipeline_model_parallel_size=1,
        csa2_compress_ratios=RATIOS,
        csa2_kv_source_layers=[1, 2],
        csa2_index_source_layers=[1, 2, 3],
        csa2_candidate_source_layer=2,
        csa2_candidate_topk_blocks=4,
        csa2_candidate_block_size=16,
        csa_window_size=128,
        num_attention_heads=HEADS,
        v_head_dim=HEAD_DIM,
        qk_pos_emb_head_dim=POS_DIM,
        dsa_indexer_n_heads=32,
        dsa_indexer_head_dim=128,
        dsa_indexer_topk=32,
        dsa_indexer_loss_coeff=0.0,
        q_lora_rank=Q_LORA,
        hidden_size=HIDDEN,
        layernorm_epsilon=1e-6,
        use_cpu_initialization=False,
        attention_backend="flash",
        dsa_kernel_backend="cudnn",
        apply_rope_fusion=True,
        rotary_interleaved=False,
        multi_latent_attention=True,
        init_method=torch.nn.init.normal_,
    )


@pytest.fixture
def chain(monkeypatch):
    monkeypatch.setattr(attention, "_duplicated_linear", lambda config, i, o, name: _Linear(i, o))
    monkeypatch.setattr(attention, "_rms_norm_module", lambda config, hidden: _RMSNorm(hidden))
    torch.manual_seed(0)
    config = _config()
    pg = SimpleNamespace(tp=_Group(), cp=_Group())
    layers = []
    with torch.device("cuda"):
        for layer_id, ratio in enumerate(RATIOS):
            layer = attention.CompressedSparseAttention2(config, layer_number=2 * layer_id + 1, pg_collection=pg)
            assert layer.use_fused_kernels
            layer.rotary_pos_emb = RotaryEmbedding(POS_DIM, 1.0, rotary_base=10000 if ratio == 0 else 160000)
            with torch.no_grad():
                layer.attn_sink.normal_()
            layers.append(layer.to(torch.bfloat16))
            layer.attn_sink.data = layer.attn_sink.data.float()
    return layers


def _inputs(lengths):
    g = torch.Generator(device="cuda").manual_seed(0)
    total = sum(lengths)

    def rand(*shape):
        return torch.randn(*shape, generator=g, device="cuda").to(torch.bfloat16)

    return [
        {
            "query": rand(total, HEADS, HEAD_DIM),
            "key": rand(total, 1, HEAD_DIM),
            "x": rand(total, HIDDEN),
            "qr": rand(total, Q_LORA),
        }
        for _ in RATIOS
    ]


def _packed(layers, inputs, lengths):
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        cu_seqlens_q_padded=cu,
        cu_seqlens_kv_padded=cu,
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
    )
    attention.forward_state().reset()
    outs, indices = [], []
    for layer, inp in zip(layers, inputs):
        outs.append(
            layer(
                inp["query"], inp["key"], None, None, x=inp["x"].unsqueeze(1), qr=inp["qr"], packed_seq_params=params
            ).squeeze(1)
        )
        indices.append(attention.forward_state().csa2.global_indices)
    return outs, indices, attention.forward_state().packed


def _padded(layers, inputs, lengths):
    """Each document as a row of a batch, padded at its end with zeros (as ``remove_left_padding`` does)."""
    starts = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    pad_to = max(lengths) + 5

    def batch(t):
        rows = [torch.cat([t[s : s + n], t.new_zeros(pad_to - n, *t.shape[1:])]) for s, n in zip(starts, lengths)]
        return torch.stack(rows, dim=1)

    attention.forward_state().reset()
    outs, indices = [], []
    for layer, inp in zip(layers, inputs):
        out = layer(batch(inp["query"]), batch(inp["key"]), None, None, x=batch(inp["x"]), qr=batch(inp["qr"]))
        outs.append(torch.cat([out[:n, d] for d, n in enumerate(lengths)]))
        indices.append(attention.forward_state().csa2.global_indices)
    return outs, indices


def test_packed_forward_is_bitwise_the_padded_rows(chain):
    inputs = _inputs(LENGTHS)
    with torch.no_grad():
        packed, packed_idx, docs = _packed(chain, inputs, LENGTHS)
        padded, padded_idx = _padded(chain, inputs, LENGTHS)
    for layer_id in (1, 2, 3):
        bounds = docs.compression(RATIOS[layer_id]).bounds
        for d, (s, n) in enumerate(zip(docs.bounds, LENGTHS)):
            got = packed_idx[layer_id][0, s : s + n]
            got = torch.where(got >= 0, got - bounds[d], -1)
            want = padded_idx[layer_id][d, :n]
            width = min(got.size(-1), want.size(-1))
            assert torch.equal(got[:, :width], want[:, :width]), (layer_id, d)
            assert (got[:, width:] < 0).all() and (want[:, width:] < 0).all()
    for layer_id, (a, b) in enumerate(zip(packed, padded)):
        assert torch.equal(a, b), f"layer {layer_id}: max |diff| {(a.float() - b.float()).abs().max()}"


def test_packed_gradients_match_the_padded_rows(chain):
    inputs = _inputs(LENGTHS)
    for inp in inputs:
        inp["query"].requires_grad_(True)
        inp["key"].requires_grad_(True)
        inp["x"].requires_grad_(True)
    g = torch.Generator(device="cuda").manual_seed(1)
    weights = [torch.randn(sum(LENGTHS), HEADS * HEAD_DIM, generator=g, device="cuda") for _ in RATIOS]

    def grads(run):
        for layer in chain:
            layer.zero_grad(set_to_none=True)
        for inp in inputs:
            for t in inp.values():
                t.grad = None
        sum((o.float() * w).sum() for o, w in zip(run(), weights)).backward()
        got = {
            f"{i}.{n}": p.grad.float()
            for i, layer in enumerate(chain)
            for n, p in layer.named_parameters()
            if p.grad is not None
        }
        got.update(
            {f"{i}.{k}": t.grad.float() for i, inp in enumerate(inputs) for k, t in inp.items() if t.grad is not None}
        )
        return got

    packed = grads(lambda: _packed(chain, inputs, LENGTHS)[0])
    padded = grads(lambda: _padded(chain, inputs, LENGTHS)[0])
    assert packed.keys() == padded.keys() and any("compressor" in k for k in packed)
    for name in packed:
        # Relative to the gradient's scale: BF16 inputs, FP32 accumulation in a different order.
        scale = padded[name].abs().max().clamp(min=1e-6)
        assert (packed[name] - padded[name]).abs().max() / scale < 2e-2, name
