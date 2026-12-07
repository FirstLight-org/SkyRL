"""DeepSeek-V4.1 on packed (THD) sequences (CPU, unfused): each document of a packed stream must match the same
document as a padded-batch row (outputs, selected positions, candidate blocks, gradients, Engram n-grams)."""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.megatron
pytest.importorskip("megatron.core.transformer.experimental_attention_variant.deepseek_v4_hybrid_attention")

from megatron.core.packed_seq_params import PackedSeqParams  # noqa: E402
from megatron.core.transformer.experimental_attention_variant.csa import (  # noqa: E402
    get_window_topk_idxs,
)

from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41 import (  # noqa: E402
    attention,
)
from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.engram import (  # noqa: E402
    NgramHasher,
)

HEADS, HEAD_DIM, POS_DIM, HIDDEN, Q_LORA = 2, 16, 8, 20, 12
# Window only; ratio-2 KV + index source; ratio-1 KV + index + candidate source; ratio-1 index on candidates; consumer.
RATIOS = [0, 2, 1, 1, 1]


class _Linear(torch.nn.Module):
    """Stands in for a duplicated TELinear: ``(x @ W^T, None)``."""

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
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class _Rotary(torch.nn.Module):
    """megatron-core's RotaryEmbedding table (non-interleaved ``[n, 1, 1, dim]``) on the host."""

    def __init__(self, dim, base):
        super().__init__()
        self.inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))

    def forward(self, max_seq_len, offset=0, packed_seq=False):
        freqs = torch.outer(torch.arange(max_seq_len, dtype=torch.float32) + offset, self.inv_freq)
        return torch.cat((freqs, freqs), dim=-1)[:, None, None, :]


class _Group:
    def size(self):
        return 1

    def rank(self):
        return 0


def _config(window=4, topk=3, candidate_blocks=2, block=2):
    return SimpleNamespace(
        dsv4_version="v4.1",
        sequence_parallel=False,
        recompute_granularity=None,
        pipeline_model_parallel_size=1,
        csa2_compress_ratios=RATIOS,
        csa2_kv_source_layers=[1, 2],
        csa2_index_source_layers=[1, 2, 3],
        csa2_candidate_source_layer=2,
        csa2_candidate_topk_blocks=candidate_blocks,
        csa2_candidate_block_size=block,
        csa_window_size=window,
        num_attention_heads=HEADS,
        v_head_dim=HEAD_DIM,
        qk_pos_emb_head_dim=POS_DIM,
        # Enough heads to avoid exact ReLU-zero ties, which torch.topk breaks differently per scored length.
        dsa_indexer_n_heads=16,
        dsa_indexer_head_dim=HEAD_DIM,
        dsa_indexer_topk=topk,
        dsa_indexer_loss_coeff=0.0,
        q_lora_rank=Q_LORA,
        hidden_size=HIDDEN,
        layernorm_epsilon=1e-6,
        use_cpu_initialization=True,
        attention_backend="unfused",
        dsa_kernel_backend="none",
        apply_rope_fusion=False,
        rotary_interleaved=False,
        multi_latent_attention=True,
        init_method=torch.nn.init.normal_,
    )


@pytest.fixture
def layers(monkeypatch):
    monkeypatch.setattr(attention, "_duplicated_linear", lambda config, i, o, name: _Linear(i, o))
    monkeypatch.setattr(attention, "_rms_norm_module", lambda config, hidden: _RMSNorm(hidden))
    torch.manual_seed(0)
    config = _config()
    pg = SimpleNamespace(tp=_Group(), cp=_Group())
    chain = []
    for layer_id, ratio in enumerate(RATIOS):
        layer = attention.CompressedSparseAttention2(config, layer_number=2 * layer_id + 1, pg_collection=pg)
        layer.rotary_pos_emb = _Rotary(POS_DIM, 10000.0 if ratio == 0 else 160000.0)
        with torch.no_grad():
            layer.attn_sink.normal_()
        chain.append(layer)
    return chain


def _inputs(total, generator):
    def rand(*shape):
        return torch.randn(*shape, generator=generator)

    return [
        {
            "query": rand(total, HEADS, HEAD_DIM),
            "key": rand(total, 1, HEAD_DIM),
            "x": rand(total, HIDDEN),
            "qr": rand(total, Q_LORA),
        }
        for _ in RATIOS
    ]


def _run_packed(chain, inputs, lengths):
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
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
    for layer, inp in zip(chain, inputs):
        out = layer(
            inp["query"], inp["key"], None, None, x=inp["x"].unsqueeze(1), qr=inp["qr"], packed_seq_params=params
        )
        outs.append(out.squeeze(1))
        indices.append(attention.forward_state().csa2.global_indices)
    state = attention.forward_state()
    return outs, indices, state.packed, state.csa2.candidates


def _run_padded(chain, inputs, lengths, pad_to):
    """Each document as a row of a batch padded (at its end, with unrelated values) to ``pad_to``."""
    starts = [0, *torch.tensor(lengths).cumsum(0).tolist()]
    generator = torch.Generator().manual_seed(1)

    def batch(t):
        rows = []
        for s, n in zip(starts, lengths):
            pad = torch.randn(pad_to - n, *t.shape[1:], generator=generator)
            rows.append(torch.cat([t[s : s + n], pad.to(t.dtype)]))
        return torch.stack(rows, dim=1)  # [pad_to, b, ...]

    attention.forward_state().reset()
    outs, indices = [], []
    for layer, inp in zip(chain, inputs):
        out = layer(batch(inp["query"]), batch(inp["key"]), None, None, x=batch(inp["x"]), qr=batch(inp["qr"]))
        outs.append(out)
        indices.append(attention.forward_state().csa2.global_indices)
    return outs, indices, attention.forward_state().csa2.candidates


def _selected(row):
    return [int(i) for i in row if i >= 0]


@pytest.mark.parametrize(
    "lengths",
    [
        [1, 6, 2, 13, 9, 4],  # odd lengths: ratio-2 groups gathered per document; a document without a group
        [2, 6, 4, 12, 8],  # even lengths: ratio-2 groups are the stream's consecutive pairs
    ],
)
def test_packed_documents_match_padded_rows(layers, lengths):
    generator = torch.Generator().manual_seed(0)
    inputs = _inputs(sum(lengths), generator)
    packed_outs, packed_idx, docs, packed_cands = _run_packed(layers, inputs, lengths)
    padded_outs, padded_idx, padded_cands = _run_padded(layers, inputs, lengths, pad_to=max(lengths) + 3)
    assert docs.lengths == tuple(lengths)
    assert (docs.compression(2).rows is None) == all(n % 2 == 0 for n in lengths)
    for layer_id, (packed, padded) in enumerate(zip(packed_outs, padded_outs)):
        for d, (s, n) in enumerate(zip(docs.bounds, lengths)):
            torch.testing.assert_close(packed[s : s + n], padded[:n, d], rtol=1e-5, atol=1e-6, msg=f"layer {layer_id}")
    # Same selected positions: packed indices are into the stream's compressed KV, padded ones into their own row's.
    for layer_id in (1, 2, 3):
        bounds = docs.compression(RATIOS[layer_id]).bounds
        for d, (s, n) in enumerate(zip(docs.bounds, lengths)):
            for i in range(n):
                got = [c - bounds[d] for c in _selected(packed_idx[layer_id][0, s + i])]
                assert got == _selected(padded_idx[layer_id][d, i]), (layer_id, d, i)
    # Candidate blocks match per document, and the filter is active (longest document's last query keeps 2 blocks).
    for d, n in enumerate(lengths):
        assert torch.equal(packed_cands[d][:, 0], padded_cands[:n, d, :n]), d
    longest = max(range(len(lengths)), key=lambda d: lengths[d])
    assert 0 < int(packed_cands[longest][-1, 0].sum()) <= 4 < lengths[longest]


def test_packed_gradients_match_padded(layers):
    lengths = [3, 11, 1, 8]
    generator = torch.Generator().manual_seed(2)
    inputs = _inputs(sum(lengths), generator)
    for inp in inputs:
        for t in inp.values():
            t.requires_grad_(True)
    weights = [torch.randn(sum(lengths), HEADS * HEAD_DIM, generator=generator) for _ in RATIOS]

    def grads(run):
        for layer in layers:
            layer.zero_grad(set_to_none=True)
        for inp in inputs:
            for t in inp.values():
                t.grad = None
        outs = run()
        sum((o * w).sum() for o, w in zip(outs, weights)).backward()
        params = {n: p.grad.clone() for layer in layers for n, p in layer.named_parameters() if p.grad is not None}
        # The indexer reads x and qr detached; x carries gradient on the KV sources (compressor) only.
        return params, [{k: t.grad.clone() for k, t in inp.items() if t.grad is not None} for inp in inputs]

    def padded():
        outs = _run_padded(layers, inputs, lengths, pad_to=max(lengths))[0]
        # Back to stream order so the same weights apply.
        return [torch.cat([o[:n, d] for d, n in enumerate(lengths)]) for o in outs]

    packed_params, packed_inputs = grads(lambda: _run_packed(layers, inputs, lengths)[0])
    padded_params, padded_inputs = grads(padded)
    assert packed_params.keys() == padded_params.keys() and packed_params
    assert any("compressor" in n for n in packed_params)
    for name in packed_params:
        torch.testing.assert_close(packed_params[name], padded_params[name], rtol=1e-4, atol=1e-5, msg=name)
    assert [sorted(g) for g in packed_inputs] == [sorted(g) for g in padded_inputs]
    assert [sorted(g) for g in packed_inputs][1] == ["key", "query", "x"]
    for layer_id, (a, b) in enumerate(zip(packed_inputs, padded_inputs)):
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=1e-4, atol=1e-5, msg=f"layer {layer_id} {key}")


def test_window_restarts_at_each_document():
    lengths = [3, 1, 6, 0, 5]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    docs = attention.PackedDocs(cu)
    window = docs.window_idxs(4)[0]
    for s, n in zip(docs.bounds, lengths):
        if n == 0:
            continue
        alone = get_window_topk_idxs(4, 1, n, "cpu")[0]
        assert torch.equal(window[s : s + n], torch.where(alone >= 0, alone + s, -1))
    assert docs.positions.tolist() == [0, 1, 2, 0, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4]


def test_compressed_rows_and_positions():
    docs = attention.PackedDocs(torch.tensor([0, 5, 6, 10], dtype=torch.int32))
    packed = docs.compression(2)
    # Document 0 (5 rows): groups (0, 1), (2, 3), row 4 dropped; document 1 (1 row): none; document 2: (6, 7), (8, 9).
    assert packed.bounds == (0, 2, 2, 4)
    assert packed.rows.tolist() == [0, 1, 2, 3, 6, 7, 8, 9]
    assert packed.positions.tolist() == [0, 2, 0, 2]
    one = docs.compression(1)
    assert one.rows is None and one.bounds == docs.bounds and torch.equal(one.positions, docs.positions)


def _hasher():
    hasher = object.__new__(NgramHasher)  # the reference's hashing on small tables, without the tokenizer
    hasher.max_ngram_size = 3
    hasher.primes = torch.tensor([[[11, 13], [17, 19]], [[23, 29], [31, 37]]])  # [layers, n - 1, heads]
    hasher.offsets = torch.tensor([[0, 11, 24, 41], [0, 23, 52, 83]])  # [layers, cols]
    hasher.multipliers = torch.tensor([[3, 5, 7], [9, 11, 13]])  # [layers, n]
    hasher.token_map = torch.arange(100) % 37
    hasher.pad_id = 2
    return hasher


def test_engram_ngrams_stop_at_document_starts():
    hasher = _hasher()
    torch.manual_seed(0)
    docs = [torch.randint(0, 100, (n,)) for n in (1, 5, 2, 7)]
    stream = torch.cat(docs).unsqueeze(0)
    cu = torch.tensor([0, *torch.tensor([len(d) for d in docs]).cumsum(0).tolist()], dtype=torch.int32)
    packed = hasher(stream, attention.PackedDocs(cu).positions)
    alone = torch.cat([hasher(d.unsqueeze(0)) for d in docs], dim=1)
    assert torch.equal(packed, alone)
    # Without the positions the n-grams would read the previous document's tokens.
    assert not torch.equal(hasher(stream), alone)
