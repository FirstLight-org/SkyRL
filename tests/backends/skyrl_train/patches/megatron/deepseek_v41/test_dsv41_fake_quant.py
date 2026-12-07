"""``SKYRL_DSV41_FAKE_QUANT=vllm_sm100``: every fake-quantized value equals the engine's dequantized operand, checked
against independent numpy transcriptions of the producing kernels and against the weight sync's export hook."""

import contextlib
import functools

import numpy as np
import pytest
import torch

from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41 import fake_quant as fq

E8M0 = getattr(torch, "float8_e8m0fnu", None)


@pytest.fixture
def enabled(monkeypatch):
    """The installed hooks read the switch per call."""
    monkeypatch.setattr(fq, "ENABLED", True)


# Format tables and kernel transcriptions (numpy)

_codes = np.arange(127)  # finite non-negative E4M3 codes (0x7F is NaN)
_E4M3 = np.where(_codes >> 3 == 0, (_codes & 7) / 8 * 2.0**-6, (1 + (_codes & 7) / 8) * 2.0 ** ((_codes >> 3) - 7))
_E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
F32 = np.float32


def _round_to_table(y, table):
    """Nearest table value, ties to the even code, saturating at the largest finite value; sign kept (-0 too)."""
    a = np.minimum(np.abs(y.astype(np.float64)), table[-1])
    hi = np.clip(np.searchsorted(table, a, side="left"), 0, len(table) - 1)
    lo = np.clip(hi - 1, 0, len(table) - 1)
    d_lo, d_hi = a - table[lo], table[hi] - a
    idx = np.where((d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0)), hi, lo)
    return np.copysign(table[idx], y)


def e4m3(y):
    return _round_to_table(y, _E4M3)


def e2m1(y):
    return _round_to_table(y, _E2M1)


def _amax(v):
    return np.abs(v).max(axis=-1, keepdims=True).astype(F32)


def ref_flashinfer(x, block=32):
    """FlashInfer ``float_to_ue8m0_fast`` / ``ue8m0_to_inv_scale_fast`` / ``cvt.rn.satfinite.e4m3``."""
    v = x.reshape(*x.shape[:-1], -1, block)
    nm = (_amax(v) * F32(1 / 448)).astype(F32)
    bits = nm.view(np.uint32).astype(np.int64)
    exp, mant = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    bump = np.where((exp == 0) & (mant <= 0x400000), 0, (mant != 0).astype(np.int64))
    ue8m0 = np.where(nm <= 0, 0, np.minimum(exp + bump, 254))
    inv = (np.maximum(254 - ue8m0, 0) << 23).astype(np.uint32).view(F32)
    inv = np.where(ue8m0 == 0, F32(0), inv)
    codes = e4m3(np.clip((v * inv).astype(F32), -448, 448))
    return (codes * np.exp2(ue8m0 - 127.0)).reshape(x.shape)


def ref_window_kv(x, block=32):
    """``fused_deepseek_v4_qnorm_rope_kv_insert`` (kv_mxfp8): ``ceilf(log2f(max(amax, 1e-4f) / 448.f))``."""
    v = x.reshape(*x.shape[:-1], -1, block)
    absmax = np.maximum(_amax(v), F32(1e-4))
    exponent = np.ceil(np.log2((absmax / F32(448)).astype(F32)))
    codes = e4m3(np.clip((v * np.exp2(-exponent).astype(F32)).astype(F32), -448, 448))
    return (codes * np.exp2(exponent)).reshape(x.shape)


def ref_deepgemm(x, block=32):
    """DeepGEMM ``get_ue8m0_sf_exp`` on the BF16 amax + ``scale_bf16x2_into_fp8x4`` (BF16 multiply)."""
    v = x.reshape(*x.shape[:-1], -1, block)
    amax_bits = (_amax(v).view(np.uint32) >> 16).astype(np.int64)  # the amax of BF16 values is a BF16 value
    sf_exp = np.maximum((amax_bits + 0x7F - 0x60) >> 7, 105 + 8) - 8
    sf_inv = np.exp2(127.0 - sf_exp)
    scaled = torch.from_numpy((v * sf_inv).astype(F32)).bfloat16().float().numpy()
    return (e4m3(scaled) * np.exp2(sf_exp - 127.0)).reshape(x.shape)


def ref_index_q(x, block=128):
    """``fused_indexer_q``: ``exp2(ceil(log2(div_rn(max(amax, 1e-4), 448))))``, codes ``div_rn(x, scale)``."""
    v = x.reshape(*x.shape[:-1], -1, block)
    scale = np.exp2(np.ceil(np.log2((np.maximum(_amax(v), F32(1e-4)) / F32(448)).astype(F32)))).astype(F32)
    return (e4m3((v / scale).astype(F32)) * scale).reshape(x.shape)


def ref_index_k(x, block=128):
    """``indexer_k_store`` (FP8): ``ceil(log2(max(amax, 1e-4) * fl(1/448)))``, codes ``clamp(x * 2^-e)``."""
    v = x.reshape(*x.shape[:-1], -1, block)
    exponent = np.ceil(np.log2((np.maximum(_amax(v), F32(1e-4)) * F32(1 / 448)).astype(F32)))
    codes = e4m3(np.clip((v * np.exp2(-exponent).astype(F32)).astype(F32), -448, 448))
    return (codes * np.exp2(exponent)).reshape(x.shape)


def ref_attention_output(x, block=32):
    """FlashMLA ``finish_tile`` cast with the normalization already applied: ``sf = max(amax, 1e-4) / 448``,
    ``e = ((bits(sf) - 1) >> 23) + 1 - 127``, ``code = e4m3(o * 2^-e)``."""
    v = x.reshape(*x.shape[:-1], -1, block)
    sf = (np.maximum(_amax(v), F32(1e-4)) / F32(448)).astype(F32)
    e = ((sf.view(np.uint32).astype(np.int64) - 1) >> 23) + 1 - 127
    return (e4m3((v * np.exp2(-e)).astype(F32)) * np.exp2(e)).reshape(x.shape)


def ref_nvfp4(x, block=16):
    """``_rope_quant_insert_nvfp4_kernel``: ``s = e4m3(clamp(amax * fl(1/6), 2^-9, 448))``, ``e2m1(div_rn(x, s))``."""
    v = x.reshape(*x.shape[:-1], -1, block)
    scale = e4m3(np.clip((_amax(v) * F32(1 / 6)).astype(F32), F32(2.0**-9), F32(448))).astype(F32)
    return (e2m1((v / scale).astype(F32)) * scale).reshape(x.shape)


FLOORED_REFS = {
    "window_kv": (ref_window_kv, 32),
    "deepgemm": (ref_deepgemm, 32),
    "attention_output": (ref_attention_output, 32),
    "index_q": (ref_index_q, 128),
    "index_k": (ref_index_k, 128),
}

# Inputs


def _bf16_from_bits(bits):
    return torch.from_numpy(np.asarray(bits, dtype=np.int16)).view(torch.bfloat16)


def every_bf16_amax_blocks(block, seed=0):
    """One block per positive finite BF16 ``a``: ``+-a`` once, the rest random in [-a, a] with zeros and -0."""
    gen = torch.Generator().manual_seed(seed)
    amax = _bf16_from_bits(np.arange(1, 0x7F80)).float()  # 0x7F80 is inf
    n = amax.numel()
    v = (torch.rand(n, block, generator=gen) * 2 - 1) * amax[:, None]
    v[torch.rand(n, block, generator=gen) < 0.05] = 0.0
    v[torch.rand(n, block, generator=gen) < 0.05] = -0.0
    pos = torch.randint(0, block, (n,), generator=gen)
    sign = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
    v[torch.arange(n), pos] = sign * amax
    return v.bfloat16()  # |v| <= a stays true after rounding (a is representable)


def adversarial_bf16_blocks(block):
    """Blocks built on E4M3 rounding ties, saturation edges, zeros, -0 and subnormals."""
    rows = []
    mids = (_E4M3[1:] + _E4M3[:-1]) / 2
    for k in (-20, -3, 0, 5):  # block scale 2^k: amax = 448 * 2^k
        for chunk in range(0, len(mids), block - 1):
            vals = np.concatenate([[448.0], mids[chunk : chunk + block - 1]]) * 2.0**k
            rows.append(np.resize(vals * np.where(np.arange(len(vals)) % 2, -1, 1), block))
        rows.append(np.full(block, 448.0 * 2.0**k))  # amax exactly on a power-of-two boundary
        rows.append(np.full(block, 449.0 * 2.0**k))  # just above: the scale rounds up
    rows.append(np.zeros(block))
    rows.append(-np.zeros(block))
    rows.append(np.r_[1e-4, -1e-4, np.zeros(block - 2)])  # the 1e-4 floor itself
    rows.append(np.r_[5e-5, np.full(block - 1, 1e-7)])  # below the floor
    rows.append(np.r_[2.0**-133, -(2.0**-130), np.full(block - 2, 2.0**-126)])  # BF16 subnormals
    rows.append(np.r_[2.0**-118, 2.0**-127, np.zeros(block - 2)])  # FlashInfer's subnormal nm branch
    rows.append(np.r_[3.0e38, 1.0, -1.0, np.full(block - 3, 1e-30)])  # huge amax
    return torch.tensor(np.stack(rows), dtype=torch.float64).bfloat16()


def _bits_equal(actual: torch.Tensor, expected: np.ndarray):
    """Equal as FP32 values including the sign of zero."""
    a = actual.float().numpy().astype(F32)
    with np.errstate(over="ignore"):  # blocks near the BF16 maximum decode to inf on both sides
        e = expected.astype(F32)
    bad = a.view(np.uint32) != e.view(np.uint32)
    assert not bad.any(), f"{bad.sum()} / {bad.size} differ, first: got {a[bad][:5]} expected {e[bad][:5]}"


# Activation rules


@pytest.mark.parametrize("make", [every_bf16_amax_blocks, adversarial_bf16_blocks], ids=["every_amax", "adversarial"])
def test_q_fi_matches_flashinfer(make):
    x = make(32)
    expected = ref_flashinfer(x.float().numpy())
    _bits_equal(fq.mxfp8_fi(x), expected)
    _bits_equal(fq.mxfp8_fi(x).bfloat16(), expected)  # the BF16 operand the trainer uses is exact


@pytest.mark.parametrize("make", [every_bf16_amax_blocks, adversarial_bf16_blocks], ids=["every_amax", "adversarial"])
@pytest.mark.parametrize("kernel", sorted(FLOORED_REFS))
def test_floored_rule_matches_each_kernel(make, kernel):
    ref, block = FLOORED_REFS[kernel]
    x = make(block)
    expected = ref(x.float().numpy())
    _bits_equal(fq.mxfp8_pow2_floor(x, block), expected)
    _bits_equal(fq.mxfp8_pow2_floor(x, block).bfloat16(), expected)


def test_q_fi_and_floored_rule_differ_only_below_the_floor():
    x = every_bf16_amax_blocks(32)
    differ = (fq.mxfp8_fi(x) != fq.mxfp8_pow2_floor(x, 32)).any(dim=-1)
    amax = x.float().abs().amax(dim=-1)
    assert differ.any() and (amax[differ] < 448 * 2.0**-23).all()


def _nvfp4_inputs():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(4096, 512, generator=gen) * torch.exp2(torch.randint(-12, 6, (4096, 1), generator=gen).float())
    rows = []
    for s in (2.0**-9, 0.0390625, 0.75, 13.0, 448.0):  # E4M3 scales: amax = 6 s gives the scale s exactly
        ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 0.1, 5.9])
        rows.append(np.r_[6.0, ties[1:]] * s)
        rows.append(-np.r_[6.0, ties[1:]] * s)
        rows.append(np.r_[6.0, ties[:-1]] * s * np.where(np.arange(16) % 3, 1, -1))
    rows.append(np.zeros(16))
    rows.append(-np.zeros(16))
    rows.append(np.r_[1e-6, -1e-6, 3e-7, np.zeros(13)])  # amax / 6 below 2^-9: the scale clamps up
    rows.append(np.r_[1e4, -3e3, 7.0, np.zeros(13)])  # amax / 6 above 448: the scale clamps, codes saturate
    rows.append(np.r_[np.float32(6 * 0.75) * (1 + 2.0**-23), np.full(15, 0.75 * 0.75)])  # off-tie by one ulp
    adv = torch.tensor(np.stack(rows), dtype=torch.float32).repeat(1, 32)
    return torch.cat([x, adv])


def test_nvfp4_matches_vllm_writer():
    x = _nvfp4_inputs()
    expected = ref_nvfp4(x.numpy())
    _bits_equal(fq.nvfp4_kv(x), expected)
    _bits_equal(fq.nvfp4_kv(x).bfloat16(), expected)  # E2M1 x E4M3 is exact in BF16


def test_e2m1_rounds_ties_to_even():
    q = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.5, -0.25, -0.75, 1e30, -0.0, 0.2499, 0.2501])
    got = fq._e2m1(q)
    assert got.tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, -0.0, -1.0, 6.0, -0.0, 0.0, 0.5]
    assert torch.signbit(got[[8, 11]]).all()


def test_floored_rule_rejects_non_bf16_inputs():
    with pytest.raises(AssertionError):
        fq.mxfp8_pow2_floor(torch.randn(2, 32), 32)


# Straight-through gradients


@pytest.mark.parametrize(
    "point",
    [fq.window_kv, fq.index_k, fq.index_q, fq.attention_output, *[fq._ACTIVATION_RULES[r] for r in ("fi", "dg")]],
    ids=["window_kv", "index_k", "index_q", "attention_output", "q_fi", "q_dg"],
)
def test_activation_points_are_straight_through(point):
    x = (torch.randn(3, 5, 256) * 3).bfloat16().requires_grad_()
    if point in fq._ACTIVATION_RULES.values():
        y = fq._fq(x, point)
        expected = point(x.detach())
    else:
        y = point(x)
        block = 128 if point in (fq.index_k, fq.index_q) else 32
        expected = fq.mxfp8_pow2_floor(x.detach(), block)
    assert torch.equal(y.detach(), expected.bfloat16())
    grad = torch.randn_like(y)
    y.backward(grad)
    assert torch.equal(x.grad, grad)


def test_compressed_kv_quantizes_the_fp32_rope_and_passes_the_gradient():
    exact = torch.randn(7, 2, 512) * 2
    exact[0, 0, :8] = torch.tensor([-0.0, -1.0, -0.0, 0.0, -0.0, -0.0, 1.0, -0.0])  # NoPE pairs with a -0
    exact[0, 1, -4:] = torch.tensor([-0.0, -1.0, -0.0, 0.0])  # RoPE pairs: the trainer's RoPE already ran
    kv = exact.bfloat16().requires_grad_()
    y = fq.compressed_kv(kv, exact)
    # The writer computes (even*1 - odd*0, odd*1 + even*0) on every NoPE pair, in FP32.
    rotated = exact.clone()
    even, odd = exact[..., :448:2], exact[..., 1:448:2]
    rotated[..., :448:2], rotated[..., 1:448:2] = even * 1.0 - odd * 0.0, odd * 1.0 + even * 0.0
    assert torch.equal(y.detach().float().view(torch.int32), fq.nvfp4_kv(rotated).view(torch.int32))
    assert torch.signbit(y[0, 0, :8]).tolist() == [False, True, True, False, False, True, False, False]
    assert torch.signbit(y[0, 1, -4:]).tolist() == [True, True, True, False]
    grad = torch.randn_like(y)
    y.backward(grad)
    assert torch.equal(kv.grad, grad)


# Weights: the decode of the weight sync's export

bridge_needed = pytest.mark.skipif(
    E8M0 is None or pytest.importorskip("megatron.bridge", reason="needs megatron.bridge") is None,
    reason="needs torch.float8_e8m0fnu and megatron.bridge",
)


def _export(hf_weights: dict, scale_shapes: dict):
    """The weight sync's export hook on BF16 weights, with E8M0 source scales of the release's geometry."""
    from dataclasses import dataclass

    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.bridge import (
        DeepSeekV41Bridge,
    )

    @dataclass(frozen=True)
    class Task:
        weight_dtype: torch.dtype | None = None

    bridge = object.__new__(DeepSeekV41Bridge)
    state = {k.removesuffix(".weight") + ".scale": torch.ones(s).to(E8M0) for k, s in scale_shapes.items()}
    out = bridge.maybe_modify_converted_hf_weight(Task(), dict(hf_weights), state)
    return {k: (out[k], out[k.removesuffix(".weight") + ".scale"]) for k in hf_weights}


def _decode(q_weight, q_scale):
    """Independent decode of the release formats: code x 2^(scale byte - 127)."""
    scale = np.exp2(q_scale.view(torch.uint8).numpy().astype(np.float64) - 127)
    if q_weight.dtype == torch.int8:  # packed E2M1, low nibble first
        b = q_weight.view(torch.uint8).numpy().astype(np.int64)
        nib = np.stack([b & 0xF, b >> 4], axis=-1).reshape(b.shape[0], -1)
        vals = np.where(nib & 8, -1.0, 1.0) * _E2M1[nib & 7]
        return vals * np.repeat(scale, vals.shape[1] // scale.shape[1], axis=1)
    vals = q_weight.float().numpy().astype(np.float64)
    full = np.repeat(np.repeat(scale, 32, axis=0), 32, axis=1)[: vals.shape[0], : vals.shape[1]]
    return vals * full


def _weights(rows, cols, seed):
    gen = torch.Generator().manual_seed(seed)
    w = torch.randn(rows, cols, generator=gen) * torch.exp2(torch.randint(-14, -2, (rows, 1), generator=gen).float())
    w[0, :64] = 0.0  # an all-zero block
    return w.bfloat16()


@bridge_needed
@pytest.mark.parametrize(
    "name,rows,cols",
    [("layers.3.attn.wq_b.weight", 256, 160), ("layers.3.ffn.experts.7.w2.weight", 96, 256)],
    ids=["fp8_32x32", "mxfp4"],
)
def test_weight_is_the_decode_of_the_export(name, rows, cols):
    w = _weights(rows, cols, 0)
    mxfp4 = ".ffn.experts." in name
    scale = (rows, cols // 32) if mxfp4 else (rows // 32, cols // 32)
    exported = _export({name: w}, {name: scale})[name]
    assert exported[0].dtype == (torch.int8 if mxfp4 else torch.float8_e4m3fn)
    got = fq.release_weight(w, name)
    assert got.dtype == torch.bfloat16
    _bits_equal(got, _decode(*exported))


@bridge_needed
@pytest.mark.parametrize("routed", [False, True], ids=["shared_fp8", "routed_mxfp4"])
def test_gated_fc1_equals_separate_w1_w3_exports(routed):
    rows, cols = 64, 256
    ffn = "ffn.experts.0" if routed else "ffn.shared_experts"
    w1, w3 = _weights(rows, cols, 1), _weights(rows, cols, 2)
    names = {f"layers.0.{ffn}.w1.weight": w1, f"layers.0.{ffn}.w3.weight": w3}
    scale = (rows, cols // 32) if routed else (rows // 32, cols // 32)
    exported = _export(names, {k: scale for k in names})
    expected = np.concatenate([_decode(*exported[k]) for k in names])
    _bits_equal(fq.release_weight(torch.cat([w1, w3]), f"layers.0.{ffn}.w1.weight"), expected)


@bridge_needed
@pytest.mark.parametrize("name", ["layers.0.attn.wo_b.weight", "layers.0.ffn.experts.0.w2.weight"])
@pytest.mark.parametrize("tp", [2, 4])
def test_tensor_parallel_shards_quantize_like_the_full_weight(name, tp):
    w = _weights(256, 512, 3)
    full = fq.release_weight(w, name)
    for dim in (0, 1):  # column- and row-parallel shards
        for shard, expected in zip(w.chunk(tp, dim), full.chunk(tp, dim)):
            assert torch.equal(fq.release_weight(shard.contiguous(), name), expected)


@bridge_needed
@pytest.mark.parametrize("name", ["layers.0.attn.wq_a.weight", "layers.0.ffn.experts.0.w1.weight"])
def test_released_weights_are_fixed_points(name):
    """At step 0 the masters are exact decodes of the release; fake quantization leaves them unchanged."""
    gen = torch.Generator().manual_seed(4)
    rows, cols = 128, 256
    if ".ffn.experts." in name:
        codes = torch.randint(0, 256, (rows, cols // 2), generator=gen, dtype=torch.uint8).view(torch.int8)
        scale = (torch.randint(100, 130, (rows, cols // 32), generator=gen).to(torch.uint8)).view(E8M0)
    else:
        codes = torch.randint(0, 256, (rows, cols), generator=gen, dtype=torch.uint8)
        codes[(codes & 0x7F) == 0x7F] = 0  # no NaN codes
        codes = codes.view(torch.float8_e4m3fn)
        scale = (torch.randint(100, 130, (rows // 32, cols // 32), generator=gen).to(torch.uint8)).view(E8M0)
    master = torch.from_numpy(_decode(codes, scale)).bfloat16()
    assert torch.equal(fq.release_weight(master, name), master)


@bridge_needed
def test_weight_straight_through_and_cache(enabled):
    name = "layers.3.ffn.shared_experts.w2.weight"
    module = torch.nn.Linear(256, 64, bias=False).bfloat16()
    decodes = []
    release_weight = fq.release_weight

    def counted(*args):
        decodes.append(1)
        return release_weight(*args)

    fq.weights_changed()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fq, "release_weight", counted)
        for forward in range(2):  # two model forwards of three MLP chunks each: one decode, one node per forward
            fq._CACHE.forward += 1
            chunks = [fq._fake_quant_weights(module, lambda: [module.weight], name)[0] for _ in range(3)]
            assert all(w is chunks[0] for w in chunks)
        assert len(decodes) == 1
        (w,) = chunks[:1]
        assert torch.equal(w.detach(), release_weight(module.weight.detach(), name))
        grad = torch.randn_like(w)
        w.backward(grad)
        assert torch.equal(module.weight.grad, grad)
        with torch.no_grad():  # a new weight version (the optimizer step) is decoded afresh
            module.weight.mul_(2)
        fq.weights_changed()
        fq._CACHE.forward += 1
        (w2,) = fq._fake_quant_weights(module, lambda: [module.weight], name)
        assert len(decodes) == 2 and torch.equal(w2.detach(), release_weight(module.weight.detach(), name))
        module.weight.data = module.weight.data.clone()  # new storage (a backload) without weights_changed
        fq._CACHE.forward += 1
        fq._fake_quant_weights(module, lambda: [module.weight], name)
        assert len(decodes) == 3
    fq.weights_changed()
    assert not fq._CACHE.values and not fq._CACHE.modules


class _FusedLinear(torch.autograd.Function):
    """TE's ``_Linear`` with fused wgrad: wgrad into ``main_grad``, the weight marked, a placeholder returned."""

    @staticmethod
    def forward(ctx, x, weight):
        ctx.save_for_backward(x, weight)
        ctx.main_grad_func = lambda: weight.main_grad
        ctx.weight_ref = __import__("weakref").ref(weight)
        return x @ weight.t()

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        ctx.main_grad_func().add_(dy.float().t() @ x.float())
        handed = ctx.weight_ref()
        assert handed is not None
        handed.grad_added_to_main_grad = True
        return dy @ weight, torch.full_like(weight, float("nan"))


@bridge_needed
def test_fused_wgrad_accumulates_into_the_master_main_grad(enabled):
    """The wgrad lands in the master's FP32 ``main_grad``, marked before its hook runs; the placeholder never does."""
    name = "layers.0.attn.wq_a.weight"
    module = torch.nn.Linear(256, 64, bias=False).bfloat16()
    master = module.weight
    master.main_grad = torch.zeros(master.shape, dtype=torch.float32)
    master.grad_added_to_main_grad = False
    hook_saw = []

    def ddp_hook(*_):  # megatron-core DDP's backward post hook
        hook_saw.append(master.grad_added_to_main_grad)
        if master.grad is not None and not master.grad_added_to_main_grad:
            master.main_grad.add_(master.grad.data)
        master.grad = None

    acc = master.expand_as(master).grad_fn.next_functions[0][0]
    acc.register_hook(ddp_hook)
    fq.weights_changed()
    xs = [torch.randn(8, 256).bfloat16() for _ in range(2)]
    for x in xs:  # two microbatches, two chunks each
        fq._CACHE.forward += 1
        out = sum(_FusedLinear.apply(c, fq._fake_quant_weights(module, lambda: [master], name)[0]) for c in x.chunk(2))
        out.float().sum().backward()
    decoded = fq.release_weight(master.detach(), name).float()
    expected = sum(torch.ones(8, 64).t() @ x.float() for x in xs)
    assert hook_saw == [True, True] and master.grad is None
    assert torch.allclose(master.main_grad, expected) and torch.isfinite(master.main_grad).all()
    del decoded, acc
    fq.weights_changed()


@bridge_needed
def test_wo_a_einsum_casts_the_attention_output_and_the_weight():
    torch.manual_seed(5)
    o = (torch.randn(4, 2, 2, 1024) * 2).bfloat16().requires_grad_()
    w = (torch.randn(2 * 64, 1024) * 0.02).bfloat16().requires_grad_()
    view = w.view(2, 64, -1)
    y = fq._AttentionTorch().einsum(fq.WO_A_EQUATION, o, view)
    expected = torch.einsum(
        fq.WO_A_EQUATION,
        fq.mxfp8_pow2_floor(o.detach(), 32).bfloat16(),
        fq.release_weight(w.detach(), "attn.wo_a.weight").view(2, 64, -1),
    )
    assert torch.equal(y.detach(), expected)
    y.sum().backward()
    assert torch.equal(
        w.grad,
        torch.einsum("...gr,...gd->grd", torch.ones_like(y), fq.mxfp8_pow2_floor(o.detach(), 32).bfloat16()).reshape_as(
            w
        ),
    )
    assert fq._AttentionTorch().einsum("ij,jk->ik", torch.eye(2), torch.eye(2)).equal(torch.eye(2))
    assert fq._AttentionTorch().cat is torch.cat


def _routed_experts(clamp=7.0):
    """Two local experts, H = 64, I = 32."""
    from types import SimpleNamespace

    torch.manual_seed(11)
    weights = [(torch.randn(64, 64) * 0.2).bfloat16() for _ in range(2)]
    fc1 = torch.nn.Module()
    fc1._dsv41_fq_weights = lambda: weights
    fc1._dsv41_fq_hf_param = "layers.0.ffn.experts.*.w1.weight"
    experts = torch.nn.Module()
    experts.config = SimpleNamespace(
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        moe_mlp_glu_interleave_size=None,
        activation_func_clamp_value=clamp,
    )
    experts.linear_fc1 = fc1
    experts.linear_fc2 = torch.nn.Module()
    return experts, weights


def test_routed_fc2_input_is_the_fp32_swiglu(enabled, monkeypatch):
    """FC1 and the clamped SwiGLU in FP32, then q_fi; the wgrad operand is that SwiGLU rounded once to BF16."""
    monkeypatch.setattr(fq, "_release_weight_like", lambda w, hf_param: w.detach())
    experts, weights = _routed_experts(clamp=1.5)
    hidden = (torch.randn(7, 64) * 3).bfloat16()
    value, operand = fq._routed_fc2_input(experts, hidden, [3, 4])
    xq = fq.mxfp8_fi(hidden).bfloat16()
    proj = torch.cat([x.float() @ w.float().t() for x, w in zip(xq.split([3, 4]), weights)])
    gate, up = proj[:, :32].clamp(max=1.5), proj[:, 32:].clamp(-1.5, 1.5)
    assert (proj[:, :32] > 1.5).any() and (proj[:, 32:].abs() > 1.5).any()  # both clamps bite
    h = torch.nn.functional.silu(gate) * up
    assert torch.equal(value, fq.mxfp8_fi(h).bfloat16()) and torch.equal(operand, h.bfloat16())
    native_proj = proj.bfloat16()
    gate, up = native_proj[:, :32].clamp(max=1.5), native_proj[:, 32:].clamp(-1.5, 1.5)
    native = fq.mxfp8_fi(torch.nn.functional.silu(gate) * up).bfloat16()
    assert not torch.equal(native, value)


def test_routed_experts_run_with_unit_probabilities(enabled, monkeypatch):
    """The experts see unit probabilities and FC2 its precomputed input, which the wrapper removes afterwards."""
    monkeypatch.setattr(fq, "_release_weight_like", lambda w, hf_param: w.detach())
    experts, _ = _routed_experts()
    seen = {}

    def forward(hidden, tokens_per_expert, permuted_probs):
        seen["probs"] = permuted_probs
        seen["fc2_input"] = experts.linear_fc2.__dict__.get("_dsv41_fq_input")
        return hidden * 3, None

    experts.forward = forward
    hidden = torch.randn(7, 64).bfloat16()
    probs = torch.rand(7)
    out, bias = fq._routed_experts_forward(experts)(hidden, [3, 4], probs)
    assert torch.equal(seen["probs"], torch.ones(7)) and bias is None and torch.equal(out, hidden * 3)
    value, operand = seen["fc2_input"]
    assert value.shape == operand.shape == (7, 32)
    assert "_dsv41_fq_input" not in experts.linear_fc2.__dict__


@pytest.mark.parametrize("wgrad_on_input", [True, False])
def test_wgrad_multiplies_the_pre_quantization_input(enabled, wgrad_on_input):
    """``dW = dY^T X`` with the pre-quantization ``X`` (quantized for wo_b); the forward multiplies ``q_fi(X)``."""
    torch.manual_seed(3)
    module = torch.nn.Linear(64, 32, bias=False).bfloat16()
    module._dsv41_fq_weights = lambda: [module.weight]
    module.register_forward_pre_hook(fq._input_pre_hook("fi", wgrad_on_input))
    module.register_forward_hook(fq._input_post_hook)
    x = torch.randn(8, 64).bfloat16().requires_grad_()
    q = fq.mxfp8_fi(x.detach()).bfloat16()
    assert not torch.equal(q, x.detach())
    y = module(x)
    assert torch.equal(y, torch.nn.functional.linear(q, module.weight.detach()))
    dy = torch.randn_like(y)
    y.backward(dy)
    assert torch.equal(x.grad, dy @ module.weight.detach())
    assert torch.equal(module.weight.grad, dy.t() @ (x.detach() if wgrad_on_input else q))
    assert "_dsv41_fq_wgrad_operand" not in module.__dict__


def test_tf32_rounds_to_nearest_even():
    one = 1.0
    cases = {
        one + 2**-11: one,  # tie, even below
        one + 3 * 2**-11: one + 2**-9,  # tie, even above
        one + 2**-11 + 2**-20: one + 2**-10,
        -(one + 2**-11 + 2**-20): -(one + 2**-10),
        2.0**-130: 2.0**-130,  # subnormal with no low bits set
    }
    x = torch.tensor(list(cases), dtype=torch.float32)
    assert torch.equal(fq.tf32_rne(x.clone()), torch.tensor(list(cases.values()), dtype=torch.float32))
    r = torch.randn(4096) * 10
    t = fq.tf32_rne(r.clone())
    assert ((t.view(torch.int32) & 0x1FFF) == 0).all()
    assert ((t - r).abs() <= r.abs() * 2**-11).all()


def test_mhc_collapse_and_post_round_once():
    """FP32 sums of BF16 streams with FP32 coefficients, one BF16 rounding."""
    torch.manual_seed(1)
    x = torch.randn(5, 2, 4, 64).bfloat16()
    pre = torch.rand(5, 2, 4)
    want = (x.double() * pre.double().unsqueeze(-1)).sum(2)
    got = fq._mhc_collapse(x, pre)
    assert got.dtype == torch.bfloat16 and torch.equal(got, want.float().bfloat16())
    out = torch.randn(5, 2, 64).bfloat16()
    post, comb = torch.rand(5, 2, 4), torch.rand(5, 2, 4, 4)
    want = post.double().unsqueeze(-1) * out.double().unsqueeze(2) + (
        comb.double().unsqueeze(-1) * x.double().unsqueeze(3)
    ).sum(2)
    got = fq._mhc_post(comb, x, post, out, None)
    assert got.shape == (5, 2, 4, 64) and got.dtype == torch.bfloat16
    assert (got.float() - want.float().bfloat16().float()).abs().max() <= want.abs().max() * 2**-8


def test_rope_tables_are_fp32_only_when_enabled(monkeypatch):
    calls = []

    class Rope:
        def get_cached_cos_sin(self, seq_len, offset=0, dtype=torch.bfloat16, packed_seq=False, mscale=None):
            calls.append((offset, dtype, packed_seq))

    rope = Rope()
    fq._fp32_rope_tables(rope)  # megatron-core's signature: (seq_len, offset, dtype, packed_seq, cp_group, mscale)
    monkeypatch.setattr(fq, "ENABLED", False)
    rope.get_cached_cos_sin(8, 0, torch.bfloat16, True)
    rope.get_cached_cos_sin(8, dtype=torch.bfloat16)
    monkeypatch.setattr(fq, "ENABLED", True)
    rope.get_cached_cos_sin(8, 0, torch.bfloat16, True)
    rope.get_cached_cos_sin(8, dtype=torch.bfloat16, packed_seq=True)
    rope.get_cached_cos_sin(8, 2)
    bf16, f32 = torch.bfloat16, torch.float32
    assert calls == [(0, bf16, True), (0, bf16, False), (0, f32, True), (0, f32, True), (2, f32, False)]


class _GroupedFused(torch.autograd.Function):
    """TE's ``_GroupedLinear`` with fused wgrad: saves the handed weights, accumulates each wgrad into ``main_grad``."""

    @staticmethod
    def forward(ctx, x, counts, *weights):
        ctx.save_for_backward(x, *weights)
        ctx.counts = counts
        ctx.main_grads = [lambda w=w: w.main_grad for w in weights]
        ctx.refs = [__import__("weakref").ref(w) for w in weights]
        return torch.cat([r @ w.t() for r, w in zip(x.split(counts), weights)])

    @staticmethod
    def backward(ctx, dy):
        x, *weights = ctx.saved_tensors
        for r, d, main_grad, ref in zip(x.split(ctx.counts), dy.split(ctx.counts), ctx.main_grads, ctx.refs):
            main_grad().add_(d.float().t() @ r.float())
            ref().grad_added_to_main_grad = True
        dx = torch.cat([d @ w for d, w in zip(dy.split(ctx.counts), weights)])
        return (dx, None, *[torch.full_like(w, float("nan")) for w in weights])


def _moe_layer(layer, seed):
    """One MoE layer's routed experts (2 local, H = 64, I = 32) patched as ``install`` does, masters with main_grad."""
    from types import SimpleNamespace

    gen = torch.Generator().manual_seed(seed)
    experts = torch.nn.Module()
    experts.config = SimpleNamespace(gated_linear_unit=True, activation_func=torch.nn.functional.silu,
                                     moe_mlp_glu_interleave_size=None, activation_func_clamp_value=7.0)
    for name, shape, suffix in (("linear_fc1", (64, 64), "w1"), ("linear_fc2", (64, 32), "w2")):
        linear = torch.nn.Module()
        masters = [torch.nn.Parameter((torch.randn(*shape, generator=gen) * 0.2).bfloat16()) for _ in range(2)]
        for m in masters:
            m.main_grad = torch.zeros(shape)
            m.grad_added_to_main_grad = False
        linear.masters = masters
        linear._dsv41_fq_weights = lambda masters=masters: list(masters)
        linear._dsv41_fq_hf_param = f"layers.{layer}.ffn.experts.*.{suffix}.weight"
        linear._get_weight_tensors = functools.partial(
            fq._fake_quant_weights, linear, linear._dsv41_fq_weights, linear._dsv41_fq_hf_param
        )
        setattr(experts, name, linear)

    def forward(hidden, tokens_per_expert, probs):
        h = _GroupedFused.apply(hidden, tokens_per_expert, *experts.linear_fc1._get_weight_tensors())
        h = torch.nn.functional.silu(h[:, :32]) * h[:, 32:]
        return _GroupedFused.apply(h, tokens_per_expert, *experts.linear_fc2._get_weight_tensors()), None

    experts.forward = forward
    experts.forward = fq._routed_experts_forward(experts)
    return experts


def _run_moe_layers(layers, x, counts=(3, 4)):
    out = x
    for experts in layers:
        out = out + torch.cat([experts(c, list(counts), torch.ones(7))[0] for c in out.split(7)])  # three chunks
    return out


@pytest.mark.parametrize("released", [True, False])
def test_routed_expert_decodes_live_one_layer_at_a_time(enabled, monkeypatch, released):
    """Expert decodes: once per grouped linear and forward, released by the next layer, refilled for the backward and
    released when it ends; gradients are bitwise those of never-released decodes."""
    decodes = []

    def decode(w, hf_param):
        decodes.append(hf_param)
        return (w.detach().float() * 1.5).bfloat16()

    monkeypatch.setattr(fq, "_release_weight_like", decode)
    if not released:
        monkeypatch.setattr(fq._ExpertDecode, "release", lambda self: None)
    torch.manual_seed(2)
    layers = [_moe_layer(0, 1), _moe_layer(1, 2)]
    x = torch.randn(21, 64).bfloat16().requires_grad_()
    fq.weights_changed()
    fq._CACHE.forward += 1
    out = _run_moe_layers(layers, x)
    first, second = ([fq._CACHE.experts[id(getattr(e, n))] for n in ("linear_fc1", "linear_fc2")] for e in layers)
    assert len(decodes) == 8  # 2 layers x 2 linears x 2 experts: once per forward, not per chunk
    assert all(d.live for d in second) and all(d.live != released for d in first)
    out.float().square().sum().backward()
    assert len(decodes) == (12 if released else 8)  # the first layer decoded again for its backward
    assert not fq._CACHE.live and all(d.live != released for d in first + second)
    grads = [x.grad] + [m.main_grad for e in layers for n in ("linear_fc1", "linear_fc2") for m in getattr(e, n).masters]
    masters = [m for e in layers for n in ("linear_fc1", "linear_fc2") for m in getattr(e, n).masters]
    assert all(m.grad_added_to_main_grad for m in masters)

    # the reference: the decoded values as plain tensors, nothing released
    ref_x = x.detach().clone().requires_grad_()
    out_ref = ref_x
    for experts in layers:
        w1 = [decode(m, "") for m in experts.linear_fc1.masters]
        w2 = [decode(m, "") for m in experts.linear_fc2.masters]
        for m in w1 + w2:
            m.main_grad = torch.zeros(m.shape)
            m.requires_grad_()
        outs = []
        for c in out_ref.split(7):
            h = _GroupedFused.apply(c, [3, 4], *w1)
            h = torch.nn.functional.silu(h[:, :32]) * h[:, 32:]
            outs.append(_GroupedFused.apply(h, [3, 4], *w2))
        out_ref = out_ref + torch.cat(outs)
        experts._ref = w1 + w2
    out_ref.float().square().sum().backward()
    assert torch.equal(out.detach(), out_ref.detach())
    ref_grads = [ref_x.grad] + [w.main_grad for e in layers for w in e._ref]
    assert all(torch.equal(a, b) for a, b in zip(grads, ref_grads))
    fq.weights_changed()


def test_routed_expert_decodes_are_released_after_a_forward_without_autograd(enabled, monkeypatch):
    monkeypatch.setattr(fq, "_release_weight_like", lambda w, hf_param: w.detach() * 2)
    monkeypatch.setattr(fq, "install", lambda model: None)
    layers = [_moe_layer(0, 1), _moe_layer(1, 2)]
    fq.weights_changed()
    with torch.no_grad():
        fq.run_forward(None, lambda: _run_moe_layers(layers, torch.randn(21, 64).bfloat16()))
    assert not fq._CACHE.live and not any(d.live for d in fq._CACHE.experts.values())
    fq._CACHE.forward += 1  # a forward with autograd keeps the last layer for its backward; weights_changed drops it
    _run_moe_layers(layers, torch.randn(21, 64).bfloat16().requires_grad_())
    assert len(fq._CACHE.live) == 2
    fq.weights_changed()
    assert not fq._CACHE.live and not fq._CACHE.experts


@pytest.mark.skipif(not torch.cuda.is_available() or E8M0 is None, reason="needs a GPU")
@bridge_needed
def test_compiled_expert_decode_is_the_eager_decode():
    """The compiled expert decode equals the eager one bit for bit, including zero, power-of-two and -0 blocks."""
    gen = torch.Generator(device="cuda").manual_seed(4)
    for suffix, (rows, cols) in (("w1", (96, 256)), ("w2", (256, 64))):
        name = f"layers.3.ffn.experts.*.{suffix}.weight"
        weights = [(torch.randn(rows, cols, device="cuda", generator=gen) * 0.02).bfloat16() for _ in range(4)]
        w = weights[0]
        w[0, :32] = 0
        w[1, :32] = torch.tensor([2.0**-k for k in range(32)])
        w[2, :32] = 6 * 2.0**-9 * (1 + 2.0**-7)
        w[3, :32] = -w[3, :32]
        w[4, :32] = -0.0
        eager = torch.stack([fq._release_weight_like(x, name) for x in weights])
        compiled = fq._decode_experts(weights, name)
        assert torch.equal(compiled.view(torch.int16), eager.view(torch.int16))
        assert torch.equal(fq._decode_experts(weights, name.replace("layers.3", "layers.5")).view(torch.int16),
                           eager.view(torch.int16))  # one program for every layer
    assert fq.COMPILE_SECONDS > 0 and fq.EAGER_FALLBACKS == 0
    tf32 = torch.backends.cuda.matmul.allow_tf32
    try:  # a guard fails (global state changed since the compile): an eager decode, the same values, no compile
        torch.backends.cuda.matmul.allow_tf32 = not tf32
        compiled_before = fq.COMPILE_SECONDS
        again = fq._decode_experts(weights, name)
        assert fq.EAGER_FALLBACKS == 1 and fq.COMPILE_SECONDS == compiled_before
        assert torch.equal(again.view(torch.int16), eager.view(torch.int16))
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        fq.EAGER_FALLBACKS = 0


@pytest.mark.skipif(not torch.cuda.is_available() or E8M0 is None, reason="needs a GPU")
@bridge_needed
@pytest.mark.parametrize("fuse_wgrad", [True, False])
def test_te_grouped_linear_reads_the_refilled_decodes(enabled, monkeypatch, fuse_wgrad):
    """TE grouped GEMMs on refilled first-layer decodes: output and gradients bitwise as with never-released ones."""
    te = pytest.importorskip("transformer_engine.pytorch")

    def build():
        torch.manual_seed(6)
        layers = []
        for layer in range(2):
            experts = torch.nn.Module()
            for name, (k, n), suffix in (("linear_fc1", (256, 128), "w1"), ("linear_fc2", (64, 256), "w2")):
                linear = te.GroupedLinear(4, k, n, bias=False, params_dtype=torch.bfloat16, device="cuda",
                                          fuse_wgrad_accumulation=fuse_wgrad)
                masters = [getattr(linear, f"weight{i}") for i in range(4)]
                for m in masters:
                    m.data.normal_(0, 0.05)
                    if fuse_wgrad:
                        m.main_grad = torch.zeros(m.shape, dtype=torch.float32, device="cuda")
                        m.grad_added_to_main_grad = False
                original = linear._get_weight_tensors
                linear._dsv41_fq_weights = original
                linear._dsv41_fq_hf_param = f"layers.{layer}.ffn.experts.*.{suffix}.weight"
                linear._get_weight_tensors = functools.partial(fq._fake_quant_weights, linear, original,
                                                               linear._dsv41_fq_hf_param)
                setattr(experts, name, linear)

            def forward(hidden, counts, probs, experts=experts):
                h = experts.linear_fc1(hidden, counts)
                h = torch.nn.functional.silu(h[:, :64]) * h[:, 64:]
                return experts.linear_fc2(h, counts), None

            experts.forward = forward
            experts.forward = fq._routed_experts_forward(experts)
            layers.append(experts)
        return layers

    monkeypatch.setattr(fq, "_routed_fc2_input", lambda experts, hidden, counts: None)
    results = []
    for released in (True, False):
        with pytest.MonkeyPatch.context() as mp:
            if not released:
                mp.setattr(fq._ExpertDecode, "release", lambda self: None)
            layers = build()
            fq.weights_changed()
            fq._CACHE.forward += 1
            x = (torch.randn(3 * 40, 256, device="cuda") * 0.5).bfloat16().requires_grad_()
            out = x
            for experts in layers:
                out = out + torch.cat([experts(c, [8, 16, 0, 16], torch.ones(40, device="cuda"))[0]
                                       for c in out.split(40)])
            if released:
                assert not any(fq._CACHE.experts[id(layers[0].linear_fc1)].live for _ in [0])
            out.float().square().sum().backward()
            assert not fq._CACHE.live
            masters = [getattr(getattr(e, n), f"weight{i}") for e in layers for n in ("linear_fc1", "linear_fc2")
                       for i in range(4)]
            grads = [m.main_grad if fuse_wgrad else m.grad for m in masters]
            results.append([out.detach(), x.grad] + grads)
            fq.weights_changed()
    assert all(torch.equal(a.view(torch.int16) if a.dtype == torch.bfloat16 else a, b.view(torch.int16)
                           if b.dtype == torch.bfloat16 else b) for a, b in zip(*results))
    # every expert with tokens has a gradient (expert 2 of each linear gets none)
    assert all(torch.isfinite(g).all() and (g.abs().sum() > 0) == (i % 4 != 2) for i, g in enumerate(results[0][2:]))


def test_backward_recompute_reuses_the_decodes_with_its_own_nodes(enabled):
    """A recompute in the backward (selective MoE recompute) reads the forward's decodes through its own nodes."""
    module = torch.nn.Linear(64, 32, bias=False)
    seen, handed = [], []

    def decode(w, hf_param):
        seen.append(1)
        return w.detach() * 2

    class Recompute(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 1

        @staticmethod
        def backward(ctx, grad):
            with torch.enable_grad():
                for _ in range(2):  # two chunks recomputed in this backward
                    handed.append(fq._fake_quant_weights(module, lambda: [module.weight], "attn.wq_a.weight")[0])
            return grad

    fq.weights_changed()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(fq, "_release_weight_like", decode)
        fq._CACHE.forward += 1
        first = fq._fake_quant_weights(module, lambda: [module.weight], "attn.wq_a.weight")[0]
        Recompute.apply(torch.ones(3, requires_grad=True)).sum().backward()
    assert len(seen) == 1 and handed[0] is handed[1] and handed[0] is not first
    assert torch.equal(handed[0].detach(), first.detach())
    fq.weights_changed()


def test_wo_a_einsum_is_the_only_one_with_its_equation():
    pytest.importorskip("megatron.core")
    import inspect

    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attn,
    )

    source = inspect.getsource(dsv4_attn)
    assert source.count(f'torch.einsum("{fq.WO_A_EQUATION}"') == 1
    assert source.count("einsum(") == 1 and dsv4_attn.torch is torch


def test_installed_hooks_follow_the_switch(monkeypatch):
    module = torch.nn.Linear(64, 32, bias=False)
    module._dsv41_fq_weights = lambda: [module.weight]
    hook = fq._input_pre_hook("fi", wgrad_on_input=True)
    x = torch.randn(4, 64).bfloat16()
    monkeypatch.setattr(fq, "ENABLED", False)
    assert hook(module, (x,)) is None
    assert fq._fake_quant_weights(module, lambda: [module.weight], "attn.wq_a.weight")[0] is module.weight
    monkeypatch.setattr(fq, "ENABLED", True)
    assert torch.equal(hook(module, (x,))[0], fq.mxfp8_fi(x).bfloat16())
    fq.weights_changed()


@bridge_needed
def test_fake_quant_points_are_the_bridges_quantized_weights():
    """Every installed point is a bridge-mapped FP8 / MXFP4 release weight of the same name, and vice versa."""
    import fnmatch
    from types import SimpleNamespace

    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.bridge import (
        DeepSeekV41Bridge,
    )

    bridge = object.__new__(DeepSeekV41Bridge)
    bridge.hf_config = SimpleNamespace(
        num_hidden_layers=2,
        compress_ratios=[2, 1],
        kv_source_layer_ids=[0, 1],
        index_source_layer_ids=[0, 1],
        engram_layer_ids=[1],
    )
    pairs = []
    for mapping in bridge.mapping_registry().mappings:
        hf = mapping.hf_param if isinstance(mapping.hf_param, dict) else {"": mapping.hf_param}
        for hf_name in hf.values():
            pairs.append((mapping.megatron_param, hf_name))
    quantized = {
        "wq_a",
        "wkv",
        "wq_b",
        "wo_b",
        "indexer.wq_b",
        "shared_experts.w1",
        "shared_experts.w2",
        "experts.*.w1",
        "experts.*.w2",
        "engram.wkv",
    }
    covered = set()
    for suffix, (hf_suffix, _, _) in fq._LINEARS.items():
        layer = 1 if suffix.startswith(("mlp.", "engram.")) else 0
        hybrid = 2 * layer + (1 if suffix.startswith("mlp.") else 0)
        name = f"decoder.layers.{hybrid}.{'' if suffix.startswith('engram.') else 'inner_layer.'}{suffix}.weight"
        hits = [hf for meg, hf in pairs if fnmatch.fnmatchcase(name, meg) or fnmatch.fnmatchcase(name + "0", meg)]
        assert hits, f"{name} is not a bridge-mapped weight"
        expected = f"layers.{layer}.{hf_suffix}"
        assert any(fnmatch.fnmatchcase(expected.replace("*", "0"), hf.replace("*", "0")) for hf in hits), (name, hits)
        covered.add(hf_suffix.removeprefix("attn.").removeprefix("ffn.").removesuffix(".weight"))
    assert covered == quantized
    wo_a = [hf for meg, hf in pairs if meg.endswith("self_attention.linear_o_group_proj")]
    assert wo_a == ["layers.0.attn.wo_a.weight", "layers.1.attn.wo_a.weight"]


def _engine_attention_reference(query, kv, sink, idxs, softmax_scale):
    """The engine leaf's program, one row and head at a time in FP64 except its own roundings (BF16 P; FP32 c)."""
    sq, b, heads, d = query.shape
    c = float(torch.tensor(softmax_scale * float(torch.tensor(1.44269504, dtype=torch.float32)), dtype=torch.float32))
    o = torch.zeros(sq, b, heads, d, dtype=torch.float64)
    scale = torch.zeros(sq, b, heads, dtype=torch.float64)
    for t in range(sq):
        for h in range(heads):
            m, l, acc = -1e30, 0.0, torch.zeros(d, dtype=torch.float64)
            slots = idxs[0, t].tolist()
            slots += [-1] * (-len(slots) % 64)
            for s0 in range(0, len(slots), 64):
                keys = [j for j in slots[s0 : s0 + 64] if j >= 0]
                if not keys:
                    continue  # an empty step: max -inf, no rescale, nothing added
                logits = (query[t, 0, h].double() @ kv[keys, 0].double().t()).float().double()
                mt = float(torch.tensor(float(logits.max()), dtype=torch.float32) * c)
                if mt - m > 6:
                    new = max(mt, m)
                    a, m = 2.0 ** (m - new), new
                    acc, l = acc * a, l * a
                p = torch.exp2(logits * c - m)
                l += float(p.sum())
                acc += p.bfloat16().double() @ kv[keys, 0].double()
            o[t, 0, h] = acc
            scale[t, 0, h] = 0.0 if l == 0 else 1.0 / (l + 2.0 ** (float(sink[h]) * 1.44269504 - m))
    return o, scale


def test_attention_is_recomputed_as_the_engine_does(enabled):
    """The FP32 output and scale follow the engine's program; outside a fake-quant attention forward nothing is kept."""
    torch.manual_seed(2)
    sq, b, heads, d = 9, 1, 2, 64
    query = (torch.randn(sq, b, heads, d) * 2).bfloat16()
    kv = (torch.randn(sq, b, d) * 2).bfloat16()
    sink = torch.randn(heads)
    # 70 window slots (two steps: a step with pads in place) and 4 "compressed" slots
    window = torch.arange(sq)[:, None] - torch.arange(69, -1, -1)[None, :]
    window = torch.where(window < 0, -1, window)
    compressed = torch.tensor([2, -1, 0, 1]).expand(sq, 4)  # score order; the engine lists positions ascending
    groups = (window[None], compressed[None])
    idxs = torch.cat([window, torch.tensor([0, 1, 2, -1]).expand(sq, 4)], dim=-1)[None]
    assert torch.equal(fq._slot_order(groups), idxs.int())
    out = torch.empty(sq, b, heads * d).bfloat16()
    fq.attention_fp32(out, query, kv, sink, groups, 0.3)
    assert "o" not in fq._ATTENTION  # not inside a fake-quant attention forward
    fq._ATTENTION["active"] = True
    try:
        fq.attention_fp32(out, query, kv, sink, groups, 0.3, rows_per_chunk=4)
        got, scale = fq._ATTENTION.pop("o"), fq._ATTENTION.pop("scale")
    finally:
        fq._ATTENTION.clear()
    assert got.dtype == scale.dtype == torch.float32 and got.shape == (sq, b, heads, d)
    want, want_scale = _engine_attention_reference(query, kv, sink, idxs, 0.3)
    assert torch.allclose(got.double(), want, rtol=1e-5, atol=1e-5)
    assert torch.allclose(scale.double(), want_scale, rtol=1e-5)


def test_attention_output_cast_folds_the_normalization():
    torch.manual_seed(3)
    o = torch.randn(3, 2, 64) * 40  # unnormalized
    scale = torch.rand(3, 2) * 0.1
    got = fq.attention_output_fp32(o, scale)
    v = (o * scale[..., None]).unflatten(-1, (-1, 32))
    amax = torch.clamp(v.abs().amax(-1, keepdim=True), min=1e-4)
    e = torch.ceil(torch.log2(amax / 448))
    want = ((o.unflatten(-1, (-1, 32)) * (scale[..., None, None] * torch.exp2(-e))).to(torch.float8_e4m3fn).float()
            * torch.exp2(e)).flatten(-2)
    assert torch.equal(got, want)
    # the floor applies to the normalized amax
    tiny = fq.attention_output_fp32(torch.full((1, 1, 32), 1e-3), torch.full((1, 1), 1e-3))
    assert torch.equal(tiny, (torch.full((1, 1, 32), 1e-6) * 2.0**22).to(torch.float8_e4m3fn).float() * 2.0**-22)


def test_wo_a_casts_the_recorded_engine_output(enabled, monkeypatch):
    monkeypatch.setattr(fq, "_release_weight_like", lambda w, hf_param: w.detach())
    torch.manual_seed(4)
    cast = (torch.randn(3, 1, 2, 64) * 3).bfloat16()
    o = torch.randn(3, 1, 2, 64).bfloat16().requires_grad_()
    w = (torch.randn(2 * 32, 64) * 0.1).bfloat16()
    view = w.view(2, 32, 64)
    fq._ATTENTION["cast"] = cast.float().view(3, 1, 4, 32)  # any layout with o's element order
    try:
        y = fq._AttentionTorch().einsum(fq.WO_A_EQUATION, o, view)
    finally:
        fq._ATTENTION.clear()
    assert torch.equal(y, torch.einsum(fq.WO_A_EQUATION, cast, view))
    y.float().sum().backward()  # straight through to o
    assert torch.equal(o.grad, torch.einsum("...gr,grd->...gd", torch.ones_like(y), view))
    fq.weights_changed()


def test_inverse_rope_rotates_and_casts_the_fp32_output():
    calls = []

    def rope(t, cos, sin, *args, inverse=False, **kwargs):
        calls.append((t.dtype, inverse))
        return t * 2

    wrapped = fq._inverse_rope(rope)
    t = torch.ones(2, 1, 1, 32).bfloat16()
    cos = sin = torch.zeros(2, 4)
    o, scale = torch.full((2, 1, 32), 3.0), torch.full((2, 1), 0.5)
    fq._ATTENTION.update(active=True, o=o)
    try:
        assert torch.equal(wrapped(t, cos, sin, 0, 4, inverse=False), t * 2)  # not the output's inverse RoPE
        assert "cast" not in fq._ATTENTION
        fq._ATTENTION.update(o=o, scale=scale)
        assert torch.equal(wrapped(t, cos, sin, 0, 4, inverse=True), t * 2)
        cast = fq._ATTENTION["cast"]
    finally:
        fq._ATTENTION.clear()
    assert torch.equal(cast, fq.attention_output_fp32(torch.full((2, 1, 1, 32), 6.0), scale.view(2, 1, 1)))
    assert torch.equal(cast, torch.full((2, 1, 1, 32), 3.0))
    assert calls == [(torch.bfloat16, False), (torch.bfloat16, True), (torch.float32, True)]


def _bf16(x: float) -> float:
    return float(torch.tensor(x, dtype=torch.float64).float().bfloat16().float())


def test_index_scores_fold_the_heads_in_bf16():
    """Per head bf16(relu(q . k)), four BF16 fma chains over heads 4i + c, then (c0 + c2) + (c1 + c3)."""
    torch.manual_seed(5)
    s, b, h, d, t = 3, 1, 8, 16, 5
    q = torch.randn(s, b, h, d).bfloat16().float()
    k = torch.randn(t, b, d).bfloat16().float()
    weights = (torch.randn(s, b, h) * 2.0**-6).bfloat16().float()
    got = fq.index_scores(q, k, weights)
    assert got.shape == (s, b, t) and torch.equal(got.bfloat16().float(), got)
    for i in range(s):
        for j in range(t):
            per_head = [_bf16(max(float((q[i, 0, hh].double() * k[j, 0].double()).sum()), 0.0)) for hh in range(h)]
            chains = []
            for c in range(4):
                acc = 0.0
                for hh in range(c, h, 4):  # fma.rn: the exact product plus acc, rounded once
                    acc = _bf16(acc + per_head[hh] * float(weights[i, 0, hh]))
                chains.append(acc)
            want = _bf16(_bf16(chains[0] + chains[2]) + _bf16(chains[1] + chains[3]))
            assert float(got[i, 0, j]) == want, (i, j)
    # the native FP32 sum differs from the fold
    native = (torch.einsum("sbhd,tbd->sbht", q, k).relu() * weights.unsqueeze(-1)).sum(dim=2)
    assert not torch.equal(native, got)


def test_index_topk_breaks_ties_to_the_lower_position():
    scores = torch.tensor([[1.0, 3.0, 2.0, 3.0, float("-inf"), 2.0]])
    vals, idxs = fq.index_topk(scores, 4)
    assert idxs.tolist() == [[1, 3, 2, 5]] and vals.tolist() == [[3.0, 3.0, 2.0, 2.0]]
    assert torch.equal(fq.index_topk(scores.expand(2, -1), 6)[1][1], torch.tensor([1, 3, 2, 5, 0, 4]))


def test_index_weight_scale_is_a_power_of_two():
    """The indexer's weights stay BF16 values after native's scale (the engine pre-scales by an exact 2^-k)."""
    scale = 128**-0.5 * 32**-0.5
    w = torch.randn(1000).bfloat16().float()
    assert torch.equal((w * scale).bfloat16().float(), w * scale)


# Row-parallel linears (wo_b, shared FC2) under tensor parallelism: FP32 partials, FP32 reduction


def _two_rank_row_parallel(monkeypatch, seq, n, k):
    """Rank 0 of a TP-2 sequence-parallel row-parallel linear; fake collectives supply rank 1's partial and gradient."""
    torch.manual_seed(11)
    x = (torch.randn(seq, 1, k) * 4).bfloat16()
    w = (torch.randn(n, k) * 0.05).bfloat16()
    half = k // 2
    x0, x1, w0, w1 = x[..., :half], x[..., half:], w[:, :half].contiguous(), w[:, half:].contiguous()
    p1 = fq._mm_fp32(x1.reshape(seq, half), w1.t()).view(seq, 1, n)
    dy1 = torch.randn(seq // 2, 1, n).bfloat16()
    monkeypatch.setattr(fq, "_reduce_scatter", lambda part, group: (part + p1)[: seq // 2])
    monkeypatch.setattr(fq, "_all_gather", lambda dy, group: torch.cat([dy, dy1]))
    return x0, x1, w0, w1, dy1


@pytest.mark.parametrize("fused", [False, True])
def test_row_parallel_reduces_fp32_partials(monkeypatch, fused):
    seq, n, k = 16, 64, 128
    x0, x1, w0, w1, dy1 = _two_rank_row_parallel(monkeypatch, seq, n, k)
    p0 = fq._mm_fp32(x0.reshape(seq, -1), w0.t()).view(seq, 1, n)
    p1 = fq._mm_fp32(x1.reshape(seq, -1), w1.t()).view(seq, 1, n)
    x = x0.clone().requires_grad_()
    master = w0.clone().requires_grad_()
    if fused:
        master.main_grad = torch.zeros(n, k // 2)
        master.grad_added_to_main_grad = False
    out = fq._RowParallelFP32.apply(x, master, None, True, fused, False)
    assert out.dtype == torch.bfloat16 and torch.equal(out, (p0 + p1)[: seq // 2].bfloat16())
    te_like = (p0.bfloat16() + p1.bfloat16())[: seq // 2]  # TE: BF16 partials, BF16 reduction
    assert not torch.equal(out, te_like)
    dy0 = torch.randn_like(out)
    out.backward(dy0)
    dy = torch.cat([dy0, dy1]).reshape(seq, n).double()
    assert torch.allclose(x.grad.double().reshape(seq, -1), dy @ w0.double(), rtol=1e-2, atol=1e-2)
    want = dy.t() @ x0.double().reshape(seq, -1)
    if fused:
        assert master.grad_added_to_main_grad and torch.allclose(master.main_grad.double(), want, rtol=1e-5, atol=1e-4)
    else:
        assert torch.allclose(master.grad.double(), want, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("fused", [False, True])
def test_overlapped_shared_expert_reduces_like_the_row_parallel_linear(monkeypatch, fused):
    # The overlapped shared expert (FP32 partial, then ``_ReduceFP32``) is bitwise the fused row-parallel linear.
    seq, n, k = 16, 64, 128
    x0, x1, w0, w1, dy1 = _two_rank_row_parallel(monkeypatch, seq, n, k)
    dy0 = torch.randn(seq // 2, 1, n).bfloat16()
    runs = []
    for overlapped in (False, True):
        x = x0.clone().requires_grad_()
        master = w0.clone().requires_grad_()
        if fused:
            master.main_grad = torch.zeros(n, k // 2)
            master.grad_added_to_main_grad = False
        if overlapped:
            part = fq._RowParallelFP32.apply(x, master, None, True, fused, False, False)
            assert part.dtype == torch.float32 and part.shape == (seq, 1, n)
            out = fq._ReduceFP32.apply(part, None, True, torch.bfloat16)
        else:
            out = fq._RowParallelFP32.apply(x, master, None, True, fused, False)
        out.backward(dy0)
        runs.append((out, x.grad, master.main_grad if fused else master.grad))
    (out, dx, dw), (out2, dx2, dw2) = runs
    assert out2.dtype == torch.bfloat16 and torch.equal(out, out2) and torch.equal(dx, dx2) and torch.equal(dw, dw2)


def test_overlapped_post_forward_comm_follows_the_switch(monkeypatch):
    shared_experts = pytest.importorskip("megatron.core.transformer.moe.shared_experts", reason="needs megatron-core")
    seq, n, k = 8, 32, 64
    x0, x1, w0, w1, _ = _two_rank_row_parallel(monkeypatch, seq, n, k)
    p1 = fq._mm_fp32(x1.reshape(seq, -1), w1.t()).view(seq, 1, n)
    state = shared_experts.SharedExpertState
    shared = shared_experts.SharedExpertMLP.__new__(shared_experts.SharedExpertMLP)
    torch.nn.Module.__init__(shared)
    shared.config = type("Config", (), {"moe_shared_expert_overlap": True, "sequence_parallel": True})()
    shared.linear_fc2 = type("FC2", (), {"parallel_mode": None, "_dsv41_fq_out_dtype": torch.bfloat16})()
    shared.tp_group, shared.stream = None, torch.cuda.current_stream() if torch.cuda.is_available() else None
    calls = []
    shared.post_forward_comm = lambda: calls.append("megatron")
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: contextlib.nullcontext())
    comm = fq._overlapped_post_forward_comm(shared)
    monkeypatch.setattr(fq, "ENABLED", False)
    comm()
    assert calls == ["megatron"]
    monkeypatch.setattr(fq, "ENABLED", True)
    part = fq._mm_fp32(x0.reshape(seq, -1), w0.t()).view(seq, 1, n)
    shared._overlap_state, shared.cached_fc2_output = state.FC2_FORWARD_DONE, part
    comm()
    assert calls == ["megatron"] and shared._overlap_state == state.POST_FORWARD_COMM_DONE
    assert shared.cached_fc2_output is None and torch.equal(shared.cached_output, (part + p1)[: seq // 2].bfloat16())


def test_row_parallel_forward_follows_the_switch(monkeypatch):
    pytest.importorskip("megatron.core.extensions.transformer_engine", reason="needs megatron-core with TE")
    seq, n, k = 8, 32, 64
    x0, _, w0, _, _ = _two_rank_row_parallel(monkeypatch, seq, n, k)
    te_calls = []
    module = type("RowLinear", (), {})()
    module.parallel_mode, module.tp_size, module.use_bias, module.te_return_bias = "row", 2, False, False
    module.tp_group, module.sequence_parallel, module.fuse_wgrad_accumulation = None, True, False
    module.disable_parameter_transpose_cache, module.is_first_microbatch = True, True
    module.forward = lambda x: te_calls.append(x) or ("te", None)
    module._get_weight_tensors = lambda: [w0]
    forward = fq._row_parallel_fp32_forward(module)
    monkeypatch.setattr(fq, "ENABLED", False)
    assert forward(x0) == ("te", None) and len(te_calls) == 1
    monkeypatch.setattr(fq, "ENABLED", True)
    out, bias = forward(x0)
    assert bias is None and out.shape == (seq // 2, 1, n) and len(te_calls) == 1 and not module.is_first_microbatch
