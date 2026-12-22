"""Fake-quantize native DeepSeek-V4.1 training at vLLM 0.33 SM100's quantization points (``SKYRL_DSV41_FAKE_QUANT``).
Each value equals the engine's operand bit for bit (FP32 where it keeps FP32); gradients pass straight through."""

import functools
import math
import os
import weakref
from contextlib import contextmanager

import torch
from loguru import logger

RECIPE = "vllm_sm100"
# Installed hooks read this per call (``attention.FAKE_QUANT_KV`` carries it for the KV points).
ENABLED = os.environ.get("SKYRL_DSV41_FAKE_QUANT", "") == RECIPE

E4M3_MAX = 448.0
E2M1_MAX = 6.0
MX_BLOCK = 32  # MXFP8 activations, MXFP4 weights (1 x 32 along K), FP8 weights (32 x 32)
NVFP4_BLOCK = 16
INDEX_BLOCK = 128
KV_ROPE_DIM = 64  # the KV's last 64 dims carry RoPE
MIN_SCALE_EXP = -22  # 2^ceil(log2(1e-4 / 448)); DeepGEMM's kMinSFExponent - 127
# RN-even E2M1: a midpoint goes to the even code (up at 0.75, 1.75 and 3.5, down at the others).
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_TIES_UP = (0.75, 1.75, 3.5)


class _StraightThrough(torch.autograd.Function):
    """Forward: ``value`` (computed without autograd); backward: the identity to ``x``."""

    @staticmethod
    def forward(ctx, x, value):
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def straight_through(x: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    assert value.shape == x.shape and value.dtype == x.dtype, (tuple(value.shape), value.dtype, x.dtype)
    if not (torch.is_grad_enabled() and x.requires_grad):
        return value
    return _StraightThrough.apply(x, value)


# Quantize -> dequantize: exact FP32 results; the last dim must be a multiple of the block.


def _blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    assert x.size(-1) % block == 0, f"last dim {x.size(-1)} is not a multiple of the {block}-wide quantization block"
    return x.float().unflatten(-1, (-1, block))


def _pow2(exp: torch.Tensor) -> torch.Tensor:
    """Exact FP32 ``2^exp`` for int32 ``exp`` in [-127, 127] (bit construction; -127 is the one subnormal)."""
    normal = ((exp + 127).clamp(min=1) << 23).view(torch.float32)
    return torch.where(exp >= -126, normal, torch.full_like(normal, 2.0**-127))


def _e4m3(y: torch.Tensor) -> torch.Tensor:
    """``cvt.rn.satfinite.e4m3`` of FP32 ``y``, as FP32."""
    return y.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def _ceil_log2(x: torch.Tensor) -> torch.Tensor:
    """Exact ``ceil(log2(x))`` of positive normal FP32 ``x`` from its bits, int32."""
    bits = x.view(torch.int32)
    return ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)


def mxfp8_fi(x: torch.Tensor, block: int = MX_BLOCK) -> torch.Tensor:
    """``q_fi``: FlashInfer's ``float_to_ue8m0_fast`` / ``ue8m0_to_inv_scale_fast`` / ``cvt.rn.satfinite.e4m3``."""
    v = _blocks(x, block)
    nm = v.abs().amax(dim=-1, keepdim=True) * v.new_tensor(1.0 / E4M3_MAX)  # fl(amax * fl(1/448))
    bits = nm.view(torch.int32)
    exp, mant = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    # Round up when the mantissa is nonzero, except for subnormal nm <= 2^-127; clamp to 254; nm <= 0 -> 0.
    bump = (mant != 0) & ~((exp == 0) & (mant <= 0x400000))
    e = torch.where(nm <= 0, 0, (exp + bump.to(torch.int32)).clamp(max=254))
    inv = torch.where(e == 0, 0.0, ((254 - e) << 23).view(torch.float32))  # 2^(127 - e); e = 0 -> 0
    return (_e4m3(v * inv) * _pow2(e - 127)).flatten(-2)


def mxfp8_pow2_floor(x: torch.Tensor, block: int) -> torch.Tensor:
    """``2^max(ceil(log2(amax / 448)), -22)`` scales on BF16 ``x``: the window KV, indexer q / k, attention output and
    DeepGEMM ``QuantizeToFP8`` rules, which all coincide for BF16 inputs (hence BF16 only)."""
    assert x.dtype == torch.bfloat16, f"the floored E4M3 rule is emulated for BF16 inputs only, got {x.dtype}"
    v = _blocks(x, block)
    amax = v.abs().amax(dim=-1, keepdim=True)
    e = _ceil_log2(torch.clamp(amax, min=1e-4) / E4M3_MAX).clamp(min=MIN_SCALE_EXP)
    return (_e4m3(v * _pow2(-e)) * _pow2(e)).flatten(-2)


def attention_output_fp32(o: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The engine's attention output cast on the unnormalized FP32 ``o [..., heads, head_dim]`` with its normalization
    ``scale [..., heads]`` folded in, per 32 dims of a head (1e-4 floor on the normalized amax)."""
    assert o.dtype == torch.float32 and scale.shape == o.shape[:-1], (o.dtype, tuple(scale.shape), tuple(o.shape))
    v = _blocks(o, MX_BLOCK)
    s = scale.float()[..., None, None]
    amax = torch.clamp(v.abs().amax(dim=-1, keepdim=True) * s, min=1e-4)
    e = _ceil_log2(amax / E4M3_MAX)
    return (_e4m3(v * (s * _pow2(-e))) * _pow2(e)).flatten(-2)


def _e2m1(q: torch.Tensor) -> torch.Tensor:
    """``cvt.rn.satfinite.e2m1`` of FP32 ``q``, as FP32 (sign kept, -0 included)."""
    a = q.abs()
    idx = torch.bucketize(a, q.new_tensor(_E2M1_MIDPOINTS))  # midpoints go down
    for tie in _E2M1_TIES_UP:
        idx = idx + (a == tie).to(idx.dtype)
    return torch.copysign(q.new_tensor(_E2M1_GRID)[idx], q)


def nvfp4_kv(x: torch.Tensor) -> torch.Tensor:
    """vLLM's NVFP4 compressed-KV record (``_rope_quant_insert_nvfp4_kernel``) on FP32 ``x``."""
    v = _blocks(x, NVFP4_BLOCK)
    amax = v.abs().amax(dim=-1, keepdim=True)
    scale = _e4m3((amax * v.new_tensor(1.0 / E2M1_MAX)).clamp(2.0**-9, E4M3_MAX))
    return (_e2m1(v / scale) * scale).flatten(-2)


# Activation points (straight-through)


def _fq(x: torch.Tensor, quantize) -> torch.Tensor:
    with torch.no_grad():
        value = quantize(x.detach()).to(x.dtype)
    return straight_through(x, value)


def window_kv(kv: torch.Tensor) -> torch.Tensor:
    """Window KV MXFP8 record: per 32 of the 512 dims, on the BF16-rounded RoPE output."""
    return _fq(kv, functools.partial(mxfp8_pow2_floor, block=MX_BLOCK))


def compressed_kv(kv: torch.Tensor, kv_fp32: torch.Tensor) -> torch.Tensor:
    """Compressed KV NVFP4 record: the writer quantizes the FP32 RoPE (``kv_fp32``); the gradient flows to ``kv``."""
    assert kv_fp32.dtype == torch.float32 and kv_fp32.shape == kv.shape
    with torch.no_grad():
        value = nvfp4_kv(_writer_nope_rotation(kv_fp32)).to(kv.dtype)  # at most 6 significant bits: exact in BF16
    return straight_through(kv, value)


def _writer_nope_rotation(x: torch.Tensor) -> torch.Tensor:
    """The writer also rotates NoPE pairs by (cos, sin) = (1, 0), which can turn a -0 into +0."""
    even, odd = x[..., :-KV_ROPE_DIM].unflatten(-1, (-1, 2)).unbind(-1)
    nope = torch.stack((even - odd * 0.0, odd + even * 0.0), dim=-1).flatten(-2)
    return torch.cat((nope, x[..., -KV_ROPE_DIM:]), dim=-1)


def index_k(k: torch.Tensor) -> torch.Tensor:
    """Indexer key cache (``indexer_k_store``, FP8 path): one E4M3 scale per 128-dim key."""
    return _fq(k, functools.partial(mxfp8_pow2_floor, block=INDEX_BLOCK))


def index_q(q: torch.Tensor) -> torch.Tensor:
    """Indexer query: one E4M3 scale per (token, head); a power of two, so where it is applied changes no bit."""
    return _fq(q, functools.partial(mxfp8_pow2_floor, block=INDEX_BLOCK))


def index_scores(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Indexer logits as DeepGEMM's SM100 MQA kernel computes them: per head ``bf16(relu(q . k))``, four BF16 fma chains
    over heads ``4i + c``, then ``(c0 + c2) + (c1 + c3)`` in BF16. Returns ``[s, b, t]`` FP32 holding BF16 values."""
    heads = q.size(2)
    assert heads % 4 == 0, heads
    d = torch.einsum("sbhd,tbd->sbht", q.float(), k.float())
    s = d.relu_().bfloat16().float()
    w = weights.float()
    chains = []
    for c in range(4):
        acc = torch.zeros_like(s[:, :, 0])
        for h in range(c, heads, 4):  # the product of two BF16 values is exact in FP32: one rounding, to BF16
            acc = torch.addcmul(acc, s[:, :, h], w[:, :, h, None]).bfloat16().float()
        chains.append(acc)
    low = (chains[0] + chains[2]).bfloat16().float()
    high = (chains[1] + chains[3]).bfloat16().float()
    return (low + high).bfloat16().float()


def index_topk(scores: torch.Tensor, k: int):
    """``torch.topk`` under the engine's top-k order: score descending, ties to the lower position (``dsa_topk``)."""
    order = scores.sort(dim=-1, descending=True, stable=True)
    return order.values[..., :k], order.indices[..., :k]


def attention_output(o: torch.Tensor) -> torch.Tensor:
    """FlashMLA mega attention's FP8 output cast, per 32 dims of one head (``wo_a``'s input)."""
    return _fq(o, functools.partial(mxfp8_pow2_floor, block=MX_BLOCK))


_ACTIVATION_RULES = {
    "fi": mxfp8_fi,
    "dg": functools.partial(mxfp8_pow2_floor, block=MX_BLOCK),
}


# Weights: the decode of the weight sync's export


def release_weight(weight: torch.Tensor, hf_param: str) -> torch.Tensor:
    """``decode(export(weight))`` of a 2-D BF16 weight: MXFP4 1 x 32 for routed experts, else FP8 32 x 32."""
    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41 import bridge

    rows, cols = weight.shape
    mxfp4 = ".ffn.experts." in hf_param
    shape = (rows, cols // MX_BLOCK) if mxfp4 else (math.ceil(rows / MX_BLOCK), math.ceil(cols / MX_BLOCK))
    # The release's scales are E8M0; the export reads only their shape and dtype.
    source_scale = torch.empty(shape, dtype=torch.float8_e8m0fnu, device="meta")
    q_weight, q_scale = bridge.requantize_like_release(hf_param, weight.detach(), source_scale)
    return bridge.dequantize_like_release(hf_param, q_weight, q_scale, dtype=weight.dtype)


class _WeightStraightThrough(torch.autograd.Function):
    """Straight-through decoded weight. Under gradient-accumulation fusion TE marks the tensor it was handed
    ``grad_added_to_main_grad``; backward moves the mark to the master so DDP's hook skips the placeholder gradient."""

    @staticmethod
    def forward(ctx, weight, value):
        out = value.view_as(value)
        ctx.weight = weight
        ctx.out = weakref.ref(out)
        return out

    @staticmethod
    def backward(ctx, grad):
        out = ctx.out()
        if out is not None and getattr(out, "grad_added_to_main_grad", False):
            ctx.weight.grad_added_to_main_grad = True
        return grad, None


def decoded_weight(weight: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """``value`` straight-through to ``weight``, with ``weight``'s ``main_grad`` for gradient-accumulation fusion."""
    assert value.shape == weight.shape and value.dtype == weight.dtype, (tuple(value.shape), value.dtype, weight.dtype)
    if not (torch.is_grad_enabled() and weight.requires_grad):
        return value
    out = _WeightStraightThrough.apply(weight, value)
    for attr in ("main_grad", "zero_out_wgrad"):
        if hasattr(weight, attr):
            setattr(out, attr, getattr(weight, attr))
    if hasattr(weight, "grad_added_to_main_grad"):
        out.grad_added_to_main_grad = False
    return out


class _ExpertDecode:
    """One grouped linear's ``[E, N, K]`` expert decode for one forward. Too large to keep for the step: released when
    another layer decodes, refilled in place for the backward (TE's saved views keep their identity and version)."""

    def __init__(self, module, key, owner, weights, hf_param):
        self.module = weakref.ref(module)
        self.key = key  # (generation, forward, the weights' storages)
        self.owner = owner  # (layer, generation, forward): the decodes live together
        self.weights = weights
        self.hf_param = hf_param
        self.value = _decode_experts(weights, hf_param)
        self.nbytes = self.value.untyped_storage().nbytes()

    @property
    def live(self) -> bool:
        return self.value.untyped_storage().nbytes() > 0

    def release(self):
        self.value.untyped_storage().resize_(0)

    def refill(self):
        decoded = _decode_experts(self.weights, self.hf_param)
        storage = self.value.untyped_storage()
        storage.resize_(self.nbytes)
        # Written through an alias: an in-place write to ``value`` would bump the version its saved views carry.
        alias = decoded.new_empty(0).set_(storage, self.value.storage_offset(), self.value.shape, self.value.stride())
        alias.copy_(decoded)


class _WeightCache:
    """Decoded weights: dense ones once per weight version and storage (until ``invalidate``), routed experts once per
    forward (``_ExpertDecode``). A module's decodes are shared by its MLP chunks; a backward recompute gets its own."""

    def __init__(self):
        self.generation = 0
        self.forward = 0  # model forwards started (``run_forward``)
        self.values = {}  # id(weight) -> (weakref(weight), stamp, decode)
        self.modules = {}  # id(module) -> (weakref(module), key, tensors handed to the module)
        self.experts = {}  # id(grouped module) -> its _ExpertDecode in the latest forward
        self.live = []  # the _ExpertDecodes holding memory: one MoE layer's in one forward
        self.callback_task = None  # the backward that releases them when it ends

    def invalidate(self):
        self.generation += 1
        self.values.clear()
        self.modules.clear()
        self.release_experts()
        self.experts.clear()

    def decode(self, weight: torch.Tensor, compute) -> torch.Tensor:
        stamp = (self.generation, _storage_stamp(weight))
        hit = self.values.get(id(weight))
        if hit is None or hit[0]() is not weight or hit[1] != stamp:
            self.values.pop(id(weight), None)  # free the stale decode before making the new one
            with torch.no_grad():
                hit = (weakref.ref(weight), stamp, compute())
            self.values[id(weight)] = hit
        return hit[2]

    def decode_group(self, module, weights, hf_param) -> torch.Tensor:
        """A grouped linear's expert weights decoded into one ``[E, N, K]`` once per forward; other layers' released."""
        key = (self.generation, self.forward, tuple(_storage_stamp(w) for w in weights))
        hit = self.experts.get(id(module))
        if hit is None or hit.module() is not module or hit.key != key:
            owner = (hf_param.split(".")[1], self.generation, self.forward)
            self._release_others(owner)
            hit = _ExpertDecode(module, key, owner, weights, hf_param)
            self.experts[id(module)] = hit
            self.live.append(hit)
        else:
            self.refill([hit])
        return hit.value

    def refill(self, decodes):
        """Make ``decodes`` (one layer's, one forward's) the live ones: release the others, refill these."""
        self._release_others(decodes[0].owner)
        for d in decodes:
            if not d.live:
                d.refill()
                self.live.append(d)

    def release_experts(self):
        self._release_others(None)

    def release_after_backward(self):
        """Release the last refilled layer when the running backward ends."""
        task = torch._C._current_graph_task_id()
        if task != -1 and task != self.callback_task:
            self.callback_task = task
            torch.autograd.Variable._execution_engine.queue_callback(self.release_experts)

    def _release_others(self, owner):
        keep = []
        for d in self.live:
            if d.owner == owner:
                keep.append(d)
            else:
                d.release()
        self.live = keep

    def module_weights(self, module, weights, hf_param):
        grad = torch.is_grad_enabled()
        key = (self.generation, self.forward, grad, torch._C._current_graph_task_id())
        hit = self.modules.get(id(module))
        if hit is not None and hit[0]() is module and hit[1] == key and len(hit[2]) == len(weights):
            if len(weights) > 1:  # the layer's decode, live again (released if another layer was decoded since)
                self.decode_group(module, weights, hf_param)
            return hit[2]
        if len(weights) > 1:
            values = list(self.decode_group(module, weights, hf_param).unbind(0))
        else:
            values = [self.decode(w, functools.partial(_release_weight_like, w, hf_param)) for w in weights]
        tensors = [decoded_weight(w, v) for w, v in zip(weights, values)] if grad else values
        self.modules[id(module)] = (weakref.ref(module), key, tensors)
        return tensors


def _storage_stamp(weight):
    return weight.data_ptr(), tuple(weight.shape), weight.dtype, weight.device


def _release_weight_like(weight, hf_param):
    return release_weight(weight.reshape(-1, weight.size(-1)), hf_param).view_as(weight)


# (decoded name, experts, expert shape, dtype, device) -> the compiled decode of a grouped linear's experts
_EXPERT_DECODERS = {}
COMPILE_SECONDS = 0.0  # total one-time compile time of the expert decoders
EAGER_FALLBACKS = 0  # decodes run eagerly after a guard failure (never recompiled mid-step)


def _decode_experts(weights, hf_param) -> torch.Tensor:
    """``[E, N, K]``: ``_release_weight_like`` of each expert. On GPU one compiled program per shape, bitwise equal to
    eager and never recompiled; a call failing its guards (e.g. TF32 toggled) decodes eagerly."""
    global EAGER_FALLBACKS
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        if not weights[0].is_cuda or not all(w.is_contiguous() for w in weights):
            return torch.stack([_release_weight_like(w, hf_param) for w in weights])
        name = "layers.0." + hf_param.split(".", 2)[2]  # the layer enters only the export's error messages
        key = (name, len(weights), tuple(weights[0].shape), weights[0].dtype, weights[0].device)
        decoder = _EXPERT_DECODERS.get(key)
        if decoder is None:
            decoder = _EXPERT_DECODERS[key] = _compile_expert_decoder(key, weights)
        try:
            with torch.compiler.set_stance("fail_on_recompile"):
                return decoder(*weights)
        except RuntimeError as exc:
            if "recompil" not in str(exc).lower():
                raise
            if not EAGER_FALLBACKS:
                logger.warning(f"DeepSeek-V4.1 fake quant: the compiled expert decode's guards failed; decoding "
                               f"eagerly (same values) instead of recompiling: {str(exc)[:300]}")
            EAGER_FALLBACKS += 1
            return torch.stack([_release_weight_like(w, hf_param) for w in weights])


def _compile_expert_decoder(key, weights):
    import time

    global COMPILE_SECONDS
    name = key[0]

    def decode(*ws):
        e, (n, k) = len(ws), ws[0].shape
        return release_weight(torch.cat([w.reshape(-1, k) for w in ws]), name).view(e, n, k)

    decoder = torch.compile(decode, dynamic=False, fullgraph=True)
    start = time.perf_counter()
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        decoder(*weights)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    COMPILE_SECONDS += seconds
    logger.info(f"DeepSeek-V4.1 fake quant: compiled the expert decode for {key[:3]} in {seconds:.1f} s")
    return decoder


_CACHE = _WeightCache()


def weights_changed() -> None:
    """Drop every decoded weight: the masters changed (optimizer step, checkpoint load) or moved (offload, backload)."""
    _CACHE.invalidate()


def _fake_quant_weights(module, original, hf_param):
    weights = original()
    if not ENABLED:
        return weights
    return list(_CACHE.module_weights(module, weights, hf_param))


def _decoded_group(module) -> torch.Tensor:
    """``[E, N, K]``: the decode of a grouped linear's weights (the values its forward multiplies), no autograd."""
    return _CACHE.decode_group(module, module._dsv41_fq_weights(), module._dsv41_fq_hf_param)


def _refill_hook(decodes):
    """On the gradient of a MoE layer's expert output: refill the layer's decodes before its backward reads them."""

    def hook(grad):
        _CACHE.refill(decodes)
        _CACHE.release_after_backward()

    return hook


# wo_a: the einsum inside megatron-core's DSv4 attention forward

WO_A_EQUATION = "...gd,grd->...gr"


class _AttentionTorch:
    """``torch`` for megatron-core's DSv4 attention: ``wo_a``'s einsum takes the cast input and the decoded weight."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def einsum(equation, *operands):
        if equation != WO_A_EQUATION:
            return torch.einsum(equation, *operands)
        o, w = operands  # [..., groups, group_dim], [groups, rank, group_dim] (a view of linear_o_group_proj)
        assert w.size(1) % MX_BLOCK == 0 and w.size(2) % MX_BLOCK == 0, f"wo_a shard {tuple(w.shape)} splits a block"
        param = w if w._base is None else w._base
        value = _CACHE.decode(param, functools.partial(_release_weight_like, w, "attn.wo_a.weight")).view_as(w)
        cast = _ATTENTION.pop("cast", None)
        if cast is None:  # no FP32 output recorded (the unfused attention kernel): cast the BF16 output
            cast = attention_output(o)
        else:
            assert cast.numel() == o.numel(), (tuple(cast.shape), tuple(o.shape))
            cast = straight_through(o, cast.view(o.shape).to(o.dtype))
        return torch.einsum(equation, cast, decoded_weight(w, value))


# The running attention forward's FP32 output: "o" / "scale" from ``attention_fp32``, "cast" from ``_inverse_rope``.
_ATTENTION = {}
_LOG2E = 1.44269504  # the FP32 log2(e) of the engine's kernel (CUDART_L2E_F, FlashMLA's LOG_2_E)
_TILE = 64  # list slots per softmax step
_RESCALE_THRESHOLD = 6.0  # log2 units


def _bmm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` of BF16 batches with FP32 accumulation and output."""
    if a.is_cuda:
        return torch.bmm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def _slot_order(groups) -> torch.Tensor:
    """The engine's slot list from the index groups (-1 = none): the window as built, then the compressed top-k in
    ascending position order (native's ``topk`` is ordered by score), pads last."""
    window, *compressed = groups
    big = torch.iinfo(torch.int32).max
    ordered = [torch.where(g < 0, big, g.int()).sort(dim=-1).values for g in compressed]
    return torch.cat([window.int(), *(torch.where(g == big, -1, g) for g in ordered)], dim=-1)


def attention_fp32(out, query, kv, sink, groups, softmax_scale, rows_per_chunk=2048) -> None:
    """Recompute the engine's sparse attention in FP32 (64-slot steps, lazy running max, BF16 P) and record the
    unnormalized output and ``1 / (l + sink)``; FlashMLA's BF16 ``out`` stays the gradient path."""
    if not (ENABLED and _ATTENTION.get("active")):
        return
    with torch.no_grad():
        sq, b, heads, _ = query.shape
        dv = out.size(-1) // heads
        dev = query.device
        log2e = torch.tensor(_LOG2E, dtype=torch.float32)
        c = torch.tensor(softmax_scale * float(log2e), dtype=torch.float32, device=dev)  # host FP64 product, FP32
        sink_l2 = sink.detach().float() * log2e.to(dev)
        idxs = _slot_order(groups)
        pad = -idxs.size(-1) % _TILE
        o = torch.empty(sq, b, heads, dv, dtype=torch.float32, device=dev)
        scale = torch.empty(sq, b, heads, dtype=torch.float32, device=dev)
        for bi in range(b):
            kv_b = kv[:, bi]
            for start in range(0, sq, rows_per_chunk):
                rows = slice(start, start + rows_per_chunk)
                idx = torch.nn.functional.pad(idxs[bi, rows].long(), (0, pad), value=-1)  # [r, steps * 64]
                r = idx.size(0)
                kvg = kv_b[idx.clamp(min=0)]  # [r, slots, d] BF16
                scores = _bmm_fp32(query[rows, bi], kvg.transpose(1, 2))  # [r, h, slots]
                scores = scores.masked_fill((idx < 0)[:, None, :], float("-inf")).view(r, heads, -1, _TILE)
                step_max = scores.amax(dim=-1) * c  # [r, h, steps]
                m = torch.full((r, heads), -1e30, dtype=torch.float32, device=dev)
                acc = torch.zeros(r, heads, dv, dtype=torch.float32, device=dev)
                l = torch.zeros(r, heads, dtype=torch.float32, device=dev)
                for t in range(scores.size(2)):
                    rescale = (step_max[..., t] - m) > _RESCALE_THRESHOLD
                    new = torch.where(rescale, torch.maximum(step_max[..., t], m), m)
                    a = torch.where(rescale, torch.exp2(m - new), torch.ones_like(m))
                    m = new
                    # exp2(fma(S, c, -m)): the product is exact in FP64, one rounding to FP32 after the add
                    p = torch.exp2((scores[:, :, t].double() * c.double() - m.double()[..., None]).float())
                    l = l * a + p.sum(dim=-1)
                    acc = acc * a[..., None] + _bmm_fp32(p.bfloat16(), kvg[:, t * _TILE : (t + 1) * _TILE, :dv])
                o[rows, bi] = acc
                scale[rows, bi] = torch.where(l == 0, 0.0, 1.0 / (l + torch.exp2(sink_l2 - m)))
        _ATTENTION["o"], _ATTENTION["scale"] = o, scale


def _inverse_rope(rope):
    """megatron-core's fused RoPE; on the attention output's inverse also rotates the FP32 output and casts it."""

    def wrapped(t, cos, sin, *args, **kwargs):
        out = rope(t, cos, sin, *args, **kwargs)
        o = _ATTENTION.pop("o", None)
        if o is not None and kwargs.get("inverse"):
            assert cos.dtype == torch.float32 and o.numel() == t.numel(), (cos.dtype, tuple(o.shape), tuple(t.shape))
            with torch.no_grad():
                roped = rope(o.view(t.shape), cos, sin, *args, **kwargs)
                _ATTENTION["cast"] = attention_output_fp32(roped, _ATTENTION.pop("scale").view(t.shape[:-1]))
        return out

    return wrapped


@contextmanager
def _wo_a_fake_quant():
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attn,
    )

    original, rope = dsv4_attn.torch, dsv4_attn.fused_mla_rope_out_of_place
    dsv4_attn.torch = _AttentionTorch()
    dsv4_attn.fused_mla_rope_out_of_place = _inverse_rope(rope)
    _ATTENTION.clear()
    _ATTENTION["active"] = True
    try:
        yield
    finally:
        _ATTENTION.clear()
        dsv4_attn.torch, dsv4_attn.fused_mla_rope_out_of_place = original, rope


# Installation

# Megatron module (name suffix) -> (checkpoint weight under ``layers.{i}.``, input rule, gated [w1; w3] rows).
_LINEARS = {
    "self_attention.linear_q_down_proj": ("attn.wq_a.weight", "fi", False),
    "self_attention.linear_kv_proj": ("attn.wkv.weight", "fi", False),
    "self_attention.linear_q_up_proj": ("attn.wq_b.weight", "fi", False),
    "self_attention.linear_proj": ("attn.wo_b.weight", "dg", False),
    "self_attention.core_attention.indexer.linear_wq_b": ("attn.indexer.wq_b.weight", "fi", False),
    "mlp.shared_experts.linear_fc1": ("ffn.shared_experts.w1.weight", "fi", True),
    "mlp.shared_experts.linear_fc2": ("ffn.shared_experts.w2.weight", "fi", False),
    "mlp.experts.linear_fc1": ("ffn.experts.*.w1.weight", "fi", True),
    "mlp.experts.linear_fc2": ("ffn.experts.*.w2.weight", "fi", False),
    "engram.linear_wkv": ("engram.wkv.weight", "fi", False),
}
# The row-parallel linears: their TP partial sums are reduced in FP32 (``_RowParallelFP32``).
_ROW_PARALLEL = ("attn.wo_b.weight", "ffn.shared_experts.w2.weight")


def _layer_of(name: str):
    """``decoder.layers.{n}...`` -> (hybrid layer n, logical DeepSeek layer n // 2)."""
    parts = name.split(".")
    n = int(parts[parts.index("layers") + 1])
    return n, n // 2


def _input_pre_hook(rule, wgrad_on_input):
    """The linear's input quantizer. ``wgrad_on_input``: the weight gradient uses the pre-quantization input
    (IsoExec's ``dW = dY^T X``), swapped into the saved tensor by ``_input_post_hook`` after the forward GEMM."""
    quantize = _ACTIVATION_RULES[rule]

    def hook(module, args):
        if not ENABLED:
            return None
        assert args, "fake quant expects the linear's input as its first positional argument"
        x = args[0]
        # Set by the routed experts: the engine's FC2 input and the pre-quantization operand of FC2's weight gradient.
        value, operand = module.__dict__.pop("_dsv41_fq_input", (None, x))
        if value is None:
            with torch.no_grad():
                value = quantize(x.detach()).to(x.dtype)
        assert value.shape == x.shape and value.dtype == x.dtype, (tuple(value.shape), tuple(x.shape))
        q = straight_through(x, value)
        if wgrad_on_input and torch.is_grad_enabled() and any(w.requires_grad for w in module._dsv41_fq_weights()):
            module._dsv41_fq_wgrad_operand = (q, operand)
        return (q, *args[1:])

    return hook


def _input_post_hook(module, args, output):
    pending = module.__dict__.pop("_dsv41_fq_wgrad_operand", None)
    if pending is not None:
        q, operand = pending
        # Not through autograd: the forward's quantized values are consumed; only the saved operand changes.
        q.data.copy_(operand.detach())


def _check_blocks(name, module, gated):
    for w in module._get_weight_tensors():
        out, inp = w.reshape(-1, w.size(-1)).shape
        rows = out // 2 if gated else out
        assert inp % MX_BLOCK == 0 and rows % MX_BLOCK == 0, (
            f"{name}: local weight {tuple(w.shape)} does not start every shard on a {MX_BLOCK}-wide block edge; "
            "fake quantization needs block-aligned tensor / expert parallel shards"
        )


# Row-parallel collectives of ``_RowParallelFP32`` (module level, so tests can stand in for the TP group).
def _reduce_scatter(x: torch.Tensor, group) -> torch.Tensor:
    world = torch.distributed.get_world_size(group)
    out = x.new_empty((x.size(0) // world, *x.shape[1:]))
    torch.distributed.reduce_scatter_tensor(out, x.contiguous(), group=group)
    return out


def _all_reduce(x: torch.Tensor, group) -> torch.Tensor:
    torch.distributed.all_reduce(x, group=group)
    return x


def _all_gather(x: torch.Tensor, group) -> torch.Tensor:
    world = torch.distributed.get_world_size(group)
    out = x.new_empty((x.size(0) * world, *x.shape[1:]))
    torch.distributed.all_gather_into_tensor(out, x.contiguous(), group=group)
    return out


class _RowParallelFP32(torch.autograd.Function):
    """Row-parallel linear reduced as the engine does: FP32 partial, FP32 TP sum (reduce-scatter under sequence
    parallelism), one rounding; TE's backward. ``reduce=False`` returns the partial for ``_ReduceFP32``."""

    @staticmethod
    def forward(ctx, x, weight, group, sequence_parallel, fuse_wgrad, overwrite_main_grad, reduce=True):
        part = _mm_fp32(x.reshape(-1, x.size(-1)), weight.t()).view(*x.shape[:-1], weight.size(0))
        ctx.save_for_backward(x, weight)  # ``x`` itself: the input hook may swap in the wgrad operand afterwards
        ctx.weight_ref = weakref.ref(weight)
        ctx.group, ctx.sequence_parallel, ctx.reduce = group, sequence_parallel, reduce
        ctx.fuse_wgrad, ctx.overwrite_main_grad = fuse_wgrad, overwrite_main_grad
        if not reduce:
            return part
        return _reduce_fp32(part, group, sequence_parallel).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        if ctx.reduce and ctx.sequence_parallel:
            dy = _all_gather(dy, ctx.group)
        dy = dy.to(x.dtype)  # exact: ``_ReduceFP32`` hands back its BF16 gradient as FP32
        dy2, x2 = dy.reshape(-1, dy.size(-1)), x.reshape(-1, x.size(-1))
        dx = (dy2 @ weight).view_as(x) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[1]:
            return dx, None, None, None, None, None, None
        handed = ctx.weight_ref()
        if ctx.fuse_wgrad and handed is not None and getattr(handed, "main_grad", None) is not None:
            main_grad = handed.main_grad
            if ctx.overwrite_main_grad:
                main_grad.copy_(_mm_fp32(dy2.t(), x2))
            elif main_grad.is_cuda:
                torch.ops.aten.addmm.dtype_out(main_grad, dy2.t(), x2, torch.float32, out=main_grad)
            else:
                main_grad.add_(_mm_fp32(dy2.t(), x2))
            if hasattr(handed, "grad_added_to_main_grad"):
                handed.grad_added_to_main_grad = True
                make = torch.zeros if getattr(handed, "zero_out_wgrad", False) else torch.empty
                return dx, make(handed.shape, dtype=handed.dtype, device=handed.device), None, None, None, None, None
            return dx, None, None, None, None, None, None
        return dx, dy2.t() @ x2, None, None, None, None, None


def _reduce_fp32(part: torch.Tensor, group, sequence_parallel: bool) -> torch.Tensor:
    return _reduce_scatter(part, group) if sequence_parallel else _all_reduce(part, group)


class _ReduceFP32(torch.autograd.Function):
    """``_RowParallelFP32``'s FP32 TP reduction for partials computed with ``reduce=False``, rounded once to ``dtype``;
    backward all-gathers under sequence parallelism and returns FP32 (exact)."""

    @staticmethod
    def forward(ctx, part, group, sequence_parallel, dtype):
        assert part.dtype == torch.float32, part.dtype
        ctx.group, ctx.sequence_parallel = group, sequence_parallel
        return _reduce_fp32(part, group, sequence_parallel).to(dtype)

    @staticmethod
    def backward(ctx, dy):
        if ctx.sequence_parallel:
            dy = _all_gather(dy, ctx.group)
        return dy.float(), None, None, None


def _row_parallel_fp32_forward(module, reduce=True):
    """TE row-parallel linear ``forward`` at TP > 1 running ``_RowParallelFP32`` when enabled. ``reduce=False``: the
    overlapped shared expert's FC2, whose TP reduction runs in ``post_forward_comm``."""
    from megatron.core.extensions.transformer_engine import _resolve_is_first_microbatch

    te_forward = module.forward
    mode = "row" if reduce else None
    assert module.parallel_mode == mode and module.tp_size > 1, (module.parallel_mode, module.tp_size)
    assert not module.use_bias and not getattr(module, "ub_overlap_rs_fprop", False), "FP32 TP reduce: no bias / UB"
    assert getattr(module, "symmetric_ar_type", None) is None, "FP32 TP reduce replaces TE's all-reduce"

    def forward(x):
        if not ENABLED:
            return te_forward(x)
        first = _resolve_is_first_microbatch(module)
        (weight,) = module._get_weight_tensors()
        out = _RowParallelFP32.apply(x, weight, module.tp_group, module.sequence_parallel,
                                     module.fuse_wgrad_accumulation, first is True, reduce)
        if not reduce:
            module._dsv41_fq_out_dtype = x.dtype
        module.is_first_microbatch = False
        return out if module.te_return_bias else (out, None)

    return forward


def _overlapped_post_forward_comm(shared):
    """``SharedExpertMLP.post_forward_comm`` under ``moe_shared_expert_overlap``: FC2's FP32 partials reduced in FP32
    and rounded once (``_ReduceFP32``), same stream and state machine as megatron-core's."""
    from megatron.core.transformer.moe import shared_experts

    assert isinstance(shared, shared_experts.SharedExpertMLP), type(shared)
    assert shared.config.moe_shared_expert_overlap and shared.linear_fc2.parallel_mode is None
    original = shared.post_forward_comm

    @shared_experts.overlap_state_check(
        shared_experts.SharedExpertState.FC2_FORWARD_DONE, shared_experts.SharedExpertState.POST_FORWARD_COMM_DONE
    )
    def fp32(self):
        with torch.cuda.stream(self.stream):
            self.cached_output = _ReduceFP32.apply(self.cached_fc2_output, self.tp_group,
                                                   self.config.sequence_parallel, self.linear_fc2._dsv41_fq_out_dtype)
            self.cached_fc2_output = None
            shared_experts.set_tensor_grad_fn_sequence_sr(self.cached_output, torch.iinfo(torch.int).max)

    def post_forward_comm():
        return fp32(shared) if ENABLED else original()

    return post_forward_comm


# Between quantization points: FP32 where the engine keeps FP32, one BF16 rounding where it rounds once.


def tf32_rne(x: torch.Tensor) -> torch.Tensor:
    """FP32 ``x`` rounded to TF32 (10 explicit mantissa bits), round-to-nearest-even, as FP32."""
    assert x.dtype == torch.float32
    bits = x.view(torch.int32)
    bits = (bits + 0xFFF + ((bits >> 13) & 1)) & ~0x1FFF
    return bits.view(torch.float32)


def mhc_mappings(module, x: torch.Tensor):
    """The engine's FP32 mHC coefficients: ``fn`` read as TF32 (RN-even), ``rsqrt(mean(x^2) + eps)`` over the flattened
    streams (not megatron-core's ``1 / (rms + 1e-6)``), kept FP32 (megatron-core casts them to BF16)."""
    s, b, _ = x.shape
    x32 = x.reshape(s * b, -1).float()
    fn = module.mapping_proj.weight
    with torch.no_grad():
        fn_tf32 = tf32_rne(fn.detach())
    fn = straight_through(fn, fn_tf32)
    proj = torch.matmul(x32, fn.t())
    r = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + module.config.layernorm_epsilon)
    h_pre, h_post, h_res = module._compute_h(proj.view(s, b, -1), r.view(s, b, 1))
    h_res = module._sinkhorn_op(h_res.view(s, b, module.n, module.n), module.sinkhorn_iterations, module.sinkhorn_eps)
    return h_pre, h_post, h_res


@torch.compile
def _mhc_collapse(x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
    """``bf16(sum_j pre_j * x_j)`` in FP32 over the streams ``x [s, b, n, C]``."""
    return (x.float() * h_pre.unsqueeze(-1)).sum(dim=2).to(x.dtype)


@torch.compile
def _mhc_post(h_res, residual, h_post, x, bias):
    """``bf16(post_i * out + sum_j comb[j, i] * x_j)`` in FP32 (``residual [s, b, n, C]``, ``x [s, b, C]``)."""
    y = h_post.unsqueeze(-1) * x.unsqueeze(2).float()
    if bias is not None:
        y = y + h_post.unsqueeze(-1) * bias.float()
    y = y + (h_res.unsqueeze(-1) * residual.unsqueeze(3).float()).sum(dim=2)
    return y.to(x.dtype)


def _mhc_apply(module):
    """FP32 collapse and residual update of one ``HyperConnectionModule`` (its coefficients: ``mhc_mappings``)."""
    aggregate_op, post_op = module._h_aggregate_op, module._h_post_bda_op

    def aggregate(x, h_pre):
        return _mhc_collapse(x, h_pre) if ENABLED else aggregate_op(x, h_pre)

    def post(h_res, residual, h_post, x, bias):
        return _mhc_post(h_res, residual, h_post, x, bias) if ENABLED else post_op(h_res, residual, h_post, x, bias)

    module._h_aggregate_op = aggregate
    module._h_post_bda_op = post


def _fp32_rope_tables(rope):
    """Hand the fused MLA RoPE FP32 cos / sin so it rotates in FP32 and rounds once, as the engine does."""
    get = rope.get_cached_cos_sin

    @functools.wraps(get)
    def wrapped(seq_len, *args, **kwargs):
        if ENABLED:
            if len(args) >= 2:
                args = (args[0], torch.float32, *args[2:])
            else:
                kwargs["dtype"] = torch.float32
        return get(seq_len, *args, **kwargs)

    rope.get_cached_cos_sin = wrapped


def _mm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` of BF16 operands accumulated and returned in FP32 (no BF16 rounding)."""
    if a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def _grouped_mm_fp32(x: torch.Tensor, w: torch.Tensor, counts: list) -> torch.Tensor:
    """Per expert ``e``: its ``counts[e]`` rows of ``x [T, K]`` times ``w[e]^T``, FP32 out, via TE's grouped GEMM
    (torch's ``grouped_mm`` requires the input dtype)."""
    if not x.is_cuda:
        return torch.cat([_mm_fp32(r, we.t()) for r, we in zip(x.split(counts), w)])
    from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm

    out = torch.empty(x.size(0), w.size(1), dtype=torch.float32, device=x.device)
    general_grouped_gemm(list(w.unbind(0)), list(x.split(counts)), [out], [None] * len(counts), torch.float32,
                         single_output=True, m_splits=counts)
    return out


def _compressor_forward(compressor):
    """The compressor's GEMMs, pool and RMSNorm in FP32, the latent rounded to BF16 once (native rounds each GEMM)."""
    forward = compressor.forward

    @functools.wraps(forward)
    def wrapped(x, *args):
        latent = forward(x, *args)
        if not ENABLED or latent is None:
            return latent
        with torch.no_grad():
            value = _compressor_latent(compressor, x.detach(), *args)
        return straight_through(latent, value)

    return wrapped


def _compressor_latent(compressor, x, packed=None):
    """``CSA2Compressor.forward`` in FP32 to its BF16 latent; ``packed``: a packed stream's per-document groups."""
    sq, b, hidden = x.shape
    rows = x.reshape(-1, hidden)
    kv = _mm_fp32(rows, compressor.linear_wkv.weight.t()).view(sq, b, -1)
    ratio = compressor.compress_ratio
    if ratio > 1:
        score = _mm_fp32(rows, compressor.linear_wgate.weight.t()).view(sq, b, -1)
        n_c = sq // ratio if packed is None else packed.count
        if packed is not None and packed.rows is not None:
            kv, score = kv.index_select(0, packed.rows), score.index_select(0, packed.rows)
        kv = kv[: n_c * ratio].view(n_c, ratio, b, -1)
        score = score[: n_c * ratio].view(n_c, ratio, b, -1)
        kv = (kv * torch.softmax(score, dim=1)).sum(dim=1)
    norm = compressor.norm
    assert not getattr(norm, "zero_centered_gamma", False)
    y = kv * torch.rsqrt(kv.square().mean(dim=-1, keepdim=True) + norm.eps) * norm.weight.float()
    return y.to(x.dtype)


def _routed_fc2_input(experts, hidden, tokens_per_expert):
    """FC1 of ``q_fi(x)`` and the clamped SwiGLU in FP32 (native rounds both to BF16), then ``q_fi``. Returns
    ``(FC2 input, FC2 weight-gradient operand)``."""
    config = experts.config
    assert config.gated_linear_unit and config.activation_func is torch.nn.functional.silu
    assert not getattr(config, "glu_linear_offset", 0.0), "glu_linear_offset"
    assert getattr(config, "activation_func_tanh_clamp_scale", None) is None
    w13 = _decoded_group(experts.linear_fc1)  # [E, 2I, H]
    xq = mxfp8_fi(hidden).to(hidden.dtype)
    counts = [int(c) for c in torch.as_tensor(tokens_per_expert).reshape(-1).tolist()]
    assert len(counts) == w13.size(0) and sum(counts) == hidden.size(0), (len(counts), tuple(w13.shape))
    proj = _grouped_mm_fp32(xq, w13, counts)
    if config.moe_mlp_glu_interleave_size is not None:
        proj = experts._remove_glu_interleaving(proj, config.moe_mlp_glu_interleave_size)
    gate, up = torch.chunk(proj, 2, dim=-1)
    limit = config.activation_func_clamp_value
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    h = torch.nn.functional.silu(gate) * up
    # FC2's input, and its weight gradient's operand: the pre-quantization h in BF16 (IsoExec's ``dW2 = dE^T h``).
    return mxfp8_fi(h).to(hidden.dtype), h.to(hidden.dtype)


def _routed_experts_forward(experts):
    """Run the experts with unit probabilities and the engine's FC2 input; the routing weight is applied after FC2, in
    the FP32 finalize (``_combine_with_probs``)."""
    forward = experts.forward

    @functools.wraps(forward)
    def wrapped(hidden, tokens_per_expert, permuted_probs, *args, **kwargs):
        if not ENABLED:
            return forward(hidden, tokens_per_expert, permuted_probs, *args, **kwargs)
        with torch.no_grad():
            experts.linear_fc2._dsv41_fq_input = _routed_fc2_input(experts, hidden.detach(), tokens_per_expert)
        try:
            output, bias = forward(hidden, tokens_per_expert, torch.ones_like(permuted_probs), *args, **kwargs)
        finally:
            experts.linear_fc2.__dict__.pop("_dsv41_fq_input", None)
        assert bias is None and output.size(0) == permuted_probs.size(0)
        if output.requires_grad:  # the backward reads the decodes, released by the next layer's forward
            decodes = [_CACHE.experts[id(linear)] for linear in (experts.linear_fc1, experts.linear_fc2)]
            output.register_hook(_refill_hook(decodes))
        return output, bias

    return wrapped


def _combine_with_probs(dispatcher):
    """The finalize sums ``w_k * row_k`` in FP32 and rounds once; the dispatcher's unpermute does exactly that when
    handed the routing probabilities."""
    from megatron.core.transformer.moe import token_dispatcher

    combine = dispatcher.combine_postprocess

    @functools.wraps(combine)
    def wrapped(hidden_states):
        if not ENABLED:
            return combine(hidden_states)
        probs = dispatcher.probs
        assert probs.dtype == torch.float32, f"routing probabilities in {probs.dtype}; {RECIPE} needs FP32"
        unpermute = token_dispatcher.unpermute
        token_dispatcher.unpermute = functools.partial(unpermute, probs=probs)
        try:
            return combine(hidden_states)
        finally:
            token_dispatcher.unpermute = unpermute

    dispatcher.combine_postprocess = wrapped


def _attention_forward(attention):
    forward = attention.forward

    @functools.wraps(forward)
    def wrapped(*args, **kwargs):
        if not ENABLED:
            return forward(*args, **kwargs)
        with _wo_a_fake_quant():
            return forward(*args, **kwargs)

    return wrapped


def install(model) -> None:
    """Install every quantization point on a V4.1 ``HybridModel``. Idempotent."""
    if getattr(model, "_dsv41_fake_quant", False):
        return
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
    from megatron.core.transformer.hyper_connection import HyperConnectionModule
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.attention import (
        CSA2Compressor,
        DSv41HybridSelfAttention,
    )

    config = model.config
    # Gradient-accumulation fusion is supported (``decoded_weight``); a deferred weight-gradient GEMM is not.
    assert not getattr(config, "delay_wgrad_compute", False), f"{RECIPE} fake quant needs delay_wgrad_compute=False"
    assert not getattr(config, "moe_apply_probs_on_input", False), f"{RECIPE} applies the routing weight after FC2"
    assert config.apply_rope_fusion, f"{RECIPE} fake quant rotates with the fused MLA RoPE kernel (FP32 tables)"
    glu_interleave = getattr(config, "moe_mlp_glu_interleave_size", None)
    assert glu_interleave is None or glu_interleave % MX_BLOCK == 0, "gate / up interleave splits a 32 x 32 block"
    counts = {}

    def count(key):
        counts[key] = counts.get(key, 0) + 1

    ropes = set()
    for name, module in model.named_modules():
        if isinstance(module, RotaryEmbedding) and id(module) not in ropes:
            ropes.add(id(module))
            _fp32_rope_tables(module)
            count("rope")
        if isinstance(module, HyperConnectionModule):
            _mhc_apply(module)
            count("mhc")
        if isinstance(module, CSA2Compressor):
            module.forward = _compressor_forward(module)
            count("compressor")
        if isinstance(module, MoELayer):
            assert isinstance(module.token_dispatcher, MoEAlltoAllTokenDispatcher), type(module.token_dispatcher)
            _combine_with_probs(module.token_dispatcher)
        if isinstance(module, DSv41HybridSelfAttention):
            module.forward = _attention_forward(module)
            count("wo_a")
            continue
        if isinstance(module, TEGroupedMLP):
            assert not module._with_fused_impl, "the TE op-fuser MoE path bypasses the FC2 input quantizer"
            module.forward = _routed_experts_forward(module)
        point = next((p for suffix, p in _LINEARS.items() if name.endswith("." + suffix)), None)
        if point is None:
            continue
        hf_suffix, rule, gated = point
        _, layer_id = _layer_of(name)
        _check_blocks(name, module, gated)
        original = module._get_weight_tensors
        module._dsv41_fq_weights = original
        module._dsv41_fq_hf_param = f"layers.{layer_id}.{hf_suffix}"
        module._get_weight_tensors = functools.partial(_fake_quant_weights, module, original, module._dsv41_fq_hf_param)
        # wo_b's weight gradient multiplies its quantized input, as IsoExec's (wo_a's output is never BF16 there).
        module.register_forward_pre_hook(_input_pre_hook(rule, wgrad_on_input=hf_suffix != "attn.wo_b.weight"))
        module.register_forward_hook(_input_post_hook)
        if hf_suffix in _ROW_PARALLEL and module.tp_size > 1:
            if module.parallel_mode is None:  # megatron-core's overlapped shared expert: FC2 reduced afterwards
                shared = model.get_submodule(name.rsplit(".", 1)[0])
                module.forward = _row_parallel_fp32_forward(module, reduce=False)
                shared.post_forward_comm = _overlapped_post_forward_comm(shared)
                count("fp32_tp_reduce_overlapped")
            else:
                module.forward = _row_parallel_fp32_forward(module)
                count("fp32_tp_reduce")
        count(hf_suffix)
    assert counts.get("wo_a"), "no DeepSeek-V4.1 attention found to fake-quantize"
    model._dsv41_fake_quant = True
    logger.info(f"DeepSeek-V4.1 fake quant ({RECIPE}): {sorted(counts.items())}")


def run_forward(model, forward):
    """Run ``forward()`` (one ``HybridModel.forward``) with fake quantization; after a forward without autograd the
    last MoE layer's decodes are released."""
    install(model)
    _CACHE.forward += 1
    try:
        return forward()
    finally:
        if not torch.is_grad_enabled():
            _CACHE.release_experts()
