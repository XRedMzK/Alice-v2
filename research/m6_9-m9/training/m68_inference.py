"""M6.8 isolated inference adapters; production classes/weights stay unchanged.

The full-prefix reference selects an existing FLA path with instance flags.
The cache uses the actual FLA projection/convolution/normalization pipeline,
not the old hand-written convolution or the M6.5.2 FP32-KDA island.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields, is_dataclass

import torch
from torch.nn import functional as F

VERSION = 'alice.m68.native-state-cache.v1'
DISPATCHES = ('native', 'chunk', 'fused_recurrent')
PRECISIONS = ('bf16', 'fp32')


@contextmanager
def inference_backend(model, dispatch='chunk', precision='bf16'):
    """Select original operators; restore every flag even on failure.

    FLA forces recurrent at <=64 in eval/no-grad; setting only ``mode`` is
    insufficient. Its layer training flag forces chunk without an autograd
    graph, dropout, parameter updates or changing the enclosing Core mode.
    """
    if dispatch not in DISPATCHES or precision not in PRECISIONS:
        raise ValueError('Unknown M68 inference dispatch/precision')
    originals = []
    try:
        for kind, layer in zip(model.config.layer_types, model.layers):
            if kind != 'kda':
                continue
            inner = layer.mixer.layer
            originals.append((inner, inner.mode, inner.training))
            if dispatch == 'chunk':
                inner.mode, inner.training = 'chunk', True
            elif dispatch == 'fused_recurrent':
                inner.mode, inner.training = 'fused_recurrent', False
        device = next(model.parameters()).device.type
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16,
                                            enabled=precision == 'bf16' and device == 'cuda'):
            yield
    finally:
        for inner, mode, training in originals:
            inner.mode, inner.training = mode, training


def full_prefix(model, input_ids, *, dispatch='chunk', precision='bf16', logits_to_keep=0):
    """Reference recomputation of only the available prefix; no past cache."""
    if model.training or model.bridge_reader is not None:
        raise RuntimeError('M68 inference requires eval Core with Bridge disabled')
    with inference_backend(model, dispatch, precision):
        return model(input_ids, logits_to_keep=logits_to_keep)


@dataclass(frozen=True)
class NativeKDAState:
    recurrent: torch.Tensor  # Original state_v_first=True [B,H,V,K], FP32.
    conv_states: tuple[torch.Tensor, ...]  # Original [B,D,C], activation dtype.


@dataclass(frozen=True)
class NativeGQAState:
    key: torch.Tensor  # Rotated at absolute positions, [B,KV,T,K].
    value: torch.Tensor


@dataclass(frozen=True)
class NativeCache:
    version: str
    model_identity: int
    dispatch: str
    precision: str
    position: int
    batch_size: int
    mixers: tuple[object, ...]


def map_tensors(value, function):
    if isinstance(value, torch.Tensor):
        return function(value)
    if is_dataclass(value):
        return type(value)(**{f.name: map_tensors(getattr(value, f.name), function) for f in fields(value)})
    if isinstance(value, tuple):
        return tuple(map_tensors(v, function) for v in value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise TypeError('Unsupported cache payload')


def all_tensors(value):
    result = []
    map_tensors(value, lambda tensor: result.append(tensor) or tensor)
    return result


def cache_bytes(cache):
    seen, total = set(), 0
    for tensor in all_tensors(cache.mixers):
        storage = tensor.untyped_storage(); identity = (str(tensor.device), storage.data_ptr())
        if identity not in seen:
            seen.add(identity); total += storage.nbytes()
    return total


class _FLASlot:
    """Minimal real FLA cache contract; own states before its in-place step."""
    def __init__(self, index, previous):
        self.index = index
        self.value = None if previous is None else {
            'recurrent_state': previous.recurrent.clone(),
            'conv_state': tuple(t.clone() for t in previous.conv_states)}
        self.updated = False

    def __len__(self):
        return 0 if self.value is None else self.index + 1

    def __getitem__(self, index):
        if index != self.index or self.value is None:
            raise IndexError('Cache slot owns one explicit layer')
        return self.value

    def update(self, *, layer_idx, recurrent_state, conv_state, offset):
        if layer_idx != self.index or type(offset) is not int or offset < 1:
            raise ValueError('Invalid native FLA cache update')
        self.value = dict(recurrent_state=recurrent_state, conv_state=conv_state)
        self.updated = True
        return self.value


def _kda(mixer, hidden, previous):
    cfg = mixer.config; batch = hidden.shape[0]
    if previous is not None:
        if (not isinstance(previous, NativeKDAState)
                or previous.recurrent.shape != (batch, cfg.num_attention_heads, cfg.head_dim, cfg.head_dim)
                or previous.recurrent.dtype != torch.float32 or previous.recurrent.device != hidden.device
                or len(previous.conv_states) != (3 if cfg.use_short_conv else 0)
                or any(t.shape != (batch, cfg.hidden_size, cfg.conv_size)
                       or t.device != hidden.device or t.dtype not in (torch.float32, torch.bfloat16)
                       for t in previous.conv_states)):
            raise ValueError('Malformed native KDA recurrent/convolution state')
    slot = _FLASlot(mixer.layer.layer_idx, previous)
    output, _, returned = mixer.layer(hidden, past_key_values=slot, use_cache=True)
    if returned is not slot or not slot.updated:
        raise RuntimeError('Original FLA layer did not update its native cache')
    state = NativeKDAState(slot.value['recurrent_state'],
                           tuple(slot.value['conv_state']) if cfg.use_short_conv else ())
    mixer.last_backend = 'm68_original_fla_cached'
    return output, state


def _gqa(mixer, hidden, previous, position):
    # Same parameter modules, RoPE formula and SDPA as production _GQA.
    cfg = mixer.config; batch, length, width = hidden.shape
    heads, kv, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    query = mixer.q_norm(mixer.q_proj(hidden).view(batch, length, heads, dim)).transpose(1, 2)
    key = mixer.k_norm(mixer.k_proj(hidden).view(batch, length, kv, dim)).transpose(1, 2)
    value = mixer.v_proj(hidden).view(batch, length, kv, dim).transpose(1, 2)
    if previous is not None:
        if (not isinstance(previous, NativeGQAState) or previous.key.shape != (batch, kv, position, dim)
                or previous.value.shape != previous.key.shape or previous.key.dtype != key.dtype
                or previous.value.dtype != value.dtype or previous.key.device != hidden.device
                or previous.value.device != hidden.device):
            raise ValueError('Malformed native GQA cache')
    with torch.autocast(hidden.device.type, enabled=False):
        inverse = 1 / cfg.rope_theta ** (torch.arange(0, dim, 2, device=hidden.device).float() / dim)
        positions = torch.arange(position, position + length, device=hidden.device)
        phase = positions.float()[:, None] * inverse[None]
        phase = torch.cat((phase, phase), -1)
        cosine, sine = phase.cos().to(query.dtype)[None, None], phase.sin().to(query.dtype)[None, None]
    def rotate(tensor):
        return tensor * cosine + torch.cat((-tensor[..., dim // 2:], tensor[..., :dim // 2]), -1) * sine
    query, key = rotate(query), rotate(key)
    if previous is None:
        output = F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)
    else:
        key, value = torch.cat((previous.key, key), 2), torch.cat((previous.value, value), 2)
        allowed = torch.arange(position + length, device=hidden.device)[None, :] <= positions[:, None]
        output = F.scaled_dot_product_attention(query, key, value, attn_mask=allowed, enable_gqa=True)
    mixer.last_backend = 'm68_native_rope_cached_sdpa'
    return mixer.o_proj(output.transpose(1, 2).reshape(batch, length, width)), NativeGQAState(key, value)


class NativeCachedCore:
    """Experimental native cache; no model swapping or FP32-KDA weight island."""
    def __init__(self, model, *, dispatch='native', precision='bf16'):
        if dispatch not in DISPATCHES or precision not in PRECISIONS:
            raise ValueError('Unknown cache dispatch/precision')
        self.model, self.dispatch, self.precision = model, dispatch, precision

    def validate(self, cache):
        if (not isinstance(cache, NativeCache) or cache.version != VERSION
                or cache.model_identity != id(self.model) or cache.dispatch != self.dispatch
                or cache.precision != self.precision or type(cache.position) is not int or cache.position < 1
                or type(cache.batch_size) is not int or cache.batch_size < 1
                or len(cache.mixers) != len(self.model.layers)):
            raise ValueError('Cache version/model/precision/shape mismatch')
        if any(t.requires_grad for t in all_tensors(cache.mixers)):
            raise ValueError('Inference cache must not retain autograd graphs')
        return cache

    @torch.no_grad()
    def forward(self, input_ids, cache=None, *, logits_to_keep=0):
        model = self.model
        if model.training or model.bridge_reader is not None:
            raise RuntimeError('Cache requires eval Core with Bridge disabled')
        if (input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64)
                or min(input_ids.shape) < 1 or bool(((input_ids < 0) | (input_ids >= model.config.vocab_size)).any())):
            raise ValueError('Cache requires nonempty in-vocabulary integer IDs')
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError('Invalid logits_to_keep')
        position = 0 if cache is None else self.validate(cache).position
        if cache is not None and cache.batch_size != input_ids.shape[0]:
            raise ValueError('Cache batch mismatch')
        if position + input_ids.shape[1] > model.config.max_position_embeddings:
            raise ValueError('Native position window exceeded')
        with inference_backend(model, self.dispatch, self.precision):
            complete, partial, site, updated = [model.embed_tokens(input_ids)], None, 0, []
            for index, layer in enumerate(model.layers):
                for is_mixer, branch, norm in ((True, layer.mixer, layer.mixer_norm), (False, layer.ffn, layer.ffn_norm)):
                    if site > 0 and site % model.config.block_size == 0:
                        complete.append(partial); partial = None
                    hidden = model.depth_mixes[site](complete + ([partial] if partial is not None else []))
                    if is_mixer:
                        previous = None if cache is None else cache.mixers[index]
                        if model.config.layer_types[index] == 'kda':
                            value, state = _kda(branch, norm(hidden), previous)
                        elif model.config.layer_types[index] == 'gqa':
                            value, state = _gqa(branch, norm(hidden), previous, position)
                        else:
                            raise ValueError('M68 supports only production KDA/GQA')
                        updated.append(state)
                    else:
                        value = branch(norm(hidden))
                    partial = value if partial is None else partial + value
                    site += 1
            hidden = model.norm(model.depth_mixes[site](complete + [partial]))
            if logits_to_keep:
                hidden = hidden[:, -logits_to_keep:]
            output = model.lm_head(hidden)
        result = NativeCache(VERSION, id(model), self.dispatch, self.precision,
                             position + input_ids.shape[1], input_ids.shape[0], tuple(updated))
        return output, result

    __call__ = forward
