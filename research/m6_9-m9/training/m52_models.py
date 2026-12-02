"""Explicit M5.2 architecture ablations; never replace the production Core.

A reuses AliceNativeCore unchanged. B removes its depth aggregation only.
C uses that same Core with all-GQA mixers. D reuses the complete M5.1
Transformer and adds headwise Q/K RMSNorm before RoPE, without resizing FFNs.
All variants return ordinary causal language-model logits; memory stays off.
For C, matching tensor names/shapes are initialized from a fresh random A.
Its replacement GQA modules use a private CPU RNG; no trained state is imported.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from alice.native.config import NativeConfig
from alice.native.model import AliceNativeCore, _NativeLayer
from alice.native.mixers import mixer_definition
from training.m51_transformer import SimpleTransformer, TransformerConfig

ROOT = Path(__file__).resolve().parents[1]
VERSION = 'alice.m52.controlled-ablations.v1'
INITIALIZATION_VERSION = 'alice.m52.fresh-common-tensors.v1'
VARIANTS = ('A', 'B', 'C', 'D')
DESCRIPTIONS = {
    'A': 'Native Full: unchanged 12 KDA/4 GQA, Block AttnRes, Native QK-norm, FFN2048',
    'B': 'Native mixers/QK-norm/FFN2048 with ordinary sequential residuals, no AttnRes',
    'C': 'Native Block AttnRes/QK-norm/FFN2048 with all16 GQA, no KDA',
    'D': 'M5.1 Transformer FFN2384 plus headwise Q/K RMSNorm only',
}


def _variant(value):
    if value not in VARIANTS:
        raise ValueError('Explicit M5.2 variant A, B, C or D required')
    return value


def _check_input(model, ids, logits_to_keep):
    if ids.ndim != 2 or ids.dtype not in (torch.int32, torch.int64) or not 0 < ids.shape[1] <= model.config.max_position_embeddings:
        raise ValueError('M5.2 requires nonempty integer document rows within context limit')
    if bool(((ids < 0) | (ids >= model.config.vocab_size)).any()):
        raise ValueError('Token outside M5.2 vocabulary')
    if type(logits_to_keep) is not int or logits_to_keep < 0:
        raise ValueError('Invalid logits slice')


class NativeWithoutAttnRes(nn.Module):
    """The exact Native branch modules under ordinary pre-norm residuals.

    NativeConfig describes primitive geometry. Its parameter_count and
    architecture_hash describe production AttnRes and must not label this
    experimental residual; use model_manifest(model, 'B') instead.
    """
    def __init__(self, config):
        super().__init__(); self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(_NativeLayer(config, i) for i in range(config.num_hidden_layers))
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        object.__setattr__(self, 'bridge_reader', None)
        self.apply(self._initialize); self.tie_weights()
        if self.parameter_counts()['total'] != parameter_breakdown(config, 'B')['total']:
            raise ValueError('B parameter formula differs from actual modules')

    _initialize = AliceNativeCore._initialize
    tie_weights = AliceNativeCore.tie_weights
    tensor_manifest = AliceNativeCore.tensor_manifest
    execution_backends = AliceNativeCore.execution_backends

    def set_bridge_reader(self, reader):
        if reader is not None:
            raise ValueError('M5.2 experimental B has no memory interface')
        object.__setattr__(self, 'bridge_reader', None)

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        return {'experimental_core': total, 'total': total,
                'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad)}

    def forward(self, input_ids, *, logits_to_keep=0):
        _check_input(self, input_ids, logits_to_keep)
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = hidden + layer.mixer(layer.mixer_norm(hidden))
            hidden = hidden + layer.ffn(layer.ffn_norm(hidden))
        hidden = self.norm(hidden)
        return self.lm_head(hidden[:, -logits_to_keep:] if logits_to_keep else hidden)


class _QKNormGQA(nn.Module):
    """Preserve all initialized M5.1 projections, adding only two RMS gains."""
    def __init__(self, original):
        super().__init__(); self.config = original.config
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            setattr(self, name, getattr(original, name))
        self.q_norm = nn.RMSNorm(self.config.head_dim, eps=self.config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.config.head_dim, eps=self.config.rms_norm_eps)

    def forward(self, x):
        # This is the M5.1 GQA forward with precisely the two headwise norms
        # inserted. With identity norms, its operations and logits are identical.
        c = self.config; b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, c.num_attention_heads, c.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, c.num_key_value_heads, c.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, c.num_key_value_heads, c.head_dim).transpose(1, 2)
        with torch.autocast(x.device.type, enabled=False):
            inv = 1 / c.rope_theta ** (torch.arange(0, c.head_dim, 2, device=x.device).float() / c.head_dim)
            phase = torch.arange(t, device=x.device).float()[:, None] * inv[None]; phase = torch.cat((phase, phase), -1)
            cosine, sine = phase.cos().to(q.dtype)[None, None], phase.sin().to(q.dtype)[None, None]
        def rotate(y):
            half = c.head_dim // 2
            return y * cosine + torch.cat((-y[..., half:], y[..., :half]), -1) * sine
        y = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True, enable_gqa=True)
        return self.o_proj(y.transpose(1, 2).reshape(b, t, c.hidden_size))


class TransformerQKNorm(SimpleTransformer):
    def __init__(self, config=None):
        # Complete baseline construction/initialization first; RMS gains consume
        # no random numbers, so every old tensor matches the same-seed baseline.
        super().__init__(config)
        for layer in self.layers:
            layer.attention = _QKNormGQA(layer.attention)
        if self.parameter_counts()['total'] != parameter_breakdown(self.config, 'D')['total']:
            raise ValueError('D parameter formula differs from actual modules')

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        return {'experimental_transformer': total, 'total': total,
                'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad)}

    def tie_weights(self):
        self.lm_head.weight = self.embed_tokens.weight


def build_model(variant, model_config=None):
    """Default production geometry; explicit smaller dictionaries serve CPU tests."""
    variant = _variant(variant); values = dict(model_config or {})
    if variant == 'D':
        return TransformerQKNorm(TransformerConfig(**values))
    if variant == 'C':
        expected = ['gqa'] * values.get('num_hidden_layers', NativeConfig().num_hidden_layers)
        if 'layer_types' in values and list(values['layer_types']) != expected:
            raise ValueError('C requires all-GQA layer_types')
        # Consume exactly the CPU random draws of fresh A. This reference is
        # random initialization only, never a trained checkpoint. Meta-device
        # construction creates no actual model storage or random draws.
        starting_rng = torch.get_rng_state()
        reference_values = {key: value for key, value in values.items() if key != 'layer_types'}
        reference = AliceNativeCore(NativeConfig.from_dict(reference_values))
        seed_material = INITIALIZATION_VERSION.encode() + b'\0C-replacement-GQA\0' + starting_rng.numpy().tobytes()
        private_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], 'little') % (2 ** 63 - 1)
        with torch.random.fork_rng(devices=[]):
            # Unlike torch.manual_seed, this seeds only the CPU generator and
            # never changes already-initialized or lazy CUDA RNG state.
            torch.random.default_generator.manual_seed(private_seed)
            model = AliceNativeCore(NativeConfig.from_dict({**values, 'layer_types': expected}))
        source = reference.state_dict()
        with torch.no_grad():
            for name, tensor in model.state_dict().items():
                if name in source and tensor.shape == source[name].shape:
                    tensor.copy_(source[name])
        model.set_bridge_reader(None)
        return model
    config = NativeConfig.from_dict(values)
    model = NativeWithoutAttnRes(config) if variant == 'B' else AliceNativeCore(config)
    model.set_bridge_reader(None)
    return model


def parameter_breakdown(config, variant):
    variant = _variant(variant); d = config.hidden_size; layers = config.num_hidden_layers
    tied = config.tie_word_embeddings
    embedding = config.vocab_size * d * (1 if tied else 2)
    ffn = layers * 3 * d * config.intermediate_size
    branch_norms = 2 * layers * d; final_norm = d
    if variant == 'D':
        kv = config.num_key_value_heads * config.head_dim
        mixers = layers * (2 * d * d + 2 * d * kv + 2 * config.head_dim)
        depth = 0
    else:
        mixers = sum(mixer_definition(kind).parameter_counter(config) for kind in config.layer_types)
        depth = 0 if variant == 'B' else (2 * layers + 1) * 2 * d
    result = {'embedding_and_output_unique': embedding, 'mixers_including_QK_gains': mixers,
              'SwiGLU': ffn, 'branch_RMS_gains': branch_norms, 'final_RMS_gain': final_norm,
              'AttnRes_queries_and_RMS_gains': depth}
    result['total'] = sum(result.values())
    result['formula'] = ('V*d*(1 if tied else 2) + sum(mixer_parameters) + L*3*d*ffn + '
                         '2*L*d + d + ((2*L+1)*2*d if AttnRes else 0)')
    result['GQA_formula_per_layer'] = '2*d*d + 2*d*(KV_heads*head_dim) + 2*head_dim'
    result['KDA_formula_per_layer'] = '4*d*d + 4*d*head_dim + d*heads + heads + 2*d + head_dim + (3*d*conv_size if short_conv)'
    return result


def source_manifest(variant):
    variant = _variant(variant)
    paths = ['training/m52_models.py']
    if variant in ('A', 'B', 'C'):
        paths += ['alice/native/model.py', 'alice/native/config.py', 'alice/native/mixers.py']
    if variant == 'D':
        paths += ['training/m51_transformer.py']
    result = {'version': VERSION, 'variant': variant,
              'sha256': {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}}
    result['scope'] = 'Repository model numerical sources; installed Torch/FLA/Triton versions are pinned separately by the runner'
    return result


def initialization_policy(variant):
    variant = _variant(variant)
    return {'version': INITIALIZATION_VERSION,
        'origin': 'fresh random only; no trained checkpoints or weight files',
        'shared_tensors': ('Exact-name-and-shape copies from a separately constructed fresh A' if variant == 'C'
                           else 'Existing constructor unchanged; B omits only non-random depth parameters; D adds non-random RMS gains'),
        'C_replacement_GQA': 'Separate private CPU RNG, no KDA tensor truncation or projection',
        'C_private_seed': 'little-endian first8bytes SHA256(version UTF8 + NUL + C-replacement-GQA + NUL + starting CPU RNG state bytes), modulo(2^63-1)',
        'global_RNG': ('CPU state advances exactly as one fresh A construction; private C construction restores CPU state; CUDA generators are not seeded'
                       if variant == 'C' else 'Unchanged constructor CPU draw sequence'),
        'construction_devices': 'CPU and meta; training transfers the completed model to CUDA afterwards',
        'primary_model_seed': 5150, 'secondary_model_seed': 5251, 'data_seed': 5150}


def model_manifest(model, variant):
    variant = _variant(variant); c = model.config
    expected_type = {'A': AliceNativeCore, 'B': NativeWithoutAttnRes, 'C': AliceNativeCore, 'D': TransformerQKNorm}[variant]
    if type(model) is not expected_type:
        raise ValueError('Model class does not match declared M5.2 variant')
    if variant == 'C' and any(kind != 'gqa' for kind in c.layer_types):
        raise ValueError('C requires only GQA')
    if variant == 'A' and tuple(c.layer_types) != tuple('gqa' if i % 4 == 3 else 'kda' for i in range(c.num_hidden_layers)):
        raise ValueError('A requires unchanged Native hybrid schedule')
    architecture = {'version': VERSION, 'variant': variant, 'description': DESCRIPTIONS[variant],
        'primitive_config': c.to_dict(), 'residual': 'ordinary sequential pre-norm' if variant in ('B', 'D') else 'Native Block AttnRes',
        'KDA_layers': 0 if variant == 'D' else c.layer_types.count('kda'),
        'GQA_layers': c.num_hidden_layers if variant == 'D' else c.layer_types.count('gqa'),
        'GQA_QK_norm': 'shared-per-head-dimension learned RMS gains, before RoPE',
        'KDA_QK_norm': 'unchanged FLA L2 normalization' if variant in ('A', 'B') else 'not applicable',
        'initialization_policy': initialization_policy(variant),
        'FFN_compensation': False, 'Bridge': False, 'Memory': False,
        'parameter_formula': parameter_breakdown(c, variant), 'automatic_production_replacement': False}
    architecture_hash = hashlib.sha256(json.dumps(architecture, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    result = {'architecture': architecture, 'architecture_sha256': architecture_hash,
              'parameters': model.parameter_counts(), 'tensors': model.tensor_manifest(),
              'source_manifest': source_manifest(variant)}
    if variant == 'A':
        result['unchanged_production_architecture_sha256'] = c.architecture_hash()
    result['compatibility'] = 'Separate experimental checkpoint namespace; no existing Bridge/bank ABI compatibility or activation implied'
    return result


def flop_estimate(model, variant, batch, length):
    """Same logical approximation as M5.1, with explicit omitted mechanism work."""
    variant = _variant(variant)
    if type(batch) is not int or type(length) is not int or batch < 1 or length < 1:
        raise ValueError('Positive integer full-microbatch geometry required')
    c = model.config; n_gqa = c.num_hidden_layers if variant == 'D' else c.layer_types.count('gqa')
    n_kda = 0 if variant == 'D' else c.layer_types.count('kda')
    linear_weights = sum(module.weight.numel() for module in model.modules() if isinstance(module, nn.Linear))
    dense = 2 * batch * length * linear_weights
    square = 4 * batch * n_gqa * c.num_attention_heads * length * length * c.head_dim
    causal = 4 * batch * n_gqa * c.num_attention_heads * (length * (length + 1) // 2) * c.head_dim
    recurrent = 7 * batch * length * n_kda * c.num_attention_heads * c.head_dim ** 2
    sources = ([1 + (site + c.block_size - 1) // c.block_size for site in range(2 * c.num_hidden_layers + 1)]
               if variant in ('A', 'C') else [])
    return {'variant': variant, 'batch': batch, 'length': length, 'linear_weight_elements_used': linear_weights,
        'forward_dense_GEMM': dense, 'forward_attention_logical_causal': causal,
        'forward_attention_full_square_upper': square, 'forward_KDA_reference_state_update_approx': recurrent,
        'training_3x_forward_lower_approx': 3 * (dense + causal + recurrent),
        'training_3x_forward_square_approx': 3 * (dense + square + recurrent),
        'AttnRes_source_counts_by_site': sources,
        'AttnRes_FP32_source_vector_elements_omitted': batch * length * c.hidden_size * sum(sources),
        'GQA_QK_normalized_elements_omitted': batch * length * n_gqa * (c.num_attention_heads + c.num_key_value_heads) * c.head_dim,
        'scope': 'Multiply/add=2 FLOPs; count each Linear application including tied output head. Attention QK+AV; KDA7BTHD^2 reference recurrence. Backward assumed2xforward.',
        'excluded': 'normalization,softmax,RoPE,SwiGLU/gates,short convolution,AttnRes aggregation,FLA chunk overhead,optimizer/evaluation. Mechanism element counts are metadata, not added FLOPs. Not hardware-profiler FLOPs or compute equality.'}
