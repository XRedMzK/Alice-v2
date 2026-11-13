"""KDA/GQA + Block Attention Residuals Native Core.

Portable FLA-derived reference primitives are attributed in reference.py.
Optional optimized FLA execution requires an explicitly installed dependency.
"""
from __future__ import annotations

from typing import Callable

import torch
from torch import nn
from torch.nn import functional as F

from .reference import ReferenceKDAParameters, naive_attnres, naive_recurrent_kda

from .config import NativeConfig
from .mixers import _bind_builtin, make_mixer


class _DepthMix(nn.Module):
    def __init__(self, width: int, epsilon: float):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(width))
        self.rms_weight = nn.Parameter(torch.ones(width))
        self.epsilon = epsilon

    def forward(self, sources, output_rms_weight=None):
        return naive_attnres(self.query, tuple(sources), self.rms_weight,
                            output_rms_weight=output_rms_weight, rms_eps=self.epsilon)


class _KDA(nn.Module):
    """Keep the same parameter schema across portable and optional FLA execution."""
    def __init__(self, config: NativeConfig, index: int):
        super().__init__()
        self.config = config
        factory = ReferenceKDAParameters
        self._has_fla = False
        if config.backend != "reference":
            try:
                from fla.layers.kda import KimiDeltaAttention
            except ImportError as exc:
                if config.backend == "fla":
                    raise ImportError("The fla backend requires the optional FLA dependency") from exc
            else:
                factory = KimiDeltaAttention
                self._has_fla = True
        self.layer = factory(hidden_size=config.hidden_size, num_heads=config.num_attention_heads,
                                       head_dim=config.head_dim, expand_v=1, mode="chunk",
                                       use_short_conv=config.use_short_conv, conv_size=config.conv_size,
                                       conv_bias=False, allow_neg_eigval=False,
                                       layer_idx=index, norm_eps=config.rms_norm_eps)
        self.last_backend: str | None = None

    def _reference(self, hidden):
        layer, config = self.layer, self.config
        batch, length, _ = hidden.shape

        def prepared(projection, convolution):
            value = projection(hidden)
            if config.use_short_conv:
                # Torch equivalent of the upstream depthwise causal conv; its
                # actual parameters are reused, including future optimizer state.
                value = F.conv1d(value.transpose(1, 2), convolution.weight, convolution.bias,
                                 padding=config.conv_size - 1, groups=config.hidden_size)[..., :length].transpose(1, 2)
            return F.silu(value)

        query = prepared(layer.q_proj, getattr(layer, "q_conv1d", None))
        key = prepared(layer.k_proj, getattr(layer, "k_conv1d", None))
        value = prepared(layer.v_proj, getattr(layer, "v_conv1d", None))
        shape = (batch, length, config.num_attention_heads, config.head_dim)
        query, key, value = query.reshape(shape), key.reshape(shape), value.reshape(shape)
        # Match FLA L2norm's sum+epsilon definition (not clamp(norm,epsilon)).
        query = (query.float() * torch.rsqrt(query.float().square().sum(-1, keepdim=True) + 1e-6)).to(query.dtype)
        key = (key.float() * torch.rsqrt(key.float().square().sum(-1, keepdim=True) + 1e-6)).to(key.dtype)
        raw_gate = layer.f_proj(hidden).reshape(shape)
        decay = -layer.A_log.float().exp().view(1, 1, -1, 1) * F.softplus(
            raw_gate.float() + layer.dt_bias.float().view(1, 1, config.num_attention_heads, config.head_dim))
        beta = layer.b_proj(hidden).float().sigmoid()
        output, _ = naive_recurrent_kda(query, key, value, decay, beta)
        gate = layer.g_proj(hidden).reshape(shape)
        output = F.rms_norm(output.float(), (config.head_dim,), layer.o_norm.weight.float(), config.rms_norm_eps).to(output.dtype)
        output = output * gate.sigmoid()
        return layer.o_proj(output.reshape(batch, length, config.hidden_size))

    def forward(self, hidden):
        selected = self.config.backend
        if selected == "auto":
            selected = "fla" if hidden.is_cuda and self._has_fla else "reference"
        self.last_backend = selected
        if selected == "reference":
            return self._reference(hidden)
        if not hidden.is_cuda:
            raise ValueError("Native FLA chunk backend requires a CUDA device; select reference for CPU")
        # Optimized train/evaluation dispatch is controlled by upstream FLA.
        # Cross-dispatch numerical agreement must be checked for each environment.
        output, _, _ = self.layer(hidden, use_cache=False)
        return output


class _GQA(nn.Module):
    def __init__(self, config: NativeConfig):
        super().__init__()
        self.config = config
        self.last_backend = "pytorch_sdpa"
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        kv = config.num_key_value_heads * config.head_dim
        self.k_proj = nn.Linear(config.hidden_size, kv, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kv, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden):
        config = self.config
        batch, length, _ = hidden.shape
        query = self.q_norm(self.q_proj(hidden).view(batch, length, config.num_attention_heads, config.head_dim)).transpose(1, 2)
        key = self.k_norm(self.k_proj(hidden).view(batch, length, config.num_key_value_heads, config.head_dim)).transpose(1, 2)
        value = self.v_proj(hidden).view(batch, length, config.num_key_value_heads, config.head_dim).transpose(1, 2)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            inverse = 1 / config.rope_theta ** (torch.arange(0, config.head_dim, 2, device=hidden.device).float() / config.head_dim)
            phase = torch.arange(length, device=hidden.device).float()[:, None] * inverse[None]
            phase = torch.cat((phase, phase), -1)
            cosine, sine = phase.cos().to(query.dtype)[None, None], phase.sin().to(query.dtype)[None, None]

        def rotate(value):
            half = config.head_dim // 2
            return value * cosine + torch.cat((-value[..., half:], value[..., :half]), -1) * sine

        query, key = rotate(query), rotate(key)
        mixed = F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=True)
        return self.o_proj(mixed.transpose(1, 2).reshape(batch, length, config.hidden_size))


class _SwiGLU(nn.Module):
    def __init__(self, config: NativeConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, hidden):
        return self.down_proj(F.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


_bind_builtin("kda", _KDA)
_bind_builtin("gqa", lambda config, index: _GQA(config))


class _NativeLayer(nn.Module):
    def __init__(self, config: NativeConfig, index: int):
        super().__init__()
        self.mixer = make_mixer(config.layer_types[index], config, index)
        self.ffn = _SwiGLU(config)
        self.mixer_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class AliceNativeCore(nn.Module):
    """Trainable native architecture with an optional external hidden-state reader.

    Independent sequences reset their local KDA state and depth history. There
    is no hidden cross-batch state requiring an unrecorded checkpoint cursor.
    """
    def __init__(self, config: NativeConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(_NativeLayer(config, i) for i in range(config.num_hidden_layers))
        self.depth_mixes = nn.ModuleList(_DepthMix(config.hidden_size, config.rms_norm_eps)
                                         for _ in range(2 * config.num_hidden_layers + 1))
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        object.__setattr__(self, "bridge_reader", None)
        self.apply(self._initialize)
        self.tie_weights()
        if self.parameter_counts()["W_core"] != config.parameter_count():
            raise ValueError("Native mixer parameter count differs from its registered profile")

    def _initialize(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)
        # Preserve FLA A_log/dt_bias timescale initialization and convolution init.

    def tie_weights(self):
        """Restore the declared alias after an assign=True checkpoint import."""
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def set_bridge_reader(self, reader: Callable[[int, torch.Tensor], torch.Tensor] | None):
        """Bind an external reader using ``block-attnres-delta-source.v2``.

        The reader must be causal. Its delta is added once to the current block
        sum, persists in completed block history, and is subsequently weighted
        by AttnRes. It is not separately added again to the next branch input.
        """
        if reader is not None and not callable(reader):
            raise TypeError("Memory Reader must be callable or None")
        object.__setattr__(self, "bridge_reader", reader)

    def parameter_counts(self):
        total = sum(p.numel() for p in self.parameters())
        return {"W_core": total, "W_bridge": 0, "total": total, "active": total,
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}

    def execution_backends(self):
        return [getattr(layer.mixer, "last_backend", kind)
                for kind, layer in zip(self.config.layer_types, self.layers)]

    def tensor_manifest(self) -> dict:
        """All checkpoint tensor keys, including tied aliases; device-independent."""
        return {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in self.state_dict().items()}

    def forward(self, input_ids: torch.Tensor, *, logits_to_keep: int = 0) -> torch.Tensor:
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int64, torch.int32) or input_ids.shape[1] < 1:
            raise ValueError("Native Core input_ids must be nonempty integer [B,T]")
        if input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Native Core sequence window exceeded")
        if bool(((input_ids < 0) | (input_ids >= self.config.vocab_size)).any()):
            raise ValueError("Native Core token ID outside vocabulary")
        if type(logits_to_keep) is not int or logits_to_keep < 0:
            raise ValueError("logits_to_keep must be a nonnegative integer")
        complete = [self.embed_tokens(input_ids)]
        partial = None
        site = 0
        for index, layer in enumerate(self.layers):
            for branch, norm in ((layer.mixer, layer.mixer_norm), (layer.ffn, layer.ffn_norm)):
                if site > 0 and site % self.config.block_size == 0:
                    complete.append(partial)
                    partial = None
                sources = complete + ([partial] if partial is not None else [])
                hidden = self.depth_mixes[site](sources)
                value = branch(norm(hidden))
                # BF16-autocast branches may produce BF16 from FP32 inputs.
                # Shape/device and floating-point output remain invariant.
                if (not isinstance(value, torch.Tensor) or value.shape != hidden.shape
                        or value.device != hidden.device or not value.is_floating_point()):
                    raise ValueError("Native sublayer must preserve floating [B,T,D] shape and device")
                partial = value if partial is None else partial + value
                site += 1
            if self.bridge_reader is not None and index in self.config.bridge_layers:
                hidden = self.depth_mixes[site](complete + [partial])
                delta = self.bridge_reader(index, hidden)
                if not isinstance(delta, torch.Tensor) or delta.shape != hidden.shape or delta.dtype != hidden.dtype or delta.device != hidden.device:
                    raise ValueError("Memory Reader delta_h must match Native h_l shape/device/dtype")
                if not bool(torch.isfinite(delta).all()):
                    raise ValueError("Memory Reader delta_h must be finite")
                # Persist the external residual exactly once in this block's
                # partial sum. Later AttnRes sees that sum as one source, carries
                # it into completed history at a boundary, and may weight it.
                # No second transient addition is made to the next branch input.
                partial = partial + delta
        hidden = self.depth_mixes[site](complete + [partial])
        hidden = self.norm(hidden)
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        return self.lm_head(hidden)
