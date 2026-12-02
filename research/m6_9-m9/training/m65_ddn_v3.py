"""M6.5 Dual DeltaNet in Alice's unchanged KDA projection/norm scaffold.

DDN equations5/8 and rank2 Algorithm1: arXiv:2610.38578v1. Pinned MIT
upstream d62f906ba88b9a482425b85aaabd9acc83da26c8 is loaded separately.
Independent references below do not call its recurrence or chunk algorithm.
No PKDA, preconditioner, slot bank, QCA or ordinary-DeltaNet substitution.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from fla.layers.kda import KimiDeltaAttention
from alice.native.mixers import mixer_definition


def l2_normalize(value, eps=1e-6):
    work = value if value.dtype == torch.float64 else value.float()
    return work * torch.rsqrt(work.square().sum(-1, keepdim=True) + eps)


def _validate(q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits, initial_state, transition_eps):
    if q.ndim != 4 or k.shape != q.shape or log_alpha.shape != q.shape or min(q.shape) < 1:
        raise ValueError("DDN q/k/log decay must be nonempty [B,T,H,K]")
    if v.ndim != 4 or v.shape[:3] != q.shape[:3] or direction_logits.shape != v.shape:
        raise ValueError("DDN v/direction logits must be [B,T,H,V]")
    for t in (beta_logits, gamma_logits):
        if t.shape not in (q.shape[:3], (*q.shape[:3], 1)):
            raise ValueError("DDN scalar beta/gamma logits must be [B,T,H] or [B,T,H,1]")
    if not math.isfinite(transition_eps) or transition_eps <= 0:
        raise ValueError("DDN transition epsilon must be finite positive")
    inputs = (q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits)
    if any(t.device != q.device or not t.is_floating_point() for t in inputs):
        raise ValueError("DDN inputs must share a floating device")
    if any(not bool(torch.isfinite(t).all()) for t in inputs):
        raise ValueError("DDN inputs must be finite")
    if bool((log_alpha > 0).any()):
        raise ValueError("DDN log decay must be nonpositive")
    if initial_state is not None:
        if initial_state.shape != (q.shape[0], q.shape[2], q.shape[3], v.shape[3]):
            raise ValueError("DDN initial state must be [B,H,K,V]")
        if initial_state.device != q.device or not bool(torch.isfinite(initial_state).all()):
            raise ValueError("DDN initial state must be finite on the same device")


def ddn_reference(q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits,
                  *, scale=None, initial_state=None, output_final_state=True,
                  normalize_qk=True, transition_eps=1e-6, compute_dtype=torch.float32,
                  validate=True):
    """Direct sequential two-sided delta rule with differentiable FP32 states."""
    if validate:
        _validate(q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits, initial_state, transition_eps)
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("Reference accumulation must be FP32 or diagnostic FP64")
    output_dtype = q.dtype
    q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits = [
        t.to(compute_dtype) for t in (q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits)]
    if normalize_qk:
        q, k = l2_normalize(q), l2_normalize(k)
    scale = q.shape[-1] ** -.5 if scale is None else scale
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("DDN query scale must be finite positive")
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3]) if initial_state is None else initial_state.to(compute_dtype)
    beta = beta_logits.reshape(*q.shape[:3], 1).sigmoid()
    gamma = gamma_logits.reshape(*q.shape[:3], 1).sigmoid()
    outputs = []
    for t in range(q.shape[1]):
        key, value = k[:, t], v[:, t]
        unit_value = l2_normalize(value, transition_eps)
        selector = l2_normalize(unit_value * direction_logits[:, t].sigmoid(), transition_eps)
        state = state * log_alpha[:, t].exp().unsqueeze(-1)
        value_residual = value - torch.einsum("bhk,bhkv->bhv", key, state)
        corrected = state + beta[:, t].unsqueeze(-1) * key.unsqueeze(-1) * value_residual.unsqueeze(-2)
        target = (value * selector).sum(-1, keepdim=True) * key
        address_residual = target - torch.einsum("bhkv,bhv->bhk", corrected, selector)
        state = corrected + gamma[:, t].unsqueeze(-1) * address_residual.unsqueeze(-1) * unit_value.unsqueeze(-2)
        outputs.append(torch.einsum("bhk,bhkv->bhv", q[:, t] * scale, state))
    return torch.stack(outputs, 1).to(output_dtype), state if output_final_state else None


def ddn_rank2_reference(q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits,
                       *, scale=None, initial_state=None, output_final_state=True,
                       normalize_qk=True, transition_eps=1e-6, compute_dtype=torch.float32):
    """Independent Algorithm1: simultaneous reads from retained state, rank2 write."""
    _validate(q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits, initial_state, transition_eps)
    output_dtype = q.dtype
    q, k, v, gates, beta, gamma, direction = [x.to(compute_dtype) for x in (
        q, k, v, log_alpha, beta_logits, gamma_logits, direction_logits)]
    if normalize_qk:
        q, k = l2_normalize(q), l2_normalize(k)
    scale = q.shape[-1] ** -.5 if scale is None else scale
    hat_v = l2_normalize(v, transition_eps)
    e = l2_normalize(hat_v * direction.sigmoid(), transition_eps)
    beta = beta.reshape(*q.shape[:3], 1).sigmoid()
    gamma = gamma.reshape(*q.shape[:3], 1).sigmoid()
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[3]) if initial_state is None else initial_state.to(compute_dtype)
    outputs = []
    for t in range(q.shape[1]):
        state = state * gates[:, t].exp()[..., None]
        ell = (state * k[:, t, ..., None]).sum(-2)
        r = (state * e[:, t, :, None, :]).sum(-1)
        tilde_v = v[:, t] - ell
        factor = (v[:, t] * e[:, t]).sum(-1, keepdim=True) - beta[:, t] * (tilde_v * e[:, t]).sum(-1, keepdim=True)
        tilde_k = factor * k[:, t] - r
        key_pair = torch.stack((k[:, t], tilde_k), -1)
        value_pair = torch.stack((beta[:, t] * tilde_v, gamma[:, t] * hat_v[:, t]), -2)
        state = state + key_pair @ value_pair
        outputs.append(((q[:, t] * scale)[..., None] * state).sum(-2))
    return torch.stack(outputs, 1).to(output_dtype), state if output_final_state else None


def ddn_chunk(**kwargs):
    from training.m65_ddn_vendor_v3 import load_ddn_ops
    chunk, _ = load_ddn_ops()
    return chunk(**kwargs)


def ddn_parameter_count(config):
    d, h, k = config.hidden_size, config.num_attention_heads, config.head_dim
    return mixer_definition("kda").parameter_counter(config) + 2 * d * k + d * h + h


@dataclass(frozen=True)
class DDNCache:
    S: torch.Tensor
    conv_states: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None
    position: int


class M65DDN(nn.Module):
    """Faithful DDN with exact author extra-gate initialization and real cache."""
    def __init__(self, config, index=0, *, gamma_init=.05, transition_eps=1e-6):
        super().__init__()
        if not 0 < gamma_init < 1 or not math.isfinite(transition_eps) or transition_eps <= 0:
            raise ValueError("DDN requires 0<gamma_init<1 and positive finite epsilon")
        self.config, self.index = config, index
        self.gamma_init, self.transition_eps = gamma_init, transition_eps
        self.layer = KimiDeltaAttention(hidden_size=config.hidden_size, num_heads=config.num_attention_heads,
            head_dim=config.head_dim, expand_v=1, mode="chunk", use_short_conv=config.use_short_conv,
            conv_size=config.conv_size, conv_bias=False, allow_neg_eigval=False,
            layer_idx=index, norm_eps=config.rms_norm_eps)
        d, h, k = config.hidden_size, config.num_attention_heads, config.head_dim
        # The author's combined gate_proj [2H,D] is split into unchanged b_proj
        # and new gamma_proj [H,D]. This preserves names for paired fresh KDA
        # parameters and is exactly the same two linear maps.
        self.layer.direction_proj = nn.Sequential(nn.Linear(d, k, bias=False), nn.Linear(k, d, bias=False))
        self.layer.gamma_proj = nn.Linear(d, h, bias=False)
        self.layer.gamma_bias = nn.Parameter(torch.empty(h))
        self.layer.gamma_bias._no_weight_decay = True
        self.reset_ddn_specific_initialization()
        self.last_backend = None
        if sum(p.numel() for p in self.parameters()) != ddn_parameter_count(config):
            raise RuntimeError("DDN actual parameters differ from declared count")

    def reset_ddn_specific_initialization(self):
        """Call after NativeCore.apply(_initialize) to preserve author zero gates."""
        with torch.no_grad():
            self.layer.direction_proj[-1].weight.zero_()
            self.layer.gamma_proj.weight.zero_()
            self.layer.gamma_bias.fill_(math.log(self.gamma_init / (1 - self.gamma_init)))

    def _selected(self, hidden):
        selected = self.config.backend
        if selected == "auto":
            selected = "fla" if hidden.is_cuda else "reference"
        if selected == "fla" and not hidden.is_cuda:
            raise ValueError("DDN optimized backend requires CUDA; choose reference for CPU")
        self.last_backend = "ddn_pinned_chunk_or_rank2" if selected == "fla" else "ddn_direct_reference"
        return selected

    def _project(self, hidden, linear, convolution, old, *, selected, want_cache):
        projected = linear(hidden)
        if not self.config.use_short_conv:
            return F.silu(projected), None
        if selected == "fla":
            return convolution(projected, cache=None if old is None else old.clone(), output_final_state=want_cache)
        raw = projected.transpose(1, 2)
        size = self.config.conv_size
        prior = raw.new_zeros(raw.shape[0], raw.shape[1], size) if old is None else old
        if prior.shape != (raw.shape[0], raw.shape[1], size):
            raise ValueError("DDN convolution cache shape mismatch")
        history = prior[..., -(size - 1):] if size > 1 else prior[..., :0]
        joined = torch.cat((history, raw), -1)
        mixed = F.conv1d(joined, convolution.weight, convolution.bias, groups=self.config.hidden_size)
        new = torch.cat((prior, raw), -1)[..., -size:].contiguous() if want_cache else None
        return F.silu(mixed.transpose(1, 2)), new

    def _process(self, hidden, cache, *, want_cache, selected):
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.hidden_size or min(hidden.shape[:2]) < 1:
            raise ValueError("DDN hidden must be nonempty [B,T,D]")
        if cache is not None and (not isinstance(cache, DDNCache) or cache.S.shape[0] != hidden.shape[0]):
            raise ValueError("DDN cache type/batch mismatch")
        layer, cfg = self.layer, self.config
        conv = (None, None, None) if cache is None or cache.conv_states is None else cache.conv_states
        q, cq = self._project(hidden, layer.q_proj, getattr(layer, "q_conv1d", None), conv[0], selected=selected, want_cache=want_cache)
        k, ck = self._project(hidden, layer.k_proj, getattr(layer, "k_conv1d", None), conv[1], selected=selected, want_cache=want_cache)
        v, cv = self._project(hidden, layer.v_proj, getattr(layer, "v_conv1d", None), conv[2], selected=selected, want_cache=want_cache)
        shape = (*hidden.shape[:2], cfg.num_attention_heads, cfg.head_dim)
        q, k, v = [t.reshape(shape) for t in (q, k, v)]
        dt = layer.f_proj(hidden).reshape(shape)
        beta_logits = layer.b_proj(hidden)
        # Keep the author's fused linear+bias autocast boundary. A separate
        # addition would promote BF16 logits to FP32 when gamma_bias is FP32.
        gamma_logits = F.linear(hidden, layer.gamma_proj.weight, layer.gamma_bias)
        direction = layer.direction_proj(hidden).reshape(shape)
        initial = None if cache is None else cache.S
        if selected == "reference":
            # The pinned fused decay is rounded to activation BF16 before
            # exponentiation; FP32 reference construction keeps this boundary.
            log_alpha = (-layer.A_log.float().exp().view(1, 1, -1, 1)
                * F.softplus(dt.float() + layer.dt_bias.float().view(1, 1, cfg.num_attention_heads, cfg.head_dim))).to(q.dtype)
            output, state = ddn_reference(q, k, v, log_alpha, beta_logits, gamma_logits, direction,
                initial_state=initial, output_final_state=want_cache, transition_eps=self.transition_eps, validate=False)
        else:
            from training.m65_ddn_vendor_v3 import load_ddn_ops
            chunk, recurrent = load_ddn_ops()
            op = recurrent if not torch.is_grad_enabled() and hidden.shape[1] <= 64 else chunk
            output, state = op(q=q, k=k, v=v, dt_logits=dt, beta_logits=beta_logits,
                gamma_logits=gamma_logits, direction_logits=direction,
                alpha_log_rate=layer.A_log, dt_bias=layer.dt_bias,
                initial_state=initial, output_final_state=want_cache,
                use_qk_l2norm_in_kernel=True, transition_eps=self.transition_eps, chunk_size=32)
        gate = layer.g_proj(hidden).reshape(shape)
        if selected == "reference":
            normal = output.float() * torch.rsqrt(output.float().square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
            output = (normal * layer.o_norm.weight.float()).to(output.dtype) * gate.sigmoid()
        else:
            output = layer.o_norm(output, gate)
        result = layer.o_proj(output.reshape(*hidden.shape[:2], cfg.hidden_size))
        new = None
        if want_cache:
            new = DDNCache(state.float(), (cq, ck, cv) if cfg.use_short_conv else None,
                           (0 if cache is None else cache.position) + hidden.shape[1])
        return result, new

    def forward(self, hidden):
        return self._process(hidden, None, want_cache=False, selected=self._selected(hidden))[0]

    def reference(self, hidden):
        return self._process(hidden, None, want_cache=False, selected="reference")[0]

    def cached(self, hidden, cache=None):
        if torch.is_grad_enabled():
            raise RuntimeError("DDN cache is inference-only; use ddn_reference with states for gradients")
        return self._process(hidden, cache, want_cache=True, selected=self._selected(hidden))

    @staticmethod
    def reorder_cache(cache, indices):
        if indices.ndim != 1 or indices.dtype != torch.long or indices.numel() == 0:
            raise ValueError("Nonempty 1D long cache reorder indices required")
        if bool(((indices < 0) | (indices >= cache.S.shape[0])).any()):
            raise IndexError("DDN cache reorder index outside batch")
        def select(tensor):
            return tensor.index_select(0, indices.to(tensor.device))
        return DDNCache(select(cache.S), None if cache.conv_states is None else tuple(select(t) for t in cache.conv_states), cache.position)

    @staticmethod
    def cache_bytes(cache):
        if cache is None:
            return 0
        tensors = (cache.S, *(cache.conv_states or ()))
        storages = {(str(t.device), t.untyped_storage().data_ptr()): t.untyped_storage().nbytes() for t in tensors}
        return sum(storages.values())
