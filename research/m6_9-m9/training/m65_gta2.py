"""M6.5 GTA2: six shared maps, compact latent cache, query-side decoder.

Independent implementation of the mathematical contract in Sun et al.,
arXiv:2506.17286v2, Table 5 / Eq.8. Author reference revision:
https://github.com/plm-team/GTA/tree/d56d00cf3a9402841038f0e2de1862ce7a4f92da
The author README declares MIT; its attention file retains Apache-2.0 and
EleutherAI/HuggingFace notices. No whole upstream module is imported or copied.

Cache methods are inference-only; normal forward never retains state. Padding
Q/K to128 is an ephemeral SDPA adaptation: the stored key remains64-dimensional
and the explicit softmax scale remains 1/sqrt64.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

HEADS = 12
QUERY_GROUPS = 6
HEAD_DIM = 64
LATENT_DIM = 128
HIDDEN_SIZE = 768
FP32_FORWARD_TOLERANCE = {"atol": 1e-5, "rtol": 1e-4}
FP32_BACKWARD_TOLERANCE = {"atol": 2e-5, "rtol": 2e-4}


def _geometry(config) -> None:
    actual = (config.hidden_size, config.num_attention_heads, config.head_dim)
    if actual != (HIDDEN_SIZE, HEADS, HEAD_DIM):
        raise ValueError("M6.5 GTA2 requires hidden768 /12 output heads /head_dim64")


def gta2_parameter_count(config=None) -> int:
    """Exact author-bias GTA2 count; no internal q/k RMS gains."""
    if config is not None:
        _geometry(config)
    return (768 * 384 + 384 + 768 * 64 + 64 + 768 * 128 + 128
            + 768 * 768 + 768 + 768 * 768 + 6 * 128 * 128)


gta2_parameters = gta2_parameter_count


@dataclass(frozen=True)
class M65GTACache:
    key: torch.Tensor
    latent: torch.Tensor
    positions: torch.Tensor

    @property
    def length(self) -> int:
        return self.key.shape[2]


class M65GTA2(nn.Module):
    """Fixed Table5 GTA2 attention at Alice's unchanged hidden dimension."""

    def __init__(self, config, index: int = 0):
        super().__init__()
        _geometry(config)
        theta = float(config.rope_theta)
        std = float(config.initializer_range)
        if not math.isfinite(theta) or theta <= 0 or not math.isfinite(std) or std <= 0:
            raise ValueError("GTA2 RoPE theta and initializer range must be finite/positive")
        self.config, self.index = config, index
        self.rope_theta = theta
        self.q_proj = nn.Linear(768, 384, bias=True)
        self.k_proj = nn.Linear(768, 64, bias=True)
        self.v_proj = nn.Linear(768, 128, bias=True)
        self.g_proj = nn.Linear(768, 768, bias=True)
        self.o_proj = nn.Linear(768, 768, bias=False)
        # Only its weight view is used, as in the author implementation.
        self.v_b_proj = nn.Linear(768, 128, bias=False)
        self.register_buffer("_identity", torch.eye(128), persistent=False)
        self.last_backend = "m65_gta2_sdpa_ephemeral_padded_qk"
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if sum(p.numel() for p in self.parameters()) != gta2_parameter_count(config):
            raise RuntimeError("GTA2 parameter counter does not describe its tensors")

    @staticmethod
    def _input(hidden: torch.Tensor) -> tuple[int, int]:
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3
                or hidden.shape[-1] != 768 or min(hidden.shape[:2]) < 1
                or not hidden.is_floating_point()):
            raise ValueError("GTA2 input must be nonempty floating [B,T,768]")
        return hidden.shape[:2]

    @staticmethod
    def _positions(hidden, offset):
        if type(offset) is not int or offset < 0:
            raise ValueError("GTA2 position_offset must be a nonnegative integer")
        return torch.arange(offset, offset + hidden.shape[1], device=hidden.device,
                            dtype=torch.int64).unsqueeze(0).expand(hidden.shape[0], -1).contiguous()

    def _rope(self, value, positions):
        # Stable floating-point RoPE, independent of any hard cached table size.
        calc = torch.float64 if value.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=value.device.type, enabled=False):
            inverse = self.rope_theta ** (-torch.arange(0, 64, 2, device=value.device, dtype=calc) / 64)
            phase = positions.to(calc).unsqueeze(-1) * inverse
            cosine, sine = phase.cos().unsqueeze(1), phase.sin().unsqueeze(1)
            a, b = value[..., :32].to(calc), value[..., 32:].to(calc)
            result = torch.cat((a * cosine - b * sine, b * cosine + a * sine), dim=-1)
        return result.to(value.dtype)

    def _project(self, hidden, positions):
        batch, length = hidden.shape[:2]
        q = self.q_proj(hidden).reshape(batch, length, 6, 64).transpose(1, 2)
        k = self.k_proj(hidden).reshape(batch, length, 1, 64).transpose(1, 2)
        c = self.v_proj(hidden).reshape(batch, length, 1, 128).transpose(1, 2)
        return self._rope(q, positions), self._rope(k, positions), c

    @staticmethod
    def _attention(query, key, latent, *, mask=None, causal=False):
        # Fused backends may require d_qk == d_value. These zeros do not enter
        # cache and do not alter the original d_qk64 scaling.
        return F.scaled_dot_product_attention(
            F.pad(query, (0, 64)), F.pad(key, (0, 64)), latent,
            attn_mask=mask, dropout_p=0.0, is_causal=causal,
            scale=1.0 / math.sqrt(64), enable_gqa=True)

    def _decode_values(self, aggregate, hidden):
        # aggregate [B,6,T,128]. Two output64 heads share each map.
        z = aggregate.transpose(1, 2)
        correction = torch.einsum("btqc,qcd->btqd", z, self.v_b_proj.weight.view(6, 128, 128))
        decoded = (z + correction).reshape(hidden.shape[0], hidden.shape[1], 768)
        return self.o_proj(decoded * torch.sigmoid(self.g_proj(hidden)))

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        self._input(hidden)
        positions = self._positions(hidden, 0)
        q, k, c = self._project(hidden, positions)
        self.last_backend = "m65_gta2_sdpa_ephemeral_padded_qk"
        return self._decode_values(self._attention(q, k, c, causal=True), hidden)

    def reference(self, hidden: torch.Tensor, position_offset: int = 0) -> torch.Tensor:
        """Unfactorized head-value path: materialize each head's historical V.

        It neither calls SDPA nor uses optimized shared-map/decoder helpers.
        RoPE is independently expressed using complex rotations.
        """
        batch, length = self._input(hidden)
        positions = self._positions(hidden, position_offset)
        q = F.linear(hidden, self.q_proj.weight, self.q_proj.bias).view(batch, length, 6, 64)
        k = F.linear(hidden, self.k_proj.weight, self.k_proj.bias).view(batch, length, 1, 64)
        c = F.linear(hidden, self.v_proj.weight, self.v_proj.bias).view(batch, length, 128)
        calc = torch.float64 if q.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            freq = torch.exp(-torch.arange(32, device=hidden.device, dtype=calc)
                             * (math.log(self.rope_theta) / 32))
            angle = positions.to(calc).unsqueeze(-1) * freq
            rotation = torch.polar(torch.ones_like(angle), angle).unsqueeze(2)
            def rotated(tensor):
                pair = torch.stack((tensor[..., :32].to(calc), tensor[..., 32:].to(calc)), -1)
                product = torch.view_as_complex(pair.contiguous()) * rotation
                return torch.cat((product.real, product.imag), -1).to(tensor.dtype)
            q, k = rotated(q), rotated(k)
        gate = F.linear(hidden, self.g_proj.weight, self.g_proj.bias).sigmoid()
        lower = torch.ones(length, length, device=hidden.device, dtype=torch.bool).tril()
        learned = self.v_b_proj.weight.view(6, 128, 128)
        outputs = []
        for head in range(12):
            group, start = head // 2, (head % 2) * 64
            projection = self._identity[:, start:start + 64].to(learned.dtype) + learned[group, :, start:start + 64]
            values = c @ projection
            logits = (q[:, :, group] @ k[:, :, 0].transpose(1, 2)) * (64 ** -0.5)
            logits = logits.masked_fill(~lower, float("-inf"))
            weights = logits.softmax(-1, dtype=calc).to(q.dtype)
            value = weights @ values
            outputs.append(value * gate[:, :, head * 64:(head + 1) * 64])
        self.last_backend = "m65_gta2_independent_unfactorized_head_values"
        return F.linear(torch.cat(outputs, -1), self.o_proj.weight)

    @staticmethod
    def _cache(cache):
        if not isinstance(cache, M65GTACache):
            raise TypeError("Expected a typed M65GTACache")
        key, latent, positions = cache.key, cache.latent, cache.positions
        if (key.ndim != 4 or key.shape[1] != 1 or key.shape[-1] != 64
                or key.shape[0] < 1 or key.shape[2] < 1
                or latent.shape != (*key.shape[:3], 128)
                or positions.shape != (key.shape[0], key.shape[2])
                or positions.dtype != torch.int64
                or not key.is_floating_point() or latent.dtype != key.dtype
                or key.device != latent.device or key.device != positions.device
                or key.requires_grad or latent.requires_grad):
            raise ValueError("Malformed or grad-bearing compact GTA2 cache")
        return cache

    @torch.no_grad()
    def cached(self, hidden: torch.Tensor, cache: M65GTACache | None = None,
               position_offset: int | None = None):
        """Return current outputs and NEW compact cache; never mutate a prefix."""
        batch, length = self._input(hidden)
        if self.training:
            raise RuntimeError("GTA2 cache execution is inference-only; call eval()")
        if cache is None:
            positions = self._positions(hidden, 0 if position_offset is None else position_offset)
        else:
            cache = self._cache(cache)
            if cache.key.shape[0] != batch or cache.key.device != hidden.device:
                raise ValueError("GTA2 cache batch/device differs from current input")
            positions = cache.positions[:, -1:] + torch.arange(1, length + 1, device=hidden.device).unsqueeze(0)
            if position_offset is not None:
                declared = self._positions(hidden, position_offset)
                if not torch.equal(positions, declared):
                    raise ValueError("Explicit offset does not continue GTA2 cache")
        q, k, c = self._project(hidden, positions)
        if cache is not None:
            if k.dtype != cache.key.dtype:
                raise ValueError("GTA2 cache dtype differs from current projection dtype")
            k = torch.cat((cache.key, k), 2)
            c = torch.cat((cache.latent, c), 2)
            all_positions = torch.cat((cache.positions, positions), 1)
            allowed = all_positions[:, None, None, :] <= positions[:, None, :, None]
            aggregate = self._attention(q, k, c, mask=allowed)
        else:
            all_positions = positions
            aggregate = self._attention(q, k, c, causal=True)
        self.last_backend = "m65_gta2_sdpa_compact_cached"
        updated = M65GTACache(k, c, all_positions.contiguous())
        return self._decode_values(aggregate, hidden), updated

    forward_cached = cached

    def prefill(self, hidden, position_offset: int = 0):
        return self.cached(hidden, position_offset=position_offset)

    def decode(self, hidden, cache):
        if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or hidden.shape[1] != 1:
            raise ValueError("GTA2 decode requires exactly one new token")
        return self.cached(hidden, cache)

    @staticmethod
    def reorder_cache(cache, indices):
        cache = M65GTA2._cache(cache)
        if (not isinstance(indices, torch.Tensor) or indices.ndim != 1 or indices.numel() < 1
                or indices.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Cache reorder needs a nonempty integer index vector")
        indices = indices.to(device=cache.key.device, dtype=torch.int64)
        return M65GTACache(cache.key.index_select(0, indices), cache.latent.index_select(0, indices),
                           cache.positions.index_select(0, indices))

    @staticmethod
    def cache_bytes(cache) -> int:
        """Actual unique backing-storage bytes, including position metadata."""
        cache = M65GTA2._cache(cache)
        seen, size = set(), 0
        for tensor in (cache.key, cache.latent, cache.positions):
            storage = tensor.untyped_storage()
            identity = (str(tensor.device), storage.data_ptr())
            if identity not in seen:
                seen.add(identity)
                size += storage.nbytes()
        return size
