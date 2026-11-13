"""Independent gated cross-attention for the Native Core's existing hooks.

This module receives already-authorized memory tensors. It has no bank lookup,
text lookup, ACL, persistence or answer oracle. The caller must pin compatible
artifacts and authorize a bank before reading it. It must also obtain semantic
key anchors before the first Bridge insertion, not from teacher-forced gold.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F


BRIDGE_VERSION = "alice.gated-memory-bridge.v1"
SEMANTIC_VERSION = "alice.frozen-semantic-linear.v1"
HOOK_SCHEMA = "block-attnres-delta-source.v2"


@dataclass(frozen=True)
class BridgeConfig:
    core_dim: int = 768
    memory_dim: int = 256
    num_heads: int = 8
    head_dim: int = 64
    insertion_layers: tuple[int, ...] = (4, 10)
    semantic_seed: int = 1729
    initialization_seed: int = 1730
    gate_init: float = 1e-3
    norm_epsilon: float = 1e-6

    def __post_init__(self):
        for name in ("core_dim", "memory_dim", "num_heads", "head_dim"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"Bridge {name} must be a positive integer")
        object.__setattr__(self, "insertion_layers", tuple(self.insertion_layers))
        if (not self.insertion_layers or len(set(self.insertion_layers)) != len(self.insertion_layers)
                or any(type(layer) is not int or layer < 0 for layer in self.insertion_layers)):
            raise ValueError("Bridge insertion layers must be distinct nonnegative indices")
        for name in ("semantic_seed", "initialization_seed"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < 2**63:
                raise ValueError(f"Bridge {name} must be a bounded integer seed")
        if (type(self.gate_init) not in (float, int) or not math.isfinite(self.gate_init)
                or abs(self.gate_init) > 0.1):
            raise ValueError("Bridge gate_init must be finite and near zero (absolute value <= 0.1)")
        if (type(self.norm_epsilon) not in (float, int) or not math.isfinite(self.norm_epsilon)
                or self.norm_epsilon <= 0):
            raise ValueError("Bridge norm_epsilon must be finite and positive")

    @property
    def attention_dim(self):
        return self.num_heads * self.head_dim

    def parameter_count(self):
        d, m, a = self.core_dim, self.memory_dim, self.attention_dim
        semantic = 2 * d * m
        site = 2 * d * a + 2 * m * a + d + m + 1
        return semantic + len(self.insertion_layers) * site

    def to_dict(self):
        result = asdict(self)
        result["insertion_layers"] = list(self.insertion_layers)
        return result

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or set(value) - {field.name for field in fields(cls)}:
            raise ValueError("Unknown Bridge configuration fields")
        return cls(**value)


def _linear(input_dim, output_dim, generator):
    """Explicit CPU construction consumes no process-global CPU/CUDA RNG."""
    # Creating a meta Linear avoids its implicit random initialization. Only
    # the independent CPU generator below creates the actual initial weights.
    result = nn.Linear(input_dim, output_dim, bias=False, device="meta")
    weight = torch.randn(output_dim, input_dim, generator=generator, device="cpu", dtype=torch.float32)
    result.weight = nn.Parameter(weight / math.sqrt(input_dim))
    return result


def _floating(value, name, last_dim):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point() or value.ndim < 2:
        raise ValueError(f"{name} must be a floating tensor")
    if value.shape[-1] != last_dim or not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} dimension/finite-value contract differs")


class SemanticEncoder(nn.Module):
    """A fixed bias-free semantic projection; its coordinates form an ABI."""
    def __init__(self, core_dim=768, memory_dim=256, *, seed=1729):
        super().__init__()
        if type(core_dim) is not int or type(memory_dim) is not int or min(core_dim, memory_dim) < 1:
            raise ValueError("Semantic dimensions must be positive integers")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("Semantic seed must be a bounded integer")
        self.core_dim, self.memory_dim = core_dim, memory_dim
        self.projection = _linear(core_dim, memory_dim, torch.Generator(device="cpu").manual_seed(seed))
        self.requires_grad_(False)

    def forward(self, hidden):
        _floating(hidden, "Semantic hidden", self.core_dim)
        if hidden.device != self.projection.weight.device:
            raise ValueError("Semantic hidden and frozen encoder must share a device")
        if any(parameter.requires_grad for parameter in self.parameters()):
            raise ValueError("Semantic encoders must remain frozen; a changed encoder requires a new memory ABI")
        output = self.projection(hidden.to(self.projection.weight.dtype))
        if not bool(torch.isfinite(output).all()):
            raise ValueError("Non-finite semantic encoding")
        return output.to(hidden.dtype)


class FrozenSemantic(nn.Module):
    def __init__(self, core_dim=768, memory_dim=256, *, seed=1729):
        super().__init__()
        self.key = SemanticEncoder(core_dim, memory_dim, seed=seed)
        self.value = SemanticEncoder(core_dim, memory_dim, seed=(seed + 1) % 2**63)

    def encode_key(self, hidden):
        return self.key(hidden)

    def encode_value(self, hidden):
        return self.value(hidden)

    def fingerprint(self):
        digest = hashlib.sha256(SEMANTIC_VERSION.encode())
        for name, tensor in sorted(self.state_dict().items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(json.dumps([name, list(value.shape), str(value.dtype)], separators=(",", ":")).encode())
            digest.update(value.view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()


class _AttentionSite(nn.Module):
    def __init__(self, config, generator):
        super().__init__()
        self.config = config
        self.query_norm = nn.RMSNorm(config.core_dim, eps=config.norm_epsilon, device="cpu", dtype=torch.float32)
        self.memory_norm = nn.RMSNorm(config.memory_dim, eps=config.norm_epsilon, device="cpu", dtype=torch.float32)
        a = config.attention_dim
        self.q_proj = _linear(config.core_dim, a, generator)
        self.k_proj = _linear(config.memory_dim, a, generator)
        self.v_proj = _linear(config.memory_dim, a, generator)
        self.o_proj = _linear(a, config.core_dim, generator)
        self.gate = nn.Parameter(torch.tensor(float(config.gate_init), dtype=torch.float32, device="cpu"))

    def forward(self, hidden, slots):
        config = self.config
        batch, length = hidden.shape[:2]
        heads, width = config.num_heads, config.head_dim
        q = self.q_proj(self.query_norm(hidden.to(self.q_proj.weight.dtype)))
        normalized = self.memory_norm(slots.to(self.k_proj.weight.dtype))
        k, v = self.k_proj(normalized), self.v_proj(normalized)
        if slots.ndim == 3:
            count = slots.shape[1]
            q = q.reshape(batch, length, heads, width).transpose(1, 2)
            k = k.reshape(batch, count, heads, width).transpose(1, 2)
            v = v.reshape(batch, count, heads, width).transpose(1, 2)
            mixed = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            mixed = mixed.transpose(1, 2).reshape(batch, length, config.attention_dim)
        else:
            # Position-specific reads never attend across T. Each [B,T] slice
            # is an independent query over its own S already-authorized slots.
            count = slots.shape[2]
            q = q.reshape(batch, length, heads, 1, width)
            k = k.reshape(batch, length, count, heads, width).transpose(2, 3)
            v = v.reshape(batch, length, count, heads, width).transpose(2, 3)
            mixed = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
            mixed = mixed.reshape(batch, length, config.attention_dim)
        delta = self.o_proj(mixed)
        return (self.gate.tanh().to(delta.dtype) * delta).to(hidden.dtype)


class GatedMemoryBridge(nn.Module):
    """W_bridge only; attaching it never registers parameters inside W_core.

    ``slots[B,S,Dm]`` are fixed memory contents for a forward, not future Core
    positions. ``slots[B,T,S,Dm]`` allow causal per-position bank responses.
    Authorization and the causality of slot construction belong to the Reader.
    """
    def __init__(self, config: BridgeConfig | None = None):
        super().__init__()
        self.config = config or BridgeConfig()
        self.semantic = FrozenSemantic(self.config.core_dim, self.config.memory_dim, seed=self.config.semantic_seed)
        generator = torch.Generator(device="cpu").manual_seed(self.config.initialization_seed)
        self.sites = nn.ModuleDict({str(layer): _AttentionSite(self.config, generator)
                                    for layer in self.config.insertion_layers})
        if sum(parameter.numel() for parameter in self.parameters()) != self.config.parameter_count():
            raise ValueError("Bridge actual parameters differ from its architecture manifest")

    def forward(self, layer, hidden, slots):
        if type(layer) is not int or str(layer) not in self.sites:
            raise ValueError("Bridge layer is not a configured insertion point")
        _floating(hidden, "Bridge hidden", self.config.core_dim)
        _floating(slots, "Bridge slots", self.config.memory_dim)
        if hidden.ndim != 3 or min(hidden.shape[:2]) < 1:
            raise ValueError("Bridge hidden must have nonempty shape [B,T,Dcore]")
        if (slots.ndim not in (3, 4) or slots.shape[0] != hidden.shape[0]
                or (slots.ndim == 4 and slots.shape[1] != hidden.shape[1])):
            raise ValueError("Bridge slots must match [B,S,Dmem] or [B,T,S,Dmem]")
        site = self.sites[str(layer)]
        if hidden.device != slots.device or hidden.device != site.q_proj.weight.device:
            raise ValueError("Bridge hidden, slots and projections must share a device")
        if slots.shape[-2] == 0:
            return torch.zeros_like(hidden)
        result = site(hidden, slots)
        if not bool(torch.isfinite(result).all()):
            raise ValueError("Bridge returned non-finite delta_h")
        return result

    def trainable_parameters(self):
        return (parameter for parameter in self.parameters() if parameter.requires_grad)

    def parameter_counts(self):
        total = sum(parameter.numel() for parameter in self.parameters())
        return {"W_bridge": total,
                "frozen_semantic": sum(parameter.numel() for parameter in self.semantic.parameters()),
                "trainable": sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)}

    def architecture_manifest(self):
        return {"bridge_version": BRIDGE_VERSION, "hook_schema": HOOK_SCHEMA,
                "config": self.config.to_dict(), "parameters": self.config.parameter_count(),
                "semantic_version": SEMANTIC_VERSION,
                "semantic_encoders_sha256": self.semantic.fingerprint()}

    def architecture_hash(self):
        serialized = json.dumps(self.architecture_manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(serialized.encode()).hexdigest()

    def tensor_manifest(self):
        return {name: {"shape": list(value.shape), "dtype": str(value.dtype)}
                for name, value in self.state_dict().items()}
