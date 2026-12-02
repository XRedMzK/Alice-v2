"""Native architecture configuration; never inferred from a donor checkpoint."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math

from .mixers import mixer_definition

ARCHITECTURE_VERSION = "alice.native.v1"
BRIDGE_HOOK_SCHEMA = "block-attnres-delta-source.v2"


@dataclass(frozen=True)
class NativeConfig:
    vocab_size: int = 32768
    hidden_size: int = 768
    intermediate_size: int = 2048
    num_hidden_layers: int = 16
    num_attention_heads: int = 12
    num_key_value_heads: int = 4
    head_dim: int = 64
    layer_types: tuple[str, ...] | None = None
    backend: str = "auto"
    use_short_conv: bool = True
    conv_size: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    max_position_embeddings: int = 2048
    block_size: int = 8
    bridge_layers: tuple[int, ...] = (4, 10)
    tie_word_embeddings: bool = True
    initializer_range: float = 0.02

    def __post_init__(self):
        for name in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "head_dim", "conv_size",
                     "max_position_embeddings", "block_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"native.{name} must be a positive integer")
        if self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError("Native hidden_size must equal num_attention_heads * head_dim")
        if self.num_attention_heads % self.num_key_value_heads or self.head_dim % 2:
            raise ValueError("Native GQA needs divisible query/KV heads and even RoPE head_dim")
        if self.layer_types is None:
            object.__setattr__(self, "layer_types", tuple("gqa" if i % 4 == 3 else "kda" for i in range(self.num_hidden_layers)))
        else:
            object.__setattr__(self, "layer_types", tuple(self.layer_types))
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("native.layer_types must name exactly one registered mixer per decoder layer")
        for kind in self.layer_types:
            mixer_definition(kind)
        if self.backend not in ("auto", "reference", "fla"):
            raise ValueError("native.backend must be auto, reference or fla")
        for name in ("use_short_conv", "tie_word_embeddings"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"native.{name} must be boolean")
        for name in ("rms_norm_eps", "rope_theta", "initializer_range"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"native.{name} must be finite and positive")
        if len(set(self.bridge_layers)) != len(self.bridge_layers) or any(type(i) is not int or i < 0 for i in self.bridge_layers):
            raise ValueError("native.bridge_layers must contain distinct nonnegative layer indices")

    @classmethod
    def from_dict(cls, value: dict) -> "NativeConfig":
        if not isinstance(value, dict):
            raise ValueError("Native configuration must be a mapping")
        unknown = set(value) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown native configuration fields: {sorted(unknown)}")
        data = dict(value)
        for name in ("layer_types", "bridge_layers"):
            if name in data and data[name] is not None:
                data[name] = tuple(data[name])
        return cls(**data)

    def to_dict(self) -> dict:
        result = asdict(self)
        result["layer_types"] = list(self.layer_types)
        result["bridge_layers"] = list(self.bridge_layers)
        return result

    def parameter_count(self) -> int:
        """Exact count for this implementation, without constructing model tensors."""
        d = self.hidden_size
        embedding = self.vocab_size * d * (1 if self.tie_word_embeddings else 2)
        counts = [mixer_definition(kind).parameter_counter(self) for kind in self.layer_types]
        if any(type(count) is not int or count < 0 for count in counts):
            raise ValueError("Mixer parameter counters must return nonnegative integers")
        mixing = sum(counts)
        ffn = self.num_hidden_layers * 3 * d * self.intermediate_size
        # Two sites/layer: depth pseudo-query + key RMS gain + branch pre-norm.
        depth_and_norms = self.num_hidden_layers * 6 * d + 3 * d
        return embedding + mixing + ffn + depth_and_norms

    def architecture_manifest(self) -> dict:
        return {"architecture_version": ARCHITECTURE_VERSION, "bridge_hook_schema": BRIDGE_HOOK_SCHEMA,
                "config": self.to_dict(),
                "mixers": {name: mixer_definition(name).interface_version for name in sorted(set(self.layer_types))}}

    def architecture_hash(self) -> str:
        serialized = json.dumps(self.architecture_manifest(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(serialized.encode()).hexdigest()
