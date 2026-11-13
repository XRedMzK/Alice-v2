"""Versioned registry for shape-preserving native token mixers.

An extension supplies a real nn.Module factory and an exact parameter counter.
It is never silently mapped to GQA or another existing mixer.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Protocol, TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from .config import NativeConfig


class NativeMixer(Protocol):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Causally transform [B,T,D] into [B,T,D], with no cross-call state."""


@dataclass(frozen=True)
class MixerDefinition:
    factory: Callable[["NativeConfig", int], nn.Module] | None
    parameter_counter: Callable[["NativeConfig"], int]
    interface_version: str


def _kda_parameters(config):
    d, k, heads = config.hidden_size, config.head_dim, config.num_attention_heads
    result = 4 * d * d + 4 * d * k + d * heads + heads + 2 * d + k
    return result + (3 * d * config.conv_size if config.use_short_conv else 0)


def _gqa_parameters(config):
    d, k = config.hidden_size, config.head_dim
    return 2 * d * d + 2 * d * config.num_key_value_heads * k + 2 * k


_REGISTRY = {
    "kda": MixerDefinition(None, _kda_parameters, "fla-kda.v1"),
    "gqa": MixerDefinition(None, _gqa_parameters, "pytorch-gqa-rope.v1"),
}


def register_mixer(name: str, factory, parameter_counter, *, interface_version: str) -> None:
    """Register a new explicit architecture kind; existing kinds cannot change."""
    if not isinstance(name, str) or not name or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in name):
        raise ValueError("Mixer name must be a nonempty lowercase identifier")
    if name in _REGISTRY:
        raise ValueError(f"Mixer is already registered: {name}")
    if not callable(factory) or not callable(parameter_counter):
        raise TypeError("Mixer factory and parameter counter must be callable")
    if not isinstance(interface_version, str) or not interface_version.strip():
        raise ValueError("Mixer interface_version must be nonempty")
    _REGISTRY[name] = MixerDefinition(factory, parameter_counter, interface_version)


def mixer_definition(name: str) -> MixerDefinition:
    try:
        return _REGISTRY[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Unknown native mixer: {name!r}; register its implementation explicitly") from exc


def _bind_builtin(name: str, factory) -> None:
    definition = mixer_definition(name)
    if definition.factory is not None:
        raise RuntimeError(f"Built-in native mixer was already initialized: {name}")
    _REGISTRY[name] = MixerDefinition(factory, definition.parameter_counter, definition.interface_version)


def make_mixer(name: str, config, index: int) -> nn.Module:
    definition = mixer_definition(name)
    if definition.factory is None:
        raise RuntimeError(f"Native mixer implementation has not been initialized: {name}")
    module = definition.factory(config, index)
    if not isinstance(module, nn.Module):
        raise TypeError(f"Native mixer factory {name} must return an nn.Module")
    return module
