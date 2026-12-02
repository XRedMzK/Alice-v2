"""The single M6.5.2 correction: FP32 activation precision around A's KDA.

The frozen M6.5 factory still creates every parameter and paired RNG state.
Only A's parameter-free _KDA wrapper changes. Its original FLA layer, math,
dispatch, normalization and parameter names are retained. B is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from alice.native.model import _KDA
from training import m65_ddn_models_v3 as original

ROOT = Path(__file__).resolve().parents[1]
VERSION = "alice.m652.kda-fp32-activation-island.v1"
CACHE_VERSION = "alice.m652.original-fla-kda-value-first-cache.v1"
PINNED_UNCHANGED_SOURCES = {
    "training/m65_ddn_models_v3.py": "5e4422267493e305862d597abac8fe7a57cf4d659496c47988a0f4e8e6312e67",
    "alice/native/config.py": "82e1c75b5b2f4a6c49119aabed08eaedade574433b89fc98e232ee1950047f8c",
    "alice/native/model.py": "c5f157e01b1312f6167a7bbcffe1ea57bd31a1f2d0ca91108900cdf89749a3ef",
    "alice/native/mixers.py": "aebb61c7df2c8f7355789e137f193a13a62b6678877283a530bb90c7b2dfd94a",
    ".venv/lib/python3.12/site-packages/fla/layers/kda.py": "13f49c331554eaa065727ff3977728dd29cbd7c55f0fa616f466c3af9b8071ac",
    ".venv/lib/python3.12/site-packages/fla/layers/utils.py": "99936599a5055da5473d3da52666c69f7c417188ca1a2648edb1d24f48398653",
    ".venv/lib/python3.12/site-packages/fla/modules/causal_conv1d/ops.py": "9b59b5004b843bdface81164c0850c0b0e791df688f046fcee1c1810e06f7b16",
}


def _check_pins():
    for name, expected in PINNED_UNCHANGED_SOURCES.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Immutable M6.5.2 dependency changed: " + name)


@dataclass(frozen=True)
class M652KDACache:
    """Original FLA cache layouts; never the old manual KV/C-1 adapter."""
    recurrent: torch.Tensor  # FP32 [B,H,V,K], original state_v_first=True.
    conv_states: tuple[torch.Tensor, ...]  # FP32 [B,D,C], C=4, not C-1.

    @property
    def recurrent_vk(self):
        return self.recurrent


class _LayerSlot:
    """The exact get_layer_cache/update_layer_cache duck contract, one layer."""
    def __init__(self, index, previous):
        self.index = index
        # The no-grad short-convolution step mutates its input state. Own both
        # kinds of state so decode cannot alter any previously returned cache.
        self.value = None if previous is None else {
            "recurrent_state": previous.recurrent.clone(),
            "conv_state": tuple(t.clone() for t in previous.conv_states),
        }
        self.updated = False

    def __len__(self):
        return 0 if self.value is None else self.index + 1

    def __getitem__(self, index):
        if index != self.index or self.value is None:
            raise IndexError("The M6.5.2 cache slot owns exactly one layer")
        return self.value

    def update(self, *, layer_idx, recurrent_state, conv_state, offset):
        if layer_idx != self.index or type(offset) is not int or offset < 1:
            raise ValueError("Original FLA cache update targets the wrong slot")
        self.value = {"recurrent_state": recurrent_state, "conv_state": conv_state}
        self.updated = True
        return self.value


class M652KDA(_KDA):
    """Keep the original parameter module and disable autocast around all KDA."""
    @classmethod
    def from_original(cls, mixer):
        if type(mixer) is not _KDA:
            raise TypeError("The sole correction requires an original native KDA")
        # Calling _KDA.__init__ would draw new weights and advance the paired
        # RNG. Reuse its one registered layer without adding a wrapper level.
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result.config = mixer.config
        result.layer = mixer.layer
        result.last_backend = mixer.last_backend
        result.training = mixer.training
        object.__setattr__(result, "_m652_precision_version", VERSION)
        return result

    def forward(self, hidden):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            return super().forward(hidden.float())

    def _validate_cache(self, cache, hidden):
        if not isinstance(cache, M652KDACache):
            raise ValueError("M6.5.2 requires its typed original-FLA KDA cache")
        batch, _, _ = hidden.shape
        config = self.config
        expected = (batch, config.num_attention_heads, config.head_dim, config.head_dim)
        recurrent = cache.recurrent
        if (not isinstance(recurrent, torch.Tensor) or recurrent.shape != expected
                or recurrent.dtype != torch.float32 or recurrent.device != hidden.device
                or recurrent.requires_grad):
            raise ValueError("KDA recurrent cache must be FP32 [B,H,V,K]")
        count = 3 if config.use_short_conv else 0
        if type(cache.conv_states) is not tuple or len(cache.conv_states) != count:
            raise ValueError("KDA original convolution cache tuple differs")
        for state in cache.conv_states:
            if (not isinstance(state, torch.Tensor)
                    or state.shape != (batch, config.hidden_size, config.conv_size)
                    or state.dtype != torch.float32 or state.device != hidden.device
                    or state.requires_grad):
                raise ValueError("Original FLA convolution cache must be FP32 [B,D,C]")
        return cache

    @torch.no_grad()
    def cached(self, hidden, previous=None):
        """Run the same original FLA layer with its native state/cache path."""
        if getattr(self, "_m652_precision_version", None) != VERSION:
            raise ValueError("M6.5.2 precision marker missing")
        if self.training:
            raise RuntimeError("The original FLA temporal cache is inference-only")
        if hidden.ndim != 3 or min(hidden.shape[:2]) < 1 or not hidden.is_floating_point():
            raise ValueError("KDA cache input must be nonempty floating [B,T,D]")
        if hidden.shape[-1] != self.config.hidden_size:
            raise ValueError("KDA cache input width differs from the original Core")
        if previous is not None:
            self._validate_cache(previous, hidden)
        index = self.layer.layer_idx
        if type(index) is not int or index < 0:
            raise ValueError("Original FLA cache requires its explicit layer index")
        slot = _LayerSlot(index, previous)
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            output, _, returned = self.layer(hidden.float(), past_key_values=slot, use_cache=True)
        if returned is not slot or not slot.updated or slot.value is None:
            raise RuntimeError("Original FLA layer did not update its own cache slot")
        value = slot.value
        recurrent = value["recurrent_state"]
        conv_states = tuple(value["conv_state"]) if self.config.use_short_conv else ()
        result = self._validate_cache(M652KDACache(recurrent, conv_states), hidden)
        self.last_backend = "m652_original_fla_fp32_cached"
        return output, result


def _mark(model, variant):
    if variant == "A":
        for kind, layer in zip(model.config.layer_types, model.layers):
            if kind == "kda":
                layer.mixer = M652KDA.from_original(layer.mixer)
    object.__setattr__(model, "_m652_precision_version", VERSION)
    return model


def assert_experimental_model(model):
    if getattr(model, "_m652_precision_version", None) != VERSION:
        raise ValueError("Explicit M6.5.2 experimental model marker required")
    variant = getattr(model, "_m65_ddn_variant", None)
    if variant not in ("A", "B"):
        raise ValueError("M6.5.2 requires its declared A or B architecture")
    for kind, layer in zip(model.config.layer_types, model.layers):
        if variant == "A" and kind == "kda":
            if (type(layer.mixer) is not M652KDA
                    or getattr(layer.mixer, "_m652_precision_version", None) != VERSION):
                raise ValueError("M6.5.2 A must use the one declared KDA precision wrapper")
        elif isinstance(layer.mixer, M652KDA):
            raise ValueError("M6.5.2 B must remain unchanged")
    return variant


def build_model(variant, model_config=None):
    _check_pins()
    return _mark(original.build_model(variant, model_config), variant)


def build_pair(seed=6505, model_config=None):
    _check_pins()
    a, b = original.build_pair(seed, model_config)
    return _mark(a, "A"), _mark(b, "B")


def source_manifest(variant):
    value = original.source_manifest(variant)
    _check_pins()
    paths = dict(value["sha256"])
    paths["training/m652_models_v1.py"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    paths.update(PINNED_UNCHANGED_SOURCES)
    return {"version": VERSION, "variant": variant, "sha256": paths,
            "original_version": original.VERSION,
            "pinned_unchanged_sha256": dict(PINNED_UNCHANGED_SOURCES)}


def model_manifest(model, variant=None):
    actual = assert_experimental_model(model)
    if variant is not None and variant != actual:
        raise ValueError("M6.5.2 model variant disagrees with its manifest")
    value = original.model_manifest(model, actual)
    architecture = dict(value["architecture"])
    architecture.update(version=VERSION, original_version=original.VERSION,
        precision_policy={"version": VERSION,
            "A": "Only original KDA forward: autocast disabled, FP32 input activations; original math/dispatch/parameters",
            "B": "Unchanged original M6.5.1 DDN/GTA2 model and autocast behavior",
            "AttnRes_GQA_FFN": "Unchanged in both architectures",
            "cached_A": "Same original FLA layer and value-first recurrent/D-by-C convolution states",
            "cache_version": CACHE_VERSION,
            "experimental_corrections": 1})
    value["architecture"] = architecture
    value["architecture_sha256"] = hashlib.sha256(json.dumps(architecture, sort_keys=True,
        separators=(",", ":")).encode()).hexdigest()
    value["source_manifest"] = source_manifest(actual)
    value["compatibility"] = "New precision/runtime identity; no old Bridge/Memory semantic compatibility claimed"
    return value
