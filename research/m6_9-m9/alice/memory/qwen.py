"""Qwen3 neural memory ABI and scoped, long-term-only reads for M7."""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import ClassVar

import torch
from torch.nn import functional as F

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import GatedMemoryBridge
from alice.core.qwen import QWEN_HOOK_SCHEMA, QWEN_INSERTION_LAYERS, QwenCoreAdapter

from .neural import (AssociativeBank, MemoryAccessError, MemoryAuthority,
                     MemoryCompatibilityError, MemorySession, MemoryStore)


def _sha256(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class QwenMemoryABI:
    core_arch_hash: str
    core_weights_sha256: str
    tokenizer_hash: str
    semantic_hash: str
    bridge_weights_sha256: str
    bridge_tensor_sha256: str
    dim: int
    layers: tuple[int, ...] = QWEN_INSERTION_LAYERS

    schema: ClassVar[str] = "alice.qwen3-neural-association.v1"
    hook_schema: ClassVar[str] = QWEN_HOOK_SCHEMA
    query_schema: ClassVar[str] = "prefix-pre-insertion-mean-anchor-fp32.v1"

    def __post_init__(self):
        hashes = (self.core_arch_hash, self.core_weights_sha256, self.tokenizer_hash,
                  self.semantic_hash, self.bridge_weights_sha256, self.bridge_tensor_sha256)
        if any(not _sha256(value) for value in hashes):
            raise MemoryCompatibilityError("Qwen memory ABI requires pinned SHA256 fingerprints")
        if type(self.dim) is not int or self.dim < 1:
            raise MemoryCompatibilityError("Qwen memory dimension must be positive")
        if (not isinstance(self.layers, tuple) or len(self.layers) != 2
                or any(type(layer) is not int or layer < 0 for layer in self.layers)
                or self.layers[0] >= self.layers[1]):
            raise MemoryCompatibilityError("Qwen memory ABI requires two ordered, zero-based hooks")

    def manifest(self):
        return {**asdict(self), "layers": list(self.layers), "schema": self.schema,
                "hook_schema": self.hook_schema, "query_schema": self.query_schema}

    @classmethod
    def from_manifest(cls, manifest):
        fields = ("core_arch_hash", "core_weights_sha256", "tokenizer_hash", "semantic_hash",
                  "bridge_weights_sha256", "bridge_tensor_sha256", "dim", "layers")
        if (not isinstance(manifest, dict) or set(manifest) != {*fields, "schema", "hook_schema", "query_schema"}
                or manifest["schema"] != cls.schema or manifest["hook_schema"] != cls.hook_schema
                or manifest["query_schema"] != cls.query_schema or not isinstance(manifest["layers"], list)):
            raise MemoryCompatibilityError("Unrecognized Qwen memory ABI manifest")
        return cls(**{key: manifest[key] if key != "layers" else tuple(manifest[key]) for key in fields})

    def verify_bridge(self, bridge):
        if (not isinstance(bridge, GatedMemoryBridge) or bridge.config.memory_dim != self.dim
                or bridge.config.insertion_layers != self.layers
                or bridge.semantic.fingerprint() != self.semantic_hash
                or bridge_tensor_hash(bridge) != self.bridge_tensor_sha256):
            raise MemoryCompatibilityError("Qwen memory Bridge/semantic configuration or weights differ")

    def verify_core(self, core):
        if not isinstance(core, QwenCoreAdapter):
            raise MemoryCompatibilityError("Qwen memory requires a Qwen Core adapter")
        manifest = core.checkpoint_manifest
        if (manifest.get("core_arch_hash") != self.core_arch_hash
                or manifest.get("checkpoint_sha256") != self.core_weights_sha256
                or manifest.get("tokenizer_sha256") != self.tokenizer_hash
                or manifest.get("hook_schema") != self.hook_schema
                or core.insertion_layers != self.layers
                or any(parameter.requires_grad for parameter in core.parameters())):
            raise MemoryCompatibilityError("Qwen memory Core/tokenizer/hooks differ from its frozen ABI")


def _request(prefix_lengths, anchor_mask):
    if isinstance(prefix_lengths, torch.Tensor):
        if prefix_lengths.ndim != 1 or prefix_lengths.dtype not in (torch.int32, torch.int64):
            raise MemoryCompatibilityError("Qwen reader prefix lengths require integer [B] shape")
        prefix_lengths = prefix_lengths.detach().cpu().tolist()
    if (not isinstance(prefix_lengths, (tuple, list)) or not prefix_lengths
            or any(type(length) is not int or length < 1 for length in prefix_lengths)):
        raise MemoryCompatibilityError("Qwen reader requires positive prefix lengths")
    lengths = tuple(prefix_lengths)
    if anchor_mask is None:
        return lengths, None
    if (not isinstance(anchor_mask, torch.Tensor) or anchor_mask.dtype != torch.bool
            or anchor_mask.ndim != 2 or anchor_mask.shape[0] != len(lengths)
            or anchor_mask.shape[1] < max(lengths)):
        raise MemoryCompatibilityError("Qwen reader anchor mask must cover the complete batch prefix")
    mask = anchor_mask.detach().to("cpu", copy=True)
    outside_prefix = torch.arange(mask.shape[1])[None, :] >= torch.tensor(lengths)[:, None]
    if not bool(mask.any(dim=1).all()) or bool((mask & outside_prefix).any()):
        raise MemoryCompatibilityError("Qwen reader anchors must be nonempty and contained in the prefix")
    return lengths, mask


def _project_query(bridge, hidden, prefix_lengths, anchor_mask):
    if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or not hidden.is_floating_point()
            or hidden.shape[0] != len(prefix_lengths) or hidden.shape[-1] != bridge.config.core_dim
            or hidden.shape[1] < max(prefix_lengths)):
        raise MemoryCompatibilityError("Qwen query hidden tensor differs from the pinned prefix or Core shape")
    with torch.autocast(hidden.device.type, enabled=False):
        if anchor_mask is None:
            positions = torch.as_tensor(prefix_lengths, device=hidden.device) - 1
            anchor = hidden.detach()[torch.arange(hidden.shape[0], device=hidden.device), positions].float()
        else:
            width = min(anchor_mask.shape[1], hidden.shape[1])
            mask = anchor_mask[:, :width].to(hidden.device)
            source = hidden.detach()[:, :width].float()
            anchor = source.masked_fill(~mask[..., None], 0).sum(1) / mask.sum(1, keepdim=True)
        return F.normalize(bridge.semantic.encode_key(anchor[:, None]), dim=-1).detach()


def project_query(bridge, hidden, prefix_lengths, anchor_mask=None):
    """Return frozen FP32 [B,1,D] query coordinates from a pre-insertion state."""
    lengths, mask = _request(prefix_lengths, anchor_mask)
    return _project_query(bridge, hidden, lengths, mask)


class QwenMemoryReader:
    """One request-scoped Bridge callback with a pinned authorized W_mem bank."""

    def __init__(self, bridge, authority, session, bank, *, abi=None, reference=None):
        if not isinstance(authority, MemoryAuthority) or not isinstance(session, MemorySession):
            raise MemoryAccessError("Qwen reader requires a trusted owner session")
        grant = authority.grant(session, session.user_scope, "read")
        authority.verify_grant(grant, "read", session.user_scope, principal_id=session.principal_id)
        if not isinstance(bank, AssociativeBank) or bank.scope != session.user_scope:
            raise MemoryAccessError("Qwen reader bank belongs to another owner")
        if (not isinstance(bridge, GatedMemoryBridge) or bank.dim != bridge.config.memory_dim
                or len(bridge.config.insertion_layers) != 2):
            raise MemoryCompatibilityError("Qwen reader Bridge/hooks/memory dimensions differ")
        if reference is not None:
            if not isinstance(reference, dict) or reference.get("scope") != session.user_scope:
                raise MemoryAccessError("Qwen reader reference belongs to another owner")
            if (not isinstance(abi, QwenMemoryABI) or reference.get("abi") != abi.manifest()
                    or reference.get("component") != "W_mem" or not reference.get("version")
                    or not _sha256(reference.get("weights_sha256"))):
                raise MemoryCompatibilityError("Qwen reader reference ABI/component/version differs")
        if abi is not None:
            if not isinstance(abi, QwenMemoryABI):
                raise MemoryCompatibilityError("Qwen reader requires the Qwen memory ABI")
            abi.verify_bridge(bridge)
        self.bridge, self.bank, self.abi = bridge, bank, abi
        self.reference = copy.deepcopy(reference)
        self.authority, self._grant = authority, grant
        self._lengths, self._query, self._versions = None, None, None
        initial_bridge, initial_bank = self._tensor_versions()
        self._expected_bridge = initial_bridge if abi is not None else None
        self._expected_bank = initial_bank if reference is not None else None

    @classmethod
    def load(cls, bridge, store, session, abi, version, *, device):
        """Load an explicit immutable version through the ordinary owner ACL."""
        if not isinstance(store, MemoryStore) or not isinstance(session, MemorySession):
            raise MemoryAccessError("Qwen reader loading requires a trusted store and session")
        grant = store.authority.grant(session, session.user_scope, "read")
        if not isinstance(abi, QwenMemoryABI) or version is None:
            raise MemoryCompatibilityError("Qwen reader requires an explicit version and ABI")
        bank, ref = store.load(grant, "W_mem", abi, version)
        bank.to(device).requires_grad_(False).eval()
        return cls(bridge, store.authority, session, bank, abi=abi, reference=ref)

    def _authorize(self):
        self.authority.verify_grant(self._grant, "read", self.bank.scope,
                                    principal_id=self._grant.principal_id)

    @staticmethod
    def _module_versions(module):
        return tuple((id(tensor), tensor._version) for tensor in (*module.parameters(), *module.buffers()))

    def _tensor_versions(self):
        return self._module_versions(self.bridge), self._module_versions(self.bank)

    def begin(self, prefix_lengths, *, anchor_mask=None):
        self._authorize()
        versions = self._tensor_versions()
        if (self._expected_bridge is not None and self._expected_bridge != versions[0]
                or self._expected_bank is not None and self._expected_bank != versions[1]):
            raise MemoryCompatibilityError("Qwen reader artifact tensors changed after compatibility checks")
        self._lengths, self._anchor_mask = _request(prefix_lengths, anchor_mask)
        self._query = None
        self._inference_slots = None
        self._versions = versions
        self._has_memory = bool(self.bank.active.any())
        self._prefix_start = torch.tensor(self._lengths, device=self.bank.values.device) - 1

    def __call__(self, layer, hidden):
        self._authorize()
        if self._lengths is None or self._tensor_versions() != self._versions:
            raise MemoryCompatibilityError("Qwen reader requires a fresh request and pinned tensors")
        layers = self.bridge.config.insertion_layers
        if layer not in layers or (self._query is None and layer != layers[0]):
            raise MemoryCompatibilityError("Qwen reader hook differs from its pinned query ABI")
        if self._query is None:
            self._query = _project_query(self.bridge, hidden, self._lengths, self._anchor_mask)
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or not hidden.is_floating_point()
                or hidden.shape[0] != len(self._lengths) or hidden.shape[1] < max(self._lengths)
                or hidden.shape[-1] != self.bridge.config.core_dim or hidden.device != self._prefix_start.device):
            raise MemoryCompatibilityError("Qwen reader hidden tensor differs from the pinned request")
        if not self._has_memory:
            return torch.zeros_like(hidden)
        with_grad = torch.is_grad_enabled()
        slots = None if with_grad else self._inference_slots
        if slots is None:
            read = self.bank(self._query)
            slots = torch.cat((torch.zeros_like(read), read), dim=1)
            if not with_grad:
                self._inference_slots = slots
        delta = self.bridge(layer, hidden, slots)
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
        return delta * (positions >= self._prefix_start[:, None])[..., None]


def trusted_swap_readers(bridge, store, abi, first, second, *, device):
    """Assign separately owner-authorized readers to reversed synthetic labels.

    Each argument is (verified_session, immutable_version). This is a host
    experiment entry point only. Both readers keep their original owner grants,
    bank scopes, and signed artifact references.
    """
    first_session, first_version = first
    second_session, second_version = second
    if (not isinstance(first_session, MemorySession) or not isinstance(second_session, MemorySession)
            or first_session.principal_id == second_session.principal_id):
        raise MemoryAccessError("A swap requires separate trusted owner sessions")
    first_reader = QwenMemoryReader.load(bridge, store, first_session, abi, first_version, device=device)
    second_reader = QwenMemoryReader.load(bridge, store, second_session, abi, second_version, device=device)
    return second_reader, first_reader
