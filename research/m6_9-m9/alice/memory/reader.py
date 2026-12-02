"""Trusted scoped neural reads bound to the Native Core's existing hooks.

Recall uses only a semantic Core query and tensor banks. Key IDs, text answers
and event lookup never participate in this route. Grants are checked before
any bank operation, and the canonical pre-insertion query is pinned across
the entire full-prefix decode. The Bridge cannot alter earlier prefix states.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math

import torch
from torch.nn import functional as F

from alice.bridge.neural import GatedMemoryBridge, HOOK_SCHEMA
from .neural import (AssociativeBank, FastMemory, MemoryAccessError,
                     MemoryABI, MemoryAuthority, MemoryCompatibilityError, MemoryGrant)


@dataclass(frozen=True)
class BankBinding:
    scope: str
    readgrant: MemoryGrant
    mem: AssociativeBank | None = None
    fast: FastMemory | None = None
    mem_ref: dict | None = None
    fast_ref: dict | None = None


class NeuralMemoryReader:
    def __init__(self, bridge, authority, bindings, *, mode="joint",
                 confidence_threshold=.9999, principal_id=None, abi=None):
        if not isinstance(bridge, GatedMemoryBridge) or not isinstance(authority, MemoryAuthority):
            raise MemoryCompatibilityError("Reader requires a real Bridge and trusted authority")
        if mode not in ("joint", "mem", "fast"):
            raise MemoryCompatibilityError("Reader mode must be joint, mem or fast")
        if (type(confidence_threshold) not in (float, int) or not math.isfinite(confidence_threshold)
                or not 0 <= confidence_threshold <= 1):
            raise MemoryCompatibilityError("Reader cosine threshold must be in [0,1]")
        self.bridge, self.authority, self.mode = bridge, authority, mode
        self.abi = abi if abi is not None else getattr(bridge, "memory_abi", None)
        if self.abi is not None and (not isinstance(self.abi, MemoryABI)
                                     or self.abi.dim != bridge.config.memory_dim
                                     or self.abi.semantic_hash != bridge.semantic.fingerprint()
                                     or self.abi.layers != bridge.config.insertion_layers):
            raise MemoryCompatibilityError("Reader expected semantic/Core ABI differs")
        self.bindings = tuple(bindings)
        if not self.bindings or any(not isinstance(binding, BankBinding) for binding in self.bindings):
            raise MemoryAccessError("Reader requires explicitly authorized scope bindings")
        if len({binding.scope for binding in self.bindings}) != len(self.bindings):
            raise MemoryAccessError("Reader scope bindings must be unique")
        self.principal_id = principal_id or authority.local_session.principal_id
        self.confidence_threshold = float(confidence_threshold)
        self._authorize()
        for binding in self.bindings:
            self._validate_binding(binding)
        self.pinned_refs = [{"scope": binding.scope,
                             "W_mem": copy.deepcopy(binding.mem_ref),
                             "W_fast": copy.deepcopy(binding.fast_ref)} for binding in self.bindings]
        self._lengths, self._query, self._versions = None, None, None
        self.stats = {}

    def _authorize(self):
        # Complete this entire pass before a caller can read even the first
        # bank: a later invalid binding must not permit a partial foreign read.
        for binding in self.bindings:
            self.authority.verify_grant(binding.readgrant, "read", binding.scope,
                                        principal_id=self.principal_id)

    def _validate_binding(self, binding):
        for kind, module, reference in (("W_mem", binding.mem, binding.mem_ref),
                                        ("W_fast", binding.fast, binding.fast_ref)):
            if module is None:
                if reference is not None:
                    raise MemoryCompatibilityError("Missing bank for a pinned memory reference")
                continue
            expected_type = AssociativeBank if kind == "W_mem" else FastMemory
            if not isinstance(module, expected_type) or module.dim != self.bridge.config.memory_dim:
                raise MemoryCompatibilityError("Reader bank tensor shape/component differs")
            if getattr(module, "scope", None) not in (None, binding.scope):
                raise MemoryAccessError("Memory bank is bound to another owner scope")
            if kind == "W_fast" and (module.scope != binding.scope or module.authority is not self.authority):
                raise MemoryAccessError("Fast bank is bound to another scope or authority")
            if reference is None:
                continue  # Trusted synthetic in-memory preparation, not a disk artifact.
            if not isinstance(reference, dict) or reference.get("scope") != binding.scope:
                raise MemoryAccessError("Pinned bank reference belongs to another owner")
            abi = reference.get("abi", {})
            weights_hash = reference.get("weights_sha256")
            if (reference.get("component") != kind or not reference.get("version")
                    or not isinstance(weights_hash, str) or len(weights_hash) != 64
                    or any(char not in "0123456789abcdef" for char in weights_hash)
                    or self.abi is None or abi != self.abi.manifest()
                    or abi.get("dim") != module.dim or abi.get("hook_schema") != HOOK_SCHEMA
                    or tuple(abi.get("layers", ())) != self.bridge.config.insertion_layers
                    or abi.get("schema") != "alice.neural-association.v1"
                    or abi.get("semantic_hash") != self.bridge.semantic.fingerprint()):
                raise MemoryCompatibilityError("Pinned bank semantic/version/hook ABI differs")

    def _modules(self):
        yield self.bridge
        for binding in self.bindings:
            if self.mode in ("mem", "joint") and binding.mem is not None:
                yield binding.mem
            if self.mode in ("fast", "joint") and binding.fast is not None:
                yield binding.fast

    def _current_versions(self):
        return tuple((id(module), getattr(module, "version", None), tuple((name, id(tensor), tensor._version)
                                       for name, tensor in (*module.named_parameters(), *module.named_buffers())))
                     for module in self._modules())

    def begin(self, prefix_lengths):
        self._authorize()
        if isinstance(prefix_lengths, torch.Tensor):
            if prefix_lengths.ndim != 1 or prefix_lengths.dtype not in (torch.int32, torch.int64):
                raise MemoryCompatibilityError("Reader prefix lengths must be integer [B]")
            lengths = prefix_lengths.detach().cpu().tolist()
        elif isinstance(prefix_lengths, (tuple, list)):
            lengths = list(prefix_lengths)
        else:
            raise MemoryCompatibilityError("Reader requires trusted prefix lengths")
        if not lengths or any(type(value) is not int or value < 1 for value in lengths):
            raise MemoryCompatibilityError("Reader prefix lengths must be positive")
        self._lengths, self._query = tuple(lengths), None
        self._versions = self._current_versions()
        self.stats = {"mode": self.mode, "principal_id": self.principal_id,
                      "canonical_query_count": 0, "calls": 0, "hooks": [],
                      "delta_norm": 0.0, "mean_confidence": 0.0,
                      "pinned_refs": copy.deepcopy(self.pinned_refs),
                      "confidence_threshold": self.confidence_threshold}

    @staticmethod
    def _available(module):
        return module is not None and bool(module.active.any())

    def __call__(self, layer, hidden):
        self._authorize()
        if self._lengths is None:
            raise MemoryCompatibilityError("Reader.begin must pin a request before Core execution")
        if self._current_versions() != self._versions:
            raise MemoryCompatibilityError("Pinned Bridge or memory tensors changed during a request")
        if (not isinstance(hidden, torch.Tensor) or hidden.ndim != 3 or not hidden.is_floating_point()
                or hidden.shape[0] != len(self._lengths) or hidden.shape[-1] != self.bridge.config.core_dim
                or hidden.shape[1] < max(self._lengths) or not bool(torch.isfinite(hidden).all())):
            raise MemoryCompatibilityError("Reader hidden/prefix shapes differ")
        if layer not in self.bridge.config.insertion_layers:
            raise MemoryCompatibilityError("Reader called at an incompatible Core layer")
        if self._query is None:
            if layer != self.bridge.config.insertion_layers[0]:
                raise MemoryCompatibilityError("Canonical query must precede the first Bridge insertion")
            indices = torch.tensor(self._lengths, device=hidden.device) - 1
            anchor = hidden[torch.arange(hidden.shape[0], device=hidden.device), indices].detach()
            # Match the immutable write/extraction ABI even when Core runs
            # under BF16 autocast: semantic coordinates are FP32 unit vectors.
            with torch.autocast(hidden.device.type, enabled=False):
                projected = self.bridge.semantic.encode_key(anchor[:, None].float()).float()
                self._query = F.normalize(projected, dim=-1).detach()
            self.stats["canonical_query_count"] = 1
        if self._query.device != hidden.device:
            raise MemoryCompatibilityError("Pinned semantic query device changed")
        query = self._query
        slots = [torch.zeros((*query.shape[:2], self.bridge.config.memory_dim), device=query.device, dtype=query.dtype)]
        confidence_stats = []
        for binding in self.bindings:
            mem = binding.mem if self.mode in ("mem", "joint") else None
            fast = binding.fast if self.mode in ("fast", "joint") else None
            mem_present, fast_present = self._available(mem), self._available(fast)
            mem_conf = mem.confidence(query) if mem_present else query.new_zeros(query.shape[:2])
            fast_conf = fast.confidence(query) if fast_present else query.new_zeros(query.shape[:2])
            mem_ok = (mem_conf >= self.confidence_threshold) & mem_present
            fast_ok = (fast_conf >= self.confidence_threshold) & fast_present
            # An unrelated fast item must not override a closer known W_mem
            # item merely because semantic queries have high cosine similarity.
            use_fast = fast_ok & (~mem_ok | (fast_conf >= mem_conf - 1e-6))
            use_mem = mem_ok & ~use_fast
            selected = torch.zeros_like(query)
            if mem_present:
                selected = selected + mem(query) * use_mem[..., None]
            if fast_present:
                selected = selected + fast(query) * use_fast[..., None]
            # A physically empty scope has no memory content. Adding another
            # all-zero slot would change the softmax denominator and therefore
            # the answer solely because an empty bank was configured.
            if mem_present or fast_present:
                slots.append(selected)
            confidence_stats.append({"scope": binding.scope,
                                     "mem_mean_cosine": float(mem_conf.detach().float().mean()),
                                     "fast_mean_cosine": float(fast_conf.detach().float().mean()),
                                     "closest_mean_cosine": float(torch.maximum(mem_conf, fast_conf).detach().float().mean()),
                                     "mem_selected_fraction": float(use_mem.detach().float().mean()),
                                     "fast_selected_fraction": float(use_fast.detach().float().mean())})
        memory_slots = torch.cat(slots, dim=1)
        delta = self.bridge(layer, hidden, memory_slots)
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
        mask = positions >= (torch.tensor(self._lengths, device=hidden.device)[:, None] - 1)
        delta = delta * mask[..., None]
        self.stats["calls"] += 1
        self.stats["delta_norm"] = float(delta.detach().float().norm())
        self.stats["mean_confidence"] = sum(item["closest_mean_cosine"]
                                             for item in confidence_stats) / len(confidence_stats)
        self.stats["hooks"].append({"layer": layer, "positions": hidden.shape[1],
                                   "delta_norm": self.stats["delta_norm"],
                                   "masked_prefix_positions": int((~mask).sum()),
                                   "confidence": confidence_stats})
        return delta
