"""M7.1 learned routing over persistent event and fact tensors."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import GatedMemoryBridge
from alice.memory.neural import AssociativeBank, MemoryCompatibilityError
from alice.memory.qwen import QwenMemoryABI


INTENTS = ("current", "history", "earliest", "timeline", "history_all", "name", "color", "place", "fact", "other")
INTENT_ID = {name: index for index, name in enumerate(INTENTS)}
CAPACITY = 9
SCHEMA = "alice.qwen3-temporal-reader.v1"


@dataclass(frozen=True)
class TemporalMemoryABI:
    base: QwenMemoryABI
    mode: str

    def __post_init__(self):
        if self.mode not in ("T0", "T1"):
            raise MemoryCompatibilityError("Unknown temporal memory layout")

    @property
    def dim(self):
        return self.base.dim

    def manifest(self):
        return {
            **self.base.manifest(),
            "schema": SCHEMA,
            "query_schema": "pre-insertion-normalized-mean-and-tail-mlp.v1",
            "mode": self.mode,
            "ordered_event_slots": [0, 1, 2],
            "fact_slots": {"name": 3, "color": 4, "place": 5, "fact": 6},
            "composite_slots": {"timeline": 7, "history_all": 8} if self.mode == "T0" else {},
            "capacity": CAPACITY,
            "intents": list(INTENTS),
        }


class TemporalBridge(GatedMemoryBridge):
    """Existing two-site gated attention plus a learned query-only router."""
    def __init__(self, config):
        super().__init__(config)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(config.initialization_seed)
            self.route_projection = nn.Sequential(
                nn.Linear(3 * config.core_dim, 192),
                nn.GELU(),
                nn.Linear(192, len(INTENTS)),
            )
            self.event_position = nn.Parameter(torch.randn(3, config.memory_dim) * 0.1)

    @staticmethod
    def features(hidden, anchor_mask):
        width = anchor_mask.shape[1]
        hidden = hidden.detach()[:, :width].float()
        positions = torch.arange(width, device=hidden.device)[None, :]
        last = positions.masked_fill(~anchor_mask, -1).amax(dim=1)
        tail = anchor_mask & (positions >= last[:, None] - 4)
        batch = torch.arange(hidden.shape[0], device=hidden.device)
        pooled = [
            hidden[batch, last],
            hidden.masked_fill(~tail[..., None], 0).sum(1) / tail.sum(1, keepdim=True),
            hidden.masked_fill(~anchor_mask[..., None], 0).sum(1) / anchor_mask.sum(1, keepdim=True),
        ]
        return torch.cat([F.layer_norm(value, (value.shape[-1],)) for value in pooled], dim=-1)

    def predict(self, features):
        return self.route_projection(features)

    @staticmethod
    def select(intents, active, mode):
        """Map inferred relation to storage positions using the active chronology."""
        counts = active[:, :3].sum(dim=1)
        rows = torch.arange(counts.shape[0], device=counts.device)
        plan = torch.full((len(rows), len(INTENTS), 3), -1, dtype=torch.long, device=counts.device)
        plan[:, INTENT_ID["current"], 0] = counts - 1
        plan[:, INTENT_ID["history"], 0] = counts - 2
        plan[:, INTENT_ID["earliest"], 0] = 0
        for field, slot in (("name", 3), ("color", 4), ("place", 5), ("fact", 6)):
            plan[:, INTENT_ID[field], 0] = slot
        if mode == "T0":
            plan[:, INTENT_ID["timeline"], 0] = 7
            plan[:, INTENT_ID["history_all"], 0] = 8
        elif mode == "T1":
            order = torch.arange(3, device=counts.device)[None, :]
            plan[:, INTENT_ID["timeline"], :] = order
            plan[:, INTENT_ID["history_all"], :] = torch.where(order < counts[:, None] - 1, order, -1)
        else:
            raise ValueError("Unknown temporal Reader mode")
        selected = plan[rows, intents]
        return selected.masked_fill(~active.gather(1, selected.clamp_min(0)), -1)

    def read(self, values, active, intents, mode):
        selected = self.select(intents, active, mode)
        present = selected >= 0
        gathered = values.gather(1, selected.clamp_min(0)[..., None].expand(-1, -1, values.shape[-1]))
        if mode == "T1":
            ordered = ((intents == INTENT_ID["timeline"]) | (intents == INTENT_ID["history_all"]))
            gathered = gathered + ordered[:, None, None] * self.event_position[None, :, :]
        gathered = gathered * present[..., None]
        return torch.cat([torch.zeros_like(gathered[:, :1]), gathered], dim=1), selected


class TemporalHook:
    """One request at the two ordinary Qwen hooks, pinning only pre-delta features."""
    def __init__(self, bridge, mode, values, active, lengths, anchor,
                 *, development_intents=None):
        self.bridge = bridge
        self.mode = mode
        self.values = values
        self.active = active
        self.lengths = lengths
        self.anchor = anchor
        self._development_intents = development_intents
        self.intents = self.slots = self.selected = None

    def __call__(self, layer, hidden):
        if self.slots is None:
            if layer != self.bridge.config.insertion_layers[0]:
                raise MemoryCompatibilityError("Temporal queries must precede the first Bridge delta")
            if self._development_intents is None:
                self.intents = self.bridge.predict(self.bridge.features(hidden, self.anchor)).argmax(dim=-1)
            else:
                self.intents = self._development_intents
            self.slots, self.selected = self.bridge.read(self.values, self.active, self.intents, self.mode)
        delta = self.bridge(layer, hidden, self.slots)
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
        keep = (positions >= self.lengths[:, None] - 1) & (self.selected >= 0).any(dim=1)[:, None]
        return delta * keep[..., None]


def open_temporal_bank(store, bridge, session, abi, version, *, device):
    """Apply the store's ordinary owner grant and immutable ABI check."""
    if not isinstance(abi, TemporalMemoryABI) or not isinstance(bridge, TemporalBridge):
        raise MemoryCompatibilityError("Temporal load requires its actual Reader and ABI")
    grant = store.authority.grant(session, session.user_scope, "read")
    bank, ref = store.load(grant, "W_mem", abi, version)
    if (not isinstance(bank, AssociativeBank) or bank.capacity != CAPACITY
            or bank.scope != session.user_scope or any(p.requires_grad for p in bridge.parameters())
            or not torch.isfinite(bank.values).all()
            or bank.active[1] and not bank.active[0] or bank.active[2] and not bank.active[1]
            or abi.mode == "T1" and bank.active[7:].any()):
        raise MemoryCompatibilityError("Temporal bank or Reader state differs from the frozen layout")
    return bank.to(device).eval().requires_grad_(False), ref


def verify_temporal_bridge(bridge, abi):
    abi.base.verify_bridge(bridge)
    if bridge_tensor_hash(bridge) != abi.base.bridge_tensor_sha256:
        raise MemoryCompatibilityError("Temporal Reader tensors changed")
