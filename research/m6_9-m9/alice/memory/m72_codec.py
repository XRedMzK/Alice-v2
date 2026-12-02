"""Event-local fast weights. Read addresses depend on actual emitted tokens."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


DOMAINS = ("preference", "name", "color", "place", "fact")


class EventCodec(nn.Module):
    def __init__(self, hidden: int, width: int, rank: int, seed: int):
        super().__init__()
        rng = torch.Generator().manual_seed(seed)
        self.register_buffer("encoder", torch.randn(hidden, width, generator=rng) / math.sqrt(hidden))
        self.register_buffer("start", F.normalize(torch.randn(width, generator=rng), dim=0))
        # A compressed read cannot directly index the vocabulary. The decoder
        # traverses the remaining Qwen blocks and its original full output head.
        basis = torch.linalg.qr(torch.randn(hidden, rank, generator=rng)).Q.T.contiguous()
        self.register_buffer("basis", basis * math.sqrt(hidden / rank))
        self.boundaries = nn.Parameter(torch.zeros(2, hidden))

    def advance(self, address, token_embedding):
        cue = F.normalize(token_embedding.float() @ self.encoder, dim=-1)
        return F.normalize(cue + 0.35 * address.roll(1, -1), dim=-1)

    def teacher_addresses(self, embeddings):
        addresses = [self.start]
        for embedding in embeddings:
            addresses.append(self.advance(addresses[-1], embedding))
        return torch.stack(addresses)

    def empty(self):
        width, rank = self.start.numel(), self.basis.shape[0]
        return {
            "weights": torch.empty(0, width, rank),
            "boundary": torch.empty(0, width),
            "domains": torch.empty(0, dtype=torch.long),
        }

    def select(self, bank, domain, op):
        if domain is None:
            return []
        slots = (bank["domains"] == DOMAINS.index(domain)).nonzero().flatten().tolist()
        if op == "timeline":
            return slots
        if op == "first":
            return slots[:1]
        if op == "previous":
            return slots[-2:-1]
        return slots[-1:] if op == "current" else []

    def residual(self, address, weights):
        return (address @ weights) @ self.basis


class EventStream:
    """Carry an associative read across decoding steps and physical event boundaries."""

    def __init__(self, codec, bank, slots):
        self.codec = codec
        self.weights = bank["weights"][slots].to(codec.start.device)
        self.ends = bank["boundary"][slots].to(codec.start.device)
        self.index = 0
        self.address = codec.start
        self.separating = False
        self.finished = False

    def delta(self):
        if self.finished or self.separating:
            return self.codec.boundaries[int(self.finished)]
        return self.codec.residual(self.address, self.weights[self.index])

    def observe(self, emitted_embedding):
        if self.finished:
            return
        if self.separating:
            self.index += 1
            self.address = self.codec.start
            self.separating = False
            return
        self.address = self.codec.advance(self.address, emitted_embedding)
        if (self.address @ self.ends[self.index]).item() > 0:
            if self.index + 1 == len(self.weights):
                self.finished = True
            else:
                self.separating = True
