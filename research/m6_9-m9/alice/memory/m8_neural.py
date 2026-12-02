"""One-step associative writes and chronological reads of fast and consolidated weights."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from alice.memory.m72_codec import DOMAINS, EventStream


FAST_SCHEMA = "alice.m8.bounded-hidden-association.v1"
FAST_GAIN = 80.0
FAST_STEPS = 10
FAST_MARGIN = 12.0
RIDGE = 1e-4


def empty_fast(codec, hidden_size):
    return {
        "weights": torch.empty(0, codec.start.numel(), hidden_size),
        "boundary": torch.empty(0, codec.start.numel()),
        "domains": torch.empty(0, dtype=torch.long),
    }


def event_ids(core, value, max_tokens):
    ids = core.tokenizer.encode(value, add_special_tokens=False)
    if not 0 < len(ids) <= max_tokens or any(i in core.tokenizer.all_special_ids for i in ids):
        raise ValueError("A fast event requires a bounded sequence of ordinary tokens")
    return torch.tensor(ids, device=core.device)


def encode_fast(core, codec, config, domain, value):
    """Fit fast hidden directions on two generic cues and bind them in one solve."""
    from experiments.m7_4.workspace.training.m72_write import FrozenSuffix, WRITE_CONTEXTS

    idx = event_ids(core, value, config["max_event_tokens"])
    ids = idx.tolist()
    with torch.no_grad():
        cues = codec.teacher_addresses(core.model.model.embed_tokens(idx))
        directions = F.normalize(core.model.lm_head.weight[idx].float(), dim=-1) * FAST_GAIN
    rows, spans = [], []
    for question, lead in WRITE_CONTEXTS[:2]:
        prompt = core.encode(config["system_prompt"], question)["input_ids"][0].tolist()
        prefix = prompt + core.tokenizer.encode(lead, add_special_tokens=False)
        rows.append(prefix + ids[:-1])
        spans.append(range(len(prefix) - 1, len(prefix) - 1 + len(ids)))
    suffix = FrozenSuffix(core, config["layer"], rows, spans)
    # The second neutral cue ends in a newline. The frozen boundary residual
    # on its preceding token approximates a continuation during timeline read.
    suffix.hidden[1, spans[1][0] - 1] += codec.boundaries[0].detach().to(suffix.hidden.dtype)
    with torch.enable_grad():
        codes = directions.detach().requires_grad_(True)
        opt = torch.optim.Adam([codes], lr=0.5)
        gold = idx.repeat(len(rows))
        for _ in range(FAST_STEPS):
            logits = suffix.logits(codes.repeat(len(rows), 1))
            correct = logits.gather(1, gold[:, None]).flatten()
            competitor = logits.scatter(1, gold[:, None], -torch.inf).amax(1)
            gaps = correct - competitor
            if gaps.min().detach().item() >= FAST_MARGIN:
                break
            opt.zero_grad(set_to_none=True)
            F.softplus(FAST_MARGIN - gaps).mean().backward()
            opt.step()
    return bind_fast(cues, codes.detach(), domain)


@torch.no_grad()
def bind_fast(cues, targets, domain):
    """Only hidden associative weights, a stop detector and a field survive a write."""
    read = cues[:-1]
    gram = read @ read.T
    gram.diagonal().add_(RIDGE)
    weights = read.T @ torch.linalg.solve(gram, targets)
    end = torch.full((len(cues),), -1., device=cues.device)
    end[-1] = 1.
    gram = cues @ cues.T
    gram.diagonal().add_(RIDGE)
    boundary = cues.T @ torch.linalg.solve(gram, end)
    return {
        "weights": weights.cpu().unsqueeze(0),
        "boundary": boundary.cpu().unsqueeze(0),
        "domains": torch.tensor([DOMAINS.index(domain)]),
    }


class MixedEventStream(EventStream):
    """A single predicted temporal traversal can cross from W_mem to W_fast."""
    def __init__(self, codec, mem, fast, slots):
        self.codec = codec
        n_mem = len(mem["domains"])
        self.fast = [index >= n_mem for index in slots]
        self.weights, self.ends = [], []
        for index, is_fast in zip(slots, self.fast):
            bank = fast if is_fast else mem
            row = index - n_mem if is_fast else index
            self.weights.append(bank["weights"][row].to(codec.start.device))
            self.ends.append(bank["boundary"][row].to(codec.start.device))
        self.index = 0
        self.address = codec.start
        self.separating = self.finished = False

    def delta(self):
        if self.finished or self.separating or not self.fast[self.index]:
            return super().delta()
        return self.address @ self.weights[self.index]
