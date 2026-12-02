"""Fit event fast weights using only a single confirmed atomic write at a time."""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Public ingestion grammar for confirmed single-event notices. It is only used
# during writes and has no knowledge of question forms, owners or lexical values.
WRITE_FIELDS = {
    "preference": ("Ты любишь ", "Теперь ты любишь "),
    "name": ("Имя твоего кота — ", "Новое имя твоего кота — "),
    "color": ("Цвет твоего значка — ", "Теперь цвет твоего значка — "),
    "place": ("Твой город проживания — ", "Ты переехала; твой город проживания теперь — "),
    "fact": ("На твоём жетоне написано слово ", "Теперь на твоём жетоне написано слово "),
}


def decode_observation(text):
    text = text.strip().removesuffix(".")
    for domain, heads in WRITE_FIELDS.items():
        for head in heads:
            if text.casefold().startswith(head.casefold()):
                value = text[len(head):].strip()
                if value and "\n" not in value:
                    return domain, value
    raise ValueError("Expected a confirmed, single-event write statement")


class FrozenSuffix:
    """Cache the prefix of the frozen network during repeated offline updates."""

    def __init__(self, core, layer, rows, spans):
        self.core = core
        self.layer = layer
        length = max(map(len, rows))
        ids = torch.full((len(rows), length), 151643, dtype=torch.long, device=core.device)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.as_tensor(row, device=ids.device)
            mask[i, :len(row)] = 1
        self.rows = torch.tensor([i for i, span in enumerate(spans) for _ in span], device=ids.device)
        self.positions = torch.tensor([pos for span in spans for pos in span], device=ids.device)
        with torch.no_grad():
            base = core.model.model
            outputs = base(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
            self.hidden = outputs.hidden_states[layer + 1].detach()
            self.pos = torch.arange(length, device=ids.device).unsqueeze(0)
            self.rotary = base.rotary_emb(self.hidden, self.pos)
            # Right padding has no effect on non-padding prefix positions.
            self.causal = torch.ones(length, length, device=ids.device, dtype=torch.bool).tril()[None, None]

    def logits(self, delta):
        base = self.core.model.model
        hidden = self.hidden.clone()
        hidden[self.rows, self.positions] += delta.to(hidden.dtype)
        for block in base.layers[self.layer + 1:]:
            hidden = block(hidden, attention_mask=self.causal, position_embeddings=self.rotary,
                           position_ids=self.pos, use_cache=False)
        return self.core.model.lm_head(base.norm(hidden[self.rows, self.positions])).float()


# Generic contexts cover an answer start and continuations of unrelated lists.
# Every personalized loss is confined to the tokens of its one observed value.
WRITE_CONTEXTS = (
    ("Какое значение ты запомнила?", ""),
    ("Восстанови записи по порядку.", "липа\n"),
    ("Какой у тебя ответ?", ""),
    ("Как менялась эта запись?", "тополь\nберёза\n"),
)


def fit_event(core, codec, config, value, *, trace=None):
    ids = core.tokenizer.encode(value, add_special_tokens=False)
    if not ids or len(ids) > config["max_event_tokens"]:
        raise ValueError("Atomic observation exceeds the registered event capacity")
    tok = torch.tensor(ids, device=core.device)
    with torch.no_grad():
        embeddings = core.model.model.embed_tokens(tok)
        cues = codec.teacher_addresses(embeddings)
        end_targets = torch.full((len(cues),), -1.0, device=core.device)
        end_targets[-1] = 1
        covariance = cues @ cues.T + 0.0001 * torch.eye(len(cues), device=core.device)
        boundary = cues.T @ torch.linalg.solve(covariance, end_targets)
    contexts = WRITE_CONTEXTS[:config["write_contexts"]]
    rows, spans = [], []
    for question, preceding in contexts:
        prefix = core.encode(config["system_prompt"], question)["input_ids"][0].tolist()
        prefix += core.tokenizer.encode(preceding, add_special_tokens=False)
        rows.append(prefix + ids[:-1])
        spans.append(range(len(prefix) - 1, len(prefix) - 1 + len(ids)))
    suffix = FrozenSuffix(core, config["layer"], rows, spans)
    with torch.enable_grad():
        weights = torch.zeros(codec.start.numel(), codec.basis.shape[0],
                              device=core.device, requires_grad=True)
        optim = torch.optim.Adam([weights], lr=config["write_lr"])
        targets = tok.repeat(len(contexts))
        for step in range(config["write_steps"]):
            optim.zero_grad(set_to_none=True)
            delta = codec.residual(cues[:-1], weights)
            logits = suffix.logits(delta.repeat(len(contexts), 1))
            losses = F.cross_entropy(logits, targets, reduction="none")
            loss = losses.mean()
            if config.get("write_margin") is not None:
                # Seek a logit margin at *every* write position. In D0 one
                # locally easy continuation lost to a similar previous value.
                correct = logits.gather(1, targets[:, None]).flatten()
                competing = logits.scatter(1, targets[:, None], float("-inf")).amax(dim=1)
                gaps = correct - competing
                loss = F.softplus(config["write_margin"] - gaps).mean()
                done = gaps.min().item() >= config["write_margin"]
            else:
                done = losses.max().item() < config["write_stop"]
            if trace is not None:
                trace.append([step, loss.item(), losses.max().item()])
            if done:
                break
            loss.backward()
            optim.step()
    return weights.detach(), boundary.detach()


def fit_boundaries(core, codec, config):
    # Learn two shared discourse transitions from generic calibration examples.
    # Their supervision is independent of the personal events under evaluation.
    ids_newline = core.tokenizer.encode("\n", add_special_tokens=False)
    assert len(ids_newline) == 1
    rows, spans, labels, modes = [], [], [], []
    for text in ("янтарь", "ромашка", "кофе", "цифра семь", "север", "София", "красный", "Рязань"):
        for mode, prompt in enumerate(("Перечисли записи по порядку.", "Дай краткий ответ.")):
            prefix = core.encode(config["system_prompt"], prompt)["input_ids"][0].tolist()
            prefix += core.tokenizer.encode(text, add_special_tokens=False)
            rows.append(prefix)
            spans.append([len(prefix) - 1])
            modes.append(mode)
            labels.append([ids_newline[0], 151645][mode])
    suffix = FrozenSuffix(core, config["layer"], rows, spans)
    labels = torch.tensor(labels, device=core.device)
    optim = torch.optim.Adam([codec.boundaries], lr=config["boundary_lr"])
    losses = []
    for step in range(config["boundary_steps"]):
        optim.zero_grad(set_to_none=True)
        logits = suffix.logits(codec.boundaries[modes])
        loss = F.cross_entropy(logits, labels)
        losses.append(loss.item())
        loss.backward()
        optim.step()
    return losses
