"""Learned domain and temporal routing from frozen Qwen representations of a question."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F


DOMAINS = ("preference", "name", "color", "place", "fact", None)
OPERATIONS = ("current", "previous", "first", "timeline", "ordinary")
SCHEMA = "alice.query-reader.qwen3-pooled-mlp.v1"
FEATURE_SYSTEM = (
    "Проанализируй заданный вопрос. Определи его тему и время, о котором спрашивают. "
    "Учитывай, спрашивает ли собеседник о личном воспоминании или об общих знаниях."
)
SEMANTIC_SYSTEM = (
    "Ты определяешь смысл вопроса к Алисе. Если речь о памяти Алисы, укажи тему: "
    "любимый десерт, имя её кошки, цвет её значка, город её проживания или надпись на её жетоне. "
    "Вопрос может относиться к состоянию сейчас, состоянию непосредственно перед последним "
    "изменением, самому первому состоянию или всему ряду от первого до нынешнего. "
    "Если спрашивают об общих знаниях, просят совета или речь о другом человеке, это обычный вопрос. "
    "Мысленно определи тему и временной смысл вопроса собеседника."
)
SYSTEMS = {"baseline": FEATURE_SYSTEM, "semantic": SEMANTIC_SYSTEM, "hybrid": SEMANTIC_SYSTEM}
DOMAIN_SYSTEM = (
    "Классифицируй вопрос, который задали Алисе. "
    "Для вопроса о её личных сведениях выбери одну тему: десерт, кошка, значок, город, жетон. "
    "Кошка означает именно имя её кошки, значок — его цвет, город — её адрес, жетон — его надпись. "
    "Общие знания, советы, чужие вещи и сведения о других людях относятся к классу «общее». "
    "Ответь только названием темы, про которую спросили."
)
TEMPORAL_SYSTEM = (
    "К какому моменту относится вопрос о личном воспоминании Алисы? "
    "Класс «сейчас» — нужно назвать одно действующее значение, даже если дата вообще не упомянута. "
    "Класс «предыдущее» — ровно одно состояние перед последней переменой. "
    "Класс «первое» — всего одно самое раннее состояние. "
    "Класс «история» — нужен ряд состояний или список изменений. "
    "Класс «общее» — речь о постороннем знании, совете или чужом опыте. Назови только класс."
)
SYSTEMS["factor"] = DOMAIN_SYSTEM
NGRAM_BUCKETS = 8192
# Use the question's contextual word representations and the summarizing assistant position.
# Indices refer to Hugging Face hidden_states, including the input embeddings at zero.
MEAN_LAYERS = (9, 17, 24)
LAST_LAYERS = (17, 24, 28)
FEATURE_DIM = 1024 * (len(MEAN_LAYERS) + len(LAST_LAYERS))


def character_ngrams(questions, device):
    """Unsigned feature-hashed character n-grams, with no vocabulary or lexical rules."""
    strings = [" " + q.casefold() + " " for q in questions]
    lengths = torch.tensor([len(s) for s in strings], device=device)
    chars = torch.zeros((len(strings), max(map(len, strings))), device=device, dtype=torch.long)
    for row, s in enumerate(strings):
        chars[row, :len(s)] = torch.tensor(list(map(ord, s)), device=device)
    counts = torch.zeros((len(strings), NGRAM_BUCKETS), device=device)
    for n in (2, 3, 4, 5):
        if chars.shape[1] < n:
            continue
        windows = chars.unfold(1, n, 1)
        hashes = torch.full_like(windows[:, :, 0], n)
        for index in range(n):
            hashes = (hashes * 16777619 + windows[:, :, index]) % NGRAM_BUCKETS
        positions = torch.arange(hashes.shape[1], device=device)
        counts.scatter_add_(1, hashes, (positions + n <= lengths[:, None]).float())
    return F.normalize(counts.log1p(), dim=-1)


@torch.no_grad()
def _prompt_views(core, questions, system):
    if not questions or any(not isinstance(q, str) or not q.strip() for q in questions):
        raise ValueError("question_features needs nonempty user questions")
    prompts = [core.render_prompt(system, question) for question in questions]
    offsets = [prompt.rindex(question) for prompt, question in zip(prompts, questions, strict=True)]
    batch = core.tokenizer(prompts, add_special_tokens=False, padding=True, return_attention_mask=True,
                           return_offsets_mapping=True, return_tensors="pt")
    spans = batch.pop("offset_mapping")
    starts = torch.tensor(offsets)
    ends = starts + torch.tensor([len(question) for question in questions])
    # Only user-provided characters contribute to the mean. The classifier also sees
    # context accumulated at the final (nonpadding) position of the same frozen Core.
    word_mask = (spans[:, :, 0] < ends[:, None]) & (spans[:, :, 1] > starts[:, None])
    if not word_mask.any(dim=1).all():
        raise ValueError("Question has no tokens in the rendered input")
    batch = batch.to(core.device)
    word_mask = word_mask.to(core.device)
    positions = torch.arange(batch.input_ids.size(1), device=core.device)
    last = (positions * batch.attention_mask).amax(dim=-1)
    position_ids = (batch.attention_mask.long().cumsum(dim=1) - 1).clamp_min(0)
    with core._execution_lock:
        representation = core.model.model(**batch, position_ids=position_ids, output_hidden_states=True,
                                          use_cache=False).hidden_states
    words = word_mask[:, :, None]
    counts = words.sum(dim=1)
    views = [(representation[i].float() * words).sum(dim=1) / counts for i in MEAN_LAYERS]
    rows = torch.arange(len(questions), device=core.device)
    views.extend(representation[i][rows, last].float() for i in LAST_LAYERS)
    normalized = [F.normalize(view, dim=-1) for view in views]
    return torch.cat(normalized, dim=-1)


@torch.no_grad()
def question_features(core, questions, feature_style="baseline"):
    features = _prompt_views(core, questions, SYSTEMS[feature_style])
    if feature_style == "hybrid":
        features = torch.cat([features, character_ngrams(questions, core.device)], dim=-1)
    if feature_style == "factor":
        features = torch.cat([features, _prompt_views(core, questions, TEMPORAL_SYSTEM)], dim=-1)
    return features


class QueryReader(nn.Module):
    """Frozen at memory acquisition time. The scoring API takes only the visible question."""

    def __init__(self, feature_dim=None, width=128, feature_style="baseline"):
        super().__init__()
        if feature_style not in SYSTEMS:
            raise ValueError("Unknown M7.2 question representation")
        if feature_dim is None:
            feature_dim = FEATURE_DIM * (2 if feature_style == "factor" else 1)
            if feature_style == "hybrid":
                feature_dim += NGRAM_BUCKETS
        self.feature_style = feature_style
        self.register_buffer("center", torch.zeros(feature_dim))
        self.register_buffer("scale", torch.ones(feature_dim))
        input_dim = feature_dim // 2 if feature_style == "factor" else feature_dim
        self.project = nn.Linear(input_dim, width)
        if feature_style == "factor":
            self.time_project = nn.Linear(input_dim, width)
        self.domain = nn.Linear(width, len(DOMAINS))
        self.temporal = nn.Linear(width, len(OPERATIONS))
        self.dropout = nn.Dropout(0.15)

    def forward(self, features):
        standardized = (features - self.center) * self.scale
        if self.feature_style == "factor":
            topic, moment = standardized.chunk(2, dim=-1)
            hidden = self.dropout(F.gelu(self.project(self.dropout(topic))))
            time_hidden = self.dropout(F.gelu(self.time_project(self.dropout(moment))))
        else:
            hidden = self.dropout(F.gelu(self.project(self.dropout(standardized))))
            time_hidden = hidden
        return self.domain(hidden), self.temporal(time_hidden)

    @torch.no_grad()
    def scores(self, core, questions):
        return self(question_features(core, questions, self.feature_style))

    @staticmethod
    def decisions(domains, operations):
        # Legal class pairs are all personal domain/temporal pairs plus the ordinary
        # class. Return the highest-scoring legal pair under the two neural heads.
        dom_score, dom_index = domains[:, :-1].max(dim=1)
        op_score, op_index = operations[:, :-1].max(dim=1)
        ordinary = (domains[:, -1] + operations[:, -1] >= dom_score + op_score)
        dom_index = torch.where(ordinary, len(DOMAINS) - 1, dom_index)
        op_index = torch.where(ordinary, len(OPERATIONS) - 1, op_index)
        return dom_index, op_index

    def classify(self, core, question):
        dom, op = self.decisions(*self.scores(core, [question]))
        return DOMAINS[dom.item()], OPERATIONS[op.item()]

    def save(self, path):
        save_file({key: tensor.detach().cpu().contiguous() for key, tensor in self.state_dict().items()},
                  str(path), metadata={"schema": SCHEMA, "features": self.feature_style})

    @classmethod
    def load(cls, path: str | Path, device="cpu"):
        with safe_open(str(path), framework="pt", device="cpu") as weights:
            if (weights.metadata() or {}).get("schema") != SCHEMA:
                raise ValueError("Unknown M7.2 query reader schema")
            style = weights.metadata().get("features", "baseline")
            if style not in SYSTEMS:
                raise ValueError("Unknown M7.2 question representation")
            width, projected = weights.get_slice("project.weight").get_shape()
            feature_dim = 2 * projected if style == "factor" else projected
            reader = cls(feature_dim=feature_dim, width=width, feature_style=style)
            reader.load_state_dict({key: weights.get_tensor(key) for key in weights.keys()})
        return reader.to(device).eval().requires_grad_(False)
