"""Identify source positions where two neutral Russian questions locate a different bearer."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re

from .m9_acquisition import _morph
from .m9_attribution import CARRIERS, FIELD_OBJECTS
from .m9_scene_host import bounded_turn
from .m9_source_witness import GroundedReading

QUESTIONS = {
    'fact': ('На чём написано «{}»?', 'Какой предмет несёт текст «{}»?'),
    'color': ('Какой предмет имеет цвет «{}»?', 'Какая именно вещь описана словом «{}»?'),
}
TOKEN = re.compile(r'[^\W_]+(?:[-–][^\W_]+)*', re.UNICODE)


@dataclass(frozen=True, slots=True)
class AlternativeBearer:
    lemma: str
    positions: tuple[tuple[int, int], ...]
    source: str = field(repr=False)

    def corroborated(self, readings: tuple[GroundedReading, GroundedReading]) -> bool:
        """A counter must quote the same occurrence both extractive answers pointed to."""
        text = self.source
        for reading in readings:
            quote = reading.evidence
            if reading.interpretation != 'counter' or not quote or text.count(quote) != 1:
                continue
            offset = text.index(quote)
            for token in TOKEN.finditer(quote):
                position = (offset + token.start(), offset + token.end())
                if position in self.positions and _morph().parse(token.group().casefold())[0].normal_form == self.lemma:
                    return True
        return False


def shared_alternative(text, domain, literal, answers):
    """Isolate a single common noun and its actual positions in both source answers."""
    if domain not in QUESTIONS or len(answers) != 2:
        return None
    value_words = {token.group().casefold() for token in TOKEN.finditer(literal)}
    candidates = []
    for start, end in answers:
        if not 0 <= start < end <= len(text):
            raise ValueError('Invalid source span from physical-bearer reader')
        nouns = {}
        for token in TOKEN.finditer(text, start, end):
            word = token.group().casefold()
            parsed = _morph().parse(word)[0]
            if parsed.tag.POS == 'NOUN' and word not in value_words and parsed.normal_form not in CARRIERS[domain]:
                nouns.setdefault(parsed.normal_form, set()).add(token.span())
        if len(nouns) != 1:
            return None
        candidates.append(nouns)
    first, second = candidates
    lemma = next(iter(first))
    if lemma in FIELD_OBJECTS[domain] or lemma not in second:
        return None
    # Both the CPU reader and a quoted counter can end inside a subword.
    # Verify a complete word of the original turn at the common position.
    positions = first[lemma] & second[lemma] & {token.span() for token in TOKEN.finditer(text)}
    return AlternativeBearer(lemma, tuple(sorted(positions)), text) if positions else None


class PhysicalBearerReader:
    def __init__(self):
        from scripts.m9_bearer_setup import verify
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        folder = verify()
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            folder, local_files_only=True, use_safetensors=True,
        ).cpu().eval().requires_grad_(False)

    def alternative(self, text: str, domain: str, literal: str) -> AlternativeBearer | None:
        import torch

        if (not bounded_turn(text) or domain not in QUESTIONS or not isinstance(literal, str)
                or not literal or literal not in text):
            return None
        questions = [form.format(literal) for form in QUESTIONS[domain]]
        batch = self.tokenizer(questions, [text, text], padding=True, truncation=False,
                               return_tensors='pt', return_offsets_mapping=True)
        offsets = batch.pop('offset_mapping').tolist()
        if batch.input_ids.shape[1] > self.model.config.max_position_embeddings:
            return None
        with torch.inference_mode():
            logits = self.model(**batch)
        answers = []
        for ix in range(len(questions)):
            source = [j for j, seq in enumerate(batch.sequence_ids(ix))
                      if seq == 1 and offsets[ix][j][1] > offsets[ix][j][0]]
            if not source:
                return None
            starts = logits.start_logits[ix].tolist()
            ends = logits.end_logits[ix].tolist()
            if any(not math.isfinite(starts[j]) or not math.isfinite(ends[j]) for j in source):
                return None
            # Only contiguous spans of at most 24 source tokens were measured.
            _, first, last = max((starts[j] + ends[k], j, k)
                                 for pos, j in enumerate(source) for k in source[pos:pos + 24] if k < j + 24)
            answers.append((offsets[ix][first][0], offsets[ix][last][1]))
        return shared_alternative(text, domain, literal, answers)
