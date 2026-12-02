"""Bind a scene proposal to the original Russian source and its canonical value."""
from __future__ import annotations

from .m9_scene_host import bounded_turn
from .m9_semantic import Binding, DOMAINS, _binding, _QUOTED


def bind_literal_proposal(text: str, domain: str, span: str) -> Binding | None:
    """Return the exact witnessing span and the value the memory codec may receive."""
    if not bounded_turn(text) or not isinstance(domain, str) or domain not in DOMAINS:
        return None
    if not isinstance(span, str) or not span or span not in text:
        return None
    bound = _binding(text, domain, span)
    if bound is not None and bound.span in span:
        # The physical reader has been measured with the originally supplied
        # literal, including a preposition or classifier if the source gave one.
        return Binding(span, bound.value)
    if domain != 'fact':
        return None

    # An inscription can itself be a sentence. Keep its written form, including
    # any verbs, punctuation, capitalization and interior whitespace.
    for quotation in _QUOTED.finditer(text):
        literal = next(part for part in quotation.groups() if part is not None)
        if span in (literal, quotation.group()) and len(literal) <= 96 and len(literal.split()) <= 8:
            if any(char.isalnum() for char in literal):
                return Binding(literal, literal)
    return None
