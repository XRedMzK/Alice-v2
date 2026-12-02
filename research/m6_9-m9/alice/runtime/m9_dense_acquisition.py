"""Admit a typed, source-grounded personal observation from the current user turn."""
from __future__ import annotations

from typing import Protocol

from .m9_acquisition import Observation
from .m9_assertion import scope_blocks
from .m9_attribution import accepts_attribution
from .m9_extractive_bearer import PhysicalBearerReader
from .m9_literal_binding import bind_literal_proposal
from .m9_polarity import denies_value, represented_or_proposed
from .m9_scene_host import bounded_turn
from .m9_semantic import SemanticAcquirer, _certificate, _statement
from .m9_source_witness import GroundedReading


class SourceWitness(Protocol):
    def extract(self, text: str) -> tuple[str, str] | None:
        """Return a property and its literal source span, or abstain."""
        ...

    def assess(self, text: str, domain: str, span: str, value: str) -> tuple[GroundedReading, GroundedReading]:
        """Read the proposition and the corresponding counterfactual against this turn."""
        ...


class DenseAcquirer:
    def __init__(self, observer: SourceWitness, native_device):
        self.observer = observer
        self.native_device = native_device
        self.native = SemanticAcquirer(device=native_device)
        self._bearer = None

    def _scene_proposal(self, text: str) -> tuple[Observation, str] | None:
        claimed = self.observer.extract(text)
        if claimed is None:
            return None
        if not isinstance(claimed, (list, tuple)) or len(claimed) != 2:
            raise ValueError('Invalid local literal observer response')
        domain, span = claimed
        binding = bind_literal_proposal(text, domain, span)
        if binding is None:
            return None
        return Observation(domain, binding.value), binding.span

    def _supported(self, text: str, candidate: tuple[Observation, str]) -> bool:
        observation, span = candidate
        forward, reverse = self.observer.assess(text, observation.domain, span, observation.value)
        return forward.interpretation == reverse.interpretation == 'support'

    def _conflicting_bearer(self, text: str, observation: Observation, span: str) -> bool:
        if observation.domain not in ('fact', 'color'):
            return False
        if self._bearer is None:
            self._bearer = PhysicalBearerReader()
        alternative = self._bearer.alternative(text, observation.domain, span)
        if alternative is None:
            return False
        readings = self.observer.assess(text, observation.domain, span, observation.value)
        return alternative.corroborated(readings)

    def classify(self, text: str) -> Observation | None:
        if not bounded_turn(text):
            return None
        utterance = _statement(text)
        if utterance is None or scope_blocks(utterance):
            return None
        certified = _certificate(utterance)
        if certified:
            return Observation(certified.domain, certified.binding.value)

        # The native reader returns the span it actually verified. Run it before
        # starting the separate scene service so the two readings reuse that service.
        native = self.native.classify_with_source(utterance)
        scene = self._scene_proposal(utterance)
        if scene:
            observation, span = scene
            same = native is not None and native[0] == observation
            if not denies_value(utterance, observation.domain, span) and not represented_or_proposed(utterance, span):
                if same:
                    # The agreeing native decision already verified the physical bearer.
                    return None if self._conflicting_bearer(utterance, observation, span) else observation
                try:
                    aligned = accepts_attribution(utterance, observation.domain, span, self.native_device)
                except ValueError:
                    aligned = False
                if aligned and self._supported(utterance, scene):
                    return observation
            if same:
                return None
        if native and self._supported(utterance, native):
            return native[0]
        return None
