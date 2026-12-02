"""Typed payloads for the text-only projection of the original Alice graph."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class RuntimeContractError(ValueError):
    """A graph payload violates the local runtime contract."""


class ContextBudgetExceeded(RuntimeContractError):
    pass


class InvalidCoreResult(RuntimeContractError):
    pass


class UnsupportedOperation(RuntimeContractError):
    pass


class MemoryNotFound(RuntimeContractError):
    """Uniform host-controller refusal; it contains no generated fact or detail."""
    def __init__(self):
        super().__init__('MEMORY_NOT_FOUND')


class Role(str, Enum):
    USER = "USER"
    AGENT = "AGENT"
    OTHER = "OTHER"


@dataclass(frozen=True)
class Event:
    name: str
    payload: dict[str, Any]
    timestamp: str


@dataclass(frozen=True)
class Envelope:
    """Trusted transport metadata; payload text cannot replace these fields."""

    event_id: str
    session_id: str
    principal_id: str
    step_id: int
    payload: Any
    source_node: str
    source_port: str


@dataclass(frozen=True)
class TokenSequence:
    token_ids: tuple[int, ...]
    content: str


@dataclass(frozen=True)
class Message:
    event_id: str
    role: Role
    speaker_id: str
    content: str
    session_id: str
    token_ids: tuple[int, ...] = ()
    sequence: int = 0
    step_id: int = 0

    @property
    def content_or_token_ids(self):
        return self.content

    def to_dict(self):
        result = asdict(self)
        result["role"] = self.role.value
        result["content_or_token_ids"] = self.content
        return result


@dataclass(frozen=True)
class CoreResult:
    op: str
    content: str
    args: dict[str, Any]
    step_id: int
    confidence_hint: float | None = None
    protocol_source: str = "model"


@dataclass(frozen=True)
class StateRecord:
    state: str
    version: int
    step_id: int
    origin: str
    scope: str
    event_id: str | None = None
    speaker_id: str = "alice"

    @property
    def session_id(self):
        return self.scope


@dataclass(frozen=True)
class GeneratedText:
    """Actual decode output; no model or predetermined answer is stored here."""

    text: str
    token_ids: tuple[int, ...]
    stop_reason: str


@dataclass(frozen=True)
class OutputDelivery:
    text: str
    feedback: Message


@dataclass
class TurnResult:
    status: str
    answer: str | None
    trace: list[dict[str, Any]]
    generated_token_ids: tuple[int, ...] = ()
    stop_reason: str | None = None
    protocol_mode: str = "bootstrap"
    error: str | None = None
    event_id: str | None = None
    session_id: str | None = None
    messages: tuple[Message, ...] = ()

    def to_dict(self):
        result = asdict(self)
        result["messages"] = [message.to_dict() for message in self.messages]
        return result
