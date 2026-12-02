from dataclasses import dataclass
import time

from alice.contracts import Message, Role, RuntimeContractError, TokenSequence

NODE_ID = "node_mvu02g9g_1g"


@dataclass
class _Join:
    created: float
    tokens: TokenSequence | None = None
    sender: str | None = None
    emitted: bool = False


class MessageAssembler:
    """Bounded, idempotent join on trusted event/session/principal correlation."""

    def __init__(self, session, max_pending=64, timeout_s=5.0):
        self.session = session
        self.max_pending, self.timeout_s = max_pending, timeout_s
        self._joins = {}

    def _accept(self, envelope, kind):
        self.session.verify(envelope)
        now = time.monotonic()
        expired = [key for key, value in self._joins.items() if not value.emitted and now - value.created > self.timeout_s]
        for key in expired:
            del self._joins[key]
        key = (envelope.event_id, envelope.session_id, envelope.principal_id)
        if key in expired:
            raise RuntimeContractError("Message join timed out")
        if key not in self._joins:
            if sum(not join.emitted for join in self._joins.values()) >= self.max_pending:
                raise RuntimeContractError("Message join buffer is full")
            self._joins[key] = _Join(now)
        join = self._joins[key]
        if kind == "tokens":
            if (envelope.source_node != "node_mvtzom0r_17" or envelope.source_port != "port_mvtzom0r_19"
                    or not isinstance(envelope.payload, TokenSequence)):
                raise RuntimeContractError("Assembler expects tokens")
            if join.tokens is not None and join.tokens != envelope.payload:
                raise RuntimeContractError("Conflicting duplicate token delivery")
            join.tokens = envelope.payload
        else:
            if (envelope.source_node != "node_mvtzt93b_1b" or envelope.source_port != "port_mvtzt93b_1d"
                    or envelope.payload != self.session.principal_id):
                raise RuntimeContractError("Sender is not bound to authenticated principal")
            if join.sender is not None and join.sender != envelope.payload:
                raise RuntimeContractError("Conflicting duplicate sender delivery")
            join.sender = envelope.payload
        if join.emitted or join.tokens is None or join.sender is None:
            return None
        join.emitted = True
        # Retain a bounded duplicate guard; pending joins are not evicted.
        completed = [k for k, value in self._joins.items() if value.emitted]
        for old in completed[:-1024]:
            del self._joins[old]
        return Message(envelope.event_id, Role.USER, join.sender, join.tokens.content,
                       envelope.session_id, join.tokens.token_ids, step_id=envelope.step_id)

    def accept_tokens(self, envelope):
        return self._accept(envelope, "tokens")

    def accept_sender(self, envelope):
        return self._accept(envelope, "sender")

    def clear(self):
        self._joins.clear()
