from dataclasses import asdict, replace
import json

from alice.contracts import ContextBudgetExceeded, Message, Role, RuntimeContractError, StateRecord

NODE_ID = "node_mvu0nr4y_26"


class ContextManager:
    def __init__(self, tokenizer, session, token_limit=2048, generation_reserve=128):
        if type(token_limit) is not int or type(generation_reserve) is not int or not 0 < generation_reserve < token_limit:
            raise ValueError("Context limit must exceed the positive generation reserve")
        self.tokenizer, self.session = tokenizer, session
        self.token_limit, self.generation_reserve = token_limit, generation_reserve
        self._messages = []
        self.inner = []

    @property
    def messages(self):
        return tuple(self._messages)

    def serialize(self, messages=None, inner=None):
        messages = self._messages if messages is None else messages
        inner = self.inner if inner is None else inner
        labels = {Role.USER: "User", Role.AGENT: "Alice", Role.OTHER: "Other"}
        # JSON-quoted content cannot create another transport role or a new
        # unquoted dialogue line. This is formatting, not a prompt-injection cure.
        lines = ["A conversation between User and Alice."]
        ordered = [(message.step_id, 2 if message.role is Role.AGENT else 0, index,
                    f"{labels[message.role]}: {json.dumps(message.content, ensure_ascii=False)}")
                   for index, message in enumerate(messages)]
        ordered.extend((state.step_id, 1, index, f"Alice thought: {json.dumps(state.state, ensure_ascii=False)}")
                       for index, state in enumerate(inner))
        lines.extend(item[3] for item in sorted(ordered, key=lambda item: item[:3]))
        lines.append("Alice:")
        return "\n".join(lines)

    def prepare(self, *, reserve=None, step_id=0):
        reserve = self.generation_reserve if reserve is None else reserve
        if type(reserve) is not int or reserve < 0:
            raise ValueError("Generation reserve must be a non-negative integer")
        ids = list(self.tokenizer.encode_user_text(self.serialize()))
        if len(ids) + reserve > self.token_limit:
            raise ContextBudgetExceeded(
                f"Context needs {len(ids)} tokens plus {reserve} reserved; limit is {self.token_limit}. "
                "History was preserved. Start an explicit new session or use a larger tested limit."
            )
        return ids, {"messages": [message.to_dict() for message in self._messages],
                     "inner": [{**asdict(state), "session_id": state.session_id} for state in self.inner],
                     "vision": [], "events": [],
                     "token_budget": self.token_limit, "step_id": step_id,
                     "prompt_tokens": len(ids), "generation_reserve": reserve}

    def accept_user(self, message):
        if message.role is not Role.USER or message.session_id != self.session.session_id or message.speaker_id != self.session.principal_id:
            raise RuntimeContractError("User message has invalid attribution")
        candidate = [*self._messages, replace(message, sequence=len(self._messages))]
        count = len(self.tokenizer.encode_user_text(self.serialize(candidate, self.inner)))
        if count + self.generation_reserve > self.token_limit:
            raise ContextBudgetExceeded(f"Context needs {count} tokens plus {self.generation_reserve} reserved; limit is {self.token_limit}. History was preserved.")
        self._messages = candidate

    def accept_agent(self, message):
        if message.role is not Role.AGENT or message.session_id != self.session.session_id or message.speaker_id != "alice":
            raise RuntimeContractError("Agent message has invalid attribution")
        if any(old.event_id == message.event_id and old.role is Role.AGENT for old in self._messages):
            raise RuntimeContractError("Duplicate agent delivery")
        self._messages.append(replace(message, sequence=len(self._messages)))
        # Keep completed internal context for this session. It has the same
        # explicit overflow policy as dialogue and is never silently archived.

    def accept_other(self, message):
        """Accept a trusted external participant message, never an identity grant."""
        if message.role is not Role.OTHER or message.session_id != self.session.session_id or not message.speaker_id:
            raise RuntimeContractError("Other message has invalid attribution")
        candidate = [*self._messages, replace(message, sequence=len(self._messages))]
        count = len(self.tokenizer.encode_user_text(self.serialize(candidate)))
        if count + self.generation_reserve > self.token_limit:
            raise ContextBudgetExceeded("Other message exceeds context budget; previous context was preserved")
        self._messages = candidate

    def think(self, state: StateRecord):
        if state.scope != self.session.session_id or state.origin != "model_generated":
            raise RuntimeContractError("Internal state has invalid scope/provenance")
        candidate = [*self.inner, state]
        count = len(self.tokenizer.encode_user_text(self.serialize(inner=candidate)))
        if count + self.generation_reserve > self.token_limit:
            raise ContextBudgetExceeded("Internal context exceeds token budget; previous context was preserved")
        self.inner = candidate

    def clear(self):
        self._messages.clear()
        self.inner.clear()
