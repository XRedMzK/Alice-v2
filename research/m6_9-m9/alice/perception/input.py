from datetime import datetime, timezone
import uuid

from alice.contracts import Envelope, Event, RuntimeContractError

NODE_ID = "node_mvtzc6fi_s"


class InputInterface:
    def __init__(self, session):
        self.session = session

    def receive(self, text: str, step_id: int) -> Envelope:
        if not isinstance(text, str) or not text.strip():
            raise RuntimeContractError("Input must be non-empty text")
        if len(text) > 1_000_000 or "\x00" in text:
            raise RuntimeContractError("Input is too large or contains NUL")
        event = Event("user_text", {"text": text}, datetime.now(timezone.utc).isoformat())
        envelope = Envelope(str(uuid.uuid4()), self.session.session_id, self.session.principal_id,
                            step_id, event, NODE_ID, "port_mvtzc6fi_u")
        self.session.verify(envelope)
        return envelope
