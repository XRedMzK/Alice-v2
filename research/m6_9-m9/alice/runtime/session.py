"""Authentication for the current OS user, not a user-supplied prompt identity."""
from dataclasses import dataclass
import os
import uuid

from alice.contracts import Envelope, RuntimeContractError


@dataclass(frozen=True)
class LocalSession:
    principal_id: str
    session_id: str
    uid: int
    authentication: str = "local_os_uid"
    capabilities: tuple[str, ...] = ("text_dialogue",)

    @classmethod
    def create(cls):
        uid = os.getuid()
        return cls(principal_id=f"local:uid:{uid}", session_id=str(uuid.uuid4()), uid=uid)

    def verify(self, envelope: Envelope):
        if (self.uid != os.getuid() or self.authentication != "local_os_uid"
                or self.principal_id != f"local:uid:{os.getuid()}" or not self.session_id):
            raise RuntimeContractError("Local session is not bound to the current OS user")
        if envelope.session_id != self.session_id or envelope.principal_id != self.principal_id:
            raise RuntimeContractError("Envelope belongs to a different session or principal")
        if type(envelope.step_id) is not int or envelope.step_id < 0 or not envelope.event_id:
            raise RuntimeContractError("Invalid correlation metadata")

    def auth_payload(self):
        return {"principal_id": self.principal_id, "session_id": self.session_id,
                "authentication": self.authentication, "capabilities": list(self.capabilities)}
