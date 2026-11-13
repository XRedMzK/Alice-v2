"""An OS-bound session identity for the local trusted host (POSIX)."""
from dataclasses import dataclass
import os
import uuid


@dataclass(frozen=True)
class LocalSession:
    principal_id: str
    session_id: str
    uid: int
    authentication: str = "local_os_uid"

    @classmethod
    def create(cls):
        uid = os.getuid()
        return cls(principal_id=f"local:uid:{uid}", session_id=str(uuid.uuid4()), uid=uid)
