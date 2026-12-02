"""Immutable, signed owner checkpoints for neural event tensors on a trusted local host."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from safetensors.torch import load_file, save
import torch

from alice.memory.neural import MemoryAccessError, MemoryCompatibilityError, MemoryStore
from training.checkpoint import atomic_write, write_json


def file_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class EventState:
    scope: str
    version: str | None
    tensors: dict[str, torch.Tensor]


class EventStore(MemoryStore):
    """The trusted caller supplies the ABI bound to its currently loaded Core and Bridge."""

    def __init__(self, root, authority, abi, *, layout=None):
        super().__init__(root, authority)
        if not isinstance(abi, str) or len(abi) != 64 or any(c not in "0123456789abcdef" for c in abi):
            raise MemoryCompatibilityError("A pinned runtime ABI digest is required")
        self.abi = abi
        self.layout = None if layout is None else {
            key: (tensor.dtype, tuple(tensor.shape[1:])) for key, tensor in layout.items()
        }

    def _validate(self, tensors):
        if not tensors or any(not isinstance(key, str) or not isinstance(t, torch.Tensor) or
                              (t.is_floating_point() and not bool(torch.isfinite(t).all()))
                              for key, t in tensors.items()):
            raise MemoryCompatibilityError("Memory requires a finite tensor state")
        if self.layout is not None and (set(tensors) != set(self.layout)
                or any(t.ndim < 1 or (t.dtype, tuple(t.shape[1:])) != self.layout[key]
                       for key, t in tensors.items())
                or len({t.shape[0] for t in tensors.values()}) != 1):
            raise MemoryCompatibilityError("Event count or tensor layout differs from the runtime ABI")

    def authorize_read(self, grant, state):
        scope = self._grant_scope(grant, "read")
        if not isinstance(state, EventState) or state.scope != scope:
            raise MemoryAccessError("In-memory events belong to another owner")

    def _grant_scope(self, grant, op):
        scope = self.authority.verify_grant(grant, op)
        if scope != "user/" + grant.principal_id:
            raise MemoryAccessError("Event memory is owner-private")
        return scope

    @contextmanager
    def _exclusive(self, directory):
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (directory / ".lock").open("ab") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            yield

    def _active(self, directory, scope):
        path = directory / "active.json"
        if not path.exists():
            return None
        ref = self._read_signed(path)
        if ref["scope"] != scope or ref["abi"] != self.abi:
            raise MemoryCompatibilityError("Published memory owner or runtime ABI differs")
        return ref

    def _metadata(self, directory, scope, version):
        target = directory / self._version(version)
        ref = self._read_signed(target / "manifest.json")
        if ref["scope"] != scope or ref["owner_uid"] != os.getuid():
            raise MemoryAccessError("Event checkpoint belongs to a different owner")
        if ref["abi"] != self.abi or ref["version"] != version or ref["schema"] != "alice.event-tensors.v1":
            raise MemoryCompatibilityError("Event checkpoint version, schema or runtime ABI differs")
        weights = target / "weights.safetensors"
        self._owned(weights)
        if weights.resolve().parent != target.resolve() or file_sha(weights) != ref["weights_sha256"]:
            raise MemoryCompatibilityError("Event checkpoint tensor checksum differs")
        return weights, ref

    def _publish(self, directory, ref):
        alias = {key: ref[key] for key in ("scope", "abi", "version", "weights_sha256")}
        write_json(directory / "active.json", self._signed(alias))

    def load_event(self, grant, version=None):
        scope = self._grant_scope(grant, "read")
        directory = self._directory(scope, "W_mem")
        alias = None
        if version is None:
            alias = self._active(directory, scope)
            if alias is None:
                raise FileNotFoundError("No published event memory")
            version = alias["version"]
        weights, ref = self._metadata(directory, scope, version)
        if alias is not None and alias["weights_sha256"] != ref["weights_sha256"]:
            raise MemoryCompatibilityError("Published event checkpoint checksum differs")
        tensors = load_file(str(weights))
        self._validate(tensors)
        return EventState(scope, version, tensors), ref

    def save_event(self, grant, state, tensors, version):
        scope = self._grant_scope(grant, "write")
        if not isinstance(state, EventState) or state.scope != scope:
            raise MemoryAccessError("The preceding event memory belongs to another owner")
        version = self._version(version)
        self._validate(tensors)
        weights = save({k: t.detach().cpu().contiguous() for k, t in tensors.items()})
        ref = {"schema": "alice.event-tensors.v1", "scope": scope, "owner_uid": os.getuid(),
               "version": version, "parent": state.version, "abi": self.abi,
               "weights_sha256": hashlib.sha256(weights).hexdigest()}
        directory = self._directory(scope, "W_mem")
        with self._exclusive(directory):
            alias = self._active(directory, scope)
            active_version = alias["version"] if alias else None
            target = directory / version
            if target.exists():
                _, existing = self._metadata(directory, scope, version)
                if existing != ref or active_version not in (version, state.version):
                    raise MemoryCompatibilityError("Conflicting immutable event checkpoint")
                # Also completes recovery from interruption between rename and publication.
            elif active_version != state.version or version == state.version:
                raise MemoryCompatibilityError("Event checkpoint acquired from a stale revision")
            else:
                temp = Path(tempfile.mkdtemp(dir=directory, prefix=".staged-"))
                try:
                    atomic_write(temp / "weights.safetensors", lambda handle: handle.write(weights))
                    write_json(temp / "manifest.json", self._signed(ref))
                    os.rename(temp, target)
                finally:
                    if temp.exists():
                        shutil.rmtree(temp)
            self._publish(directory, ref)
        return ref

    def restore_event(self, grant, version, *, expected_active):
        scope = self._grant_scope(grant, "publish")
        directory = self._directory(scope, "W_mem")
        with self._exclusive(directory):
            alias = self._active(directory, scope)
            if alias is None or alias["version"] != expected_active:
                raise MemoryCompatibilityError("Cannot restore over a changed event checkpoint")
            _, ref = self._metadata(directory, scope, version)
            self._publish(directory, ref)
            return ref
