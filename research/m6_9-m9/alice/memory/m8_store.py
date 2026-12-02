"""Owner-private transactional acquisition, offline consolidation and neural-only recall."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import tempfile

from safetensors.torch import load, load_file, save
import torch

from alice.memory.m72_storage import EventStore, file_sha
from alice.memory.neural import MemoryAccessError, MemoryCapacityError, MemoryCompatibilityError
from training.checkpoint import atomic_write, write_json


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _observation_key(observation):
    if not isinstance(observation, str) or not observation.strip():
        raise ValueError("A single confirmed observation is required")
    return _digest(observation.encode("utf-8"))


def confirm_observation(authority, write_grant, *, event_id, observation, source_id,
                        origin="host_verified"):
    """Host-side confirmation binds the UTF-8 notice to authenticated provenance."""
    return authority.confirm_event(write_grant, event_id=event_id,
                                   key_id=_observation_key(observation),
                                   source_id=source_id, origin=origin)


@dataclass(frozen=True)
class LifecycleState:
    scope: str
    version: str | None
    mem: dict[str, torch.Tensor]
    fast: dict[str, torch.Tensor]
    proof: str = field(repr=False)


class LifecycleStore:
    """A signed owner head atomically selects a validated W_mem and pending W_fast rows.

    Local authentication, immutable tensor layout checks and signature primitives come
    from the promoted EventStore. Model input never includes the owner head, signed
    episode archive, validation receipt, event IDs or controller capabilities.
    """
    def __init__(self, root, authority, abi, *, mem_layout, fast_layout, fast_capacity=32):
        if type(fast_capacity) is not int or fast_capacity < 1:
            raise ValueError("A positive fast-event capacity is required")
        self.fast_capacity = fast_capacity
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Serialize initial creation of the local signing key across fresh processes.
        fd = os.open(self.root, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self._mem = EventStore(self.root, authority, abi, layout=mem_layout)
            self._fast = EventStore(self.root, authority, abi, layout=fast_layout)
            os.fsync(fd)
        finally:
            os.close(fd)
        self.authority, self.abi = authority, abi
        self._empty_mem = self._empty(mem_layout)
        self._empty_fast = self._empty(fast_layout)

    @staticmethod
    def _empty(layout):
        if not layout or any(t.ndim == 0 or len(t) != 0 for t in layout.values()):
            raise MemoryCompatibilityError("Expected empty event-bank tensor templates")
        return {k: v.detach().cpu().clone() for k, v in layout.items()}

    @contextmanager
    def _locked(self, scope):
        owner = self._mem._directory(scope, "W_mem").parent
        owner.mkdir(exist_ok=True, mode=0o700)
        self._mem._owned(owner)
        _sync_dir(self.root)
        fd = os.open(owner, os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield owner
        finally:
            os.close(fd)

    def _head(self, owner, scope):
        p = owner / "lifecycle.json"
        if not p.exists():
            return {"schema": "alice.memory-lifecycle.head.v1", "abi": self.abi,
                    "scope": scope, "version": None, "weights_sha256": None,
                    "mem_revision": 0, "fast_revision": 0, "seen": {}, "pending": [],
                    "cleanup": []}
        head = self._mem._read_signed(p)
        if head["scope"] != scope:
            raise MemoryAccessError("Foreign lifecycle head")
        if head["schema"] != "alice.memory-lifecycle.head.v1" or head["abi"] != self.abi:
            raise MemoryCompatibilityError("Incompatible lifecycle head or runtime ABI")
        return head

    def _commit_head(self, owner, head):
        write_json(owner / "lifecycle.json", self._mem._signed(head))

    @staticmethod
    def _status(head):
        return {"version": head["version"], "weights_sha256": head["weights_sha256"],
                "pending": len(head["pending"]), "seen": len(head["seen"]),
                "fast_revision": head["fast_revision"]}

    def status(self, read_grant):
        scope = self._mem._grant_scope(read_grant, "read")
        with self._locked(scope) as owner:
            return self._status(self._head(owner, scope))

    def _clean(self, owner, head):
        # A crash after the atomic switch can leave unreferenced physical fast rows.
        # Only the exact already-acknowledged rows in this signed list may be removed.
        if head["cleanup"]:
            folder = owner / "W_fast"
            for event in head["cleanup"]:
                (folder / (event + ".safetensors")).unlink(missing_ok=True)
            _sync_dir(folder)
            head["cleanup"] = []
            self._commit_head(owner, head)

    @staticmethod
    def _as_bytes(bank):
        return save({k: t.detach().cpu().contiguous() for k, t in bank.items()})

    def acquire(self, write_grant, event, observation, encode_fast):
        scope = self._mem._grant_scope(write_grant, "write")
        self.authority.verify_event(event, scope)
        if event.key_id != _observation_key(observation):
            raise MemoryAccessError("Observation differs from its authenticated confirmation")
        identity = _digest(event.event_id.encode())
        record = {"scope": scope, "event_id": event.event_id, "key_id": event.key_id,
                  "principal_id": event.principal_id, "source_id": event.source_id,
                  "origin": event.origin, "training_scope": event.training_scope,
                  "observation": observation}
        fingerprint = _digest(_canonical(record))
        with self._locked(scope) as owner:
            head = self._head(owner, scope)
            self._clean(owner, head)
            if identity in head["seen"]:
                if head["seen"][identity] != fingerprint:
                    raise MemoryCompatibilityError("Event ID already records other content or provenance")
                return {**self._status(head), "idempotent": True}
            if len(head["pending"]) >= self.fast_capacity:
                raise MemoryCapacityError("W_fast is full; pending memories are retained")
            fast = encode_fast(observation)
            self._fast._validate(fast)
            if len(next(iter(fast.values()))) != 1:
                raise MemoryCompatibilityError("Acquisition must encode exactly one fast event")
            weights = self._as_bytes(fast)
            # The head is written last. An ack is safe only after both dependencies
            # and their directory entries are durable.
            archive, folder = owner / "episodes", owner / "W_fast"
            for directory in (archive, folder):
                directory.mkdir(mode=0o700, exist_ok=True)
                self._mem._owned(directory)
            write_json(archive / (identity + ".json"), self._mem._signed(record))
            atomic_write(folder / (identity + ".safetensors"), lambda f: f.write(weights))
            _sync_dir(owner)
            head["seen"][identity] = fingerprint
            head["pending"].append({"id": identity, "sha256": _digest(weights)})
            head["fast_revision"] += 1
            self._commit_head(owner, head)
            return {**self._status(head), "idempotent": False}

    def _long_bank(self, owner, scope, version, expected_hash=None):
        if version is None:
            return self._empty(self._empty_mem), []
        path = owner / "W_mem" / self._mem._version(version)
        self._mem._owned(path)
        ref = self._mem._read_signed(path / "manifest.json")
        if ref["scope"] != scope or ref["owner_uid"] != os.getuid():
            raise MemoryAccessError("Foreign consolidated memory")
        if (ref["schema"] != "alice.memory-lifecycle.mem.v1" or ref["abi"] != self.abi
                or ref["version"] != version or not ref["validated"]):
            raise MemoryCompatibilityError("Incompatible consolidated memory")
        weights = path / "weights.safetensors"
        self._mem._owned(weights)
        if (expected_hash is not None and expected_hash != ref["weights_sha256"]
                or file_sha(weights) != ref["weights_sha256"]):
            raise MemoryCompatibilityError("Consolidated memory checksum differs")
        bank = load_file(str(weights))
        self._mem._validate(bank)
        return bank, ref["events"]

    def _fast_bank(self, owner, pending):
        if not pending:
            return self._empty(self._empty_fast)
        rows = []
        for item in pending:
            p = owner / "W_fast" / (item["id"] + ".safetensors")
            self._mem._owned(p)
            if file_sha(p) != item["sha256"]:
                raise MemoryCompatibilityError("Fast memory checksum differs")
            bank = load_file(str(p))
            self._fast._validate(bank)
            rows.append(bank)
        return {k: torch.cat([r[k] for r in rows]) for k in self._empty_fast}

    def load(self, read_grant, source="combined"):
        scope = self._mem._grant_scope(read_grant, "read")
        if source not in ("combined", "fast", "mem"):
            raise ValueError("Unknown neural memory source")
        with self._locked(scope) as owner:
            head = self._head(owner, scope)
            mem = self._empty(self._empty_mem)
            if source != "fast":
                mem, _ = self._long_bank(owner, scope, head["version"], head["weights_sha256"])
            fast = self._empty(self._empty_fast)
            if source != "mem":
                fast = self._fast_bank(owner, head["pending"])
            version = head["version"]
            return LifecycleState(scope, version, mem, fast, self._read_proof(scope, version, mem, fast))

    def _read_proof(self, scope, version, mem, fast):
        fields = {"schema": "alice.memory-lifecycle.read.v1", "scope": scope, "abi": self.abi,
                  "version": version, "mem": _digest(self._as_bytes(mem)),
                  "fast": _digest(self._as_bytes(fast))}
        return self._mem._signed(fields)["signature"]

    def authorize_read(self, read_grant, state):
        scope = self._mem._grant_scope(read_grant, "read")
        if not isinstance(state, LifecycleState) or state.scope != scope:
            raise MemoryAccessError("In-memory lifecycle state belongs to another owner")
        if not hmac.compare_digest(state.proof, self._read_proof(scope, state.version, state.mem, state.fast)):
            raise MemoryAccessError("In-memory lifecycle state differs from its authorized snapshot")

    def recall(self, read_grant, question, generate, *, source="combined"):
        state = self.load(read_grant, source)
        self.authorize_read(read_grant, state)
        return generate(state.mem, state.fast, question)

    def _observations(self, owner, head, ids):
        records = []
        for identity in ids:
            record = self._mem._read_signed(owner / "episodes" / (identity + ".json"))
            if (record["scope"] != head["scope"]
                    or _digest(_canonical(record)) != head["seen"][identity]):
                raise MemoryAccessError("Archived episode differs from its confirmed provenance")
            records.append(record["observation"])
        return records

    def consolidate(self, write_grant, publish_grant, train, validate, *, failpoint=None):
        """Fit only a W_mem candidate. Independent appenders can acquire during training.

        validate receives the reloaded candidate and confirmed chronological notices.
        It must generate and score the candidate before returning a JSON receipt with
        passed=True. An exception or a rejected receipt leaves pending rows reachable.
        """
        scope = self._mem._grant_scope(write_grant, "write")
        if self._mem._grant_scope(publish_grant, "publish") != scope:
            raise MemoryAccessError("Consolidation grants belong to different owners")
        checkpoint = failpoint or (lambda name: None)
        with self._locked(scope) as owner:
            head = self._head(owner, scope)
            self._clean(owner, head)
            initial = self._status(head)
            pending = [entry["id"] for entry in head["pending"]]
            if not pending:
                return {**initial, "passed": True, "changed": False, "consolidated": 0,
                        "evaluation": None}
            parent, previous = self._long_bank(owner, scope, head["version"], head["weights_sha256"])
            events = previous + pending
            texts = self._observations(owner, head, events)
            revision = head["mem_revision"]
        candidate = train({k: t.clone() for k, t in parent.items()}, texts[len(previous):])
        self._mem._validate(candidate)
        if (len(next(iter(candidate.values()))) != len(events)
                or any(not torch.equal(candidate[k][:len(previous)].cpu(), parent[k]) for k in parent)):
            raise MemoryCompatibilityError("Candidate changed prior events or lost pending events")
        # An unlinked staging file is reclaimed by the kernel even on SIGKILL.
        weights = self._as_bytes(candidate)
        digest = _digest(weights)
        with tempfile.TemporaryFile(dir=owner) as staged:
            staged.write(weights)
            staged.flush()
            os.fsync(staged.fileno())
            checkpoint("candidate_staged")
            staged.seek(0)
            serialized = staged.read()
        if _digest(serialized) != digest:
            raise MemoryCompatibilityError("Staged candidate checksum differs")
        evaluation = validate(load(serialized), list(texts))
        if not isinstance(evaluation, dict) or type(evaluation.get("passed")) is not bool:
            raise MemoryCompatibilityError("Validator must return an explicit pass/fail receipt")
        evidence = _canonical(evaluation)
        if not evaluation["passed"]:
            return {**initial, "passed": False, "changed": False, "consolidated": 0,
                    "evaluation": evaluation}
        checkpoint("validated")
        version = "v-" + _digest(_canonical([scope, self.abi, initial["version"], events, digest]))
        ref = {"schema": "alice.memory-lifecycle.mem.v1", "version": version, "scope": scope,
               "owner_uid": os.getuid(), "parent": initial["version"], "events": events,
               "abi": self.abi, "weights_sha256": digest, "validated": True,
               "evidence_sha256": _digest(evidence)}
        with self._locked(scope) as owner:
            head = self._head(owner, scope)
            if (head["mem_revision"] != revision
                    or [e["id"] for e in head["pending"][:len(pending)]] != pending):
                raise MemoryCompatibilityError("Candidate was validated against a stale memory revision")
            directory = owner / "W_mem"
            directory.mkdir(exist_ok=True, mode=0o700)
            self._mem._owned(directory)
            path = directory / version
            path.mkdir(exist_ok=True, mode=0o700)
            self._mem._owned(path)
            # A version first becomes restorable once the head acknowledges it.
            # Replay can finish an unpublished directory left by process termination.
            atomic_write(path / "weights.safetensors", lambda f: f.write(weights))
            atomic_write(path / "evaluation.json", lambda f: f.write(evidence))
            write_json(path / "manifest.json", self._mem._signed(ref))
            _sync_dir(directory)
            _sync_dir(owner)
            if file_sha(path / "weights.safetensors") != digest:
                raise MemoryCompatibilityError("Final weights differ from the validated candidate")
            head.update(version=version, weights_sha256=digest, pending=head["pending"][len(pending):],
                        cleanup=pending, mem_revision=revision + 1, fast_revision=head["fast_revision"] + 1)
            head.setdefault("versions", []).append(version)
            self._commit_head(owner, head)
            checkpoint("published")
            self._clean(owner, head)
            checkpoint("cleaned")
            return {**self._status(head), "passed": True, "changed": True,
                    "consolidated": len(pending), "evaluation": evaluation}

    def rollback(self, publish_grant, version, *, expected_active):
        scope = self._mem._grant_scope(publish_grant, "publish")
        version = self._mem._version(version)
        with self._locked(scope) as owner:
            head = self._head(owner, scope)
            self._clean(owner, head)
            if head["version"] != expected_active or version not in head.get("versions", []):
                raise MemoryCompatibilityError("Restore requires the active revision and a published target")
            self._long_bank(owner, scope, version)
            path = owner / "W_mem" / version
            ref = self._mem._read_signed(path / "manifest.json")
            if file_sha(path / "evaluation.json") != ref["evidence_sha256"]:
                raise MemoryCompatibilityError("Validated receipt checksum differs")
            head.update(version=version, weights_sha256=ref["weights_sha256"],
                        mem_revision=head["mem_revision"] + 1)
            self._commit_head(owner, head)
            return self._status(head)
