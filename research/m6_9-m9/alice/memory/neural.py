"""Owner-scoped neural association banks and a trusted local artifact boundary.

W_mem is a trainable key/value parameter bank. W_fast is a separately versioned
event-updated tensor bank. Reads are cosine-softmax tensor operations; key IDs
only locate a slot for a confirmed write and never participate in recall.

The authority is part of the trusted host, not an authentication protocol for
remote clients. Its verified-session entry point must be called by a server
that has already authenticated the principal. The CLI uses the current OS UID.
Same-UID arbitrary Python code is inside this local trust boundary.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import tempfile

import torch
from torch import nn
from torch.nn import functional as F

from alice.runtime.session import LocalSession
from training.checkpoint import atomic_write, write_json


class MemoryAccessError(ValueError):
    pass


class MemoryCompatibilityError(ValueError):
    pass


class MemoryCapacityError(ValueError):
    pass


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def _sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class MemoryABI:
    core_arch_hash: str
    core_weights_sha256: str
    tokenizer_hash: str
    semantic_hash: str
    dim: int = 256
    schema: str = "alice.neural-association.v1"
    hook_schema: str = "block-attnres-delta-source.v2"
    layers: tuple[int, ...] = (4, 10)

    def __post_init__(self):
        if any(not _hex(value) for value in (self.core_arch_hash, self.core_weights_sha256,
                                           self.tokenizer_hash, self.semantic_hash)):
            raise MemoryCompatibilityError("Memory ABI requires four pinned SHA256 hashes")
        if type(self.dim) is not int or self.dim < 1 or self.layers != (4, 10):
            raise MemoryCompatibilityError("Invalid memory shape/hook ABI")
        if self.schema != "alice.neural-association.v1" or self.hook_schema != "block-attnres-delta-source.v2":
            raise MemoryCompatibilityError("Unsupported memory ABI")

    def manifest(self):
        result = asdict(self)
        result["layers"] = list(self.layers)
        return result


@dataclass(frozen=True)
class MemorySession:
    principal_id: str
    session_id: str
    administrator: bool
    _proof: str

    @property
    def user_scope(self):
        return "user/" + self.principal_id


@dataclass(frozen=True)
class MemoryGrant:
    principal_id: str
    session_id: str
    scope: str
    operation: str
    _proof: str


@dataclass(frozen=True)
class VerifiedEvent:
    event_id: str
    key_id: str
    scope: str
    principal_id: str
    source_id: str
    origin: str
    training_scope: str
    _proof: str


class MemoryAuthority:
    """Host-issued capabilities; model text cannot create sessions or grants."""
    def __init__(self, local_session: LocalSession):
        if (not isinstance(local_session, LocalSession) or local_session.uid != os.getuid()
                or local_session.principal_id != f"local:uid:{os.getuid()}"
                or local_session.authentication != "local_os_uid" or not local_session.session_id):
            raise MemoryAccessError("Memory authority requires an authenticated local OS session")
        self.uid = os.getuid()
        self._key = secrets.token_bytes(32)
        self.local_session = self._session(local_session.principal_id, local_session.session_id, False)

    def _sign(self, kind, fields):
        if os.getuid() != self.uid:
            raise MemoryAccessError("Authority OS owner changed")
        return hmac.new(self._key, kind.encode() + b":" + _canonical(fields), hashlib.sha256).hexdigest()

    def _session(self, principal, session, admin):
        return MemorySession(principal, session, admin, self._sign("session", [principal, session, admin]))

    def issue_verified_session(self, principal_id: str, *, administrator=False):
        """Trusted authentication-adapter API, never called with model arguments.

        Synthetic multi-owner evaluation uses this seam. This method does not
        authenticate a remote user and must not be exposed as a chat command.
        """
        if (not isinstance(principal_id, str) or not principal_id or len(principal_id) > 256
                or any(ord(c) < 32 for c in principal_id) or type(administrator) is not bool):
            raise MemoryAccessError("Invalid verified principal")
        return self._session(principal_id, secrets.token_hex(16), administrator)

    def operator_session(self):
        """Explicit local operator capability, not a privilege inferred from text."""
        return self._session(self.local_session.principal_id, secrets.token_hex(16), True)

    def grant(self, session: MemorySession, scope: str, operation="read"):
        if not isinstance(session, MemorySession):
            raise MemoryAccessError("Missing trusted memory session")
        expected = self._sign("session", [session.principal_id, session.session_id, session.administrator])
        if not hmac.compare_digest(session._proof, expected):
            raise MemoryAccessError("Untrusted memory session")
        if operation not in ("read", "write", "publish"):
            raise MemoryAccessError("Unknown memory operation")
        if scope not in ("agent", "public", session.user_scope):
            raise MemoryAccessError("Foreign owner memory is not authorized")
        if operation != "read" and scope in ("agent", "public") and not session.administrator:
            raise MemoryAccessError("Shared memory writes require the trusted operator")
        fields = [session.principal_id, session.session_id, scope, operation]
        return MemoryGrant(*fields, self._sign("grant", fields))

    def verify_grant(self, grant: MemoryGrant, operation: str, scope: str | None = None,
                     *, principal_id: str | None = None):
        if not isinstance(grant, MemoryGrant):
            raise MemoryAccessError("Memory access requires a trusted grant")
        fields = [grant.principal_id, grant.session_id, grant.scope, grant.operation]
        if (grant.operation != operation or (scope is not None and scope != grant.scope)
                or (principal_id is not None and principal_id != grant.principal_id)
                or not hmac.compare_digest(grant._proof, self._sign("grant", fields))):
            raise MemoryAccessError("Memory grant operation/scope/proof differs")
        return grant.scope

    def confirm_event(self, grant: MemoryGrant, *, event_id: str, key_id: str,
                      source_id: str, origin="synthetic_verified", training_scope="owner_only"):
        self.verify_grant(grant, "write")
        for value in (event_id, key_id, source_id, origin):
            if not isinstance(value, str) or not value or len(value) > 512:
                raise MemoryAccessError("Verified event provenance is incomplete")
        required = "owner_only" if grant.scope.startswith("user/") else grant.scope
        if training_scope != required:
            raise MemoryAccessError("Private data cannot be promoted into shared training scope")
        fields = [event_id, key_id, grant.scope, grant.principal_id, source_id, origin, training_scope]
        return VerifiedEvent(*fields, self._sign("event", fields))

    def verify_event(self, event: VerifiedEvent, scope):
        if not isinstance(event, VerifiedEvent):
            raise MemoryAccessError("Fast updates require a confirmed event")
        fields = [event.event_id, event.key_id, event.scope, event.principal_id,
                  event.source_id, event.origin, event.training_scope]
        if event.scope != scope or not hmac.compare_digest(event._proof, self._sign("event", fields)):
            raise MemoryAccessError("Untrusted or foreign verified event")


def _shape(capacity, dim, temperature):
    if type(capacity) is not int or type(dim) is not int or capacity < 1 or dim < 1:
        raise ValueError("Memory capacity/dimension must be positive integers")
    if not isinstance(temperature, (int, float)) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Memory attention scale must be positive and finite")


def _read(query, keys, values, active, temperature):
    if (not isinstance(query, torch.Tensor) or query.ndim != 3 or query.shape[-1] != keys.shape[-1]
            or not query.is_floating_point() or query.device != keys.device or not bool(torch.isfinite(query).all())):
        raise MemoryCompatibilityError("Memory query must be finite floating [B,T,D] on bank device")
    if not bool(active.any()):
        return query * 0
    # Semantic geometry is frozen FP32. An outer Core BF16-autocast region must
    # not quantize near-identical cosine scores or exact-key confidence gates.
    with torch.autocast(device_type=query.device.type, enabled=False):
        logits = F.normalize(query.float(), dim=-1) @ F.normalize(keys.float(), dim=-1).T
        logits = (logits * temperature).masked_fill(~active, float("-inf"))
        weights = torch.softmax(logits, dim=-1)
        return (weights @ values.float()).to(query.dtype)


def _confidence(query, keys, active):
    if (not isinstance(query, torch.Tensor) or query.ndim != 3 or query.shape[-1] != keys.shape[-1]
            or not query.is_floating_point() or query.device != keys.device or not bool(torch.isfinite(query).all())):
        raise MemoryCompatibilityError("Memory query must be finite floating [B,T,D] on bank device")
    if not bool(active.any()):
        return torch.zeros(query.shape[:-1], dtype=query.dtype, device=query.device)
    with torch.autocast(device_type=query.device.type, enabled=False):
        cosine = F.normalize(query.float(), dim=-1) @ F.normalize(keys.float(), dim=-1).T
        return cosine.masked_fill(~active, float("-inf")).amax(dim=-1).to(query.dtype)


class AssociativeBank(nn.Module):
    """Minimal W_mem: 2*capacity*dim independent trainable coefficients."""
    component = "W_mem"

    def __init__(self, capacity=64, dim=256, seed=42, temperature=32.0, *, scope=None):
        super().__init__()
        _shape(capacity, dim, temperature)
        self.capacity, self.dim, self.temperature = capacity, dim, float(temperature)
        self.scope = scope
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.keys = nn.Parameter(F.normalize(torch.randn(capacity, dim, generator=generator), dim=-1))
        self.values = nn.Parameter(torch.zeros(capacity, dim))
        self.register_buffer("active", torch.zeros(capacity, dtype=torch.bool))

    def activate(self, count):
        """Trusted preparation allocates slots; ordinary reads never mutate them."""
        if type(count) is not int or not 0 <= count <= self.capacity:
            raise MemoryCapacityError("W_mem allocation exceeds fixed capacity")
        self.active[:count] = True

    def forward(self, query):
        return _read(query, self.keys, self.values, self.active, self.temperature)

    def slots(self, query):
        return self(query).unsqueeze(-2)

    def confidence(self, query):
        return _confidence(query, self.keys, self.active)


class FastMemory(nn.Module):
    """Bounded W_fast state; no optimizer and no implicit conversational writes."""
    component = "W_fast"

    def __init__(self, capacity=64, dim=256, temperature=32.0, *, authority=None, scope=None,
                 max_update_norm=2.0, value_norm_limit=1.0):
        super().__init__()
        _shape(capacity, dim, temperature)
        if not 0 < max_update_norm <= 2 or not 0 < value_norm_limit <= 1:
            raise ValueError("Fast update bounds exceed the declared unit-sphere policy")
        self.capacity, self.dim, self.temperature = capacity, dim, float(temperature)
        self.max_update_norm, self.value_norm_limit = float(max_update_norm), float(value_norm_limit)
        self.register_buffer("keys", torch.zeros(capacity, dim))
        self.register_buffer("values", torch.zeros(capacity, dim))
        self.register_buffer("active", torch.zeros(capacity, dtype=torch.bool))
        self.authority, self.scope = authority, scope
        self.key_ids, self.events, self.version = [], [], 0

    def forward(self, query):
        return _read(query, self.keys, self.values, self.active, self.temperature)

    def slots(self, query):
        return self(query).unsqueeze(-2)

    def confidence(self, query):
        return _confidence(query, self.keys, self.active)

    @torch.no_grad()
    def update(self, event: VerifiedEvent, key: torch.Tensor, value: torch.Tensor):
        if self.authority is None or self.scope is None:
            raise MemoryAccessError("Fast bank is not bound to a trusted owner authority")
        self.authority.verify_event(event, self.scope)
        for vector in (key, value):
            if (not isinstance(vector, torch.Tensor) or vector.shape != (self.dim,)
                    or not vector.is_floating_point() or not bool(torch.isfinite(vector).all())):
                raise MemoryCompatibilityError("Fast write requires finite semantic [D] vectors")
        if float(key.norm()) < 1e-8:
            raise MemoryCompatibilityError("Fast key must have nonzero semantic norm")
        key, value = key.detach().to(self.keys), value.detach().to(self.values)
        key = F.normalize(key, dim=-1)
        value = value * min(1.0, self.value_norm_limit / max(float(value.norm()), 1e-12))
        content = hashlib.sha256(key.cpu().numpy().tobytes() + value.cpu().numpy().tobytes()
                                 + event.key_id.encode()).hexdigest()
        old = next((item for item in self.events if item["event_id"] == event.event_id), None)
        if old is not None:
            if old["content_sha256"] != content:
                raise MemoryAccessError("A confirmed event ID cannot be reused for different content")
            return {"ok": True, "idempotent": True, "version": self.version}
        known = event.key_id in self.key_ids
        if known:
            slot = self.key_ids.index(event.key_id)
            if not torch.allclose(self.keys[slot], key, atol=1e-5, rtol=1e-5):
                raise MemoryCompatibilityError("Existing key changed semantic coordinates")
        else:
            if len(self.key_ids) >= self.capacity:
                raise MemoryCapacityError("W_fast is full; existing associations were retained")
            slot = len(self.key_ids)
        delta = value - self.values[slot]
        delta *= min(1.0, self.max_update_norm / max(float(delta.norm()), 1e-12))
        self.keys[slot].copy_(key)
        self.values[slot].add_(delta)
        self.active[slot] = True
        if not known:
            self.key_ids.append(event.key_id)
        self.version += 1
        self.events.append({"event_id": event.event_id, "key_id": event.key_id,
                            "scope": event.scope, "principal_id": event.principal_id,
                            "source_id": event.source_id, "origin": event.origin,
                            "training_scope": event.training_scope, "content_sha256": content,
                            "slot": slot, "delta_norm": float(delta.norm()), "version": self.version})
        return {"ok": True, "idempotent": False, "version": self.version,
                "delta_norm": float(delta.norm()), "slot": slot}


class MemoryStore:
    """Immutable physical versions plus explicit local-controller publication.

    Files are private to the OS owner and integrity authenticated locally. The
    evaluation receipt passed to publish is trusted controller input, never a
    model/tool argument. This is not a remote identity or evaluator service.
    """
    def __init__(self, root, authority: MemoryAuthority):
        self.root, self.authority = Path(root).resolve(), authority
        if not isinstance(authority, MemoryAuthority):
            raise MemoryAccessError("Memory store requires the trusted authority")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._owned(self.root)
        if self.root.stat().st_mode & 0o077:
            raise MemoryAccessError("Memory root must be private (mode 0700)")
        secret_path = self.root / ".controller.key"
        if not secret_path.exists():
            try:
                descriptor = os.open(secret_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(secrets.token_bytes(32)); handle.flush(); os.fsync(handle.fileno())
            except FileExistsError:
                pass
        self._owned(secret_path)
        if secret_path.stat().st_mode & 0o077:
            raise MemoryAccessError("Memory controller key must be private")
        self._key = secret_path.read_bytes()
        if len(self._key) != 32:
            raise MemoryAccessError("Invalid local memory controller key")

    @staticmethod
    def _owned(path):
        if path.is_symlink() or path.stat().st_uid != os.getuid():
            raise MemoryAccessError("Memory artifact must be owned by the local OS user")

    def _signed(self, value):
        return {**value, "signature": hmac.new(self._key, _canonical(value), hashlib.sha256).hexdigest()}

    def _read_signed(self, path):
        self._owned(path)
        value = json.loads(path.read_text())
        signature = value.pop("signature", None)
        expected = hmac.new(self._key, _canonical(value), hashlib.sha256).hexdigest()
        if not isinstance(signature, str) or not hmac.compare_digest(signature, expected):
            raise MemoryAccessError("Memory artifact manifest signature differs")
        return value

    def _directory(self, scope, component):
        if component not in ("W_mem", "W_fast"):
            raise MemoryCompatibilityError("Unknown independent memory component")
        identity = hashlib.sha256(scope.encode()).hexdigest()
        directory = self.root / identity / component
        if not directory.resolve().is_relative_to(self.root):
            raise MemoryAccessError("Memory path escaped its physical owner partition")
        return directory

    @staticmethod
    def _version(version):
        if not isinstance(version, str) or not version or len(version) > 80 or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for c in version) or version in (".", ".."):
            raise MemoryCompatibilityError("Invalid immutable memory version")
        return version

    def save(self, grant, module, abi: MemoryABI, version):
        scope = self.authority.verify_grant(grant, "write")
        if not isinstance(module, (AssociativeBank, FastMemory)) or module.dim != abi.dim:
            raise MemoryCompatibilityError("Memory component differs from semantic ABI")
        if module.scope is not None and module.scope != scope:
            raise MemoryAccessError("Memory state belongs to another owner; no private-to-shared copy")
        if isinstance(module, FastMemory) and module.scope is None:
            raise MemoryAccessError("Fast state has no bound owner")
        directory = self._directory(scope, module.component)
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        target = directory / self._version(version)
        if target.exists():
            raise MemoryCompatibilityError("Immutable memory version already exists")
        state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        if any(tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()) for tensor in state.values()):
            raise MemoryCompatibilityError("Nonfinite memory state")
        staging = Path(tempfile.mkdtemp(prefix=".staged-", dir=directory))
        try:
            weights = staging / "weights.pt"
            atomic_write(weights, lambda handle: torch.save(state, handle))
            metadata = {"format_version": 1, "component": module.component, "version": version,
                        "scope": scope, "owner_uid": os.getuid(), "abi": abi.manifest(),
                        "capacity": module.capacity, "dim": module.dim, "temperature": module.temperature,
                        "parameters": sum(p.numel() for p in module.parameters()), "weights_sha256": _sha(weights),
                        "tensors": {name: {"shape": list(t.shape), "dtype": str(t.dtype)} for name, t in state.items()}}
            if isinstance(module, FastMemory):
                metadata["fast"] = {"key_ids": module.key_ids, "events": module.events, "update_version": module.version,
                                    "max_update_norm": module.max_update_norm, "value_norm_limit": module.value_norm_limit}
            write_json(staging / "manifest.json", self._signed(metadata))
            os.rename(staging, target)
            descriptor = os.open(directory, os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            module.scope = scope
            return metadata
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def publish(self, grant, component, version, *, expected_weights_sha256, evaluation):
        """Trusted controller commits only a checksum-bound accepted receipt."""
        scope = self.authority.verify_grant(grant, "publish")
        directory = self._directory(scope, component)
        metadata = self._read_signed(directory / self._version(version) / "manifest.json")
        if (metadata.get("scope") != scope or metadata.get("component") != component
                or metadata.get("version") != version or metadata.get("owner_uid") != os.getuid()):
            raise MemoryAccessError("Candidate owner/component/version differs from publication request")
        weights = directory / version / "weights.pt"
        self._owned(weights)
        if weights.resolve().parent != (directory / version).resolve() or _sha(weights) != metadata["weights_sha256"]:
            raise MemoryCompatibilityError("Candidate tensors changed before publication")
        if (metadata["weights_sha256"] != expected_weights_sha256
                or not isinstance(evaluation, dict) or evaluation.get("passed") is not True
                or evaluation.get("weights_sha256") != expected_weights_sha256
                or not _hex(evaluation.get("evidence_sha256"))):
            raise MemoryAccessError("Candidate lacks an accepted checksum-bound evaluation receipt")
        alias = {"component": component, "scope": scope, "version": version,
                 "weights_sha256": expected_weights_sha256, "evaluation": evaluation,
                 "controller_principal": grant.principal_id}
        write_json(directory / "active.json", self._signed(alias))
        return alias

    def load(self, grant, component, abi: MemoryABI, version=None):
        # This is deliberately before any path resolution or tensor load.
        scope = self.authority.verify_grant(grant, "read")
        directory = self._directory(scope, component)
        alias = None
        if version is None:
            alias = self._read_signed(directory / "active.json")
            if alias.get("scope") != scope or alias.get("component") != component:
                raise MemoryAccessError("Active memory alias scope differs")
            version = alias["version"]
        target = directory / self._version(version)
        metadata = self._read_signed(target / "manifest.json")
        if metadata.get("scope") != scope or metadata.get("owner_uid") != os.getuid():
            raise MemoryAccessError("Memory artifact owner differs")
        if (metadata.get("component") != component or metadata.get("version") != version
                or metadata.get("abi") != abi.manifest()):
            raise MemoryCompatibilityError("Memory shape/version/semantic/core/tokenizer ABI differs")
        if alias and alias["weights_sha256"] != metadata["weights_sha256"]:
            raise MemoryCompatibilityError("Pinned active weights differ from immutable version")
        weights = target / "weights.pt"
        self._owned(weights)
        if weights.resolve().parent != target.resolve() or _sha(weights) != metadata["weights_sha256"]:
            raise MemoryCompatibilityError("Memory tensor checksum/path differs")
        if component == "W_mem":
            module = AssociativeBank(metadata["capacity"], metadata["dim"],
                                     temperature=metadata["temperature"], scope=scope)
        else:
            fast = metadata["fast"]
            module = FastMemory(metadata["capacity"], metadata["dim"], metadata["temperature"],
                                authority=self.authority, scope=scope, max_update_norm=fast["max_update_norm"],
                                value_norm_limit=fast["value_norm_limit"])
            module.key_ids = list(fast["key_ids"])
            module.events = list(fast["events"])
            module.version = fast["update_version"]
        state = torch.load(weights, map_location="cpu", weights_only=True)
        expected = module.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise MemoryCompatibilityError("Memory tensor names differ")
        for name, tensor in state.items():
            if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected[name].shape
                    or tensor.dtype != expected[name].dtype
                    or metadata["tensors"].get(name) != {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                    or (tensor.is_floating_point() and not bool(torch.isfinite(tensor).all()))):
                raise MemoryCompatibilityError("Memory tensor shape/dtype/finite manifest differs")
        module.load_state_dict(state, strict=True)
        if isinstance(module, FastMemory):
            count = len(module.key_ids)
            if (len(set(module.key_ids)) != count or count > module.capacity
                    or module.version != len(module.events)
                    or not bool(module.active[:count].all()) or bool(module.active[count:].any())):
                raise MemoryCompatibilityError("Fast event/slot metadata differs from tensor state")
        return module, metadata
