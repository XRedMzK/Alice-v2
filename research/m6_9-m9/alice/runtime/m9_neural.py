"""Owner-bound neural operations for the M9 executive. M8 owns the tensor format and commits."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import fcntl
import hashlib
import hmac
import json
from pathlib import Path
from threading import Lock
import time
from weakref import WeakValueDictionary

import torch

from alice.memory.m8_store import LifecycleStore, _canonical, confirm_observation
from alice.memory.neural import MemoryAuthority, MemoryCompatibilityError
from alice.runtime.m9_scene_host import device_lock_fd, model_load_slot
from alice.runtime.session import LocalSession


_M8_REGISTRATION = "a9bbccf99b19e4ab3884e66ff9962e0c38377ed94c5cc374c0ef359efa7813fb"
ROOT = Path(__file__).resolve().parents[2]
MAX_DIALOGUE_TOKENS = 2048
_loaded = WeakValueDictionary()
_load_lock = Lock()


class InputLimit(ValueError):
    """A permanent, turn-local admission failure."""


def verify_baseline():
    registration = (ROOT / "experiments/m8/qualification-v1/registration.json").read_bytes()
    if hashlib.sha256(registration).hexdigest() != _M8_REGISTRATION:
        raise MemoryCompatibilityError("Unrecognized M8 qualification receipt")
    for name, expected in json.loads(registration)["sources"].items():
        if name.endswith(".py"):
            with (ROOT / name).open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise MemoryCompatibilityError(f"Qualified M8 source differs: {name}")


@contextmanager
def _device_slot(checkpoint=None):
    """Serialize bounded M9 GPU operations, including across local CLI processes."""
    with device_lock_fd('gpu') as fd:
        if checkpoint is None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        else:
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    checkpoint("gpu_wait")
                    time.sleep(0.05)
        yield


def _runtime_slot(runtime, checkpoint=None):
    if torch.device(runtime.core.device).type == "cuda":
        return _device_slot(checkpoint)
    return nullcontext()


def open_runtime(seed):
    """Share a frozen runtime among hosted owners of the same Bridge in one process."""
    with _load_lock:
        runtime = _loaded.get(seed)
        if runtime is None:
            with model_load_slot(), _device_slot():
                verify_baseline()
                from training.m8_runtime import load_runtime

                runtime = load_runtime(seed)
            _loaded[seed] = runtime
        return runtime


@dataclass
class _SleepWork:
    """Private volatile scratch. No reference to this object enters foreground recall.

    At most one transaction keeps up to fast_capacity finished CPU rows and up to
    one actual generation receipt per candidate horizon, O(number of candidate
    events), with each output bounded by the frozen generation configuration.
    """
    snapshot: tuple
    rows: list = field(default_factory=list)
    candidate: tuple | None = None
    reads: dict = field(default_factory=dict)


def _history_digest(observations):
    material = json.dumps(observations, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(material).digest()


class _ValidationReads:
    """The qualified validator sees the same generator with an interruptible GPU lease."""
    def __init__(self, runtime, checkpoint, reads):
        self.core = runtime.core
        self.runtime = runtime
        self.checkpoint = checkpoint
        self.reads = reads

    def generate(self, mem, fast, question):
        key = (len(mem["domains"]), question)
        if key in self.reads:
            return self.reads[key]
        with _runtime_slot(self.runtime, self.checkpoint):
            self.checkpoint("before_validation_read")
            result = self.runtime.generate(mem, fast, question)
        self.reads[key] = result
        self.checkpoint("after_validation_read")
        return result


class NeuralBackend:
    def __init__(self, root, seed=7201, *, runtime=None, authority=None, session=None, fast_capacity=32):
        self.runtime = open_runtime(seed) if runtime is None else runtime
        self.abi = self.runtime.abi
        if authority is None:
            authority = MemoryAuthority(LocalSession.create())
        if session is None:
            session = authority.local_session
        self.owner_scope = session.user_scope
        self.read, self.write, self.publish = (
            authority.grant(session, self.owner_scope, op) for op in ("read", "write", "publish")
        )
        self.store = LifecycleStore(root, authority, self.abi, mem_layout=self.runtime.empty_mem(),
                                    fast_layout=self.runtime.empty_fast(), fast_capacity=fast_capacity)
        self._sleep_lock = Lock()
        self._assessor = None
        self._observer = None
        self._work = None
        # M8 normally replays acknowledged physical cleanup on the next write. Cold
        # dialogue may remain read-only, so reconcile the signed head on startup.
        scope = self.store._mem._grant_scope(self.write, "write")
        with self.store._locked(scope) as owner:
            self.store._clean(owner, self.store._head(owner, scope))

    def status(self):
        return self.store.status(self.read)

    def can_encode(self, value):
        # The qualified notice grammar strips surrounding whitespace from values.
        if not value or value != value.strip() or "\n" in value:
            return False
        tokenizer = self.runtime.core.tokenizer
        ids = tokenizer.encode(value, add_special_tokens=False)
        # The frozen reader renders these IDs through its native tokenizer.
        return (0 < len(ids) <= self.runtime.config["max_event_tokens"]
                and not any(token in tokenizer.all_special_ids for token in ids)
                and tokenizer.decode(ids, skip_special_tokens=True) == value)

    def observation(self, text):
        if self._assessor is None:
            from alice.runtime.m9_dense_acquisition import DenseAcquirer
            from alice.runtime.m9_scene_host import SceneHost
            from alice.runtime.m9_semantic import eligible
            from alice.runtime.m9_semantic_device import ObservationDevice

            if not eligible(text):
                return None
            device = ObservationDevice.from_runtime(self.runtime)
            self._observer = SceneHost()
            self._assessor = DenseAcquirer(self._observer, device)
        return self._assessor.classify(text)

    def close(self):
        if self._observer is not None:
            self._observer.close()

    def admit(self, text):
        tokenizer = self.runtime.core.tokenizer
        prompt = tokenizer.apply_chat_template(
            [{"role": "system", "content": self.runtime.system_prompt}, {"role": "user", "content": text}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if len(tokenizer.encode(prompt, add_special_tokens=False)) > MAX_DIALOGUE_TOKENS:
            raise InputLimit(f"Turn and chat template exceed {MAX_DIALOGUE_TOKENS} input tokens")

    def can_consolidate(self):
        device = torch.device(self.runtime.core.device)
        if device.type == "cpu":
            return True
        return torch.cuda.device_count() == 1 and torch.cuda.mem_get_info(device)[0] >= 1024**3

    def acquire(self, event_id, canonical, source_id=None):
        event = confirm_observation(self.store.authority, self.write, event_id=event_id,
                                    observation=canonical, source_id=source_id or event_id,
                                    origin="host_verified_dialogue")

        def encode(observation):
            with _runtime_slot(self.runtime):
                return self.runtime.encode_fast(observation)

        return self.store.acquire(self.write, event, canonical, encode)

    def already_acquired(self, event_id, source_id):
        """A committed turn can finish its reply after a crash without running its classifier again."""
        scope = self.store._mem._grant_scope(self.write, "write")
        identity = hashlib.sha256(event_id.encode()).hexdigest()
        with self.store._locked(scope) as owner:
            expected = self.store._head(owner, scope)["seen"].get(identity)
            if expected is None:
                return False
            receipt = self.store._mem._read_signed(owner / "episodes" / (identity + ".json"))
            fields = ("scope", "principal_id", "event_id", "source_id", "origin", "training_scope")
            if (hashlib.sha256(_canonical(receipt)).hexdigest() != expected
                    or tuple(receipt.get(key) for key in fields) !=
                    (scope, self.write.principal_id, event_id, source_id, "host_verified_dialogue", "owner_only")):
                raise MemoryCompatibilityError("Committed event differs from this owner or delivered turn")
            return True

    def prepare_write(self, event_id, source_id, canonical):
        """Authenticate the verified notice if W_fast is busy or the process exits before writing."""
        scope = self.store._mem._grant_scope(self.write, "write")
        payload = {"schema": "alice.m9.pending-write.v1", "scope": scope, "abi": self.abi,
                   "event_id": event_id, "source_id": source_id, "canonical": canonical}
        return self.store._mem._signed(payload)

    def restore_write(self, event_id, source_id, ticket):
        if not isinstance(ticket, dict) or not isinstance(ticket.get("canonical"), str):
            raise MemoryCompatibilityError("Invalid pending acquisition")
        expected = self.prepare_write(event_id, source_id, ticket["canonical"])
        if not hmac.compare_digest(_canonical(expected), _canonical(ticket)):
            raise MemoryCompatibilityError("Pending acquisition differs from its signed owner, source or content")
        return ticket["canonical"]

    def generate(self, text, history=()):
        """History is an in-memory snapshot supplied only by the active context manager."""
        def generate(mem, fast, question):
            with _runtime_slot(self.runtime), self.runtime.core._execution_lock:
                if history:
                    domain, _ = self.runtime.bridge.reader.classify(self.runtime.core, question)
                    if domain is None:
                        return self._ordinary_dialogue(question, history)
                result = self.runtime.generate(mem, fast, question)
                return {**result, "input_mode": "single_turn", "history_turns": 0}

        return self.store.recall(self.read, text, generate)

    @torch.no_grad()
    def _ordinary_dialogue(self, question, history):
        from transformers import GenerationConfig

        core = self.runtime.core
        system = {"role": "system", "content": self.runtime.system_prompt}
        current = {"role": "user", "content": question}
        prior = []
        for turn in history:
            if turn["role"] not in ("assistant", "user") or not isinstance(turn["content"], str):
                raise ValueError("Invalid active dialogue turn")
            prior.append({"role": turn["role"], "content": turn["content"]})

        while True:
            prompt = core.tokenizer.apply_chat_template(
                [system, *prior, current], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            encoded = core.tokenizer(prompt, add_special_tokens=False, return_tensors="pt",
                                     return_attention_mask=True).to(core.device)
            if encoded["input_ids"].shape[1] <= MAX_DIALOGUE_TOKENS:
                break
            if not prior:
                raise ValueError("User turn exceeds the dialogue token budget")
            prior.pop(0)
            while prior and prior[0]["role"] == "assistant":
                prior.pop(0)

        config = GenerationConfig(**self.runtime.config["generation"])
        output = core.model.generate(**encoded, generation_config=config)
        inputs = encoded["input_ids"][0].tolist()
        ids = output[0, len(inputs):].tolist()
        return {"input_ids": inputs, "generated_ids": ids,
                "text": core.tokenizer.decode(ids, skip_special_tokens=True),
                "raw_text": core.tokenizer.decode(ids, skip_special_tokens=False),
                "domain": None, "operation": "ordinary", "selected_slots": [],
                "input_mode": "active_dialogue" if prior else "single_turn",
                "history_turns": len(prior)}

    def consolidate(self, checkpoint):
        with self._sleep_lock:
            return self._consolidate(checkpoint)

    def _consolidate(self, checkpoint):
        from training.m8_runtime import LifecycleRuntime

        rt = self.runtime
        interrupted = False

        def check(stage):
            nonlocal interrupted
            try:
                checkpoint(stage)
            except Exception:
                interrupted = True
                raise

        def train(parent, observations):
            # The qualified fitter constructs each new row from one observation.
            # The signed head and actual parent/ordered notices bind retries even
            # if another process appends between status and the M8 snapshot.
            snapshot = (self.owner_scope, self.abi, initial["version"], initial["fast_revision"],
                        hashlib.sha256(self.store._as_bytes(parent)).digest(), _history_digest(observations))
            if self._work is None or self._work.snapshot != snapshot:
                self._work = _SleepWork(snapshot)
            fitted = self._work.rows
            rows = [parent]
            for i, observation in enumerate(observations):
                if i < len(fitted):
                    rows.append(fitted[i])
                    continue
                with _runtime_slot(rt, check):
                    check("before_fit")
                    row = rt.consolidate(rt.empty_mem(), [observation])
                if len(fitted) < self.store.fast_capacity:
                    fitted.append(row)
                rows.append(row)
                check("after_fit")
            return {key: torch.cat([row[key] for row in rows]) for key in parent}

        def validate(reloaded, observations):
            # The staged file was synced, re-read, checked and deserialized by M8.
            # A different byte, observation or horizon must never reuse an output.
            key = (hashlib.sha256(self.store._as_bytes(reloaded)).digest(), _history_digest(observations))
            if self._work.candidate != key:
                self._work.candidate = key
                self._work.reads.clear()
            reads = _ValidationReads(rt, check, self._work.reads)
            # On resume M8 scores every genuine output again, including cached
            # reads. A cached model prediction alone never counts as validation.
            return LifecycleRuntime.validate(reads, reloaded, observations)

        def boundary(stage):
            # After this last safe point M8 runs the short atomic publish and
            # cleanup section to completion, even if a user arrives meanwhile.
            if stage in ("candidate_staged", "validated"):
                check(stage)

        try:
            check("before_snapshot")
            initial = self.status()
            return self.store.consolidate(self.write, self.publish, train, validate, failpoint=boundary)
        finally:
            if not interrupted:
                self._work = None
