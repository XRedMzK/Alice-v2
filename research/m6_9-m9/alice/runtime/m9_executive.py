"""M9 owner-scoped runtime. A foreground arrival takes priority at a safe checkpoint."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
import math
import shutil
import sqlite3
import threading
import time
import uuid

from alice.memory.neural import MemoryAccessError, MemoryCapacityError, MemoryCompatibilityError
from alice.runtime.m9_context import DialogueJournal, digest, private_dir, verified_source
from alice.runtime.m9_neural import InputLimit


@dataclass(frozen=True)
class Policy:
    idle_seconds: float = 30
    sleep_seconds: float = 15
    sleep_budget: float = 180
    context_turns: int = 4
    queue_limit: int = 32
    minimum_free_bytes: int = 64 * 1024**2
    retry_seconds: float = 30

    def __post_init__(self):
        for seconds in (self.idle_seconds, self.sleep_seconds, self.sleep_budget, self.retry_seconds):
            if not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Runtime timers must be finite and positive")
        if type(self.context_turns) != int or not 0 <= self.context_turns <= 32:
            raise ValueError("Active context supports 0 to 32 complete turns")
        if type(self.queue_limit) != int or not 1 <= self.queue_limit <= 32 or self.minimum_free_bytes < 0:
            raise ValueError("Invalid queue or disk limit")


class SleepInterrupted(Exception):
    pass


class DeferredTurn(RuntimeError):
    """Accepted in the durable inbox; retry the same ID to receive the eventual reply."""


class Executive:
    def __init__(self, root, backend, policy=Policy()):
        self.root = private_dir(root)
        self.backend = backend
        self.policy = policy
        self.journal = DialogueJournal(self.root / "runtime-v1", backend.owner_scope, backend.abi)
        self.condition = threading.Condition()
        self.operation = threading.Lock()
        self.waiting = 0
        self._callers = 0
        self._deferred = {}
        self._recent = {}
        self._inbox_full = False
        self.closed = False
        self._shutdown_complete = False
        self.mode = "ACTIVE"
        self.transitions = deque(maxlen=256)
        self.background = deque(maxlen=128)
        self.checkpoint = None
        self.archive_error = None
        self.last_input = time.monotonic()
        self.eligible = self.last_input
        self.worker = threading.Thread(target=self._schedule, name="alice-executive", daemon=True)
        self.worker.start()

    def _transition(self, mode, reason):
        if self.mode != mode:
            self.transitions.append({"from": self.mode, "to": mode, "reason": reason,
                                     "at": time.monotonic()})
            self.mode = mode
            self.condition.notify_all()

    def _prune(self):
        try:
            self.journal.prune(self.policy.context_turns)
            if self.archive_error:
                with self.condition:
                    self._inbox_full = False
            self.archive_error = None
        except (sqlite3.Error, OSError, ValueError) as exc:
            self.archive_error = str(exc)

    def _acquire_turn(self, turn):
        committed = getattr(self.backend, "already_acquired", None)
        if committed is not None and committed(turn["id"], turn["digest"]):
            if turn["no_write"] is not None:
                raise MemoryCompatibilityError("Pending no-write decision conflicts with signed acquisition")
            return True, "acquired"
        if turn["no_write"] is not None:
            if turn["write_intent"] is not None or turn["no_write"] not in ("no_observation", "value_exceeds_memory_capacity"):
                raise MemoryCompatibilityError("Unknown decision in pending dialogue")
            return False, turn["no_write"]
        if turn["write_intent"] is not None:
            try:
                ticket = json.loads(turn["write_intent"])
            except (ValueError, TypeError) as exc:
                raise MemoryCompatibilityError("Invalid serialized pending acquisition") from exc
            canonical = self.backend.restore_write(turn["id"], turn["digest"], ticket)
        else:
            observation = self.backend.observation(turn["body"])
            if observation is None or not self.backend.can_encode(observation.value):
                reason = "no_observation" if observation is None else "value_exceeds_memory_capacity"
                self.journal.record_no_write(turn["id"], turn["digest"], reason)
                return False, reason
            canonical = observation.canonical
            prepare = getattr(self.backend, "prepare_write", None)
            if prepare is not None:
                self.journal.prepare_write(turn["id"], turn["digest"], prepare(turn["id"], turn["digest"], canonical))
        try:
            self.backend.acquire(turn["id"], canonical, turn["digest"])
        except MemoryCapacityError as exc:
            raise DeferredTurn(f"Event {turn['id']} is queued until W_fast has space") from exc
        return True, "acquired"

    def _drain(self, target=None):
        for turn in self.journal.pending():
            if target is None:
                with self.condition:
                    if self.waiting or self.closed:
                        return
            try:
                self.backend.admit(verified_source(turn))
            except InputLimit as exc:
                # A pre-upgrade inbox can contain an input that cannot fit even by itself.
                # Preserve its ID and source and finish the delivery with an explicit error.
                self._complete(turn["id"], {"event_id": turn["id"], "error": "input_limit",
                                            "detail": str(exc), "acquired": False})
                self._prune()
                if turn["id"] == target:
                    break
                continue
            acquired, decision = self._acquire_turn(turn)
            generation = self.backend.generate(turn["body"], history=self.journal.history(self.policy.context_turns))
            reply = {**generation, "event_id": turn["id"], "acquired": acquired, "decision": decision}
            self._complete(turn["id"], reply)
            self._prune()
            if turn["id"] == target:
                break

    def _complete(self, event_id, reply):
        self.journal.complete(event_id, reply)
        with self.condition:
            self._deferred.pop(event_id, None)
            self._inbox_full = False

    def _remember(self, event_id, fingerprint):
        # Only a recent ID/digest classifies an exact retransmission as passive.
        # The journal still verifies the source and supplies the response.
        with self.condition:
            self._recent.pop(event_id, None)
            self._recent[event_id] = fingerprint
            if len(self._recent) > self.policy.queue_limit:
                self._recent.pop(next(iter(self._recent)))

    def chat(self, text, event_id=None):
        if not isinstance(text, str) or not text.strip() or len(text.encode()) > 2048:
            raise ValueError("A dialogue turn must contain 1 to 2048 UTF-8 bytes")
        event_id = str(uuid.uuid4()) if event_id is None else event_id
        if (not isinstance(event_id, str) or not 1 <= len(event_id) <= 256
                or not event_id.isprintable()):
            raise ValueError("Invalid source event ID")
        fingerprint = digest(text)
        with self.condition:
            if self.closed:
                raise RuntimeError("Executive has closed")
            if event_id in self._deferred:
                # Redelivery of the same accepted, capacity-blocked turn must
                # leave the scheduler free to publish the weights it waits for.
                if fingerprint != self._deferred[event_id]:
                    raise MemoryCompatibilityError("Event ID reused with different user text")
                raise DeferredTurn(f"Event {event_id} is queued until W_fast has space")
            if self._callers >= self.policy.queue_limit:
                raise MemoryCapacityError("Foreground request queue is full")
            recent = self._recent.get(event_id) == fingerprint
            passive = recent or self._inbox_full
            self._callers += 1
            if not passive:
                self.waiting += 1
            self.condition.notify_all()
        activity = False
        try:
            with self.operation:
                if self.archive_error:
                    self._prune()
                try:
                    self.journal.enqueue(event_id, text, self.policy.queue_limit,
                                         self.policy.context_turns + self.policy.queue_limit, admit=self.backend.admit)
                except MemoryCapacityError:
                    with self.condition:
                        self._inbox_full = True
                    raise
                self._remember(event_id, fingerprint)
                reply = self.journal.result(event_id)
                if reply is None:
                    if not recent:
                        # The inbox may have regained room for a previously
                        # refused delivery. It is a new user event on admission.
                        with self.condition:
                            if passive:
                                self.waiting += 1
                                passive = False
                            activity = True
                            self._transition("ACTIVE", "user")
                    try:
                        self._drain(target=event_id)
                    except DeferredTurn:
                        # enqueue committed this particular ID before the FIFO
                        # hit a full bank. There are at most queue_limit IDs.
                        with self.condition:
                            self._deferred[event_id] = fingerprint
                        raise
                    reply = self.journal.result(event_id)
                if reply.get("error") == "input_limit":
                    raise InputLimit(reply["detail"])
                return reply
        finally:
            with self.condition:
                self._callers -= 1
                if not passive:
                    self.waiting -= 1
                if activity:
                    self.last_input = time.monotonic()
                self.condition.notify_all()

    def _boundary(self, stage, deadline):
        with self.condition:
            self.checkpoint = stage
            self.condition.notify_all()
            if self.waiting or self.closed:
                raise SleepInterrupted("user" if self.waiting else "shutdown")
            if time.monotonic() >= deadline:
                raise SleepInterrupted("budget")

    def _maintain(self):
        # Only one foreground turn, recovery pass or consolidation runs at a time.
        with self.operation:
            with self.condition:
                if self.waiting or self.closed or self.mode != "IDLE":
                    return
            self._prune()
            try:
                self._drain()
            except DeferredTurn:
                pass  # The next automatic publication frees capacity for the inbox.
            except (MemoryAccessError, MemoryCompatibilityError):
                raise
            except (OSError, RuntimeError, ValueError, sqlite3.OperationalError) as exc:
                # A failed source or reply stays at the FIFO head. Previously
                # acquired, signed weights can independently validate and publish.
                with self.condition:
                    self.background.append({"outcome": "error", "stage": "inbox", "detail": str(exc)})
            if not self.backend.status()["pending"]:
                return
            if (shutil.disk_usage(self.root).free < self.policy.minimum_free_bytes
                    or not self.backend.can_consolidate()):
                with self.condition:
                    self.background.append({"outcome": "resource_limit"})
                return
            with self.condition:
                if self.waiting or self.closed:
                    return
                self.checkpoint = "start"
                self._transition("SLEEP", "pending_memory")
            deadline = time.monotonic() + self.policy.sleep_budget
            try:
                receipt = self.backend.consolidate(lambda stage: self._boundary(stage, deadline))
                record = {key: receipt[key] for key in ("version", "changed", "consolidated", "passed")}
                record["outcome"] = "committed" if receipt["passed"] and receipt["changed"] else "unpublished"
            except SleepInterrupted as exc:
                record = {"outcome": "paused", "reason": str(exc), "checkpoint": self.checkpoint}
            finally:
                with self.condition:
                    self.checkpoint = None
                    self._transition("ACTIVE" if self.waiting else "IDLE",
                                     "user" if self.waiting else "maintenance_finished")
            with self.condition:
                self.background.append(record)
                if record["outcome"] == "committed":
                    self._deferred.clear()
                    return True

    def _schedule(self):
        while True:
            with self.condition:
                if self.closed:
                    return
                if self.waiting:
                    self.condition.wait()
                    continue
                now = time.monotonic()
                if self.mode == "ACTIVE":
                    remaining = self.last_input + self.policy.idle_seconds - now
                    if remaining > 0:
                        self.condition.wait(remaining)
                        continue
                    self._transition("IDLE", "inactivity")
                    self.eligible = now + self.policy.sleep_seconds
                if now < self.eligible:
                    self.condition.wait(self.eligible - now)
                    continue
            try:
                committed = self._maintain()
            except Exception as exc:
                committed = False
                with self.condition:
                    self.background.append({"outcome": "error", "detail": str(exc)})
            with self.condition:
                # Even a slow failed recovery gets the configured retry interval.
                delay = self.policy.sleep_seconds if committed else self.policy.retry_seconds
                self.eligible = time.monotonic() + delay

    def status(self):
        state = self.backend.status()
        journal = self.journal.status()
        with self.condition:
            return {**state, **journal, "mode": self.mode, "checkpoint": self.checkpoint,
                    "transitions": list(self.transitions), "background": list(self.background),
                    "archive_error": self.archive_error}

    def close(self):
        with self.condition:
            if self.closed:
                self.condition.wait_for(lambda: self._shutdown_complete)
                return
            self.closed = True
            self.condition.notify_all()
            self.condition.wait_for(lambda: not self._callers)
        self.worker.join()
        try:
            close = getattr(self.backend, "close", None)
            if close is not None:
                close()
        finally:
            try:
                self.journal.close()
            finally:
                with self.condition:
                    self._shutdown_complete = True
                    self.condition.notify_all()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
