"""Bounded handling of Linux exit-mm races in M6.5 host memory sampling.

An exiting userspace task can still report state R while /proc/PID/status has
already lost both VmRSS and VmHWM. Only that exact missing-both condition may
be retried. Valid samples from other PIDs are retained; no tree-wide resampling
can erase an earlier high reading. The frozen Acquisition cap checks are used
unchanged by the explicit, scoped collector adapter below.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

from training import m652_resources_v1 as resources


MAX_MISSING_RETRIES = 4
RETRY_DELAY_S = 0.005
GLOBAL_RETRY_BUDGET_S = 0.100
_EXITED = {"Z", "X", "x"}


class MemoryTelemetryError(resources.AcquisitionError):
    def __init__(self, message, evidence):
        self.evidence = evidence
        super().__init__(message + ": " + json.dumps(evidence, sort_keys=True, allow_nan=False))


def _stat(directory):
    fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
    return {"state": fields[0], "parent_pid": int(fields[1]), "process_start_ticks": fields[19]}


def _status(directory):
    memory, detail = {}, {}
    for line in (directory / "status").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in {"Name", "State", "Pid", "PPid", "Kthread", "Threads", "VmRSS", "VmHWM"}:
            detail[name] = value.strip()
        if name in {"VmRSS", "VmHWM"}:
            parts = value.split()
            if len(parts) != 2 or parts[1] != "kB" or not parts[0].isdigit() or name in memory:
                raise ValueError("Invalid live process RSS telemetry: " + name)
            memory[name] = int(parts[0]) * 1024
    return memory, detail


def memory_tree_snapshot(roots=None, *, proc_root=Path("/proc")):
    """Return the original collector's sample shape plus bounded race evidence.

    Each missing task gets at most four 5ms waits. All retries in one snapshot
    share a 100ms elapsed-time budget beginning at the first missing sample.
    Permission errors, invalid values, and one-field-only telemetry fail at once.
    No process is assigned zero RSS to stand in for unavailable live telemetry.
    """
    proc_root = Path(proc_root)
    if roots is None:
        own = os.getpid()
        roots = {own: _stat(proc_root / str(own))["process_start_ticks"]}
    todo = [(int(pid), str(start), None) for pid, start in roots.items()]
    seen, rows, transients = set(), [], []
    retry_start = None
    while todo:
        pid, expected_start, expected_parent = todo.pop()
        directory = proc_root / str(pid)
        history, retries = [], 0
        identity_start = expected_start
        memory = None
        while True:
            observation = {"attempt": retries, "captured_unix": time.time()}
            try:
                before = _stat(directory)
                observation["before"] = before
                if identity_start is None:
                    identity_start = before["process_start_ticks"]
                if before["process_start_ticks"] != identity_start or (pid, identity_start) in seen:
                    if history:
                        transients.append({"pid": pid, "process_start_ticks": identity_start,
                                           "resolution": "identity_departed", "history": [*history, observation]})
                    memory = None
                    break
                if before["state"] in _EXITED:
                    if history:
                        transients.append({"pid": pid, "process_start_ticks": identity_start,
                                           "resolution": "confirmed_exited", "history": [*history, observation]})
                    memory = None
                    break
                if expected_parent is not None and before["parent_pid"] != expected_parent:
                    if history:
                        raise MemoryTelemetryError("Live process parent changed during memory retry", {
                            "pid": pid, "process_start_ticks": identity_start, "expected_parent_pid": expected_parent,
                            "history": [*history, observation]})
                    memory = None
                    break  # An initial child PID that has already left the tree.
                memory, status = _status(directory)
                observation["status"] = status
                if memory and set(memory) != {"VmRSS", "VmHWM"}:
                    raise MemoryTelemetryError("Partial live process RSS/VmHWM telemetry", {
                        "pid": pid, "process_start_ticks": identity_start, "history": [*history, observation]})
                after = _stat(directory)
                observation["after"] = after
                if after["process_start_ticks"] != identity_start:
                    if history:
                        transients.append({"pid": pid, "process_start_ticks": identity_start,
                                           "resolution": "identity_departed", "history": [*history, observation]})
                    memory = None
                    break
                if after["state"] in _EXITED:
                    if history or not memory:
                        transients.append({"pid": pid, "process_start_ticks": identity_start,
                                           "resolution": "confirmed_exited", "history": [*history, observation]})
                    memory = None
                    break
                if expected_parent is not None and after["parent_pid"] != expected_parent:
                    raise MemoryTelemetryError("Live process parent changed during memory sample", {
                        "pid": pid, "process_start_ticks": identity_start, "expected_parent_pid": expected_parent,
                        "history": [*history, observation]})
                if set(memory) == {"VmRSS", "VmHWM"}:
                    if history:
                        transients.append({"pid": pid, "process_start_ticks": identity_start,
                                           "resolution": "complete_telemetry", "history": [*history, observation]})
                    break
                history.append(observation)
                if retry_start is None:
                    retry_start = time.monotonic()
                if retries >= MAX_MISSING_RETRIES or time.monotonic() - retry_start + RETRY_DELAY_S > GLOBAL_RETRY_BUDGET_S:
                    raise MemoryTelemetryError("Persistent missing live process RSS/VmHWM telemetry", {
                        "pid": pid, "process_start_ticks": identity_start, "expected_parent_pid": expected_parent,
                        "retries": retries, "retry_elapsed_s": time.monotonic() - retry_start, "history": history})
                time.sleep(RETRY_DELAY_S)
                retries += 1
            except (FileNotFoundError, ProcessLookupError):
                if history:
                    transients.append({"pid": pid, "process_start_ticks": identity_start,
                                       "resolution": "confirmed_gone", "history": history})
                memory = None
                break
            except MemoryTelemetryError:
                raise
            except (OSError, ValueError, IndexError) as error:
                raise MemoryTelemetryError("Live process memory telemetry unavailable", {
                    "pid": pid, "process_start_ticks": identity_start, "expected_parent_pid": expected_parent,
                    "error_type": type(error).__name__, "error": str(error), "history": [*history, observation]}) from error
        if memory is None:
            continue
        # Keep this valid PID observation even if children disappear while their
        # task directory is enumerated. It cannot be erased by another PID race.
        seen.add((pid, identity_start))
        rows.append({"pid": pid, "process_start_ticks": identity_start,
                     "rss_bytes": memory["VmRSS"], "process_lifetime_VmHWM_bytes": memory["VmHWM"]})
        children = set()
        try:
            for task in (directory / "task").iterdir():
                try:
                    children.update(int(child) for child in (task / "children").read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    continue
        except (FileNotFoundError, ProcessLookupError):
            pass
        except (OSError, ValueError) as error:
            raise MemoryTelemetryError("Live process children telemetry unavailable", {
                "pid": pid, "process_start_ticks": identity_start,
                "error_type": type(error).__name__, "error": str(error)}) from error
        todo.extend((child, None, pid) for child in children)
    return {"captured_unix": time.time(), "processes": sorted(rows, key=lambda row: row["pid"]),
            "tree_rss_bytes": sum(row["rss_bytes"] for row in rows),
            "max_process_current_or_lifetime_HWM_bytes": max(
                (max(row["rss_bytes"], row["process_lifetime_VmHWM_bytes"]) for row in rows), default=0),
            "telemetry_transients": transients,
            "memory_guard_version": "m65-memory-guard-v1",
            "scope": "Current RSS union of live PID/start-bound roots and descendants; missing-both RSS/HWM exit-mm races get at most4x5ms perPID and100ms elapsed across retries. No unknown live RSS is treated as zero; frozen caps remain unchanged."}


@contextmanager
def activate_memory_guard():
    """Temporarily replace only the collector used by frozen Acquisition."""
    previous = resources._memory_tree_snapshot
    if previous is memory_tree_snapshot:
        raise resources.AcquisitionError("M6.5 memory guard v2 is already active")
    resources._memory_tree_snapshot = memory_tree_snapshot
    try:
        yield {"kind": "alice.m64.memory-guard-adapter.v2", "max_missing_retries_per_pid": MAX_MISSING_RETRIES,
               "retry_delay_s": RETRY_DELAY_S, "global_retry_budget_s": GLOBAL_RETRY_BUDGET_S,
               "resource_cap_checks": "unchanged frozen Acquisition._memory_check"}
    finally:
        resources._memory_tree_snapshot = previous
