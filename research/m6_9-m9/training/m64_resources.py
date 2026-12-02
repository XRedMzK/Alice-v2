"""Bounded M6.4 acquisition. Historical trees and archive disks are read-only.

Only explicit fetch()/metadata() calls access the network. guard() is also the
CPU writer's heartbeat: call at least once a second between bounded documents.
Interrupted read reservations remain charged; they are never guessed to be zero.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import stat
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


CHUNK = 1 << 20
USER_AGENT = "AliceM64Corpus/1.0 (local research corpus; Wikimedia API etiquette; bounded acquisition)"


class AcquisitionError(RuntimeError):
    pass


class BudgetExceeded(AcquisitionError):
    pass


def _sha(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        while block := stream.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def _atomic_json(path, value):
    temporary = path.with_name(path.name + f".next.{os.getpid()}.{time.monotonic_ns()}")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _proc_stat(pid):
    data = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return data, data[19]  # start ticks; field22 with field3 at index0


def _cpu_tree_seconds():
    own = resource.getrusage(resource.RUSAGE_SELF)
    reaped = resource.getrusage(resource.RUSAGE_CHILDREN)
    total = own.ru_utime + own.ru_stime + reaped.ru_utime + reaped.ru_stime
    todo, seen = [os.getpid()], {os.getpid()}
    ticks = os.sysconf("SC_CLK_TCK")
    while todo:
        parent = todo.pop()
        try:
            children = set()
            for task in Path(f"/proc/{parent}/task").iterdir():
                children.update(int(x) for x in (task / "children").read_text().split())
        except (FileNotFoundError, ProcessLookupError):
            continue
        for child in children - seen:
            seen.add(child)
            try:
                data, _ = _proc_stat(child)
                total += sum(int(data[i]) for i in (11, 12, 13, 14)) / ticks
            except (FileNotFoundError, ProcessLookupError):
                continue
            todo.append(child)
    return total


def _memory_tree_snapshot(roots=None, *, proc_root=Path("/proc")):
    """Sample live RSS for a union of PID/start-tick bound process trees.

    Current RSS values are simultaneous samples, rather than a sum of lifetime
    process HWMs. VmHWM is retained separately as kernel-observed per-process
    evidence. A process disappearing during the sample is an ordinary race;
    unreadable live-process telemetry is an error, never a zero measurement.
    """
    proc_root = Path(proc_root)
    if roots is None:
        roots = {os.getpid(): _proc_stat(os.getpid())[1]}
    todo = [(int(pid), str(start), None) for pid, start in roots.items()]
    seen, rows = set(), []
    while todo:
        pid, expected_start, expected_parent = todo.pop()
        directory = proc_root / str(pid)
        try:
            before = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            start = before[19]
            if ((expected_start is not None and start != expected_start)
                    or (expected_parent is not None and int(before[1]) != expected_parent)
                    or (pid, start) in seen):
                continue  # Exited/reused PID or an already sampled nested root.
            status = {}
            for line in (directory / "status").read_text().splitlines():
                name, _, value = line.partition(":")
                if name in ("VmRSS", "VmHWM"):
                    parts = value.split()
                    if len(parts) != 2 or parts[1] != "kB" or not parts[0].isdigit():
                        raise AcquisitionError("Invalid live process RSS telemetry")
                    status[name] = int(parts[0]) * 1024
            after = (directory / "stat").read_text().rsplit(")", 1)[1].split()
            if after[19] != start or before[0] != after[0] and after[0] in ("Z", "X", "x"):
                continue
            if "VmRSS" not in status or "VmHWM" not in status:
                if after[0] in ("Z", "X", "x"):
                    continue  # Zombie/exited process has no resident payload.
                raise AcquisitionError("Missing live process RSS/VmHWM telemetry")
            children = set()
            for task in (directory / "task").iterdir():
                try:
                    children.update(int(child) for child in (task / "children").read_text().split())
                except (FileNotFoundError, ProcessLookupError):
                    continue
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, ValueError, IndexError) as error:
            raise AcquisitionError("Live process memory telemetry unavailable: " + str(pid)) from error
        seen.add((pid, start))
        rows.append({"pid": pid, "process_start_ticks": start,
                     "rss_bytes": status["VmRSS"], "process_lifetime_VmHWM_bytes": status["VmHWM"]})
        todo.extend((child, None, pid) for child in children)
    return {"captured_unix": time.time(), "processes": sorted(rows, key=lambda row: row["pid"]),
            "tree_rss_bytes": sum(row["rss_bytes"] for row in rows),
            "max_process_current_or_lifetime_HWM_bytes": max(
                (max(row["rss_bytes"], row["process_lifetime_VmHWM_bytes"]) for row in rows), default=0),
            "scope": "Current RSS union of live active Acquisition roots and descendants, deduplicated by PID/start ticks; VmHWM is a separate kernel process-lifetime observation, not a simultaneous tree peak."}


def _tree_bytes(root):
    total = 0
    if not root.exists():
        return total
    for directory, dirs, files in os.walk(root, followlinks=False):
        for name in dirs:
            if (Path(directory) / name).is_symlink():
                raise AcquisitionError("Symlink in owned M6 namespace")
        for name in files:
            path = Path(directory) / name
            try:
                s = path.lstat()
            except FileNotFoundError:  # atomic publication by another worker
                continue
            if not stat.S_ISREG(s.st_mode):
                raise AcquisitionError("Nonregular file in owned M6 namespace")
            total += s.st_size
    return total


class Acquisition:
    def __init__(self, budget_path=None, *, root=None, ledger_path=None, opener=None):
        self.root = Path(root or Path(__file__).resolve().parents[1]).resolve()
        self.base = self.root / "data/m6_4"
        self.budget_path = Path(budget_path or self.root / "configs/m6_4/resource_budget_v1.json").resolve()
        self.budget = json.loads(self.budget_path.read_text())
        self.budget_sha256 = _sha(self.budget_path)
        self.ledger_path = Path(ledger_path or self.base / "acquisition_ledger.json").resolve()
        if not self.ledger_path.is_relative_to(self.base) or self.ledger_path.is_symlink():
            raise AcquisitionError("Ledger must be in the new M6 data namespace")
        self.base.mkdir(parents=True, exist_ok=True)
        for name in ("sources", "metadata", "tmp", "receipts", "locks"):
            (self.base / name).mkdir(exist_ok=True)
            if (self.base / name).is_symlink():
                raise AcquisitionError("Owned M6 directory is a symlink")
        self.opener = opener or urlopen
        self._closed = False
        self._close_status = None
        self.pid_key = str(os.getpid()) + ":" + _proc_stat(os.getpid())[1]
        # Cumulative process-lifetime CPU makes multiple Acquisition instances in
        # one worker unable to reset the same PID/start-tick counter.
        self.cpu_baseline = 0.0
        self.deadline = time.monotonic() + max(0, self.budget["deadline_unix"] - time.time())
        self._last_storage = 0.0
        self._storage = (0, 0)
        with self._ledger() as ledger:
            self._check(ledger)

    def _new_ledger(self):
        actual, unknown, imported = 0, 0, []
        evidence = self.root / "docs/evidence/m6_4"
        probes = evidence / "metadata_probes.json"
        if probes.exists():
            for row in json.loads(probes.read_text())["entries"]:
                path = (self.root / row["path"]).resolve()
                if not path.is_relative_to(self.base) or path.stat().st_size != row["response_bytes"] or _sha(path) != row["sha256"]:
                    raise AcquisitionError("Preflight metadata identity differs")
                actual += row["response_bytes"]
                imported.append({**row, "budget_import": "actual body"})
        failure = evidence / "metadata_acquisition_failure.json"
        if failure.exists():
            row = json.loads(failure.read_text())
            unknown += row["metadata_budget_guard_charge_bytes"]
            imported.append({"path": str(failure.relative_to(self.root)), "sha256": _sha(failure),
                             "budget_import": "unmeasured failure conservative charge", "bytes": unknown})
        return {"schema": "alice.m64.acquisition-ledger.v1", "budget_sha256": self.budget_sha256,
                "created_unix": time.time(), "network_actual_bytes": actual, "metadata_actual_bytes": actual,
                "unknown_network_guard_bytes": unknown, "unknown_metadata_guard_bytes": unknown,
                "preflight_imports": imported, "reservations": {}, "requests": [], "files": {},
                "cpu_processes": {}, "external_cpu": {}, "next_reservation": 0,
                "body_scope": "Application-consumed response bodies; failed unknown chunks conservatively charged. Transport overhead is unmeasured."}

    @contextmanager
    def _ledger(self):
        if _sha(self.budget_path) != self.budget_sha256:
            raise AcquisitionError("Frozen budget file changed")
        lock = self.base / "locks/ledger.lock"
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            ledger = json.loads(self.ledger_path.read_text()) if self.ledger_path.exists() else self._new_ledger()
            if ledger["budget_sha256"] != self.budget_sha256:
                raise AcquisitionError("Frozen budget changed")
            try:
                yield ledger
            finally:
                ledger["updated_unix"] = time.time()
                _atomic_json(self.ledger_path, ledger)
        finally:
            os.close(fd)

    def _charges(self, ledger):
        pending = list(ledger["reservations"].values())
        network = ledger["network_actual_bytes"] + ledger["unknown_network_guard_bytes"] + sum(x["bytes"] for x in pending)
        metadata = ledger["metadata_actual_bytes"] + ledger["unknown_metadata_guard_bytes"] + sum(x["bytes"] for x in pending if x["metadata"])
        cpu = sum(x["observed_core_s"] + x["unknown_tail_guard_core_s"] for x in ledger["cpu_processes"].values())
        cpu += sum(x["actual_core_s"] + x["unknown_guard_core_s"] for x in ledger["external_cpu"].values())
        return network, metadata, cpu

    def _memory_check(self, ledger, *, enforce=True):
        roots = {}
        for identity, value in ledger["cpu_processes"].items():
            if not value.get("closed"):
                pid, start = identity.split(":", 1)
                roots[int(pid)] = start
        own_pid, own_start = self.pid_key.split(":", 1)
        roots[int(own_pid)] = own_start
        try:
            sample = _memory_tree_snapshot(roots)
            if not any(row["pid"] == int(own_pid) and row["process_start_ticks"] == own_start
                       for row in sample["processes"]):
                raise AcquisitionError("Calling worker is absent from live memory telemetry")
        except AcquisitionError as error:
            ledger["memory_telemetry_error"] = {"captured_unix": time.time(), "type": type(error).__name__, "message": str(error)}
            if enforce:
                raise
            return ["RSS_telemetry"]
        ledger["memory_observation"] = sample
        ledger["sampled_tree_rss_peak_bytes"] = max(ledger.get("sampled_tree_rss_peak_bytes", 0), sample["tree_rss_bytes"])
        observations = ledger.setdefault("process_memory_observations", {})
        for row in sample["processes"]:
            key = str(row["pid"]) + ":" + row["process_start_ticks"]
            old = observations.get(key, {})
            observations[key] = {"max_sampled_rss_bytes": max(old.get("max_sampled_rss_bytes", 0), row["rss_bytes"]),
                                 "max_observed_process_lifetime_VmHWM_bytes": max(old.get("max_observed_process_lifetime_VmHWM_bytes", 0), row["process_lifetime_VmHWM_bytes"]),
                                 "last_observed_unix": sample["captured_unix"]}
        limits = []
        if any(max(row["rss_bytes"], row["process_lifetime_VmHWM_bytes"]) > self.budget["worker_max_rss_bytes"] for row in sample["processes"]):
            limits.append("RSS")
        if sample["tree_rss_bytes"] > self.budget["max_tree_rss_bytes"]:
            limits.append("tree_RSS")
        if limits:
            ledger.setdefault("memory_limit_violations", []).append({"captured_unix": sample["captured_unix"],
                "limits": limits, "tree_rss_bytes": sample["tree_rss_bytes"],
                "max_process_current_or_lifetime_HWM_bytes": sample["max_process_current_or_lifetime_HWM_bytes"]})
            if enforce:
                raise BudgetExceeded("M6 live process/tree RSS budget reached: " + ",".join(limits))
        return limits

    def _check(self, ledger, reserve_bytes=0):
        observed = max(0, _cpu_tree_seconds() - self.cpu_baseline)
        prior = ledger["cpu_processes"].get(self.pid_key, {})
        # A killed worker retains this finite, explicitly conservative heartbeat tail.
        ledger["cpu_processes"][self.pid_key] = {
            "observed_core_s": max(prior.get("observed_core_s", 0), observed),
            "unknown_tail_guard_core_s": 35 * self.budget["max_parallel_cpu_workers"],
            "heartbeat_unix": time.time(), "measurement": "self + reaped children + snapshot live descendant CPU"}
        network, metadata, cpu = self._charges(ledger)
        ledger.update(network_charged_bytes=network, metadata_charged_bytes=metadata, cpu_charged_core_s=cpu)
        if time.time() >= self.budget["deadline_unix"] or time.monotonic() >= self.deadline:
            raise BudgetExceeded("M6 wall deadline reached")
        if network > self.budget["network_body_cap_bytes"] or metadata > self.budget["metadata_preflight_cap_bytes"]:
            raise BudgetExceeded("M6 network/metadata budget reached")
        if cpu > self.budget["cpu_core_seconds_cap"]:
            raise BudgetExceeded("M6 CPU budget reached")
        self._memory_check(ledger)
        if time.monotonic() - self._last_storage > 1:
            total = sum(_tree_bytes(p) for p in (self.base, self.root / "docs/evidence/m6_4", self.root / "configs/m6_4", self.root / "experiments/m6_4"))
            temporary = _tree_bytes(self.base / "tmp")
            self._storage = total, temporary
            self._last_storage = time.monotonic()
        total, temporary = self._storage
        if total + reserve_bytes > self.budget["new_namespace_cap_bytes"] or temporary + reserve_bytes > self.budget["temporary_namespace_cap_bytes"]:
            raise BudgetExceeded("M6 namespace/temporary storage budget reached")
        fs = os.statvfs(self.base)
        if fs.f_bavail * fs.f_frsize - reserve_bytes < self.budget["free_ssd_floor_bytes"]:
            raise BudgetExceeded("M6 free SSD floor reached")
        ledger["storage_observation"] = {"new_namespace_bytes": total, "temporary_bytes": temporary,
                                         "free_bytes": fs.f_bavail * fs.f_frsize, "captured_unix": time.time()}

    def guard(self, reserve_bytes=0):
        """Heartbeat for the calling writer; no network, model load, or training."""
        if self._closed:
            raise AcquisitionError("Acquisition is closed; no new work admitted")
        if reserve_bytes < 0:
            raise ValueError("Negative disk reservation")
        with self._ledger() as ledger:
            self._check(ledger, reserve_bytes)
            return {"network_charged_bytes": ledger["network_charged_bytes"],
                    "cpu_charged_core_s": ledger["cpu_charged_core_s"], **ledger["storage_observation"]}

    def record_external_cpu(self, key, actual_core_s, unknown_guard_core_s=0):
        if self._closed:
            raise AcquisitionError("Acquisition is closed; no new work admitted")
        if not all(math.isfinite(x) and x >= 0 for x in (actual_core_s, unknown_guard_core_s)):
            raise ValueError("Negative external CPU charge")
        with self._ledger() as ledger:
            old = ledger["external_cpu"].get(key, {"actual_core_s": 0, "unknown_guard_core_s": 0})
            if actual_core_s < old["actual_core_s"]:
                raise AcquisitionError("External cumulative CPU charge decreased")
            ledger["external_cpu"][key] = {"actual_core_s": actual_core_s, "unknown_guard_core_s": unknown_guard_core_s}
            self._check(ledger)

    def _reserve(self, count, metadata, key):
        with self._ledger() as ledger:
            self._check(ledger, count)
            network, meta, _ = self._charges(ledger)
            if network + count > self.budget["network_body_cap_bytes"] or (metadata and meta + count > self.budget["metadata_preflight_cap_bytes"]):
                raise BudgetExceeded("No budget for next bounded read")
            number = str(ledger["next_reservation"])
            ledger["next_reservation"] += 1
            ledger["reservations"][number] = {"bytes": count, "metadata": metadata, "key": key,
                                               "pid": self.pid_key, "reserved_unix": time.time()}
            self._check(ledger)
            return number

    def _settle(self, reservation, actual):
        with self._ledger() as ledger:
            item = ledger["reservations"].pop(reservation)
            if not 0 <= actual <= item["bytes"]:
                raise AcquisitionError("Response exceeded bounded reservation")
            ledger["network_actual_bytes"] += actual
            source = ledger["files"].get(item["key"])
            if source is not None:
                source["network_actual_bytes"] = source.get("network_actual_bytes", 0) + actual
            if item["metadata"]:
                ledger["metadata_actual_bytes"] += actual
            self._check(ledger)

    def _checked_sha(self, path, algorithm="sha256"):
        h = hashlib.new(algorithm)
        last = time.monotonic()
        before = path.lstat()
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise AcquisitionError("Payload identity changed before SHA read")
            while block := os.read(fd, CHUNK):
                h.update(block)
                if time.monotonic() - last >= 1:
                    self.guard()
                    last = time.monotonic()
            after = os.fstat(fd)
            current = path.lstat()
            fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)
            if fields(before) != fields(after) or fields(after) != fields(current):
                raise AcquisitionError("Payload changed during SHA read")
        finally:
            os.close(fd)
        self.guard()
        return h.hexdigest()

    def metadata(self, url, key, *, max_bytes=8 * CHUNK, expected_sha256=None):
        return self.fetch(url, key, max_bytes=max_bytes, _metadata=True, expected_sha256=expected_sha256)

    def fetch(self, url, key, expected_bytes=None, expected_sha1=None, max_bytes=2 << 30,
              *, expected_sha256=None, _metadata=False):
        if self._closed:
            raise AcquisitionError("Acquisition is closed; no new work admitted")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,180}", key):
            raise AcquisitionError("Unsafe source key")
        if urlsplit(url).scheme != "https" or urlsplit(url).username or urlsplit(url).password:
            raise AcquisitionError("Only public HTTPS source URLs are allowed")
        if max_bytes <= 0 or (expected_bytes is not None and not 0 <= expected_bytes <= max_bytes):
            raise AcquisitionError("Invalid bounded source size")
        for digest, length in ((expected_sha1, 40), (expected_sha256, 64)):
            if digest is not None and not re.fullmatch("[0-9a-f]{" + str(length) + "}", digest):
                raise AcquisitionError("Malformed expected digest")
        folder = "metadata" if _metadata else "sources"
        final = self.base / folder / key
        part = self.base / "tmp" / (key + ".part")
        receipt = self.base / "receipts" / (key + ".json")
        fingerprint = {"url": url, "key": key, "expected_bytes": expected_bytes, "expected_sha1": expected_sha1,
                       "expected_sha256": expected_sha256, "max_bytes": max_bytes, "metadata": _metadata}
        key_fd = os.open(self.base / "locks" / (key + ".lock"), os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        try:
            try:
                fcntl.flock(key_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise AcquisitionError("Source key already has an active fetch") from error
            self.guard()
            if receipt.exists():
                r = json.loads(receipt.read_text())
                if r["request"] != fingerprint or not final.is_file() or final.is_symlink() or self._checked_sha(final) != r["sha256"]:
                    raise AcquisitionError("Completed source/receipt changed")
                return final
            with self._ledger() as ledger:
                prior = ledger["files"].get(key)
                if prior is not None and prior["request"] != fingerprint:
                    raise AcquisitionError("Existing source key has a different request")
                if prior is None:
                    if os.path.lexists(final) or os.path.lexists(part):
                        raise AcquisitionError("Untracked file at new source path")
                    fd = os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
                    s = os.fstat(fd)
                    os.close(fd)
                    ledger["files"][key] = {"request": fingerprint, "part_device": s.st_dev, "part_inode": s.st_ino,
                                             "attempts": 0, "status": "CREATED"}
                elif os.path.lexists(final):
                    raise AcquisitionError("Orphan final payload needs explicit accounting reconciliation")
            last_error = None
            for _ in range(2):
                with self._ledger() as ledger:
                    row = ledger["files"][key]
                    if row["attempts"] >= 2:
                        raise AcquisitionError("Finite two-attempt source budget exhausted")
                    s = part.lstat()
                    if not stat.S_ISREG(s.st_mode) or (s.st_dev, s.st_ino) != (row["part_device"], row["part_inode"]):
                        raise AcquisitionError("Partial source identity changed")
                    offset = s.st_size
                    if offset > max_bytes:
                        raise AcquisitionError("Partial source exceeds bound")
                    row["attempts"] += 1
                    attempt = row["attempts"]
                    row["status"] = "REQUESTING"
                reservation = self._reserve(min(CHUNK, max(1, max_bytes - offset)), _metadata, key)
                headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity"}
                if offset:
                    headers["Range"] = f"bytes={offset}-"
                    if row.get("etag") and not row["etag"].startswith("W/"):
                        headers["If-Range"] = row["etag"]
                response = None
                try:
                    response = self.opener(Request(url, headers=headers), timeout=30)
                    status_code = response.status
                    resolved_url = getattr(response, "geturl", lambda: url)()
                    if urlsplit(resolved_url).scheme != "https":
                        raise AcquisitionError("Source redirected outside HTTPS")
                    if (offset and status_code != 206) or (not offset and status_code != 200):
                        raise AcquisitionError("Unvalidated status for full/range request")
                    length = response.headers.get("Content-Length")
                    length = int(length) if length is not None else None
                    if offset:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                        if not match or int(match[1]) != offset or int(match[2]) + 1 != int(match[3]):
                            raise AcquisitionError("Invalid resumed Content-Range")
                        total = int(match[3])
                        if length is not None and length != total - offset:
                            raise AcquisitionError("Range Content-Length differs")
                        etag = response.headers.get("ETag")
                        if row.get("etag") and etag != row["etag"]:
                            raise AcquisitionError("Resumed ETag changed")
                        strong = bool(etag and not etag.startswith("W/"))
                        if not (expected_sha1 or expected_sha256 or strong):
                            raise AcquisitionError("Range lacks a strong identity/checksum")
                    else:
                        total = length
                    if total is not None and (total > max_bytes or (expected_bytes is not None and total != expected_bytes)):
                        raise AcquisitionError("HTTP total differs from bounded expected size")
                    if response.headers.get("Content-Encoding", "identity") not in ("identity", ""):
                        raise AcquisitionError("Unexpected transport content encoding")
                    with self._ledger() as ledger:
                        ledger["files"][key].update(etag=response.headers.get("ETag"), response_total=total)
                    fd = os.open(part, os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW)
                    current = os.fstat(fd)
                    if (current.st_dev, current.st_ino, current.st_size) != (s.st_dev, s.st_ino, offset):
                        os.close(fd)
                        raise AcquisitionError("Partial payload changed before append")
                    with os.fdopen(fd, "ab", buffering=0) as stream:
                        got = 0
                        while True:
                            remaining = max_bytes - offset - got
                            limit = min(CHUNK, max(1, remaining))
                            if total is not None:
                                limit = min(limit, max(0, total - offset - got))
                            block = response.read(limit) if limit else b""
                            self._settle(reservation, len(block))
                            reservation = None
                            if not block:
                                break
                            if len(block) > remaining:
                                raise AcquisitionError("Source body exceeded maximum bytes")
                            stream.write(block)
                            got += len(block)
                            if total is not None and offset + got == total:
                                break
                            reservation = self._reserve(min(CHUNK, max(1, max_bytes - offset - got)), _metadata, key)
                        os.fsync(stream.fileno())
                    size = part.stat().st_size
                    if (total is not None and size != total) or (expected_bytes is not None and size != expected_bytes):
                        raise URLError("Incomplete response body")
                    sha256, sha1 = self._checked_sha(part), self._checked_sha(part, "sha1")
                    if (expected_sha256 and sha256 != expected_sha256) or (expected_sha1 and sha1 != expected_sha1):
                        raise AcquisitionError("Source digest mismatch; branch stopped")
                    self.guard()
                    # link() atomically refuses an existing destination; unlink only
                    # removes this exact owned temporary name after publication.
                    os.link(part, final, follow_symlinks=False)
                    part.unlink()
                    record = {"schema": "alice.m64.source-fetch.v1", "passed": True, "request": fingerprint,
                              "path": str(final.relative_to(self.root)), "bytes": size, "sha256": sha256,
                              "sha1": sha1, "completed_unix": time.time(), "attempts": attempt,
                              "response_status": status_code, "range_resumed_from": offset,
                              "resolved_url": resolved_url, "etag": response.headers.get("ETag"),
                              "source_overwrite": False, "historical_or_archive_writes": False}
                    with receipt.open("x") as stream:
                        json.dump(record, stream, indent=2, allow_nan=False)
                        stream.write("\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                    with self._ledger() as ledger:
                        ledger["files"][key].update(status="COMPLETE", receipt=str(receipt.relative_to(self.root)),
                                                     sha256=sha256, bytes=size, completed_unix=record["completed_unix"])
                        ledger["requests"].append({"key": key, "attempt": attempt, "status": "COMPLETE", "bytes_saved": got})
                        self._check(ledger)
                    return final
                except (OSError, URLError, AcquisitionError, ValueError) as error:
                    last_error = error
                    # An unresolved reservation is retained, not refunded on an
                    # exception: read() may have consumed an unreported chunk.
                    with self._ledger() as ledger:
                        ledger["requests"].append({"key": key, "attempt": attempt, "status": "FAILED",
                                                   "error": type(error).__name__ + ": " + str(error),
                                                   "unknown_reservation_retained": reservation if reservation in ledger["reservations"] else None})
                        ledger["files"][key]["status"] = "FAILED"
                    if isinstance(error, BudgetExceeded) or isinstance(error, AcquisitionError):
                        raise
                    if isinstance(error, HTTPError) and error.code not in (408, 429, 500, 502, 503, 504):
                        raise AcquisitionError(f"HTTP branch stopped: {error.code}") from error
                    if attempt == 2:
                        raise AcquisitionError("Finite two-attempt source request failed") from error
                    time.sleep(1)
                finally:
                    if response is not None:
                        response.close()
            raise AcquisitionError("Source request failed") from last_error
        finally:
            os.close(key_fd)

    def close(self):
        """Seal accounting even after a finite stop; never admit more data work.

        This is final bookkeeping, not another budget admission. Expired limits
        are returned and persisted, never hidden or used to start a new request.
        Integrity/I/O errors remain real exceptions rather than being suppressed.
        """
        if self._closed:
            return self._close_status
        with self._ledger() as ledger:
            prior = ledger["cpu_processes"].get(self.pid_key, {})
            ledger["cpu_processes"][self.pid_key] = {
                "observed_core_s": max(prior.get("observed_core_s", 0), _cpu_tree_seconds()),
                "unknown_tail_guard_core_s": 0, "heartbeat_unix": time.time(),
                "measurement": "final self + reaped children + snapshot live descendant CPU", "closed": True}
            network, metadata, cpu = self._charges(ledger)
            ledger.update(network_charged_bytes=network, metadata_charged_bytes=metadata)
            ledger["cpu_charged_core_s"] = cpu
            total = sum(_tree_bytes(p) for p in (self.base, self.root / "docs/evidence/m6_4", self.root / "configs/m6_4", self.root / "experiments/m6_4"))
            temporary = _tree_bytes(self.base / "tmp")
            fs = os.statvfs(self.base)
            limits = self._memory_check(ledger, enforce=False)
            # A later low-RSS sample cannot erase an observed earlier breach.
            limits = sorted(set(limits) | {name for row in ledger.get("memory_limit_violations", []) for name in row["limits"]})
            if time.time() >= self.budget["deadline_unix"] or time.monotonic() >= self.deadline:
                limits.append("wall_deadline")
            for exceeded, name in (
                (network > self.budget["network_body_cap_bytes"], "network"),
                (metadata > self.budget["metadata_preflight_cap_bytes"], "metadata"),
                (cpu > self.budget["cpu_core_seconds_cap"], "CPU"),
                (total > self.budget["new_namespace_cap_bytes"], "namespace"),
                (temporary > self.budget["temporary_namespace_cap_bytes"], "temporary"),
                (fs.f_bavail * fs.f_frsize < self.budget["free_ssd_floor_bytes"], "SSD_free_floor"),
            ):
                if exceeded:
                    limits.append(name)
            status = {"closed": True, "over_budget": bool(limits), "exceeded_limits": limits,
                      "network_charged_bytes": network, "metadata_charged_bytes": metadata,
                      "cpu_charged_core_s": cpu, "new_namespace_bytes": total, "temporary_bytes": temporary,
                      "closed_unix": time.time(), "new_data_work_admitted": False,
                      "memory_observation": ledger.get("memory_observation"),
                      "sampled_tree_rss_peak_bytes": ledger.get("sampled_tree_rss_peak_bytes"),
                      "memory_peak_scope": "Maximum actually sampled simultaneous current-RSS sum; not reconstructed between samples or from process lifetime HWMs."}
            ledger.setdefault("closed_workers", {})[self.pid_key] = status
        self._closed = True
        self._close_status = status
        return status
