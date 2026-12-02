"""Finite target-proportional stratum merge; metadata only, never replacement."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import heapq
import json
import os
from pathlib import Path
import sqlite3

import numpy as np

from training.m66_corpus import ROOT, DOMAINS, ORIGINS, checked, need, reference, sha, verify_proof

INDEX_KIND = "alice.m66.stratified-window-index.v1"
STATE_KIND = "alice.m66.stratified-sampler-state.v1"
AXES = ("domain", "topic", "genre", "origin", "family", "is_swe", "is_encyclopedic", "cohort", "collector", "novelty")
PROOF_FLAGS = ("all_train_windows_once", "no_replacement", "target_proportional_merge_verified")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_new(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False); handle.write("\n")


@dataclass(frozen=True)
class WindowRef:
    source_window_index: int
    target_count: int
    stratum: int
    scheduled_target_start: int
    scheduled_target_end: int


class _Merge:
    def __init__(self, manifest):
        self.manifest = manifest
        self.queues = []
        for item in manifest["strata"]:
            path = checked(item["queue"])
            need(path.stat().st_size == 24 * item["windows"] and item["windows"] > 0 and item["targets"] > 0,
                 "Invalid finite stratum queue shape")
            queue = np.memmap(path, mode="r", dtype="<i8", shape=(item["windows"], 3))
            need(np.all((queue[:, 1] >= 1) & (queue[:, 1] <= 1024))
                 and np.array_equal(np.cumsum(queue[:, 1]), queue[:, 2])
                 and int(queue[-1, 2]) == item["targets"], "Stratum cumulative target counts differ")
            self.queues.append(queue)
        self.positions, self.emitted_targets = [0] * len(self.queues), 0
        self.heap = []
        self._rebuild()

    def _rebuild(self):
        self.heap.clear()
        for i, queue in enumerate(self.queues):
            position = self.positions[i]
            if position < len(queue):
                item = self.manifest["strata"][i]
                # Exact rational finish time; deterministic tie break. A
                # stratum cannot be frontloaded and leave its whole tail last.
                heapq.heappush(self.heap, (Fraction(int(queue[position, 2]), item["targets"]), item["tie"], i))

    def next_ref(self):
        if not self.heap:
            raise StopIteration("Finite M66 sampler exhausted; no refill/replacement")
        _, _, i = heapq.heappop(self.heap)
        position = self.positions[i]
        source, count, _ = map(int, self.queues[i][position])
        result = WindowRef(source, count, i, self.emitted_targets, self.emitted_targets + count)
        self.emitted_targets += count; self.positions[i] += 1
        if self.positions[i] < len(self.queues[i]):
            item = self.manifest["strata"][i]
            cumulative = int(self.queues[i][self.positions[i], 2])
            heapq.heappush(self.heap, (Fraction(cumulative, item["targets"]), item["tie"], i))
        return result


def build_index(rows, output, *, source_manifest_sha256, seed=6606, guard=lambda: None):
    need(type(seed) is int and 0 <= seed < 2**63 and len(source_manifest_sha256) == 64
         and all(c in "0123456789abcdef" for c in source_manifest_sha256), "Invalid M66 permutation identity")
    output = Path(output).absolute()
    need(output.resolve() == output and output.is_relative_to(ROOT / "data/m6_6") and not output.exists(),
         "New M66 sampler output required")
    output.mkdir(parents=True)
    temporary = output / "sqlite-temp"; temporary.mkdir()
    previous_temp = os.environ.get("SQLITE_TMPDIR")
    os.environ["SQLITE_TMPDIR"] = str(temporary)
    db = sqlite3.connect(output / "metadata.sqlite")
    db.execute("PRAGMA cache_size=-65536"); db.execute("PRAGMA temp_store=FILE")
    db.executescript("CREATE TABLE windows(source INTEGER PRIMARY KEY,target INTEGER NOT NULL,stratum INTEGER NOT NULL,priority BLOB NOT NULL);"
                     "CREATE TABLE strata(id INTEGER PRIMARY KEY,metadata_json TEXT NOT NULL);")
    keys, strata, previous, total = {}, [], -1, 0
    pending = []
    try:
        for row in rows:
            row = {"cohort": "unknown", "collector": "unknown", "novelty": "inherited", **row}
            guard(); index, count = row["window_index"], row["target_count"]
            need(type(index) is int and index == previous + 1 and type(count) is int and 1 <= count <= 1024,
                 "M66 source IDs must be contiguous and target counts literal")
            need(row["domain"] in DOMAINS and row["origin"] in ORIGINS
                 and type(row["is_swe"]) is bool and type(row["is_encyclopedic"]) is bool,
                 "Invalid M66 categorical metadata")
            for label in ("topic", "genre", "family"):
                need(isinstance(row[label], str) and 0 < len(row[label]) <= 4096, "Unbounded M66 stratum label")
            key = canonical({axis: row[axis] for axis in AXES})
            if key not in keys:
                number = len(strata); keys[key] = number
                need(number < 4096, "M66 stratum count exceeds frozen metadata scheduling bound")
                strata.append({**json.loads(key), "windows": 0, "targets": 0,
                               "tie": hashlib.sha256((str(seed) + ":" + key).encode()).hexdigest()})
                db.execute("INSERT INTO strata VALUES(?,?)", (number, key))
            number = keys[key]; item = strata[number]
            item["windows"] += 1; item["targets"] += count
            priority = hashlib.sha256(("alice.m66.stratum.v1\0" + str(seed) + "\0" + source_manifest_sha256 + "\0" + key + "\0" + str(index)).encode()).digest()
            pending.append((index, count, number, priority)); previous = index; total += count
            if len(pending) == 4096:
                db.executemany("INSERT INTO windows VALUES(?,?,?,?)", pending); pending.clear(); db.commit()
        if pending:
            db.executemany("INSERT INTO windows VALUES(?,?,?,?)", pending)
        need(previous >= 0, "No qualified M66 training windows")
        db.commit(); db.execute("CREATE INDEX queue_order ON windows(stratum,priority,source)"); db.commit()
        for number, item in enumerate(strata):
            guard(); path = output / f"stratum-{number:04d}.i64"
            cumulative, batch = 0, []
            with path.open("xb") as handle:
                for index, count in db.execute("SELECT source,target FROM windows WHERE stratum=? ORDER BY priority,source", (number,)):
                    cumulative += count; batch.append((index, count, cumulative))
                    if len(batch) == 8192:
                        np.asarray(batch, dtype="<i8").tofile(handle); batch.clear(); guard()
                if batch:
                    np.asarray(batch, dtype="<i8").tofile(handle)
            need(cumulative == item["targets"], "Stratum permutation lost target capacity")
            item["queue"] = reference(path)
    finally:
        db.close()
        if previous_temp is None:
            os.environ.pop("SQLITE_TMPDIR", None)
        else:
            os.environ["SQLITE_TMPDIR"] = previous_temp
    manifest = {"kind": INDEX_KIND, "qualified": False, "split": "train", "seed": seed,
                "source_manifest_sha256": source_manifest_sha256, "train_windows": previous + 1,
                "unique_train_targets": total, "stratum_axes": list(AXES), "strata": strata,
                "metadata_database": reference(output / "metadata.sqlite"),
                "merge": "exact cumulative_stratum_targets/stratum_capacity; SHA stratum tie; whole windows without replacement",
                "tail_scope": "Last10% of full corpus is a proxy; no training WSD horizon is configured",
                "training_started": False}
    engine = _Merge(manifest)
    order_path = output / "all-windows.u64"
    with order_path.open("xb") as handle:
        batch = []
        while True:
            try:
                item = engine.next_ref()
            except StopIteration:
                break
            batch.append(item.source_window_index)
            if len(batch) == 8192:
                np.asarray(batch, dtype="<u8").tofile(handle); batch.clear(); guard()
        if batch:
            np.asarray(batch, dtype="<u8").tofile(handle)
    manifest["order"] = {**reference(order_path), "dtype": "<u8", "count": previous + 1}
    path = output / "pending_manifest.json"; write_new(path, manifest)
    return path


class M66Sampler(_Merge):
    def __init__(self, path, *, allow_unqualified=False):
        path = Path(path).absolute()
        need(path.resolve() == path and path.is_relative_to(ROOT / "data/m6_6"), "Unaliased M66 sampler namespace required")
        self.manifest_path, self.manifest_sha256 = path, sha(path)
        manifest = json.loads(path.read_text())
        need(manifest.get("kind") == INDEX_KIND and manifest.get("split") == "train", "M66 sampler kind/role differs")
        verify_proof(manifest, PROOF_FLAGS, allow_unqualified)
        super().__init__(manifest)
        entry = manifest["order"]
        path = checked(entry)
        need(entry["dtype"] == "<u8" and entry["count"] == manifest["train_windows"]
             and path.stat().st_size == 8 * entry["count"], "M66 order shape differs")
        self.order = np.memmap(path, mode="r", dtype="<u8", shape=(entry["count"],))

    def state_dict(self):
        return {"kind": STATE_KIND, "manifest_sha256": self.manifest_sha256,
                "source_manifest_sha256": self.manifest["source_manifest_sha256"],
                "positions": list(self.positions), "emitted_targets": self.emitted_targets}

    def load_state_dict(self, state):
        own = self.state_dict()
        need(set(state) == set(own) and all(state[k] == own[k] for k in ("kind", "manifest_sha256", "source_manifest_sha256")),
             "M66 Resume source/index identity differs")
        positions = state["positions"]
        need(isinstance(positions, list) and len(positions) == len(self.queues)
             and all(type(p) is int and 0 <= p <= len(q) for p, q in zip(positions, self.queues)), "Invalid M66 Resume positions")
        targets = sum(int(q[p - 1, 2]) if p else 0 for p, q in zip(positions, self.queues))
        need(type(state["emitted_targets"]) is int and state["emitted_targets"] == targets, "M66 Resume target totals differ")
        # A sum alone does not prove that cursors form a legal merge prefix.
        emitted_finishes, next_finishes = [], []
        for i, (p, q) in enumerate(zip(positions, self.queues)):
            item = self.manifest["strata"][i]
            if p:
                emitted_finishes.append((Fraction(int(q[p - 1, 2]), item["targets"]), item["tie"], i))
            if p < len(q):
                next_finishes.append((Fraction(int(q[p, 2]), item["targets"]), item["tie"], i))
        need(not emitted_finishes or not next_finishes or max(emitted_finishes) < min(next_finishes),
             "M66 Resume cursors are not a consistent merge prefix")
        self.positions, self.emitted_targets = list(positions), targets; self._rebuild()


def audit_index(path, *, report_interval=10_000_000, guard=lambda: None):
    """Full metadata-order replay; classification truth needs source qualification."""
    need(type(report_interval) is int and report_interval > 0, "Positive target-count report interval required")
    sampler = M66Sampler(path, allow_unqualified=True)
    count, total = len(sampler.order), sampler.manifest["unique_train_targets"]
    seen = np.zeros(count, dtype=np.bool_); emitted = 0
    bins, tail, overall = {}, {}, {}
    tail_start = 9 * total // 10

    def add(target, labels, size):
        target["targets"] = target.get("targets", 0) + size
        for axis in ("domain", "topic", "genre", "origin", "family", "cohort", "collector", "novelty"):
            values = target.setdefault(axis, {})
            value = labels[axis]; values[value] = values.get(value, 0) + size
        for flag in ("is_swe", "is_encyclopedic"):
            target[flag] = target.get(flag, 0) + int(labels[flag]) * size

    for scheduled in range(count):
        if scheduled % 8192 == 0:
            guard()
        ref = sampler.next_ref(); index = ref.source_window_index
        need(0 <= index < count and not seen[index] and int(sampler.order[scheduled]) == index,
             "M66 order repeats/omits a source or differs from exact proportional merge")
        seen[index] = True; labels = sampler.manifest["strata"][ref.stratum]
        add(overall, labels, ref.target_count)
        position = ref.scheduled_target_start
        while position < ref.scheduled_target_end:
            number = position // report_interval
            length = min(ref.scheduled_target_end, (number + 1) * report_interval) - position
            add(bins.setdefault(number, {}), labels, length); position += length
        retained = max(0, ref.scheduled_target_end - max(tail_start, ref.scheduled_target_start))
        if retained:
            add(tail, labels, retained)
        emitted += ref.target_count
    need(bool(np.all(seen)) and emitted == total, "M66 fullpool coverage/target capacity differs")
    try:
        sampler.next_ref()
    except StopIteration:
        pass
    else:
        raise ValueError("M66 sampler repeated after finite exhaustion")
    for bucket in [overall, tail, *bins.values()]:
        n = bucket["targets"]
        bucket["swe_share"] = bucket["is_swe"] / n
        bucket["encyclopedic_share"] = bucket["is_encyclopedic"] / n
        bucket["origin_shares"] = {label: bucket["origin"].get(label, 0) / n for label in ORIGINS}
    return {"passed": True, "all_train_windows_once": True, "no_replacement": True,
            "target_proportional_merge_verified": True, "actual_unique_train_targets": total, "train_windows": count,
            "overall": overall, "blocks": [{"target_start": i * report_interval, **v} for i, v in sorted(bins.items())],
            "last10percent": {"target_start": tail_start, **tail},
            "tail_minus_fullpool": {"swe_share": tail["swe_share"] - overall["swe_share"],
                                    "encyclopedic_share": tail["encyclopedic_share"] - overall["encyclopedic_share"]},
            "tail_scope": "Corpus-tail proxy only, not an actual training WSD decay verification",
            "classification_scope": "Pinned source metadata labels; unknown origin remains in denominator",
            "training_started": False, "GPU_used": False}
