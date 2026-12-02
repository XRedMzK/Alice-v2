"""Finite, target-counted M6.2 domain scheduling without document packing.

V2 fixes baseline-prefix starvation with a pinned seeded domain permutation.
Only small window metadata is indexed. Token arrays are read by the source
corpus on demand; the sampler never joins independent documents or cycles a
domain. The schedule counts supervised positions, not padded input positions,
token IDs, optimizer steps, or physical presentations from previous runs.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import os
import sqlite3
from typing import Iterable, Mapping

import numpy as np


DOMAINS = ("ru", "en", "code")
PROFILES = {
    "balanced_40_40_20": {"ru": 2, "en": 2, "code": 1},
    "language_45_40_15": {"ru": 9, "en": 8, "code": 3},
}
DEFAULT_PROFILE = "balanced_40_40_20"


def profile_weights(profile):
    if not isinstance(profile, str) or profile not in PROFILES:
        raise ValueError("Unknown versioned M6.2 sampler profile")
    return dict(PROFILES[profile])
INDEX_KIND = "alice.m62.domain-window-index.v2"
STATE_KIND = "alice.m62.domain-sampler-state.v2"
COLUMNS = ["source_window_index", "target_count", "cumulative_domain_targets", "cohort_id", "genre_id"]
DEFAULT_PERMUTATION_SEED = 6202


def sha(path: str | Path) -> str:
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def object_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def permutation_definition(seed, source_sha):
    return {"algorithm": "sha256-domain-window-rank-v2", "seed": seed,
            "source_manifest_sha256": source_sha, "byte_prefix": "alice.m62.permutation.v2\0",
            "preimage": "prefix + decimalASCII(seed) + NUL + lowercaseASCII(source_manifest_sha256) + NUL + ASCII(domain) + NUL + decimalASCII(source_window_index)",
            "tie_breaker": "source_window_index_ascending",
            "sort": "priority_digest_bytes_ascending_then_global_id_ascending"}


def permutation_priority(seed, source_sha, domain, index):
    return hashlib.sha256(b"alice.m62.permutation.v2\0" + str(seed).encode("ascii") + b"\0"
                          + source_sha.encode("ascii") + b"\0" + domain.encode("ascii") + b"\0"
                          + str(index).encode("ascii")).digest()


def build_domain_index(rows: Iterable[Mapping], output: str | Path, *,
                       source_manifest_sha256: str, max_window_targets=1024,
                       permutation_seed=DEFAULT_PERMUTATION_SEED, baseline_window_boundary=0) -> Path:
    """Metadata-only external hash sort, across the complete qualified union.

    All global train IDs must appear exactly once in contiguous input order.
    Domain queues then use the fixed seeded SHA256 priority, never old/new input
    order. SQLite metadata and priority evidence remain pinned in the new index.
    No token data, document packing, role change, repeat, or source rewrite.
    """
    if not valid_sha(source_manifest_sha256):
        raise ValueError("A pinned source manifest SHA256 is required")
    positive_int(max_window_targets, "max_window_targets")
    if type(permutation_seed) is not int or not 0 <= permutation_seed < 2**63:
        raise ValueError("permutation_seed must be a nonnegative signed int64")
    if type(baseline_window_boundary) is not int or baseline_window_boundary < 0:
        raise ValueError("baseline_window_boundary must be nonnegative")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    temporary = output / "sqlite-temp"; temporary.mkdir()
    os.environ["SQLITE_TMPDIR"] = str(temporary.resolve())
    database = output / "permutation.sqlite"
    connection = sqlite3.connect(database)
    counts, targets, genre_ids = Counter(), Counter(), {}
    cohort_targets, genre_targets, cohort_domain = Counter(), Counter(), Counter()
    previous, pending = -1, []
    try:
        connection.execute("PRAGMA cache_size=-65536")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("CREATE TABLE windows(globalid INTEGER PRIMARY KEY,domain TEXT NOT NULL,target INTEGER NOT NULL,cohort INTEGER NOT NULL,genre TEXT NOT NULL,priority BLOB NOT NULL)")
        connection.execute("BEGIN IMMEDIATE")
        for row in rows:
            index, domain, count = row["window_index"], row["domain"], row["target_count"]
            if type(index) is not int or index != previous + 1:
                raise ValueError("Source window indexes must be contiguous, increasing and unique")
            if domain not in DOMAINS or type(count) is not int or not 1 <= count <= max_window_targets:
                raise ValueError("Unknown domain or invalid supervised target count")
            genre = row.get("genre", "inherited_unspecified")
            if not isinstance(genre, str) or not genre or len(genre) > 200:
                raise ValueError("Invalid source genre metadata")
            if genre not in genre_ids:
                genre_ids[genre] = len(genre_ids)
            cohort = int(index >= baseline_window_boundary)
            previous = index; counts[domain] += 1; targets[domain] += count
            cohort_targets["new" if cohort else "baseline"] += count
            genre_targets[genre] += count; cohort_domain[(cohort, domain)] += count
            if max(index, targets[domain]) >= 2**63:
                raise ValueError("Index/target coordinates exceed signed int64")
            pending.append((index, domain, count, cohort, genre,
                            permutation_priority(permutation_seed, source_manifest_sha256, domain, index)))
            if len(pending) == 4096:
                connection.executemany("INSERT INTO windows VALUES(?,?,?,?,?,?)", pending); pending.clear()
        if pending:
            connection.executemany("INSERT INTO windows VALUES(?,?,?,?,?,?)", pending)
        connection.commit()
        if any(not counts[d] for d in DOMAINS):
            raise ValueError("All three qualified train domains are required; no quota filler")
        if baseline_window_boundary > previous + 1:
            raise ValueError("Baseline boundary exceeds complete union")
        connection.execute("CREATE INDEX domain_priority ON windows(domain,priority,globalid)")
        connection.commit()
        for domain in DOMAINS:
            total, batch = 0, []
            with (output / f"{domain}.i64").open("xb") as stream:
                for index, count, cohort, genre in connection.execute(
                        "SELECT globalid,target,cohort,genre FROM windows WHERE domain=? ORDER BY priority,globalid", (domain,)):
                    total += count
                    batch.append((index, count, total, cohort, genre_ids[genre]))
                    if len(batch) == 8192:
                        np.asarray(batch, dtype="<i8").tofile(stream); batch.clear()
                if batch:
                    np.asarray(batch, dtype="<i8").tofile(stream)
            if total != targets[domain]:
                raise ValueError("External permutation lost domain capacity")
    finally:
        connection.close()
    definition = permutation_definition(permutation_seed, source_manifest_sha256)
    manifest = {"kind": INDEX_KIND, "source_manifest_sha256": source_manifest_sha256,
        "max_window_targets": max_window_targets, "columns": COLUMNS, "dtype": "<i8", "split": "train",
        "total_windows": sum(counts.values()), "total_unique_target_positions": sum(targets.values()),
        "permutation_seed": permutation_seed, "permutation": definition,
        "permutation_definition_sha256": object_sha(definition), "baseline_window_boundary": baseline_window_boundary,
        "genres": list(genre_ids),
        "metadata_database": {"path": database.name, "bytes": database.stat().st_size, "sha256": sha(database)},
        "source_cohort_targets": dict(cohort_targets), "source_genre_targets": dict(genre_targets),
        "source_cohort_domain_targets": {label: {d: cohort_domain[(i, d)] for d in DOMAINS}
                                         for i, label in enumerate(("baseline", "new"))},
        "indexes": {d: {"path": f"{d}.i64", "bytes": (output / f"{d}.i64").stat().st_size,
                         "sha256": sha(output / f"{d}.i64"), "windows": counts[d], "targets": targets[d]} for d in DOMAINS},
        "scope": "Seeded domain-local permutation of all qualified train window metadata; no token copy, packing, role change or replacement. Genre is original document metadata, unspecified where not supplied."}
    path = output / "manifest.json"
    with path.open("x") as handle:
        json.dump(manifest, handle, indent=2, allow_nan=False); handle.write("\n")
    return path


@dataclass(frozen=True)
class WindowRef:
    domain: str
    source_window_index: int
    domain_window_index: int
    target_count: int
    scheduled_target_start: int
    scheduled_target_end: int


class DomainExhausted(RuntimeError):
    """The requested mixture cannot continue without repeating a domain."""

    def __init__(self, details):
        self.details = details
        super().__init__("Finite domain quota exhausted; no cycling or renormalization: " + json.dumps(details, sort_keys=True))


class DomainAwareSampler:
    """Deterministic integer weighted-fair scheduling of immutable windows.

    Profile weights are fixed and versioned; both profiles share one immutable
    metadata index. State advances on ``next_ref``. Save its state in the same checkpoint as
    the optimizer/target mask; a failed optimizer update must resume the last
    committed checkpoint, rather than saving this uncommitted iterator state.
    """

    def __init__(self, manifest: str | Path, *, profile=DEFAULT_PROFILE, report_interval=10_000_000):
        self.manifest_path = Path(manifest).resolve()
        self.root = self.manifest_path.parent
        self.manifest = m = json.loads(self.manifest_path.read_text())
        self.manifest_sha256 = sha(self.manifest_path)
        self.profile = profile
        self.weights = profile_weights(profile)
        self.profile_definition_sha256 = object_sha({"profile": profile, "weights": self.weights})
        if set(self.weights) != set(DOMAINS) or any(type(v) is not int or v <= 0 for v in self.weights.values()):
            raise ValueError("Three positive integer domain weights required")
        self.weight_total = sum(self.weights.values())
        self.report_interval = positive_int(report_interval, "report_interval")
        if (m.get("kind") != INDEX_KIND or m.get("split") != "train" or m.get("columns") != COLUMNS
                or m.get("dtype") != "<i8" or not valid_sha(m.get("source_manifest_sha256"))
                or set(m.get("indexes", {})) != set(DOMAINS)):
            raise ValueError("Qualified train domain index contract differs")
        self.max_window_targets = positive_int(m["max_window_targets"], "max_window_targets")
        positive_int(m["total_windows"], "total_windows")
        positive_int(m["total_unique_target_positions"], "total_unique_target_positions")
        self.permutation_seed = m.get("permutation_seed")
        if type(self.permutation_seed) is not int or not 0 <= self.permutation_seed < 2**63:
            raise ValueError("Invalid permutation seed")
        definition = permutation_definition(self.permutation_seed, m["source_manifest_sha256"])
        self.permutation_definition_sha256 = object_sha(definition)
        if m.get("permutation") != definition or m.get("permutation_definition_sha256") != self.permutation_definition_sha256:
            raise ValueError("Permutation definition binding differs")
        boundary, genres = m.get("baseline_window_boundary"), m.get("genres")
        if (type(boundary) is not int or not 0 <= boundary <= m["total_windows"] or not isinstance(genres, list)
                or not genres or len(set(genres)) != len(genres)
                or any(not isinstance(g, str) or not g or len(g) > 200 for g in genres)):
            raise ValueError("Cohort boundary or source genre dictionary differs")
        db_ref = m.get("metadata_database", {})
        database = self.root / db_ref.get("path", "")
        if (database.resolve() != database or not database.is_relative_to(self.root) or not database.is_file()
                or database.is_symlink() or database.stat().st_size != db_ref.get("bytes") or sha(database) != db_ref.get("sha256")):
            raise ValueError("Pinned source metadata database differs")
        connection = sqlite3.connect("file:" + str(database) + "?mode=ro&immutable=1", uri=True)
        seen = np.zeros((m["total_windows"] + 7) // 8, dtype=np.uint8)
        self.indexes = {}
        seen_count, cohort_counts, genre_counts, cohort_domain = 0, Counter(), Counter(), Counter()
        try:
            if connection.execute("SELECT count(*),min(globalid),max(globalid) FROM windows").fetchone() != (m["total_windows"], 0, m["total_windows"] - 1):
                raise ValueError("Global source metadata coverage differs")
            for domain in DOMAINS:
                ref = m["indexes"][domain]
                positive_int(ref["targets"], "domain_targets")
                path = self.root / ref["path"]
                if (path.resolve() != path or not path.is_relative_to(self.root) or path.is_symlink()
                        or type(ref["windows"]) is not int or ref["windows"] < 1
                        or ref["bytes"] != ref["windows"] * len(COLUMNS) * 8
                        or path.stat().st_size != ref["bytes"] or sha(path) != ref["sha256"]):
                    raise ValueError("Domain index path, size or SHA256 differs")
                index = np.memmap(path, dtype="<i8", mode="r", shape=(ref["windows"], len(COLUMNS)))
                previous_targets, previous_priority = 0, None
                expected = iter(connection.execute("SELECT globalid,target,cohort,genre,priority FROM windows WHERE domain=? ORDER BY priority,globalid", (domain,)))
                for start in range(0, len(index), 65_536):
                    chunk = index[start:start + 65_536]
                    ids = chunk[:, 0]
                    if (np.any(ids < 0) or np.any(ids >= m["total_windows"])
                            or len(np.unique(ids)) != len(ids) or np.any(chunk[:, 1] < 1)
                            or np.any(chunk[:, 1] > self.max_window_targets)
                            or not np.array_equal(chunk[:, 2], np.cumsum(chunk[:, 1], dtype=np.int64) + previous_targets)
                            or not np.array_equal(chunk[:, 3], (ids >= boundary).astype(np.int64))
                            or np.any(chunk[:, 4] < 0) or np.any(chunk[:, 4] >= len(genres))):
                        raise ValueError("Domain index coverage, attributes or cumulative totals differ")
                    slots = ids >> 3; bits = (1 << (ids & 7)).astype(np.uint8)
                    if np.any(seen[slots] & bits):
                        raise ValueError("Source window repeated across domain indexes")
                    np.bitwise_or.at(seen, slots, bits); seen_count += len(ids)
                    for row in chunk:
                        globalid, count, cumulative, cohort, genre_id = map(int, row)
                        sql = next(expected, None)
                        rank = permutation_priority(self.permutation_seed, m["source_manifest_sha256"], domain, globalid)
                        if (sql is None or sql != (globalid, count, cohort, genres[genre_id], rank)
                                or (previous_priority is not None and (rank, globalid) <= previous_priority)):
                            raise ValueError("Domain permutation priority order or SQLite source attributes differ")
                        previous_priority = rank, globalid
                        cohort_counts["new" if cohort else "baseline"] += count
                        genre_counts[genres[genre_id]] += count; cohort_domain[(cohort, domain)] += count
                    previous_targets = int(chunk[-1, 2])
                if next(expected, None) is not None or previous_targets != ref["targets"]:
                    raise ValueError("Domain target capacity differs")
                self.indexes[domain] = index
            if (seen_count != m["total_windows"] or sum(len(a) for a in self.indexes.values()) != m["total_windows"]
                    or sum(int(a[-1, 2]) for a in self.indexes.values()) != m["total_unique_target_positions"]
                    or dict(cohort_counts) != m.get("source_cohort_targets") or dict(genre_counts) != m.get("source_genre_targets")
                    or {label: {d: cohort_domain[(i, d)] for d in DOMAINS} for i, label in enumerate(("baseline", "new"))} != m.get("source_cohort_domain_targets")):
                raise ValueError("Complete source coverage/capacity/genre/cohort totals differ")
        finally:
            connection.close()
        self.cursors = dict.fromkeys(DOMAINS, 0)
        self.served = dict.fromkeys(DOMAINS, 0)
        self.total = 0; self.current_block = dict.fromkeys(DOMAINS, 0)
        self.completed_blocks = []
        # Weighted least-served virtual-time spread <= max_window/min(weight).
        self.prefix_error_bound = (self.max_window_targets * max(self.weights.values())
                                   + min(self.weights.values()) - 1) // min(self.weights.values())
        self.block_error_bound = 2 * self.prefix_error_bound

    def _remaining(self):
        return {d: self.manifest["indexes"][d]["targets"] - self.served[d] for d in DOMAINS}

    def _less_served(self, left, right):
        return self.served[left] * self.weights[right] < self.served[right] * self.weights[left]

    def _choose(self):
        if all(self.cursors[d] == len(self.indexes[d]) for d in DOMAINS):
            raise StopIteration("All finite supervised positions scheduled once")
        lowest = DOMAINS[0]
        for domain in DOMAINS[1:]:
            if self._less_served(domain, lowest):
                lowest = domain
        tied = [d for d in DOMAINS if self.served[d] * self.weights[lowest] == self.served[lowest] * self.weights[d]]
        available = [d for d in tied if self.cursors[d] < len(self.indexes[d])]
        if not available:
            raise DomainExhausted({"required_domains": tied, "scheduled_targets": self.total,
                                   "domain_targets": deepcopy(self.served), "remaining_targets": self._remaining(),
                                   "policy": "stop; retain unscheduled data; no repeat, cycling, renormalization or quota filler"})
        return available[0]

    def _block(self, counts, start, end):
        targets = end - start
        errors = {d: counts[d] - self.weights[d] * targets / self.weight_total for d in DOMAINS}
        passed = all(abs(counts[d] * self.weight_total - self.weights[d] * targets)
                     <= self.block_error_bound * self.weight_total for d in DOMAINS)
        return {"start_targets": start, "end_targets": end, "targets": targets,
                "domain_targets": dict(counts), "domain_fractions": {d: counts[d] / targets for d in DOMAINS},
                "deviation_targets": errors, "max_absolute_deviation_targets": max(map(abs, errors.values())),
                "error_bound_targets": self.block_error_bound, "bounded_deviation_passed": passed,
                "complete_10M_block": targets == 10_000_000,
                "complete_configured_block": targets == self.report_interval}

    def next_ref(self):
        domain = self._choose(); ordinal = self.cursors[domain]
        source_index, count, _ = map(int, self.indexes[domain][ordinal, :3])
        begin = self.total; remaining = count
        while remaining:
            take = min(remaining, self.report_interval - self.total % self.report_interval)
            self.current_block[domain] += take; self.total += take; remaining -= take
            if self.total % self.report_interval == 0:
                block = self._block(self.current_block, self.total - self.report_interval, self.total)
                if not block["bounded_deviation_passed"]:
                    raise ValueError("Domain target deviation exceeded declared block bound")
                self.completed_blocks.append(block); self.current_block = dict.fromkeys(DOMAINS, 0)
        self.cursors[domain] += 1; self.served[domain] += count
        if any(abs(self.served[d] * self.weight_total - self.weights[d] * self.total)
               > self.prefix_error_bound * self.weight_total for d in DOMAINS):
            raise ValueError("Domain target deviation exceeded declared prefix bound")
        return WindowRef(domain, source_index, ordinal, count, begin, self.total)

    def __iter__(self):
        return self

    def __next__(self):
        return self.next_ref()

    def report(self):
        blocks = deepcopy(self.completed_blocks)
        if self.total % self.report_interval:
            blocks.append(self._block(self.current_block, self.total - self.total % self.report_interval, self.total))
        return {"kind": "alice.m62.domain-schedule-report.v2", "index_manifest_sha256": self.manifest_sha256,
                "source_manifest_sha256": self.manifest["source_manifest_sha256"],
                "permutation_seed": self.permutation_seed, "permutation_definition_sha256": self.permutation_definition_sha256,
                "profile": self.profile, "profile_definition_sha256": self.profile_definition_sha256,
                "weights": dict(self.weights), "target_fractions": {d: self.weights[d] / self.weight_total for d in DOMAINS},
                "scheduled_unique_source_windows": sum(self.cursors.values()), "scheduled_target_positions": self.total,
                "domain_targets": deepcopy(self.served), "remaining_unscheduled_targets": self._remaining(),
                "report_interval_targets": self.report_interval, "blocks": blocks,
                "prefix_error_bound_targets": self.prefix_error_bound, "block_error_bound_targets": self.block_error_bound,
                "exhaustion_policy": "stop; no cycling or renormalization", "token_payloads_read_by_sampler": 0,
                "cross_document_packing": False, "training_performed": False,
                "continuous_without_replacement_capacity": self.continuous_capacity(),
                "actual_minus_continuous_capacity_floor": self.total - self.continuous_capacity()["floor_target_positions"]}

    def continuous_capacity(self):
        """Exact-ratio continuous bound, distinct from whole-window rounding.

        The deterministic schedule may straddle this bound by the reported
        prefix tolerance. It cannot continue after its required domain is
        exhausted, and never repeats windows to fill the remaining quotas.
        """
        capacity = {d: self.manifest["indexes"][d]["targets"] for d in DOMAINS}
        limiting = DOMAINS[0]
        for d in DOMAINS[1:]:
            if capacity[d] * self.weights[limiting] < capacity[limiting] * self.weights[d]:
                limiting = d
        tied = [d for d in DOMAINS
                if capacity[d] * self.weights[limiting] == capacity[limiting] * self.weights[d]]
        return {"floor_target_positions": capacity[limiting] * self.weight_total // self.weights[limiting],
                "limiting_domains": tied, "domain_capacity": capacity,
                "scope": "Maximum continuous exact-ratio capacity; actual finite whole-window policy has bounded rounding deviation."}

    def state_dict(self):
        value = {"kind": STATE_KIND, "index_manifest_sha256": self.manifest_sha256,
                 "source_manifest_sha256": self.manifest["source_manifest_sha256"],
                 "permutation_seed": self.permutation_seed, "permutation_definition_sha256": self.permutation_definition_sha256,
                "profile": self.profile, "profile_definition_sha256": self.profile_definition_sha256,
                 "weights": dict(self.weights), "report_interval": self.report_interval,
                 "cursors": deepcopy(self.cursors), "served": deepcopy(self.served), "total": self.total,
                 "current_block": deepcopy(self.current_block), "completed_blocks": deepcopy(self.completed_blocks)}
        return {**value, "integrity_sha256": object_sha(value)}

    def load_state_dict(self, state):
        state = deepcopy(state); digest = state.pop("integrity_sha256", None)
        if digest != object_sha(state):
            raise ValueError("Sampler state integrity SHA256 differs")
        if (state.get("kind") != STATE_KIND or state.get("index_manifest_sha256") != self.manifest_sha256
                or state.get("source_manifest_sha256") != self.manifest["source_manifest_sha256"]
                or state.get("permutation_seed") != self.permutation_seed
                or state.get("permutation_definition_sha256") != self.permutation_definition_sha256
                or state.get("profile") != self.profile
                or state.get("profile_definition_sha256") != self.profile_definition_sha256
                or state.get("weights") != self.weights or state.get("report_interval") != self.report_interval):
            raise ValueError("Sampler Resume manifest/configuration differs")
        for field in ("cursors", "served", "current_block"):
            if set(state[field]) != set(DOMAINS) or any(type(n) is not int or n < 0 for n in state[field].values()):
                raise ValueError("Invalid sampler state counters")
        for d in DOMAINS:
            cursor = state["cursors"][d]
            if cursor > len(self.indexes[d]) or state["served"][d] != (int(self.indexes[d][cursor - 1, 2]) if cursor else 0):
                raise ValueError("Resume counters differ from finite indexed prefixes")
        total = state["total"]
        if type(total) is not int or total < 0 or total != sum(state["served"].values()):
            raise ValueError("Resume total differs from served positions")
        if len(state["completed_blocks"]) != total // self.report_interval or sum(state["current_block"].values()) != total % self.report_interval:
            raise ValueError("Resume block accounting differs")
        combined = Counter(state["current_block"])
        for i, block in enumerate(state["completed_blocks"]):
            if (set(block["domain_targets"]) != set(DOMAINS)
                    or any(type(n) is not int or n < 0 for n in block["domain_targets"].values())):
                raise ValueError("Invalid resumed block domain counters")
            expected = self._block(block["domain_targets"], i * self.report_interval, (i + 1) * self.report_interval)
            if block != expected or not block["bounded_deviation_passed"] or sum(block["domain_targets"].values()) != self.report_interval:
                raise ValueError("Resume block reports differ")
            combined.update(block["domain_targets"])
        if dict(combined) != state["served"]:
            raise ValueError("Resume block/domain totals differ")
        if any(abs(state["served"][d] * self.weight_total - self.weights[d] * total)
               > self.prefix_error_bound * self.weight_total for d in DOMAINS):
            raise ValueError("Resume domain prefix exceeds declared target bound")
        self.cursors = state["cursors"]; self.served = state["served"]; self.total = total
        self.current_block = state["current_block"]; self.completed_blocks = state["completed_blocks"]

    def load_window(self, source, ref: WindowRef):
        """Return the original single-document row, with no tensor mutation."""
        if source.manifest_sha256 != self.manifest["source_manifest_sha256"]:
            raise ValueError("Lazy source manifest differs from sampler pin")
        if (ref.domain not in DOMAINS or not 0 <= ref.domain_window_index < len(self.indexes[ref.domain])
                or tuple(map(int, self.indexes[ref.domain][ref.domain_window_index, :2])) != (ref.source_window_index, ref.target_count)):
            raise ValueError("Window reference differs from indexed identity")
        row = source.window(ref.source_window_index); meta = row["meta"]
        if (meta["domain"] != ref.domain or meta["target_count"] != ref.target_count or not meta.get("doc_id")
                or np.asarray(row["targets"]).ndim != 1 or np.count_nonzero(np.asarray(row["targets"]) != -100) != ref.target_count):
            raise ValueError("Lazy row domain/document/actual target mask differs")
        return row
