"""Disk-backed, model-blind M6.0 historical exclusion and split assignment.

The index contains *blocking* history, including heldout and rejected material;
it is never a training source. Exact matching is exhaustive within this index.
Near matching uses bottom-64 five-gram anchors followed by full Jaccard. It is a
bounded surface filter, not an all-pairs or semantic/translation guarantee.
Overflow rejects the candidate rather than silently truncating its comparison.
Only one document and bounded candidates are decompressed at a time.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
import heapq
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
from urllib.parse import urlsplit
import zlib


VERSION = "alice.m60.disk-dedup.v2"
ROLES = ("train", "validation", "test")


def normalized(text: str, domain: str) -> str:
    if domain == "code":
        return text
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def fingerprint(text: str, domain: str) -> str:
    kind = "code:" if domain == "code" else "prose:"
    return hashlib.sha256((kind + normalized(text, domain)).encode()).hexdigest()


def features(text: str, domain: str) -> set[bytes]:
    # Kept compatible with historical M51--M54 cached sketches. NFKC is an
    # additional EXACT check; it is not mixed into these historical features.
    value = text if domain == "code" else text.casefold()
    tokens = re.findall(r"\w+|[^\w\s]", value) if domain == "code" else re.findall(r"\w+", value)
    if len(tokens) < 5:
        return {hashlib.blake2b(value.encode(), digest_size=8).digest()}
    return {hashlib.blake2b(" ".join(tokens[i:i + 5]).encode(), digest_size=8).digest()
            for i in range(len(tokens) - 4)}


def bottom_sketch(grams: set[bytes]) -> bytes:
    return b"".join(heapq.nsmallest(64, grams))


def _group(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _group_ids(values) -> tuple[str, ...]:
    if isinstance(values, str):
        values = (values,)
    result = tuple(sorted({_group(x) for x in values if isinstance(x, str) and x.strip()}))
    if any(len(x) > 4096 for x in result):
        raise ValueError("Unbounded group identifier")
    return result


def related_groups(metadata: dict, text: str | None = None) -> tuple[str, ...]:
    """Explicit source/work/project/translation/synthetic aliases, never guesses.

    Acquisition must supply missing canonical work/translation IDs. A title or
    surface similarity does not establish that two books are unrelated.
    """
    values = []
    for key in ("group", "group_id", "work_id", "work", "translation_group"):
        if isinstance(metadata.get(key), str):
            values.append(metadata[key])
    for key, prefix in (("plot_id", "plot:"), ("topic_id", "topic:"),
                        ("source_task_id", "synthetic-task:")):
        if isinstance(metadata.get(key), str):
            values.append(prefix + metadata[key])
    if re.fullmatch(r"Q\d+", str(metadata.get("qid", "")), re.I):
        values.append("wikidata:" + metadata["qid"])
    for value in metadata.get("original_creator_keys", []):
        if isinstance(value, str):
            values.append("pg-author:" + value)
    for agent in metadata.get("creative_agents", []):
        if isinstance(agent, dict) and agent.get("publisher_agent_uri"):
            values.append("pg-author:" + agent["publisher_agent_uri"])
    repository = metadata.get("repository")
    if isinstance(repository, str) and re.fullmatch(r"[^/:\s]+/[^/:\s]+", repository):
        values.append("project:" + repository.removesuffix(".git"))
    for key in ("source_url", "contributors_url"):
        value = metadata.get(key)
        if not isinstance(value, str):
            continue
        url = urlsplit(value)
        parts = url.path.strip("/").split("/")
        if url.hostname in ("github.com", "raw.githubusercontent.com") and len(parts) >= 2:
            values.append("project:" + "/".join(parts[:2]).removesuffix(".git"))
    if text is not None and metadata.get("provenance_class", metadata.get("category")) == "synthetic_verified":
        # Conservatively block mechanical name/number replacements. This is a
        # surface heuristic in addition to explicit task/topic/plot families.
        abstract = re.sub(r"\b[A-ZА-ЯЁ][a-zа-яё]+\b", "NAME", text)
        abstract = re.sub(r"\d+(?:[.,]\d+)?", "NUMBER", abstract)
        values.append("synthetic-template:" + fingerprint(abstract, "en"))
    return _group_ids(values)


@dataclass(frozen=True)
class Decision:
    accepted: bool
    reason: str | None = None
    duplicate_id: str | None = None
    candidates_checked: int = 0
    split: str | None = None


@dataclass(frozen=True)
class PreparedFeatures:
    domain: str
    raw_sha: str
    normalized_sha: str
    grams: frozenset[bytes]
    sketch: bytes


class GroupSplitConflict(ValueError):
    pass


class DedupIndex:
    def __init__(self, path, *, max_candidates=128, near_threshold=.8,
                 max_document_chars=1_000_000, split_seed=6060, readonly=False):
        if not 1 <= max_candidates <= 4096 or not 0 < near_threshold <= 1:
            raise ValueError("Invalid bounded near-filter policy")
        self.path = Path(path)
        self.max_candidates = max_candidates
        self.near_threshold = near_threshold
        self.max_document_chars = max_document_chars
        self.split_seed = split_seed
        self.readonly = readonly
        self.counters = Counter()
        existed = self.path.exists()
        if readonly:
            self.db = sqlite3.connect(f"file:{self.path.resolve()}?mode=ro&immutable=1", uri=True)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(self.path)
            if existed:
                # Refuse v1 BEFORE any CREATE/PRAGMA write. Migration always
                # targets a new file; historical private indexes stay intact.
                version = self.db.execute("SELECT value FROM metadata WHERE key='version'").fetchone()
                if version != (VERSION,):
                    self.db.close()
                    raise ValueError("Wrong dedup index version; use a new v2 copy")
            self.db.execute("PRAGMA journal_mode=DELETE")
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);
                CREATE TABLE IF NOT EXISTS documents(
                  id INTEGER PRIMARY KEY,external_id TEXT UNIQUE NOT NULL,
                  raw_sha TEXT NOT NULL,normalized_sha TEXT NOT NULL,domain TEXT NOT NULL,
                  split TEXT NOT NULL,historical INTEGER NOT NULL,sketch BLOB NOT NULL,
                  text BLOB NOT NULL,provenance_json TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS exact_raw ON documents(raw_sha);
                CREATE INDEX IF NOT EXISTS exact_normalized ON documents(normalized_sha);
                CREATE TABLE IF NOT EXISTS fingerprints(
                  digest TEXT PRIMARY KEY,document_id INTEGER NOT NULL) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS anchors(anchor BLOB,document_id INTEGER,
                  PRIMARY KEY(anchor,document_id)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS groups(group_id TEXT PRIMARY KEY,
                  split TEXT NOT NULL,historical INTEGER NOT NULL);
            """)
            self.db.execute("INSERT OR IGNORE INTO metadata VALUES('version',?)", (VERSION,))
            self.db.commit()
        version = self.db.execute("SELECT value FROM metadata WHERE key='version'").fetchone()
        if version != (VERSION,):
            self.db.close()
            raise ValueError("Wrong dedup index version")

    def _text(self, text, domain):
        if not isinstance(text, str) or domain not in ("ru", "en", "code"):
            raise ValueError("Text/domain contract")
        if not text or len(text) > self.max_document_chars:
            raise ValueError("Document exceeds the explicit per-document RAM bound")

    def _role(self, split, historical=False):
        split = "validation" if split == "dev" else split
        if split not in ROLES and not (historical and split == "unknown"):
            raise ValueError("Unknown split")
        return split

    def prepare(self, text, domain):
        self._text(text, domain)
        grams = frozenset(features(text, domain))
        return PreparedFeatures(domain, hashlib.sha256(text.encode()).hexdigest(),
                                fingerprint(text, domain), grams, bottom_sketch(grams))

    def _prepared(self, text, domain, prepared):
        if prepared is None:
            return self.prepare(text, domain)
        if not isinstance(prepared, PreparedFeatures) or prepared.domain != domain or prepared.raw_sha != hashlib.sha256(text.encode()).hexdigest():
            raise ValueError("Prepared features belong to a different text/domain")
        return prepared

    def assign_split(self, group_ids, requested=None):
        groups = _group_ids(group_ids)
        if not groups:
            if requested is None:
                raise ValueError("A canonical related group is required")
            return self._role(requested)
        existing = [self.db.execute("SELECT split,historical FROM groups WHERE group_id=?", (x,)).fetchone()
                    for x in groups]
        existing = [x for x in existing if x]
        if any(x[1] for x in existing):
            raise GroupSplitConflict("Historical group is excluded from all new corpus roles")
        roles = {x[0] for x in existing}
        if len(roles) > 1:
            raise GroupSplitConflict("Related aliases connect existing different splits")
        if requested is not None:
            requested = self._role(requested)
            if roles and roles != {requested}:
                raise GroupSplitConflict("Requested role conflicts with related group")
            return requested
        if roles:
            return next(iter(roles))
        number = int.from_bytes(hashlib.sha256(f"{self.split_seed}:{groups[0]}".encode()).digest()[:8], "big") % 100
        return "test" if number < 2 else "validation" if number < 4 else "train"

    def check(self, text, domain, *, group_ids=(), split=None, prepared=None):
        self._text(text, domain)
        groups = _group_ids(group_ids)
        for value in groups:
            old = self.db.execute("SELECT historical FROM groups WHERE group_id=?", (value,)).fetchone()
            if old and old[0]:
                self.counters['historical_group'] += 1
                return Decision(False, "historical_group", duplicate_id=value)
        try:
            role = self.assign_split(groups, requested=split) if groups or split is not None else None
        except GroupSplitConflict:
            self.counters['group_split_conflict'] += 1
            return Decision(False, "group_split_conflict")
        raw = hashlib.sha256(text.encode()).hexdigest()
        found = self.db.execute("SELECT d.external_id FROM fingerprints f JOIN documents d ON d.id=f.document_id WHERE f.digest IN (?,?) LIMIT 1",
                                ('raw:' + raw, 'normalized:' + fingerprint(text, domain))).fetchone()
        if found:
            self.counters['exact'] += 1
            return Decision(False, "exact", found[0], split=role)
        prepared = self._prepared(text, domain, prepared)
        grams, sketch = prepared.grams, prepared.sketch
        anchors = [sketch[i:i + 8] for i in range(0, len(sketch), 8)]
        marks = ",".join("?" for _ in anchors)
        minimum = max(1, min(4, len(anchors) // 4))
        candidates = self.db.execute(f"""SELECT document_id,COUNT(*) AS shared FROM anchors
            WHERE anchor IN ({marks}) GROUP BY document_id HAVING COUNT(*)>=?
            ORDER BY shared DESC,document_id LIMIT ?""", (*anchors, minimum, self.max_candidates + 1)).fetchall()
        if len(candidates) > self.max_candidates:
            self.counters['near_candidate_overflow'] += 1
            return Decision(False, "near_candidate_overflow", candidates_checked=0, split=role)
        for checked, (number, _) in enumerate(candidates, 1):
            old = self.db.execute("SELECT external_id,text,domain FROM documents WHERE id=?", (number,)).fetchone()
            other = features(zlib.decompress(old[1]).decode(), old[2])
            if len(grams & other) / max(1, len(grams | other)) >= self.near_threshold:
                self.counters['near'] += 1
                return Decision(False, "near", old[0], checked, role)
        self.counters['novel'] += 1
        return Decision(True, candidates_checked=len(candidates), split=role)

    def register(self, text, domain, *, doc_id, split, group_ids=(), historical=False,
                 provenance=None, sketch=None, prepared=None):
        """Register only after quality/tokenization acceptance, or seed history.

        Historical duplicates merge into one payload while retaining every group
        alias. For new material call check() first; register() rejects exact
        duplicates and conflicting group roles itself as a final guard.
        """
        if self.readonly:
            raise ValueError("Read-only exclusion index")
        self._text(text, domain)
        role = self._role(split, historical)
        groups = _group_ids(group_ids)
        if not historical:
            self.assign_split(groups, requested=role)
        raw = hashlib.sha256(text.encode()).hexdigest()
        exact = fingerprint(text, domain)
        old = self.db.execute("SELECT d.id,d.historical FROM fingerprints f JOIN documents d ON d.id=f.document_id WHERE f.digest IN (?,?) LIMIT 1",
                              ('raw:' + raw, 'normalized:' + exact)).fetchone()
        if old and not historical:
            raise ValueError("Exact duplicate was not admitted")
        if old and not old[1]:
            raise ValueError("History cannot be inserted after new corpus acquisition")
        if not old:
            sketch = self._prepared(text, domain, prepared).sketch if sketch is None else bytes(sketch)
            anchors = [sketch[i:i + 8] for i in range(0, len(sketch), 8)]
            if not anchors or len(sketch) % 8 or len(anchors) > 64 or anchors != sorted(set(anchors)):
                raise ValueError("Malformed bottom-64 sketch")
            cursor = self.db.execute("INSERT INTO documents(external_id,raw_sha,normalized_sha,domain,split,historical,sketch,text,provenance_json) VALUES(?,?,?,?,?,?,?,?,?)",
                                     (doc_id, raw, exact, domain, role, int(historical), sketch,
                                      zlib.compress(text.encode(), 1), json.dumps(provenance or {}, sort_keys=True)))
            number = cursor.lastrowid
            self.db.executemany("INSERT INTO anchors VALUES(?,?)", [(a, number) for a in anchors])
        else:
            number = old[0]
        # A merged payload may have several raw/normalizer representations.
        # Every observed fingerprint remains searchable, including CODE/PROSE
        # bridges and normalized prose variants whose original bytes differ.
        self.db.executemany("INSERT OR IGNORE INTO fingerprints VALUES(?,?)",
                            [('raw:' + raw, number), ('normalized:' + exact, number)])
        for value in groups:
            previous = self.db.execute("SELECT split,historical FROM groups WHERE group_id=?", (value,)).fetchone()
            if previous:
                if not historical and (previous[1] or previous[0] != role):
                    raise GroupSplitConflict("Related group changed after check")
                # Mixed *historical* project aliases are conservatively blocked;
                # their existence is recorded rather than rewriting old splits.
                combined = previous[0] if previous[0] == role else "mixed"
                self.db.execute("UPDATE groups SET split=?,historical=? WHERE group_id=?",
                                (combined, int(historical or previous[1]), value))
            else:
                self.db.execute("INSERT INTO groups VALUES(?,?,?)", (value, role, int(historical)))
        return number

    def statistics(self):
        return {"kind": VERSION, "documents": self.db.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
                "historical_documents": self.db.execute("SELECT COUNT(*) FROM documents WHERE historical=1").fetchone()[0],
                "groups": self.db.execute("SELECT COUNT(*) FROM groups").fetchone()[0],
                "mixed_historical_aliases": self.db.execute("SELECT COUNT(*) FROM groups WHERE historical=1 AND split='mixed'").fetchone()[0],
                "anchors": self.db.execute("SELECT COUNT(*) FROM anchors").fetchone()[0],
                "fingerprint_aliases": self.db.execute("SELECT COUNT(*) FROM fingerprints").fetchone()[0],
                "current_process_decisions": dict(self.counters), "max_candidates": self.max_candidates,
                "near_threshold": self.near_threshold, "max_document_chars": self.max_document_chars,
                "near_scope": "bottom64 inverted anchor candidate retrieval, full five-gram Jaccard confirmation; overflow rejects; no all-pairs/semantic guarantee"}

    def commit(self):
        if not self.readonly:
            self.db.commit()

    def close(self):
        self.commit()
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if exc[0] is not None and not self.readonly:
            self.db.rollback()
        self.close()
