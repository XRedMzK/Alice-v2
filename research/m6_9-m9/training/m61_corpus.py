"""Versioned M6.1 CLM shards and a lazy union with the immutable qualified M6.0 corpus.

Each row belongs to one document. Targets partition [text tokens, EOS] exactly
once; BOS is context only. No recurrent state or attention crosses documents.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import time
import zlib

import numpy as np

from alice.native.tokenizer import NativeTokenizer
from training.m50_corpus import TOKENIZER, TOKENIZER_SHA256, token_byte_lengths
from training.m51_corpus import M51Corpus, VERSION, sha

ROOT = Path(__file__).resolve().parents[1]
KIND = "alice.m61.large-corpus.v1"
DOMAINS = ("ru", "en", "code")
SPLITS = ("train", "validation", "test")
SCHEMA = """CREATE TABLE documents(
doc_no INTEGER PRIMARY KEY,doc_id TEXT UNIQUE,domain TEXT,group_id TEXT,
source_id TEXT,title TEXT,source_url TEXT,revision TEXT,token_shard TEXT,
token_offset INTEGER,sequence_tokens INTEGER,text_utf8_bytes INTEGER,
text_sha256 TEXT,order_key TEXT,text BLOB,metadata_json TEXT);
CREATE INDEX doc_order ON documents(order_key,doc_id);"""


def dump_new(path, value):
    path = Path(path)
    with path.open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        handle.write("\n")


def reference(root, path):
    path, root = Path(path), Path(root)
    return {"path": str(path.relative_to(root)), "bytes": path.stat().st_size, "sha256": sha(path)}


class SegmentWriter:
    """Append to a NEW namespace, then seal once; unfinished roots are unqualified."""

    def __init__(self, root, *, seed=6000, shard_tokens=16_000_000):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=False)
        self.seed, self.shard_tokens = seed, shard_tokens
        self.tokenizer = NativeTokenizer(TOKENIZER)
        if self.tokenizer.artifact_hash != TOKENIZER_SHA256:
            raise ValueError("Production tokenizer differs")
        self.byte_lengths = token_byte_lengths(self.tokenizer)
        self.connections, self.shards, self.open_shards = {}, {}, {}
        self.counts, self.doc_no = Counter(), 0
        self.sealed, self.failed = False, False
        for split in SPLITS:
            folder = self.root / ("closed_test" if split == "test" else split)
            folder.mkdir()
            connection = sqlite3.connect(folder / "documents.sqlite")
            connection.execute("PRAGMA cache_size=-32768")
            connection.executescript(SCHEMA)
            self.connections[split] = connection
        # A disk-backed registry covers every split, avoiding both an unbounded
        # in-memory group table and separate-DB duplicate-ID loopholes.
        self.registry = self.connections["train"]
        self.registry.executescript("""CREATE TABLE writer_identities(
            doc_id TEXT PRIMARY KEY,group_id TEXT NOT NULL,split TEXT NOT NULL);
            CREATE INDEX writer_group_roles ON writer_identities(group_id,split);""")

    @property
    def train_targets(self):
        return sum(self.counts["train", d, "targets"] for d in DOMAINS)

    def _shard(self, split, domain, count):
        current = self.open_shards.get((split, domain))
        if current is None or current["sequence_tokens"] + count > self.shard_tokens:
            if current:
                for handle in current["handles"]:
                    handle.flush()
                    handle.close()
            number = sum(s["split"] == split and s["domain"] == domain for s in self.shards.values())
            key = f"{split}-{domain}-{number:05d}"
            folder = self.root / ("closed_test/shards" if split == "test" else "shards")
            folder.mkdir(parents=True, exist_ok=True)
            paths = [folder / (key + suffix) for suffix in (".tokens.u16", ".bytes.u16")]
            current = {"key": key, "split": split, "domain": domain,
                       "sequence_tokens": 0, "paths": paths,
                       "handles": [path.open("xb") for path in paths]}
            self.shards[key] = current
            self.open_shards[split, domain] = current
        return current

    def add(self, record, text, *, ids=None):
        if self.sealed or self.failed:
            raise ValueError("Sealed or failed corpus is immutable")
        domain, split = record["domain"], record["split"]
        if domain not in DOMAINS or split not in SPLITS:
            raise ValueError("Unknown domain/split")
        if record["rights_category"] not in ("verified", "synthetic_verified"):
            raise ValueError("Unqualified rights")
        identity, group = record["id"], record["group_id"]
        if not isinstance(identity, str) or not identity or not isinstance(group, str) or not group:
            raise ValueError("Document and related-group identities are required")
        if self.registry.execute("SELECT 1 FROM writer_identities WHERE doc_id=?", (identity,)).fetchone():
            raise ValueError("Document identity already exists in the corpus")
        old_role = self.registry.execute("SELECT split FROM writer_identities WHERE group_id=? LIMIT 1", (group,)).fetchone()
        if old_role is not None and old_role[0] != split:
            raise ValueError("Related group crosses roles")
        ids = self.tokenizer.encode_user_text(text) if ids is None else list(ids)
        if not ids or any(type(i) is not int or i < 7 or i >= 32768 for i in ids) or self.tokenizer.decode(ids) != text:
            raise ValueError("Literal production BPE validation failed")
        raw = text.encode("utf-8")
        weights = self.byte_lengths[np.asarray(ids)]
        if int(weights.sum()) != len(raw):
            raise ValueError("Byte accounting differs")
        order = hashlib.sha256(f"{self.seed}:{identity}".encode()).hexdigest()
        metadata = {**record, "source_text_sha256": hashlib.sha256(raw).hexdigest(),
                    "literal_tokens": len(ids), "supervised_targets": len(ids) + 1}
        # Validate required provenance and metadata before any shard append.
        source_id, source_url, revision = record["source_id"], record["source_url"], record["revision"]
        encoded_metadata = json.dumps(metadata, ensure_ascii=False, sort_keys=True, allow_nan=False)
        compressed = zlib.compress(raw, 1)
        try:
            self.registry.execute("INSERT INTO writer_identities VALUES(?,?,?)", (identity, group, split))
            shard = self._shard(split, domain, len(ids) + 2)
            offset = shard["sequence_tokens"]
            np.asarray([1, *ids, 2], dtype="<u2").tofile(shard["handles"][0])
            np.asarray([0, *weights, 0], dtype="<u2").tofile(shard["handles"][1])
            shard["sequence_tokens"] += len(ids) + 2
            self.connections[split].execute("INSERT INTO documents VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                self.doc_no + 1, identity, domain, group, source_id, record.get("title", ""),
                source_url, revision, shard["key"], offset, len(ids) + 2,
                len(raw), metadata["source_text_sha256"], order, compressed, encoded_metadata))
        except BaseException:
            # An I/O/SQL failure after a partial append cannot be qualified by
            # seal(); keep the new namespace for diagnosis instead.
            self.failed = True
            raise
        self.doc_no += 1
        self.counts[split, domain, "targets"] += len(ids) + 1
        self.counts[split, domain, "documents"] += 1
        self.counts[split, domain, "utf8_bytes"] += len(raw)
        if self.doc_no % 500 == 0:
            for connection in self.connections.values():
                connection.commit()
        return len(ids) + 1

    def seal(self, *, sources, reason):
        if self.sealed or self.failed:
            raise ValueError("Segment already sealed or failed; cannot qualify")
        for current in self.open_shards.values():
            for handle in current["handles"]:
                handle.flush()
                handle.close()
        shard_refs = {}
        for key, value in self.shards.items():
            shard_refs[key] = {"split": value["split"], "domain": value["domain"],
                               "sequence_tokens": value["sequence_tokens"],
                               "tokens": reference(self.root, value["paths"][0]),
                               "byte_counts": reference(self.root, value["paths"][1])}
        splits = {}
        for split, connection in self.connections.items():
            connection.commit()
            folder = self.root / ("closed_test" if split == "test" else split)
            index_path = folder / "windows-s1024.i64"
            count, by_domain = 0, Counter()
            with index_path.open("xb") as handle:
                for number, n, domain in connection.execute(
                        "SELECT doc_no,sequence_tokens,domain FROM documents ORDER BY order_key,doc_id"):
                    for start in range(0, n - 1, 1024):
                        targets = min(1024, n - 1 - start)
                        handle.write(struct.pack("<qqq", number, start, targets))
                        count += 1
                        by_domain[domain] += targets
            connection.close()
            splits[split] = {"documents": sum(self.counts[split, d, "documents"] for d in DOMAINS),
                             "supervised_targets": sum(by_domain.values()),
                             "database": reference(self.root, folder / "documents.sqlite"),
                             "indexes": {"1024": {**reference(self.root, index_path), "count": count,
                                                   "actual_targets_by_domain": dict(by_domain)}}}
        manifest = {"kind": VERSION, "m61_segment_version": 1, "qualified": True,
                    "created_unix": time.time(), "order_seed": self.seed,
                    "tokenizer": {"path": str(TOKENIZER.relative_to(ROOT)), "sha256": TOKENIZER_SHA256},
                    "splits": splits, "shards": shard_refs, "sources": sources,
                    "statistics": {s: {d: {k: self.counts[s, d, k] for k in
                                           ("documents", "targets", "utf8_bytes")} for d in DOMAINS} for s in SPLITS},
                    "stop_reason": reason, "document_local": True, "cross_document_packing": False,
                    "target_definition": "Each text token plus one genuine EOS per document; BOS is context only."}
        dump_new(self.root / "manifest.json", manifest)
        self.sealed = True
        return reference(ROOT, self.root / "manifest.json")


class LazySegment(M51Corpus):
    """Existing audited window implementation, without scanning every row on load."""

    def __init__(self, manifest_path, split="train", *, allow_closed_test=False):
        if split not in SPLITS or (split == "test" and not allow_closed_test):
            raise PermissionError("Unknown/closed split")
        self.manifest_path = Path(manifest_path).resolve()
        self.root = self.manifest_path.parent
        self.manifest, self.manifest_sha256 = json.loads(self.manifest_path.read_text()), sha(self.manifest_path)
        if (self.manifest["kind"] != VERSION or not self.manifest.get("qualified")
                or self.manifest["tokenizer"]["sha256"] != TOKENIZER_SHA256
                or sha(TOKENIZER) != TOKENIZER_SHA256):
            raise ValueError("Unqualified segment/tokenizer")
        self.split, self.sequence_length, self.seed, self.window_limit = split, 1024, self.manifest["order_seed"], None
        self._verified, self._maps = {}, OrderedDict()
        entry = self.manifest["splits"][split]
        database = self._file(entry["database"])
        self.connection = sqlite3.connect(f"file:{database}?mode=ro&immutable=1", uri=True)
        self.connection.row_factory = sqlite3.Row
        index = entry["indexes"]["1024"]
        path = self._file(index)
        self.windows = (np.memmap(path, mode="r", dtype="<i8", shape=(index["count"], 3))
                        if index["count"] else np.empty((0, 3), dtype="<i8"))
        self._count = len(self.windows)
        self.tokenizer = NativeTokenizer(TOKENIZER)
        self.tokenizer_sha256, self.corpus_source_sha256 = TOKENIZER_SHA256, sha(Path(__file__))
        self.info = {"total_actual_targets": entry["supervised_targets"], "documents": entry["documents"]}


class M61Corpus:
    def __init__(self, root, split="train", *, allow_closed_test=False, allow_unqualified=False):
        self.manifest_path = Path(root)
        if self.manifest_path.is_dir():
            self.manifest_path /= "manifest.json"
        self.manifest_path = self.manifest_path.resolve()
        self.manifest_sha256 = sha(self.manifest_path)
        self.manifest = json.loads(self.manifest_path.read_text())
        if self.manifest["kind"] != KIND or self.manifest["tokenizer_sha256"] != TOKENIZER_SHA256:
            raise ValueError("M6 corpus identity differs")
        if not self.manifest.get("qualified") and not allow_unqualified:
            raise ValueError("Pending corpus requires explicit audit-only unqualified access")
        from training.m54_corpus import M54Corpus
        self.segments, self.ends, running = [], [], 0
        refs = [self.manifest["baseline_manifest"], *self.manifest["new_segments"]]
        seen_paths, seen_digests = set(), set()
        for index, entry in enumerate(refs):
            literal = ROOT / entry["path"]
            path = literal.resolve()
            if (not path.is_relative_to(ROOT) or path != literal.absolute() or not path.is_file()
                    or path in seen_paths or entry["sha256"] in seen_digests):
                raise ValueError("Duplicate, aliased or escaping union manifest")
            if sha(path) != entry["sha256"]:
                raise ValueError("Union input manifest changed")
            seen_paths.add(path); seen_digests.add(entry["sha256"])
            if index == 0:
                if entry["sha256"] != "8c1f47b6d264785aca3ae528f74be35d3b0b610ab2df166df8e25d7c83cfef40":
                    raise ValueError("M61 must preserve the exact qualified M60 source")
                from training.m60_corpus import M60Corpus
                segment = M60Corpus(path, split=split, allow_closed_test=allow_closed_test)
            else:
                segment = LazySegment(path, split, allow_closed_test=allow_closed_test)
            if segment.manifest_sha256 != entry["sha256"]:
                raise ValueError("Union manifest changed while loading its segment")
            self.segments.append(segment)
            running += len(segment)
            self.ends.append(running)
        self.sequence_length, self.split = 1024, split
        self.info = {"total_actual_targets": sum(s.info["total_actual_targets"] for s in self.segments),
                     "windows": running, "finite_nonrepeating": True, "document_local": True}
        if split == "train" and self.info["total_actual_targets"] != self.manifest["unique_train_targets"]:
            raise ValueError("Union target count differs")

    def __len__(self):
        return self.ends[-1]

    def window(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("Window outside finite union")
        segment = bisect_right(self.ends, index)
        local = index - (self.ends[segment - 1] if segment else 0)
        result = self.segments[segment].window(local)
        result["meta"]["window_index"] = index
        result["meta"]["m61_origin_segment"] = segment
        return result

    @staticmethod
    def _metadata(segment, index):
        if hasattr(segment, "window_metadata"):
            return segment.window_metadata(index)
        if hasattr(segment, "segments"):
            origin, local, n = map(int, segment.windows[index])
            domain, count = M61Corpus._metadata(segment.segments[origin], local)
            if n != count:
                raise ValueError("Nested window target count differs")
            return domain, count
        no, _, count = map(int, segment.windows[index])
        return segment._doc(no)["domain"], count

    def iter_window_metadata(self):
        if self.split != "train":
            raise PermissionError("Domain scheduling metadata is train-only")
        offset = 0
        for segment in self.segments:
            if hasattr(segment, "iter_window_metadata"):
                for row in segment.iter_window_metadata():
                    yield {**row, "window_index": offset + row["window_index"]}
                offset += len(segment)
                continue
            for index in range(len(segment)):
                domain, count = self._metadata(segment, index)
                yield {"window_index": offset + index, "domain": domain, "target_count": count}
            offset += len(segment)
