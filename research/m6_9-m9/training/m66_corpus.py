"""M66 source-coordinate corpus and a separately scheduled, document-local view."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np

from training.m50_corpus import TOKENIZER_SHA256
from training.m51_corpus import M51Corpus
from training.m61_corpus import LazySegment
from training.m63_corpus import M63Corpus
from training.m63_metadata import metadata_leaf, typed_attributes

ROOT = Path(__file__).resolve().parents[1]
KIND = "alice.m66.qualified-corpus.v1"
PARENT_PATH = "data/m6_3/corpus-v1/manifest.json"
PARENT_SHA = "88701a25ac27ed9bd4b9fa20855cf7765eb8a9493a2e923be1a49ca426baace5"
DOMAINS = ("ru", "en", "code")
ORIGINS = ("HUMAN", "SYNTH", "UNKNOWN")
PROOF_FLAGS = ("all_original_labels_preserved", "no_cross_document_windows", "train_heldout_isolation_preserved")


def need(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked(ref, root=None):
    root = ROOT if root is None else Path(root)
    relative = Path(ref["path"])
    need(not relative.is_absolute() and ".." not in relative.parts, "Unsafe M66 reference")
    path = root / relative
    need(path.resolve() == path.absolute() and path.is_relative_to(root) and path.is_file(), "Aliased M66 reference")
    need(path.stat().st_size == ref["bytes"] and sha(path) == ref["sha256"], "M66 reference SHA/size differs")
    return path


def reference(path):
    path = Path(path)
    return {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size, "sha256": sha(path)}


def verify_proof(manifest, flags, allow_unqualified):
    if manifest.get("qualified") is not True:
        need(allow_unqualified, "Pending M66 artifact requires explicit audit-only access")
        return
    proof = json.loads(checked(manifest["qualification"]).read_text())
    pending = json.loads(checked(proof["pending_manifest"]).read_text())
    pending.update(qualified=True, qualification=manifest["qualification"])
    need(proof.get("passed") is True and pending == manifest and all(proof.get(f) is True for f in flags),
         "M66 qualification does not bind the exact manifest")
    if "unique_train_targets" in manifest:
        need(proof.get("actual_unique_train_targets") == manifest["unique_train_targets"]
             and proof.get("train_windows") == manifest["train_windows"], "M66 proof capacities differ")


class M66Corpus:
    """Immutable M63 plus whole-window extensions; no implicit old-human replay."""
    def __init__(self, path, *, allow_unqualified=False, guard=lambda: None):
        path = Path(path).absolute()
        if path.is_dir():
            path /= "manifest.json"
        need(path.resolve() == path and path.is_relative_to(ROOT / "data/m6_6"), "New unaliased M66 namespace required")
        self.manifest_path, self.manifest_sha256 = path, sha(path)
        self.manifest = m = json.loads(path.read_text())
        need(m.get("kind") == KIND and m.get("split") == "train" and m.get("tokenizer_sha256") == TOKENIZER_SHA256,
             "M66 train/tokenizer contract differs")
        verify_proof(m, PROOF_FLAGS, allow_unqualified)
        parent = m["parent_manifest"]
        need(parent["path"] == PARENT_PATH and parent["sha256"] == PARENT_SHA, "Immutable M63 parent differs")
        self.parent = M63Corpus(checked(parent))
        self.extensions, self.ends, self.cache = [], [len(self.parent)], OrderedDict()
        seen, seen_sha = {parent["path"]}, {parent["sha256"]}
        for item in m["extensions"]:
            guard(); segment_path = checked(item["manifest"])
            need(item["manifest"]["path"] not in seen and item["manifest"]["sha256"] not in seen_sha,
                 "Repeated M66 extension would replay source windows")
            seen.add(item["manifest"]["path"]); seen_sha.add(item["manifest"]["sha256"])
            need(item.get("novelty") in ("new", "inherited"), "Explicit inherited/new provenance required")
            segment = LazySegment(segment_path, "train")
            selection = None
            if item.get("selection"):
                index = checked(item["selection"])
                need(index.is_relative_to(ROOT / "data/m6_6") and index.stat().st_size % 8 == 0, "New M66 selection required")
                selection = np.memmap(index, mode="r", dtype="<u8") if index.stat().st_size else np.empty(0, dtype="<u8")
                need(not len(selection) or (int(selection[-1]) < len(segment)
                     and np.all(selection[1:] > selection[:-1])), "Repeated/out-of-range M66 selected window")
            overlay = None
            if item.get("metadata"):
                metadata = checked(item["metadata"])
                need(metadata.is_relative_to(ROOT / "data/m6_6"), "New M66 metadata namespace required")
                overlay = sqlite3.connect(metadata.as_uri() + "?mode=ro&immutable=1", uri=True)
                overlay.execute("PRAGMA query_only=ON"); overlay.execute("PRAGMA cache_size=-8192")
            self.extensions.append((segment, selection, overlay, item))
            self.ends.append(self.ends[-1] + (len(segment) if selection is None else len(selection)))
        self.split, self.sequence_length, self.seed = "train", 1024, m.get("order_seed", 6606)
        self.tokenizer_sha256 = TOKENIZER_SHA256
        totals = Counter(self.parent.manifest["targets_by_domain"]); new = 0
        for index in range(len(self.parent), len(self)):
            guard(); row = self.window_metadata(index)
            totals[row["domain"]] += row["target_count"]
            if row["novelty"] == "new":
                new += row["target_count"]
        need(m["train_windows"] == len(self) and m["unique_train_targets"] == sum(totals.values())
             and m["targets_by_domain"] == {d: totals[d] for d in DOMAINS}
             and m["new_unique_train_targets"] == new, "Actual finite M66 source capacities differ")
        self.info = {"total_actual_targets": sum(totals.values()), "targets_by_domain": dict(totals),
                     "windows": len(self), "finite_nonrepeating": True, "document_local": True,
                     "new_unique_train_targets": new}

    def __len__(self):
        return self.ends[-1]

    def _location(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError("Window outside finite M66 corpus")
        origin = bisect_right(self.ends, index)
        if origin == 0:
            return self.parent, index, None, {"cohort": "M63", "collector": "historical", "novelty": "inherited"}
        source, selection, overlay, item = self.extensions[origin - 1]
        local = index - self.ends[origin - 1]
        return source, local if selection is None else int(selection[local]), overlay, item

    def source_location(self, index):
        source, local, _, _ = self._location(index)
        return metadata_leaf(source, local)

    def window_metadata(self, index):
        source, local, overlay, item = self._location(index)
        leaf, raw = metadata_leaf(source, local); no, start, count = map(int, raw)
        key = leaf.manifest_sha256, no, id(overlay)
        if key not in self.cache:
            doc = leaf.connection.execute("SELECT doc_id,domain,source_id,metadata_json FROM documents WHERE doc_no=?", (no,)).fetchone()
            need(doc is not None and doc[1] in DOMAINS, "Original M66 metadata missing")
            original = json.loads(doc[3] or "{}")
            typed = typed_attributes(original, doc[1], doc[2])
            annotation = {}
            if overlay is not None:
                row = overlay.execute("SELECT metadata_json FROM documents WHERE doc_id=?", (doc[0],)).fetchone()
                if row:
                    annotation = json.loads(row[0])
            origin = annotation.get("origin", original.get("origin", "SYNTH" if typed["synthetic_source"] else "UNKNOWN"))
            need(origin in ORIGINS, "Origin must be HUMAN/SYNTH/UNKNOWN")
            need(not typed["synthetic_source"] or origin != "HUMAN", "Synthetic source cannot become HUMAN")
            origin_basis = annotation.get("origin_basis") or original.get("origin_basis") or (
                "qualified_synthetic_source" if typed["synthetic_source"] else "unclassified")
            need(origin == "UNKNOWN" or origin_basis != "unclassified" or bool(annotation.get("evidence")),
                 "Explicit HUMAN/SYNTH origin requires preserved evidence or origin_basis")
            values = {"domain": doc[1], "doc_id": doc[0], "topic": annotation.get("topic", original.get("topic", "Unknown")),
                      "genre": annotation.get("genre", typed["genre"]), "origin": origin,
                      "family": annotation.get("family", original.get("family", doc[2])),
                      "is_swe": annotation.get("is_swe", doc[1] == "code"),
                      "is_encyclopedic": annotation.get("is_encyclopedic", typed["genre"] == "Encyclopedic"),
                      "origin_basis": origin_basis,
                      "cohort": item.get("cohort", "unknown"), "collector": item.get("collector", "unknown"), "novelty": item["novelty"]}
            need(all(isinstance(values[k], str) and 0 < len(values[k]) <= 4096 for k in ("topic", "genre", "family"))
                 and type(values["is_swe"]) is bool and type(values["is_encyclopedic"]) is bool, "Invalid M66 typed metadata")
            self.cache[key] = values
            if len(self.cache) > 8192:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return {**self.cache[key], "window_index": index, "target_count": count,
                "leaf_manifest_sha256": leaf.manifest_sha256, "doc_no": no, "input_start": start}

    def iter_window_metadata(self):
        for index in range(len(self)):
            yield self.window_metadata(index)

    def window(self, index):
        source, local, _, item = self._location(index)
        result = source.window(local)
        result["meta"].update(window_index=index, m66_cohort=item.get("cohort"), m66_novelty=item["novelty"])
        return result

    def target_count_in_batch(self, index, batch_size):
        need(type(index) is int and index >= 0 and type(batch_size) is int and batch_size > 0, "Invalid M66 batch cursor")
        if index * batch_size >= len(self):
            raise StopIteration("Finite M66 corpus exhausted")
        return sum(int(self.source_location(i)[1][2]) for i in range(index * batch_size, min((index + 1) * batch_size, len(self))))

    batch = M51Corpus.batch


class ScheduledM66Corpus:
    """Frozen sampler order mapped to unchanged original document-local windows."""
    def __init__(self, source, sampler_manifest, *, allow_unqualified=False):
        from training.m66_sampler import M66Sampler
        sampler = M66Sampler(sampler_manifest, allow_unqualified=allow_unqualified)
        need(sampler.manifest["source_manifest_sha256"] == source.manifest_sha256, "M66 schedule/source mismatch")
        need(len(sampler.order) == len(source), "M66 schedule does not cover the complete source")
        self.source, self.order = source, sampler.order
        self.manifest_sha256 = hashlib.sha256((source.manifest_sha256 + ":" + sampler.manifest_sha256).encode()).hexdigest()
        self.seed, self.sequence_length, self.split = sampler.manifest["seed"], 1024, "train"
        self.info = dict(source.info); self.tokenizer_sha256 = TOKENIZER_SHA256

    def __len__(self):
        return len(self.order)

    def window(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        result = self.source.window(int(self.order[index]))
        result["meta"].update(source_window_index=int(self.order[index]), window_index=index)
        return result

    def source_location(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError(index)
        return self.source.source_location(int(self.order[index]))

    def iter_window_metadata(self):
        for index, original in enumerate(self.order):
            row = self.source.window_metadata(int(original))
            yield {**row, "window_index": index, "source_window_index": int(original)}

    def target_count_in_batch(self, index, batch_size):
        need(type(index) is int and index >= 0 and type(batch_size) is int and batch_size > 0, "Invalid scheduled batch cursor")
        if index * batch_size >= len(self):
            raise StopIteration("Finite scheduled M66 corpus exhausted")
        return sum(int(self.source.source_location(int(self.order[i]))[1][2]) for i in range(index * batch_size, min((index + 1) * batch_size, len(self))))

    batch = M51Corpus.batch
