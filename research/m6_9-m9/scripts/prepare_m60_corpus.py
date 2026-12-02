"""Finite, explicitly invoked M6 acquisition/curation; never launches training.

Inputs are a frozen source plan and the independently built historical/QID
indexes. Failed or exhausted sources stop their branch, not a repetition epoch.
Only sealed segments enter the union. The archive HDD is never opened.
"""
from __future__ import annotations

import argparse
import bz2
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tarfile
import time
import urllib.parse
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from training.m60_corpus import SegmentWriter, KIND, TOKENIZER_SHA256, dump_new, reference, sha
from training.m60_dedup import DedupIndex, related_groups, features, bottom_sketch, fingerprint, PreparedFeatures

_WORKER_TOKENIZER = None


def source_role_policy(record, source):
    if source["kind"] != "dialogue":
        return record, None
    if record.get("upstream_split") == "validation" or record.get("requested_split") == "validation":
        return None, "upstream_dialogue_validation_exclusion"
    # Exported trees have no cross-tree translation IDs. Keep the WHOLE
    # admitted collection in one role; upstream validation is exclusion-only.
    return {**record, "work_id": record.get("work_id", record["group_id"]),
            "group_id": "dialogue-collection:" + source["repository"] + ":" + source["revision"],
            "requested_split": "train",
            "corpus_split_policy": "Whole source collection train-only; upstream validation excluded; original tree retained as work subgroup."}, None


def prepare_candidate(candidate):
    """CPU-heavy BPE/fingerprints in a bounded worker, never a corpus-sized tensor."""
    global _WORKER_TOKENIZER
    record, text, reason = candidate
    if reason:
        return record, text, reason, None, None
    if len(text) > 1_000_000:
        return record, text, "document_ram_bound", None, None
    # Every adapter crosses the same hygiene boundary. Public-source review
    # labels and per-book rights checks do not replace content/privacy checks.
    reason = quality_reason(text, record["domain"])
    if reason:
        return record, text, reason, None, None
    if _WORKER_TOKENIZER is None:
        from alice.native.tokenizer import NativeTokenizer
        from training.m50_corpus import TOKENIZER
        _WORKER_TOKENIZER = NativeTokenizer(TOKENIZER)
        if _WORKER_TOKENIZER.artifact_hash != TOKENIZER_SHA256:
            raise ValueError("Worker production tokenizer differs")
    ids = _WORKER_TOKENIZER.encode_user_text(text)
    if not 128 <= len(ids) <= 262144:
        return record, text, "token_length", None, None
    grams = frozenset(features(text, record["domain"]))
    prepared = PreparedFeatures(record["domain"], hashlib.sha256(text.encode()).hexdigest(),
                                fingerprint(text, record["domain"]), grams, bottom_sketch(grams))
    return record, text, None, prepared, ids


def prepare_wiki_candidate(item):
    return prepare_candidate(preprocess_wiki(item))


def quality_reason(text, domain):
    """Conservative public-source hygiene; no matched personal values are logged."""
    from scripts.prepare_m52_panels import private_reason
    if not 300 <= len(text.encode("utf-8")) <= 4 * 2**20:
        return "text_length"
    if "\ufffd" in text or any(ord(c) < 32 and c not in "\n\r\t" for c in text):
        return "damaged_encoding_or_control"
    reason = private_reason(text)
    if reason:
        return reason
    if re.search(r"(?i)(-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY|\bAKIA[A-Z0-9]{16}\b)", text):
        return "private_key_or_access_key"
    if re.search(r"(?i)lorem ipsum|as an ai language model|as a large language model", text):
        return "template_or_unqualified_ai"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    meaningful_lines = ([line for line in lines if not re.fullmatch(r"[{}\[\]();,]+", line)]
                        if domain == "code" else lines)
    if len(meaningful_lines) >= 12 and max(Counter(meaningful_lines).values()) > max(4, len(meaningful_lines) // 5):
        return "repeated_lines"
    words = re.findall(r"\w+", text)
    if len(words) < 60:
        return "too_few_words"
    # Newlines are not required for artificial repetition. Bound the temporary
    # n-gram table per document; copied function bodies are covered as well as
    # repetitive prose, while ordinary C punctuation is not a lexical gram.
    sample = [word.casefold() for word in words[:65536]]
    if len(sample) >= 200:
        grams = Counter(tuple(sample[i:i + 5]) for i in range(len(sample) - 4))
        n = len(sample) - 4
        if len(grams) < .15 * n or max(grams.values()) > max(12, n // 12):
            return "artificial_ngram_repetition"
    if domain != "code":
        letters = sum(c.isalpha() for c in text)
        if letters / len(text) < .45:
            return "navigation_or_low_prose_density"
        cyrillic = len(re.findall(r"[А-Яа-яЁё]", text))
        latin = len(re.findall(r"[A-Za-z]", text))
        if domain == "ru" and cyrillic / max(1, letters) < .65:
            return "language_mismatch"
        if domain == "en" and latin / max(1, letters) < .8:
            return "language_mismatch"
    return None


def preprocess_wiki(item):
    from scripts.prepare_m51_corpus import plaintext, privacy_reason
    record, raw = item
    if not raw or len(raw.encode()) > 4 * 2**20:
        return record, None, "raw_length"
    reason = privacy_reason(raw, wiki=True)
    if reason:
        return record, None, reason
    if re.search(r"(?i)\{\{\s*(?:copyvio|copyright violation|non-free|fair use|копивио|нарушение авторских)", raw):
        return record, None, "source_rights_warning"
    text = plaintext(raw, record["title"])
    return record, text, quality_reason(text, record["domain"])


def bounded_ordered(pool, function, iterable, pending=16):
    """3.12 Executor.map eagerly consumes input; this wrapper bounds that queue."""
    source, queue = iter(iterable), deque()
    for _ in range(pending):
        try:
            queue.append(pool.submit(function, next(source)))
        except StopIteration:
            break
    while queue:
        yield queue.popleft().result()
        try:
            queue.append(pool.submit(function, next(source)))
        except StopIteration:
            pass


def wiki_records(path, source, qids, guard, stats):
    domain = source["domain"]
    with bz2.open(path, "rb") as handle:
        events = ET.iterparse(handle, events=("start", "end"))
        _, root = next(events)
        for event, element in events:
            if event != "end" or not element.tag.endswith("}page"):
                continue
            try:
                stats["pages_seen"] += 1
                if stats["pages_seen"] % 100 == 0:
                    guard()
                if element.findtext("{*}ns") != "0" or element.find("{*}redirect") is not None:
                    continue
                page_value = element.findtext("{*}id")
                if (not page_value or re.fullmatch(r"[0-9]{1,19}", page_value) is None
                        or not 1 <= int(page_value) <= 2**63 - 1):
                    stats["invalid_page_id"] += 1
                    continue
                page_id = int(page_value)
                found = qids.execute("SELECT qid FROM page_qid WHERE language=? AND page_id=?", (domain, page_id)).fetchone()
                if not found:
                    stats["missing_qid"] += 1
                    continue
                revision = element.find("{*}revision")
                rid = revision.findtext("{*}id") if revision is not None else None
                title, qid = element.findtext("{*}title") or "", found[0]
                if (not rid or re.fullmatch(r"[0-9]{1,19}", rid) is None or not 1 <= int(rid) <= 2**63 - 1 or not title.strip()
                        or not isinstance(qid, str) or re.fullmatch(r"Q[1-9]\d*", qid) is None):
                    stats["invalid_revision_or_identity"] += 1
                    continue
                raw = revision.findtext("{*}text") or ""
                record = {"id": f"m60:wiki:{domain}:{page_id}:{rid}", "domain": domain,
                          "group_id": "wikidata:" + qid, "qid": qid, "page_id": page_id,
                          "source_id": source["key"], "title": title, "revision": rid,
                          "revision_timestamp": revision.findtext("{*}timestamp"),
                          "source_url": f"https://{domain}.wikipedia.org/w/index.php?oldid={rid}",
                          "contributors_url": f"https://{domain}.wikipedia.org/w/index.php?title=" + urllib.parse.quote(title) + "&action=history",
                          "license": "CC-BY-SA-4.0", "rights_category": "verified",
                          "rights_evidence": source["rights_evidence"], "genre": "encyclopedic",
                          "attribution": f"{domain}.wikipedia.org contributors, {title}",
                          "source_container_sha256": source["source_sha256"],
                          "changes": "Removed wikitext templates/media/reference/math/third-party quotation tags; normalized paragraph whitespace; title prefixed."}
                yield record, raw
            finally:
                element.clear()
                root.clear()


CODE_SUFFIXES = {".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".go", ".rs", ".ts", ".js", ".java", ".py", ".scala", ".swift"}
SKIP_DIRS = {"vendor", "third_party", "thirdparty", "third-party", "external", "externals", "node_modules", "generated", "testdata", "test_data", "tests", "test", "testing", "fixtures", "samples", "examples"}
PERMISSIVE = {"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC", "Zlib", "BSL-1.0"}
GPL = {"GPL-2.0", "GPL-2.0-only", "GPL-2.0-or-later", "GPL-2.0+"}


def code_license(text, source, legal, path):
    """Small allowlist, exact SPDX terms; unresolved expressions are rejected."""
    identifiers = re.findall(r"SPDX-License-Identifier:\s*([^\n*]+)", text[:12000])
    if source.get("license_policy") == "linux-spdx":
        if len(identifiers) != 1:
            return None
        expression = identifiers[0].strip()
        if expression in GPL:
            return expression if any(p.endswith("/GPL-2.0") and b"GNU GENERAL PUBLIC LICENSE" in v
                                     for p, v in legal.items()) else None
        if expression in {x + " WITH Linux-syscall-note" for x in GPL}:
            return expression if (any(p.endswith("Linux-syscall-note") for p in legal)
                                  and any(p.endswith("/GPL-2.0") and b"GNU GENERAL PUBLIC LICENSE" in v
                                          for p, v in legal.items())) else None
        # Single explicit permissive SPDX identifier is also independently valid.
        return expression if expression in PERMISSIVE else None
    expression = identifiers[0].strip() if len(identifiers) == 1 else source.get("license") if not identifiers else None
    if expression not in PERMISSIVE:
        return None
    for name, raw in legal.items():
        ancestor = name.rsplit("/", 1)[0] if "/" in name else ""
        if not ancestor or path.startswith(ancestor + "/"):
            if re.search(rb"(?i)(GNU (?:GENERAL|LESSER)|Mozilla Public|non.commercial|proprietary)", raw):
                return None
    if re.search(r"(?i)(GNU (?:GENERAL|LESSER)|Mozilla Public|non.commercial|proprietary)", text[:12000]) and not identifiers:
        return None
    return expression


def code_records(path, source, evidence, guard, stats):
    from scripts.prepare_m54_corpus import legal_source_body
    legal = {}
    with tarfile.open(path, "r|*") as archive:
        for item in archive:
            guard()
            name = "/".join(item.name.split("/")[1:])
            leaf = name.rsplit("/", 1)[-1].upper()
            if item.isfile() and item.size < 500000 and (leaf.startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")) or name.startswith("LICENSES/")
                                                       or name == "Documentation/process/license-rules.rst"):
                if not name or ".." in Path(name).parts or Path(name).is_absolute():
                    raise ValueError("Unsafe license archive path")
                raw = archive.extractfile(item).read()
                legal[name] = raw
                target = evidence / "licenses" / source["key"] / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open("xb") as handle:
                    handle.write(raw)
    if not legal:
        raise ValueError("No archived upstream license")
    with tarfile.open(path, "r|*") as archive:
        for item in archive:
            guard()
            if not item.isfile() or not 300 <= item.size <= 4 * 2**20:
                continue
            name = "/".join(item.name.split("/")[1:])
            parts = Path(name).parts
            if not name or ".." in parts or Path(name).suffix not in CODE_SUFFIXES or any(p.lower() in SKIP_DIRS for p in parts):
                continue
            stats["code_files_seen"] += 1
            raw = archive.extractfile(item).read()
            try:
                text = raw.decode("utf-8")
            except UnicodeError:
                stats["non_utf8"] += 1
                continue
            if re.search(r"(?i)(auto.generated|automatically generated|DO NOT EDIT|generated (?:from|by|on))", text[:5000]):
                stats["generated_code"] += 1
                continue
            license_ = code_license(text, source, legal, name)
            if not license_:
                stats["unresolved_file_rights"] += 1
                continue
            text, notices = legal_source_body(text, Path(name).suffix)
            record = {"id": f"m60:code:{source['repository']}:{source['revision']}:{name}",
                      "domain": "code", "group_id": "project:" + source["repository"].casefold(),
                      "project": source["repository"], "source_id": source["key"], "title": name,
                      "revision": source["revision"], "source_url": f"https://github.com/{source['repository']}/blob/{source['revision']}/{name}",
                      "source_file_sha256": hashlib.sha256(raw).hexdigest(),
                      "source_container_sha256": source["source_sha256"], "rights_category": "verified",
                      "rights_evidence": source["rights_evidence"], "license": license_,
                      "requested_split": source.get("split", "train"),
                      "attribution_notice": "".join(x["text"] for x in notices),
                      "ancestor_license_paths": [p for p in legal if "/" not in p
                                                 or name.startswith(p.rsplit("/", 1)[0] + "/")
                                                 or p.startswith("LICENSES/") and
                                                 (p.endswith("GPL-2.0") or p.rsplit("/", 1)[-1] in license_)],
                      "genre": "source_code", "attribution": source["repository"] + " contributors; retained source copyright notices",
                      "changes": "Leading legal comments removed from training body and retained verbatim in metadata; code order otherwise preserved."}
            yield record, text, quality_reason(text, "code")


class Preparation:
    def __init__(self, plan, output, acquisition, *, plan_path=None):
        self.plan, self.output, self.acquisition = plan, Path(output).resolve(), acquisition
        self.plan_path = Path(plan_path or ROOT / "configs/m6_0/source_plan.json").resolve()
        if not self.plan_path.is_relative_to(ROOT) or json.loads(self.plan_path.read_text()) != plan:
            raise ValueError("Collector plan must be an exact saved local version")
        baseline = ROOT / plan["baseline_manifest"]
        baseline_audit = json.loads((ROOT / plan["baseline_audit"]["path"]).read_text())
        if (sha(ROOT / plan["baseline_audit"]["path"]) != plan["baseline_audit"]["sha256"]
                or not baseline_audit["passed"] or baseline_audit["manifest"]["sha256"] != sha(baseline)
                or baseline_audit["actual_unique_train_targets"] != sum(plan["baseline_targets_by_domain"].values())):
            raise ValueError("Baseline differs from its independent qualification")
        self.output.mkdir(parents=True, exist_ok=False)
        history_path = ROOT / plan["history_index"]
        history_receipt = json.loads((ROOT / plan["history_index_receipt"]).read_text())
        # The qualified historical exclusion index is immutable. Only its NEW
        # working copy receives new candidate fingerprints.
        self.output.joinpath("private").mkdir()
        active = self.output / "private/active_dedup.sqlite"
        original_sha = sha(history_path)
        expected_history = history_receipt["index"]
        if (expected_history["path"] != str(history_path.relative_to(ROOT))
                or expected_history["sha256"] != original_sha
                or expected_history["bytes"] != history_path.stat().st_size):
            raise ValueError("Historical exclusion index differs from the qualified receipt")
        acquisition.guard(reserve_bytes=history_path.stat().st_size)
        shutil.copy2(history_path, active)
        if sha(active) != original_sha:
            raise ValueError("Historical exclusion-index copy differs")
        dump_new(self.output / "private/history_copy_receipt.json", {
            "source": str(history_path.relative_to(ROOT)), "source_sha256": original_sha,
            "working_copy": str(active.relative_to(ROOT)), "history_receipt_passed": history_receipt["passed"]})
        if not history_receipt["passed"]:
            raise ValueError("Historical exclusion index has not passed audit")
        self.history = DedupIndex(active)
        qid_path = ROOT / plan["qid_index"]
        qid_receipt = json.loads((ROOT / plan["qid_receipt"]).read_text())
        if (not qid_receipt["passed"] or qid_receipt["index"]["path"] != plan["qid_index"]
                or qid_receipt["index"]["bytes"] != qid_path.stat().st_size
                or qid_receipt["index"]["sha256"] != sha(qid_path)):
            raise ValueError("Full QID map differs from qualified metadata")
        self.qids = sqlite3.connect(f"file:{qid_path}?mode=ro&immutable=1", uri=True)
        self.writer, self.segments, self.source_records, self.branch_records = None, [], {}, []
        self.counts = Counter(plan["baseline_targets_by_domain"])
        self.source_caps = {s["key"]: s.get("max_train_targets") for s in plan["sources"]}
        self.rejections, self.by_genre, self.by_source = Counter(), Counter(), Counter()
        self.source_documents, self.source_targets, self.source_dedup_checked = Counter(), Counter(), Counter()
        self.next_milestone = 0
        self.started = time.time()
        self.prepared_books = None
        self.last_guard = 0.
        self.last_pin_check = 0.
        producer_paths = [
            Path(__file__).resolve(), ROOT / "training/m60_corpus.py", ROOT / "training/m60_dedup.py",
            ROOT / "training/m60_baseline.py", ROOT / "scripts/audit_m60_corpus.py",
            ROOT / "training/m60_acquisition.py", self.plan_path,
            ROOT / "configs/m6_0/acquisition_budget.json"]
        for kind, name in (("dialogue", "m60_dialogue_sources.py"), ("stories", "m60_stories.py"),
                           ("roleplay", "m60_roleplay.py"), ("books", "m60_books.py"),
                           ("books", "m60_books_v2.py")):
            if any(s["kind"] == kind for s in plan["sources"]):
                producer_paths.append(ROOT / "scripts" / name)
        self.producer_pins = {str(path.relative_to(ROOT)): sha(path) for path in producer_paths}
        dump_new(self.output / "producer_pins.json", self.producer_pins)

    def guard(self):
        if time.monotonic() - self.last_guard >= 1:
            self.acquisition.guard()
            if (self.output / "STOP_AFTER_DOCUMENT").exists():
                from training.m60_acquisition import BudgetExceeded
                raise BudgetExceeded("Explicit owner stop marker; qualify only completed document data")
            ledger = json.loads(self.acquisition.ledger_path.read_text())
            reserve = self.plan.get("collection_cpu_reserve_core_s", 3600)
            if ledger["cpu_charged_core_s"] >= self.acquisition.budget["cpu_core_seconds_cap"] - reserve:
                from training.m60_acquisition import BudgetExceeded
                raise BudgetExceeded("Finite collection CPU allowance; final audit reserve retained")
            if time.time() >= self.plan["collection_stop_unix"]:
                from training.m60_acquisition import BudgetExceeded
                raise BudgetExceeded("Finite collection deadline; final audit reserve retained")
            self.last_guard = time.monotonic()
            if self.last_guard - self.last_pin_check >= 10:
                if any(sha(ROOT / name) != digest for name, digest in self.producer_pins.items()):
                    raise ValueError("Frozen producer/source plan changed while running")
                self.last_pin_check = self.last_guard

    def accept(self, record, text, reason=None, prepared=None, ids=None):
        self.guard()
        if reason:
            self.rejections[reason] += 1
            return
        if len(text) > self.history.max_document_chars:
            self.rejections["document_ram_bound"] += 1
            return
        fetched = self.source_records[record["source_id"]]
        record, rejected_role = source_role_policy(record, fetched)
        if rejected_role:
            self.rejections[rejected_role] += 1
            return
        container_sha = fetched["source_sha256"]
        if record.get("source_container_sha256", container_sha) != container_sha:
            raise ValueError("Document source container differs from the fetched immutable source")
        record = {**record, "source_container_sha256": container_sha}
        if record.get("rights_category") == "synthetic_verified":
            if "synthetic_verification" not in record and "qualification" in record:
                record["synthetic_verification"] = record["qualification"]
            if not record.get("synthetic_verification"):
                raise ValueError("Synthetic text has no completed verification proof")
        if fetched.get("publisher_genre") and record.get("genre") == "historical_book_prose":
            record = {**record, "genre": fetched["publisher_genre"],
                      "publisher_subjects": fetched.get("publisher_subjects", fetched.get("subjects", "")),
                      "publisher_genre_evidence": fetched["publisher_genre_evidence"]}
        domain = record["domain"]
        domain_cap = min(self.plan["final_domain_caps"][domain],
                         fetched.get("domain_cap_during_source", self.plan["final_domain_caps"][domain]))
        if self.counts[domain] >= domain_cap - 128:
            self.rejections["domain_budget"] += 1
            return
        groups = related_groups(record, text)
        for group in groups:
            row = self.history.db.execute("SELECT historical FROM groups WHERE group_id=?", (group,)).fetchone()
            if row and row[0]:
                self.rejections["historical_group"] += 1
                return
        prepared = self.history.prepare(text, domain) if prepared is None else prepared
        self.source_dedup_checked[record["source_id"]] += 1
        decision = self.history.check(text, domain, group_ids=groups,
                                      split=record.get("requested_split"), prepared=prepared)
        if not decision.accepted:
            self.rejections[decision.reason] += 1
            return
        if self.writer is None:
            self.writer = SegmentWriter(self.output / "segments" / f"segment-{len(self.segments):04d}")
        ids = self.writer.tokenizer.encode_user_text(text) if ids is None else ids
        if not 128 <= len(ids) <= 262144:
            self.rejections["token_length"] += 1
            return
        count = len(ids) + 1
        split = decision.split
        source_cap = self.source_caps.get(record["source_id"])
        if split == "train" and (self.counts[domain] + count > domain_cap
                                 or sum(self.counts.values()) + count > self.plan["target_unique_train_targets"]
                                 or source_cap is not None and self.by_source[record["source_id"]] + count > source_cap):
            self.rejections["whole_document_exceeds_remaining_budget"] += 1
            return
        record = {**record, "split": split, "related_group_ids": list(groups)}
        self.writer.add(record, text, ids=ids)
        self.history.register(text, domain, doc_id=record["id"], split=split,
                              group_ids=groups, provenance={"source_id": record["source_id"]}, prepared=prepared)
        self.source_documents[record["source_id"], split] += 1
        self.source_targets[record["source_id"], split] += count
        if split == "train":
            self.counts[domain] += count
            self.by_genre[domain + ":" + record["genre"]] += count
            self.by_source[record["source_id"]] += count
        if self.writer.doc_no % 250 == 0:
            self.history.commit()
            self.progress("CURATING")
        milestone_due = any(sum(self.counts.values()) >= milestone and
                            not (self.output / f"milestone-{milestone}").exists()
                            for milestone in self.plan["milestones"])
        if self.writer.train_targets >= self.plan["segment_target_positions"] or milestone_due:
            self.seal_segment("Independent milestone reached" if milestone_due else "Finite segment target reached")

    def progress(self, status):
        value = {"status": status, "unix_time": time.time(), "unique_train_targets": sum(self.counts.values()),
                 "targets_by_domain": dict(self.counts), "new_genre_targets": dict(self.by_genre),
                 "rejections": dict(self.rejections), "sealed_segments": len(self.segments),
                 "wall_s": time.time() - self.started}
        path = ROOT / "docs/evidence/m6_0/preparation_progress.json"
        temporary = path.with_suffix(".next.json")
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(path)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def seal_segment(self, reason):
        if self.writer is None:
            return
        self.history.commit()
        ref = self.writer.seal(sources=dict(self.source_records), reason=reason)
        self.segments.append(ref)
        self.writer = None
        self.progress("SEGMENT_SEALED")
        total = sum(self.counts.values())
        for milestone in self.plan["milestones"]:
            if total >= milestone and not (self.output / f"milestone-{milestone}").exists():
                self.publish(self.output / f"milestone-{milestone}", reason, independent_audit=True)

    def publish(self, folder, reason, *, independent_audit=False):
        folder.mkdir(exist_ok=False)
        baseline = ROOT / self.plan["baseline_manifest"]
        manifest = {"kind": KIND, "qualified": False, "tokenizer_sha256": TOKENIZER_SHA256,
                    "baseline_manifest": reference(ROOT, baseline), "new_segments": list(self.segments),
                    "unique_train_targets": sum(self.counts.values()), "targets_by_domain": dict(self.counts),
                    "new_genre_targets": dict(self.by_genre), "new_source_targets": dict(self.by_source),
                    "history_index_receipt": self.plan["history_index_receipt"],
                    "source_plan_sha256": sha(self.plan_path), "source_plan": reference(ROOT, self.plan_path),
                    "branch_records": self.branch_records, "stop_reason": reason,
                    "qualification": "Await independent CPU audit; no neural test scores/training used."}
        dump_new(folder / "manifest.pending.json", manifest)
        if independent_audit:
            import subprocess
            subprocess.run([sys.executable, str(ROOT / "scripts/audit_m60_corpus.py"),
                            "--manifest", str(folder / "manifest.pending.json"),
                            "--receipt", str(folder / "independent_audit.json")], check=True)
            # Promote by exclusive new manifest after an independent successful audit.
            result = json.loads((folder / "independent_audit.json").read_text())
            if not result["passed"]:
                raise ValueError("Independent corpus audit failed")
            manifest["qualified"] = True
            manifest["qualification"] = reference(ROOT, folder / "independent_audit.json")
            dump_new(folder / "manifest.json", manifest)

    def prepared_book(self, source):
        """Consume only the completed, separately qualified finite acquisition."""
        from training.m60_acquisition import AcquisitionError
        if self.prepared_books is None:
            path = ROOT / self.plan["books_preparation_receipt"]
            began = time.monotonic()
            while not path.exists():
                self.guard()
                if time.monotonic() - began > self.plan.get("books_ready_wait_s", 7200):
                    raise AcquisitionError("Finite book qualification did not finish within readiness allowance")
                time.sleep(1)
            receipt = json.loads(path.read_text())
            expected_plan = ROOT / self.plan["books_source_plan"]["path"]
            if (not receipt["passed"] or receipt["source_plan_sha256"] != sha(expected_plan)
                    or sha(expected_plan) != self.plan["books_source_plan"]["sha256"]):
                raise ValueError("Book qualification receipt/finite source plan differs")
            self.prepared_books = {entry["key"]: entry for entry in receipt["sources"]}
        entry = self.prepared_books.get(source["key"])
        if entry is None:
            return None
        for key in ("url", "id", "domain", "group_id", "revision", "publisher_rdf_sha256"):
            if entry[key] != source[key]:
                raise ValueError("Qualified book identity differs from frozen candidate: " + key)
        path = (ROOT / entry["local_path"]).resolve()
        if (not path.is_relative_to(ROOT / "data/m6_0/sources") or path.is_symlink()
                or sha(path) != entry["captured_sha256"]):
            raise ValueError("Qualified local book bytes differ")
        return {**source, **entry}, path

    def run(self):
        from training.m60_acquisition import AcquisitionError, BudgetExceeded
        reason = "Finite qualified source list exhausted; no repeated filler"
        try:
            with ProcessPoolExecutor(max_workers=self.plan["cpu_workers"]) as pool:
                for source in self.plan["sources"]:
                    self.guard()
                    active_cap = (min(self.plan["final_domain_caps"][source["domain"]],
                                      source.get("domain_cap_during_source", self.plan["final_domain_caps"][source["domain"]]))
                                  if source["domain"] in self.plan["final_domain_caps"] else None)
                    if (source["domain"] in self.plan["final_domain_caps"]
                            and self.counts[source["domain"]] >= active_cap - 128):
                        continue
                    stats, before, started = Counter(), dict(self.counts), time.time()
                    prior_rejections = self.rejections.copy()
                    try:
                        if source["kind"] == "books":
                            prepared = self.prepared_book(source)
                            if prepared is None:
                                self.branch_records.append({"source": source["key"], "new_train_targets": 0,
                                                            "stop": "Per-book format/rights/edition did not qualify"})
                                continue
                            source, path = prepared
                        else:
                            path = self.acquisition.fetch(source["url"], source["key"],
                                                          expected_bytes=source.get("expected_bytes"),
                                                          expected_sha1=source.get("expected_sha1"),
                                                          expected_sha256=source.get("expected_sha256"),
                                                          max_bytes=source.get("max_bytes", 2 << 30))
                    except BudgetExceeded:
                        raise
                    except AcquisitionError as error:
                        self.branch_records.append({"source": source["key"], "stop": "source acquisition failed",
                                                    "error_type": type(error).__name__, "error": str(error),
                                                    "new_train_targets": 0})
                        self.progress("BRANCH_STOPPED")
                        continue
                    source = {**source, "source_sha256": sha(path)}
                    self.source_records[source["key"]] = {**source, "local_path": str(path.relative_to(ROOT))}
                    if source["kind"] == "wiki":
                        records = bounded_ordered(pool, prepare_wiki_candidate, wiki_records(path, source, self.qids, self.guard, stats))
                    elif source["kind"] == "code":
                        records = bounded_ordered(pool, prepare_candidate, code_records(path, source, self.output, self.guard, stats))
                    elif source["kind"] == "dialogue":
                        from scripts.m60_dialogue_sources import dialogue_records
                        records = bounded_ordered(pool, prepare_candidate, dialogue_records(path, source, self.guard, stats))
                    elif source["kind"] == "stories":
                        from scripts.m60_stories import story_records
                        records = bounded_ordered(pool, prepare_candidate, story_records(path, source, self.guard, stats))
                    elif source["kind"] == "roleplay":
                        from scripts.m60_roleplay import roleplay_records
                        records = bounded_ordered(pool, prepare_candidate, roleplay_records(path, source, self.guard, stats))
                    elif source["kind"] == "books":
                        from scripts.m60_books_v2 import book_records
                        records = bounded_ordered(pool, prepare_candidate, book_records(path, source, self.guard, stats))
                    else:
                        raise ValueError("Source recipe not qualified: " + source["kind"])
                    for candidate in records:
                        stats["processed_candidates"] += 1
                        self.accept(*candidate)
                        if ((source["domain"] in self.plan["final_domain_caps"]
                             and self.counts[source["domain"]] >= active_cap - 128)
                                or source.get("max_train_targets") is not None
                                and self.by_source[source["key"]] >= source["max_train_targets"] - 128):
                            break
                    rejected_delta = self.rejections - prior_rejections
                    checked = self.source_dedup_checked[source["key"]]
                    self.branch_records.append({"source": source["key"], "domain": source["domain"],
                                                "wall_s": time.time() - started, "statistics": dict(stats),
                                                "accepted_documents_by_split": {s: self.source_documents[source["key"], s] for s in ("train", "validation", "test")},
                                                "accepted_targets_by_split": {s: self.source_targets[source["key"], s] for s in ("train", "validation", "test")},
                                                "rejection_counts": dict(rejected_delta), "dedup_checked_after_quality": checked,
                                                "exact_near_duplicate_fraction": (rejected_delta["exact"] + rejected_delta["near"]) / max(1, checked),
                                                "new_train_targets": sum(self.counts.values()) - sum(before.values()),
                                                "stop": "source exhausted or declared domain cap"})
                    self.progress("SOURCE_COMPLETE")
        except BudgetExceeded as error:
            reason = str(error)
        if all(self.counts[d] >= self.plan["final_domain_caps"][d] - 128 for d in self.counts):
            reason = "Domain budgets reached at whole-document boundaries; fewer than129 targets remain per domain"
        self.seal_segment(reason)
        self.publish(self.output / "final", reason, independent_audit=True)
        self.progress("QUALIFIED_FINITE_PREPARATION_COMPLETE")
        self.history.close()
        self.qids.close()
        closed = self.acquisition.close()
        dump_new(self.output / "resource_final.json", closed)
        if closed.get("over_budget"):
            raise RuntimeError("Hard resource limits exceeded: " + str(closed["exceeded_limits"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-plan", type=Path, default=ROOT / "configs/m6_0/source_plan.json")
    parser.add_argument("--output", type=Path, default=ROOT / "data/m6_0/corpus-v1")
    args = parser.parse_args()
    from training.m60_acquisition import Acquisition
    plan = json.loads(args.source_plan.read_text())
    acquisition = Acquisition()
    preparation = Preparation(plan, args.output, acquisition, plan_path=args.source_plan)
    try:
        preparation.run()
    except BaseException as error:
        preparation.progress("STOPPED: " + type(error).__name__)
        raise


if __name__ == "__main__":
    main()
