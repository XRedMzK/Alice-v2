"""Publisher-format adapter for the SAME finite PG candidate list.

The original producer/plan/partial acquisition remain preserved. No replacement
IDs, URL fallback or budget reset occurs. Only metadata-qualified Text/plain
sources continue; cross-publisher Russian author aliases are excluded too.
"""
from __future__ import annotations

from collections import Counter
import argparse
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from scripts.m60_books import (book_records as original_book_records, sha, dump_new,
                               PER_BOOK_BYTES, BRANCH_BYTES, _branch_charge)
from training.m60_acquisition import Acquisition, AcquisitionError, BudgetExceeded, CHUNK

PLAN = ROOT / "docs/evidence/m6_0/books_source_plan_v2.json"


def normalized_name(value):
    return " ".join("".join(c for c in unicodedata.normalize("NFKD", value).casefold()
                             if not unicodedata.combining(c)).split())


def crosspublisher_author_reason(agents, blocklist):
    for agent in agents:
        name = normalized_name(agent["name"])
        for entry in blocklist["entries"]:
            matched = any(re.search(r"(?<!\w)" + re.escape(normalized_name(alias)) + r"(?!\w)", name)
                          for alias in entry["name_variants"])
            if matched:
                return "pg_old_Russian_author_translation" if agent.get("death") == entry["death_year"] else "pg_unresolved_crosspublisher_author_identity"
    return None


def freeze_plan():
    original_path = ROOT / "docs/evidence/m6_0/books_source_plan.json"
    formats_path = ROOT / "docs/evidence/m6_0/books_format_qualification.json"
    block_path = ROOT / "docs/evidence/m6_0/pg_russian_author_blocklist.json"
    original, formats, blocklist = [json.loads(p.read_text()) for p in (original_path, formats_path, block_path)]
    if formats["source_plan_sha256"] != sha(original_path) or not formats["passed"] or formats["new_candidate_ids_added"]:
        raise ValueError("Same-candidate publisher format proof required")
    by_id = {row["id"]: row for row in formats["sources"]}
    ledger = json.loads((ROOT / "data/m6_0/acquisition_ledger.json").read_text())
    blocked_components = set()
    direct = {}
    for source in original["sources"]:
        reason = crosspublisher_author_reason(source["creative_agents"], blocklist)
        if reason:
            direct[source["id"]] = reason
            blocked_components.add(source["group_id"])
    selected, rejected = [], Counter()
    for source in original["sources"]:
        row = by_id[source["id"]]
        reason = row["rejection"]
        if not reason:
            reason = direct.get(source["id"])
        if not reason and source["group_id"] in blocked_components:
            reason = "pg_connected_crosspublisher_historical_author"
        prior = ledger["files"].get(source["key"])
        if not reason and prior and prior["status"] == "FAILED":
            last = next((r for r in reversed(ledger["requests"]) if r["key"] == source["key"]), None)
            if last and any("HTTP Error " + str(code) in last.get("error", "") for code in (400, 401, 403, 404, 410)):
                reason = "pg_prior_nontransient_mirror_failure_no_URL_fallback"
        if reason:
            rejected[reason] += 1
            continue
        if row["publisher_RDF_record_sha256"] != source["publisher_rdf_sha256"]:
            raise ValueError("Per-book original RDF record changed")
        refs = {"format": {"path": str(formats_path.relative_to(ROOT)), "sha256": sha(formats_path)},
                "crosspublisher_authors": {"path": str(block_path.relative_to(ROOT)), "sha256": sha(block_path)}}
        selected.append({**source, "genre": row["genre"], "format_qualification": refs["format"],
                         "publisher_genre": row["genre"], "subjects": row["subjects"],
                         "publisher_genre_evidence": refs["format"],
                         "crosspublisher_author_exclusion": refs["crosspublisher_authors"],
                         "publisher_media_metadata": row,
                         "rights_evidence": {**source["rights_evidence"], **refs},
                         "producer_adapter": "scripts/m60_books_v2.py"})
    result = {"schema": "alice.m60.finite-new-books-plan.v2", "created_unix": time.time(),
              "bulk_started_under_this_adapter": False, "original_source_plan_sha256": sha(original_path),
              "original_frozen_candidate_count": len(original["sources"]), "maximum_books_unchanged": original["maximum_books"],
              "branch_application_body_cap_bytes": BRANCH_BYTES, "global_and_branch_counters_reset": False,
              "same_frozen_candidate_ids_only": True, "new_candidate_ids_added": [],
              "sources": selected, "candidate_sources": len(selected), "metadata_rejections": dict(rejected),
              "genre_counts": dict(Counter(s["genre"] for s in selected)),
              "format_qualification": {"path": str(formats_path.relative_to(ROOT)), "sha256": sha(formats_path)},
              "crosspublisher_author_exclusion": {"path": str(block_path.relative_to(ROOT)), "sha256": sha(block_path)},
              "producer_sha256": sha(Path(__file__)), "original_producer_sha256": sha(ROOT / "scripts/m60_books.py"),
              "URL_policy": "Keep original captured official-mirror cache URL; publisher RDF proves corresponding plain-text media exists. No invented fallback or guessed alternate file. Actual body ID/rights/edition/source SHA must still pass.",
              "qualified_new_targets": 0}
    dump_new(PLAN, result)
    print(json.dumps({"new_plan": str(PLAN.relative_to(ROOT)), "same_original_ids": True,
                      "sources": len(selected), "rejections": dict(rejected), "genres": result["genre_counts"]}))


def book_records(path, source, guard, stats):
    for name in ("format_qualification", "crosspublisher_author_exclusion"):
        ref = source[name]
        if sha(ROOT / ref["path"]) != ref["sha256"]:
            raise ValueError("Publisher-format/crosspublisher qualification changed")
    media = source["publisher_media_metadata"]
    if media["rejection"] or media["id"] != source["id"] or "Text" not in media["types"] or not media["plain_text_formats"]:
        yield {"id": "m60:pg:" + str(source["id"]), "domain": source["domain"]}, None, "pg_unsupported_publisher_media"
        return
    block = json.loads((ROOT / source["crosspublisher_author_exclusion"]["path"]).read_text())
    reason = crosspublisher_author_reason(source["creative_agents"], block)
    if reason:
        yield {"id": "m60:pg:" + str(source["id"]), "domain": source["domain"]}, None, reason
        return
    for record, text, reason in original_book_records(path, source, guard, stats):
        if reason:
            yield record, text, reason
            continue
        yield {**record, "genre": source["genre"], "publisher_media_metadata": media,
               "format_qualification": source["format_qualification"],
               "crosspublisher_author_exclusion": source["crosspublisher_author_exclusion"]}, text, None


def prepare_books():
    plan = json.loads(PLAN.read_text())
    acquisition = Acquisition()
    stats, rejected, qualified = Counter(), Counter(), []
    root = ROOT / "data/m6_0/books-v2"
    root.mkdir(exist_ok=False)
    started, consecutive_failures, processed = time.monotonic(), 0, 0
    stopped = "Finite metadata-qualified subset exhausted; publisher catalog itself not claimed exhausted"
    for source in plan["sources"]:
        acquisition.guard()
        remaining = BRANCH_BYTES - _branch_charge(json.loads(acquisition.ledger_path.read_text()))
        if remaining <= 2 * CHUNK:
            stopped = "Cumulative PG application-body budget reached"
            break
        limit = min(PER_BOOK_BYTES, remaining - 2 * CHUNK)
        processed += 1
        try:
            path = acquisition.fetch(source["url"], source["key"], max_bytes=limit)
        except BudgetExceeded:
            stopped = "Global finite acquisition budget reached"
            break
        except AcquisitionError:
            stats["book_acquisition_failures"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 10:
                stopped = "Ten consecutive remaining publisher mirror paths unavailable; branch stopped"
                break
            continue
        consecutive_failures = 0
        current = {**source, "captured_sha256": sha(path), "local_path": str(path.relative_to(ROOT)), "fetch_max_bytes": limit}
        valid = 0
        for record, text, reason in book_records(path, current, acquisition.guard, stats):
            if reason:
                rejected[reason] += 1
            else:
                valid += 1
        if valid:
            qualified.append(current)
        if processed % 10 == 0:
            partial = {"processed_candidates": processed, "qualified_books": len(qualified),
                       "stats": dict(stats), "body_rights_rejections": dict(rejected),
                       "branch_charged_bytes": _branch_charge(json.loads(acquisition.ledger_path.read_text())),
                       "wall_s": time.monotonic() - started}
            temporary = root / "progress.next.json"
            temporary.write_text(json.dumps(partial) + "\n")
            temporary.replace(root / "progress.json")
        time.sleep(0.2)
    result = {"schema": "alice.m60.new-books-preparation.v2", "passed": True, "source_plan_sha256": sha(PLAN),
              "sources": qualified, "qualified_source_books": len(qualified), "processed_candidates": processed,
              "stats": dict(stats), "body_rights_rejections": dict(rejected), "stop_reason": stopped,
              "branch_charged_bytes": _branch_charge(json.loads(acquisition.ledger_path.read_text())),
              "v1_charges_included": True, "global_or_branch_budget_reset": False,
              "genre_counts": dict(Counter(s["genre"] for s in qualified)),
              "wall_s": time.monotonic() - started, "corpus_targets_added": 0,
              "generic_quality_history_dedup_BPE_still_required": True,
              "old_books_modified": False, "model_or_GPU_used": False}
    dump_new(ROOT / "docs/evidence/m6_0/books_preparation_receipt_v2.json", result)
    acquisition.close()
    print(json.dumps({"qualified_books": len(qualified), "processed_candidates": processed,
                      "rejections": dict(rejected), "stop_reason": stopped, "corpus_targets_added": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze-plan", "prepare"))
    args = parser.parse_args()
    freeze_plan() if args.command == "freeze-plan" else prepare_books()
