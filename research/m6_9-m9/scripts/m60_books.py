"""Finite new PG books under the owner-confirmed U.S. basis.

Candidate metadata is not permission to admit every downloaded body. Actual
ebook identity, rights notices and <=1920 edition evidence are checked before
nonoverlapping source slices reach the normal M6 quality/dedup/BPE pipeline.
"""
from __future__ import annotations

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from training.m60_acquisition import Acquisition, AcquisitionError, BudgetExceeded, CHUNK

PLAN = ROOT / "docs/evidence/m6_0/books_source_plan.json"
MAX_BOOKS = 1000
BRANCH_BYTES = 3 << 30
PER_BOOK_BYTES = 8 << 20



# Exact pure helpers copied from immutable M5.4, avoiding its unrelated wiki/Torch imports.
# test_m60_books verifies AST equality with the approved historical parsers.
def chunks(text,maximum=180000):
 """Lossless nonoverlapping paragraph-sized source slices, never cross books."""
 begin=0
 while begin<len(text):
  end=min(begin+maximum,len(text))
  if end<len(text):
   boundary=text.rfind('\n\n',begin+maximum//2,end)
   if boundary>begin:end=boundary+2
  yield begin,end,text[begin:end];begin=end

def strip_gutenberg(text):
 start=re.search(r'(?im)^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n',text)
 end=re.search(r'(?im)^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*',text)
 if not start or not end or end.start()<=start.end():return None,None
 return text[start.end():end.start()],text[:start.end()]+text[end.start():]

def edition_evidence(body):
 """Explicit front-matter copyright/imprint evidence, not arbitrary story years."""
 front=body[:20000]
 for statement in re.findall(r'(?im)^.{0,30}copyright(?:ed)?[^\n]{0,160}',front):
  if any(int(y)>1920 for y in re.findall(r'(?<!\d)(1[6-9]\d\d|20\d\d)(?!\d)',statement)):return []
 patterns=[r'(?im)^.{0,30}copyright(?:ed)?[^\n]{0,160}',r'(?im)^\s*(?:first |second |third |revised |new )?edition[^\n]{0,120}',r'(?im)^\s*(?:London|New York|Boston|Edinburgh|Москва|Санкт-Петербург|Санктпетербург)[^\n]{0,100}']
 evidence=[]
 for pattern in patterns:
  for m in re.finditer(pattern,front):
   years=[int(x) for x in re.findall(r'(?<!\d)(1[6-8]\d\d|19[01]\d|1920)(?!\d)',m.group())]
   if years:evidence.append({'frontmatter_character_start':m.start(),'statement':m.group(),'years':years})
 return evidence

CITY=re.compile(r'(?i)\b(?:LONDON|NEW YORK|BOSTON|EDINBURGH|PHILADELPHIA|CHICAGO|CAMBRIDGE|OXFORD|MOSCOW|МОСКВА|ПЕТЕРБУРГ)\b')

PUBLISHER=re.compile(r'(?i)\b(?:PRESS|PUBLISH(?:ER|ERS|ING|ED)|COMPANY|LIMITED|LTD|BROTHERS|SONS|MACMILLAN|SCRIBNER|HOUGHTON|HARPERS?|LONGMANS|PUTNAM|UNWIN|CHAPMAN|HUTCHINSON|CONSTABLE|METHUEN|ИЗДАТЕЛЬСТВО|ТИПОГРАФИЯ)\b|\b(?:&|AND)\s+CO\b')

def contextual_edition_evidence(body):
 front=body[:10000]
 heading=re.search(r'(?im)^\s*(?:CHAPTER|BOOK|PART|ГЛАВА|ЧАСТЬ)\s+(?:[IVXLCDM]+|\d+|ONE|FIRST|ПЕРВАЯ)\b',front)
 if heading:front=front[:heading.start()]
 for claim in re.findall(r'(?im)^.{0,30}copyright(?:ed)?[^\n]{0,160}',body[:20000]):
  if any(int(y)>1920 for y in re.findall(r'(?<!\d)(1[6-9]\d\d|20\d\d)(?!\d)',claim)):return []
 lines=front.splitlines(keepends=True);offsets=[];offset=0
 for line in lines:offsets.append(offset);offset+=len(line)
 out=[]
 for i,line in enumerate(lines):
  match=re.fullmatch(r'\s*(1[6-8]\d\d|19[01]\d|1920)\s*',line)
  if not match:continue
  begin=max(0,i-6);end=min(len(lines),i+2);context=''.join(lines[begin:end])
  if not CITY.search(context) or not PUBLISHER.search(context):continue
  out.append({'kind':'contextual_imprint_standalone_year','years':[int(match[1])],'frontmatter_character_start':offsets[i],'frontmatter_character_end':offsets[i]+len(line),'statement':line,'publisher_city_context_character_start':offsets[begin],'publisher_city_context':context,'scope':'Printed old-edition imprint evidence only; not a new copyright permission grant.'})
 return out


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _work_title(title):
    return re.sub(r"\W+", " ", title.split("\n", 1)[0].casefold()).strip()


def source_eligibility(candidate, identity, old_groups, *, already_fetched=False):
    if already_fetched:
        return "pg_historical_download"
    if candidate.get("domain") not in ("ru", "en") or candidate.get("publisher_rights", "").casefold() != "public domain in the usa.":
        return "pg_publisher_rights_or_language"
    agents = candidate.get("creative_agents")
    if not isinstance(agents, list) or not agents:
        return "pg_missing_creative_agents"
    if any(not isinstance(a, dict) or type(a.get("death")) is not int or a["death"] > 1920
           or not a.get("publisher_agent_uri") or not a.get("name") for a in agents):
        return "pg_unverified_creative_agent"
    if not identity or identity.get("rejected_role_conflict") or not identity.get("group"):
        return "pg_original_author_component_missing_or_conflicting"
    if identity.get("role") is not None:
        return "pg_predeclared_historical_author_role"
    aliases = {identity["group"], *("pg-author:" + a["publisher_agent_uri"] for a in agents),
               *("pg-author:" + k for k in identity.get("original_creator_keys", []))}
    if aliases.intersection(old_groups):
        return "pg_historical_author_or_translator"
    if re.search(r"\b(?:poems?|poetry|sonnets?|verse)\b|стихотвор|поэм|сонет", candidate["title"], re.I):
        return "pg_poetry_outside_prose_branch"
    return None


def freeze_plan():
    jurisdiction = ROOT / "docs/evidence/m6_0/jurisdiction_qualification.json"
    proof = json.loads(jurisdiction.read_text())
    if not proof["passed"] or proof["country_code"] != "US" or not proof["owner_confirmed"]:
        raise ValueError("Confirmed applicable U.S. basis required before the PG branch")
    mirror = ROOT / "data/m6_0/metadata/PG-MIRRORS.ALL"
    if "gutenberg.pglaf.org" not in mirror.read_text():
        raise ValueError("Chosen mirror is not in the captured publisher list")
    old = ROOT / "data/m5_4/sources-v1"
    catalog_path = old / "book_candidate_manifest.json"
    groups_path = ROOT / "data/m5_4/corpus-v2-qualified/extension/licenses/pg_original_author_groups.json"
    catalog, original = json.loads(catalog_path.read_text()), json.loads(groups_path.read_text())
    rdf_sha = sha(old / "rdf-files.tar.bz2")
    if catalog["RDF_source_sha256"] != rdf_sha or original["RDF_source_sha256"] != rdf_sha:
        raise ValueError("Original rights catalog/author graph binding changed")
    history_path = ROOT / "data/m6_0/private/history-v2.sqlite"
    history = sqlite3.connect("file:" + str(history_path) + "?mode=ro&immutable=1", uri=True)
    try:
        old_groups = {r[0] for r in history.execute("SELECT group_id FROM groups WHERE historical=1 AND (group_id LIKE 'pg-%' OR group_id LIKE 'ru-author:%')")}
    finally:
        history.close()
    historical_ids = {r["id"] for r in json.loads((old / "book_sources.json").read_text())["records"]}
    # Connect original components AND all credited translator/editor aliases over
    # the whole saved2500 candidate pool before selecting new books.
    parents = {}

    def find(value):
        parents.setdefault(value, value)
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def join(a, b):
        a, b = find(a), find(b)
        if a != b:
            parents[max(a, b)] = min(a, b)

    aliases_by_id, blocked = {}, set(old_groups)
    for candidate in catalog["selected"]:
        identity = original["groups"].get(str(candidate["id"]), {})
        aliases = [identity.get("group", "missing:" + str(candidate["id"]))]
        aliases += ["pg-author:" + a["publisher_agent_uri"] for a in candidate["creative_agents"]]
        aliases += ["pg-author:" + k for k in identity.get("original_creator_keys", [])]
        aliases_by_id[candidate["id"]] = aliases
        for value in aliases:
            join(aliases[0], value)
        if identity.get("role") is not None or candidate["id"] in historical_ids:
            blocked.update(aliases)
    blocked_roots = {find(value) for value in blocked if value in parents}
    components = {}
    for value in parents:
        components.setdefault(find(value), []).append(value)
    selected, rejected, works = [], Counter(), set()
    for candidate in catalog["selected"]:
        identity = original["groups"].get(str(candidate["id"]), {})
        reason = source_eligibility(candidate, identity, old_groups,
                                    already_fetched=candidate["id"] in historical_ids or (old / "books" / ("pg" + str(candidate["id"]) + ".txt")).exists())
        root = find(aliases_by_id[candidate["id"]][0])
        if reason is None and root in blocked_roots:
            reason = "pg_connected_historical_author_translator_component"
        if reason:
            rejected[reason] += 1
            continue
        work = identity["group"] + ":" + _work_title(candidate["title"])
        if work in works:
            rejected["pg_same_work_other_edition"] += 1
            continue
        works.add(work)
        component = "pg-m60-agent-component:" + hashlib.sha256("\n".join(sorted(components[root])).encode()).hexdigest()[:24]
        ident = candidate["id"]
        selected.append({**candidate, "kind": "books", "key": f"pg-m60-{ident}.txt",
                         "url": f"https://gutenberg.pglaf.org/cache/epub/{ident}/pg{ident}.txt",
                         "revision": candidate["publisher_rdf_sha256"], "expected_bytes": None, "max_bytes": PER_BOOK_BYTES,
                         "group_id": component, "original_author_component": identity["group"],
                         "original_creator_keys": identity["original_creator_keys"],
                         "connected_author_translator_aliases": sorted(components[root]),
                         "work_id": "pg-work:" + hashlib.sha256(work.encode()).hexdigest(),
                         "rights_category": "verified", "license": "LicenseRef-PD-US-vetted-old-authors",
                         "rights_evidence": {"path": str(jurisdiction.relative_to(ROOT)), "sha256": sha(jurisdiction),
                                             "publisher_RDF_record_sha256": candidate["publisher_rdf_sha256"],
                                             "publisher_RDF_snapshot_sha256": rdf_sha,
                                             "publisher_mirror_list_path": str(mirror.relative_to(ROOT)), "publisher_mirror_list_sha256": sha(mirror),
                                             "basis": "Owner confirmed U.S./Texas; per-work PD-US +all credited agents died<=1920; actual ebook edition/notice checks still required."},
                         "source_admission_conditional": "Actual ebook identity, notices, <=1920edition and generic quality/dedup required; metadata alone is not corpus admission."})
        if len(selected) == MAX_BOOKS:
            break
    result = {"schema": "alice.m60.finite-new-books-plan.v1", "created_unix": time.time(), "bulk_started": False,
              "maximum_books": MAX_BOOKS, "branch_application_body_cap_bytes": BRANCH_BYTES,
              "per_book_max_bytes": PER_BOOK_BYTES, "per_book_retry_tail_reserve_bytes": 2 * CHUNK,
              "sources": selected, "candidate_sources": len(selected), "preflight_rejections": dict(rejected),
              "immutable_inputs": {str(p.relative_to(ROOT)): sha(p) for p in (catalog_path, groups_path, jurisdiction, mirror)},
              "history_index_path": str(history_path.relative_to(ROOT)), "all_old_author_groups_blocked": True,
              "grouping": "Full saved candidate pool original-author +translator/editor connected components; declared historical roles/downloads and old metadata aliases excluded before fetch.",
              "parser_sources": {"scripts/prepare_m54_corpus.py": sha(ROOT / "scripts/prepare_m54_corpus.py"),
                                 "scripts/prepare_m54_pg_edition_correction.py": sha(ROOT / "scripts/prepare_m54_pg_edition_correction.py")},
              "no_global_budgets_reset": True, "qualified_new_targets": 0}
    dump_new(PLAN, result)
    print(json.dumps({"plan": str(PLAN.relative_to(ROOT)), "candidate_books": len(selected),
                      "domains": dict(Counter(s["domain"] for s in selected)), "preflight_rejections": dict(rejected), "bulk_started": False}))


def book_records(path, source, guard, stats):
    stats["books_seen"] += 1
    base = {"id": "m60:pg:" + str(source["id"]), "domain": source["domain"]}
    proof = source["rights_evidence"]
    jurisdiction = ROOT / proof["path"]
    if sha(jurisdiction) != proof["sha256"]:
        raise ValueError("Applicable jurisdiction proof changed")
    basis = json.loads(jurisdiction.read_text())
    if not basis["passed"] or basis["country_code"] != "US" or not basis["owner_confirmed"]:
        raise ValueError("No applicable confirmed U.S. basis")
    if source.get("publisher_rights", "").casefold() != "public domain in the usa." or any(type(a.get("death")) is not int or a["death"] > 1920 for a in source["creative_agents"]):
        yield base, None, "pg_unverified_per_work_rights"
        return
    guard()
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > PER_BOOK_BYTES:
        raise ValueError("Book source path/size outside frozen bound")
    raw = path.read_bytes()
    raw_sha = hashlib.sha256(raw).hexdigest()
    if source.get("captured_sha256") and raw_sha != source["captured_sha256"]:
        raise ValueError("Book raw source changed after capture")
    try:
        original = raw.decode("utf-8-sig", errors="strict")
    except UnicodeError:
        yield base, None, "pg_damaged_encoding"
        return
    body, legal = strip_gutenberg(original)
    if body is None:
        yield base, None, "pg_missing_publisher_boundaries"
        return
    header = original[:original.find(body)]
    ebook_ids = {int(value) for value in re.findall(r"(?i)e-?book\s*#\s*(\d+)", header)}
    if ebook_ids != {source["id"]}:
        yield base, None, "pg_ebook_identity_mismatch"
        return
    if re.search(r"(?i)copyrighted (?:e-?book|work)|(?:used|posted) (?:with|by) permission|permission of (?:the )?copyright", header):
        yield base, None, "pg_permission_only_or_conflicting_header"
        return
    front = body[:10000]
    heading = re.search(r"(?im)^\s*(?:CHAPTER|BOOK|PART|ГЛАВА|ЧАСТЬ)\s+(?:[IVXLCDM]+|\d+|ONE|FIRST|ПЕРВАЯ)\b", front)
    if heading:
        front = front[:heading.start()]
    modern = re.findall(r"(?im)^.{0,30}copyright(?:ed)?[^\n]{0,160}", body[:20000])
    if any(int(year) > 1920 for line in modern for year in re.findall(r"(?<!\d)(1[6-9]\d\d|20\d\d)(?!\d)", line)):
        yield base, None, "pg_conflicting_modern_edition"
        return
    # The approved direct parser is applied only to actual pre-chapter front
    # matter. A city+story date alone is not edition proof; copyright/edition
    # claims or the previously approved publisher+city standalone imprint are.
    evidence = [row for row in edition_evidence(front) if re.search(r"copyright|edition", row["statement"], re.I)]
    if not evidence:
        evidence = contextual_edition_evidence(body)
    if not evidence:
        yield base, None, "pg_old_edition_unverified"
        return
    if len(body.strip()) < 1000 or "\ufffd" in body or "\x00" in body:
        yield base, None, "pg_empty_short_or_damaged_body"
        return
    stats["rights_qualified_books"] += 1
    for index, (begin, end, text) in enumerate(chunks(body)):
        guard()
        record = {**base, "id": base["id"] + ":" + raw_sha[:16] + ":part" + str(index),
                  "group_id": source["group_id"], "work_id": source["work_id"],
                  "original_author_component": source["original_author_component"],
                  "original_creator_keys": source["original_creator_keys"], "creative_agents": source["creative_agents"],
                  "source_id": source["key"], "revision": raw_sha,
                  "source_url": "https://www.gutenberg.org/ebooks/" + str(source["id"]),
                  "source_fetch_url": source["url"], "publisher_RDF_record_sha256": source["publisher_rdf_sha256"],
                  "title": source["title"] + " [nonoverlapping source slice" + str(index) + "]",
                  "rights_category": "verified", "provenance_class": "verified", "license": source["license"],
                  "rights_evidence": source["rights_evidence"], "publisher_rights": source["publisher_rights"],
                  "old_edition_evidence": evidence, "attribution_notice": legal,
                  "source_file_sha256": raw_sha, "source_character_slice": [begin, end],
                  "genre": "historical_book_prose", "source_text_parts_nonoverlapping": True,
                  "jurisdiction_scope": "United States/Texas confirmed by owner; no worldwide/public-weights rights claim.",
                  "changes": "Full publisher legal header/footer retained outside training body; remaining published prose sliced without overlap at paragraph boundaries; no rewrite."}
        stats["qualified_source_slices"] += 1
        yield record, text, None


def _branch_charge(ledger):
    actual = sum(v.get("network_actual_bytes", 0) for k, v in ledger["files"].items() if k.startswith("pg-m60-"))
    unknown = sum(v["bytes"] for v in ledger["reservations"].values() if v["key"].startswith("pg-m60-"))
    return actual + unknown


def prepare_books():
    plan = json.loads(PLAN.read_text())
    acquisition = Acquisition()
    stats, rejected, qualified = Counter(), Counter(), []
    root = ROOT / "data/m6_0/books"
    root.mkdir(exist_ok=False)
    started, consecutive_failures = time.monotonic(), 0
    stopped = "Finite qualified candidate list exhausted"
    for source in plan["sources"]:
        acquisition.guard()
        ledger = json.loads(acquisition.ledger_path.read_text())
        remaining = BRANCH_BYTES - _branch_charge(ledger)
        if remaining <= 2 * CHUNK:
            stopped = "Finite PG application-body budget reached"
            break
        limit = min(PER_BOOK_BYTES, remaining - 2 * CHUNK)
        try:
            path = acquisition.fetch(source["url"], source["key"], max_bytes=limit)
        except BudgetExceeded:
            stopped = "Global finite acquisition budget reached"
            break
        except AcquisitionError as error:
            stats["book_acquisition_failures"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 10:
                stopped = "Ten consecutive unavailable publisher book paths; branch stopped"
                break
            continue
        consecutive_failures = 0
        current = {**source, "captured_sha256": sha(path), "local_path": str(path.relative_to(ROOT)), "fetch_max_bytes": limit}
        # This verifies body rights/edition only. Literal filters/BPE and all-old
        # exact+near dedup remain the main collector's independent responsibility.
        count = 0
        for record, text, reason in book_records(path, current, acquisition.guard, stats):
            if reason:
                rejected[reason] += 1
            else:
                count += 1
        if count:
            qualified.append(current)
        if (len(qualified) + stats["book_acquisition_failures"]) % 20 == 0:
            progress = {"qualified_books": len(qualified), "stats": dict(stats), "body_rights_rejections": dict(rejected),
                        "branch_charged_bytes": _branch_charge(json.loads(acquisition.ledger_path.read_text())), "wall_s": time.monotonic() - started}
            temporary = root / "progress.next.json"
            temporary.write_text(json.dumps(progress) + "\n")
            temporary.replace(root / "progress.json")
        time.sleep(0.2)
    receipt = {"schema": "alice.m60.new-books-preparation.v1", "passed": True, "source_plan_sha256": sha(PLAN),
               "sources": qualified, "qualified_source_books": len(qualified), "stats": dict(stats),
               "body_rights_rejections": dict(rejected), "stop_reason": stopped,
               "branch_charged_bytes": _branch_charge(json.loads(acquisition.ledger_path.read_text())),
               "wall_s": time.monotonic() - started, "corpus_targets_added": 0,
               "qualification_scope": "Per-book U.S. rights/identity/old-edition qualification; root generic quality/privacy/history dedup+BPE still mandatory.",
               "historical_books_modified": False, "model_or_GPU_used": False}
    dump_new(ROOT / "docs/evidence/m6_0/books_preparation_receipt.json", receipt)
    acquisition.close()
    print(json.dumps({"qualified_books": len(qualified), "rights_rejections": dict(rejected), "stop_reason": stopped, "corpus_targets_added": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze-plan", "prepare"))
    args = parser.parse_args()
    freeze_plan() if args.command == "freeze-plan" else prepare_books()
