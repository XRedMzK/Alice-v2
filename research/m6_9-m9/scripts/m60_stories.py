"""Bounded TinyStories candidate qualification; no model inference or training.

Raw publisher files are never synthetic_verified automatically. A sealed
validation/task map, fixed filter policy and independent sample-review receipt
are required before story_records can yield training candidates.
"""
from __future__ import annotations

from collections import Counter
import argparse
import gzip
import hashlib
import heapq
import io
import json
from pathlib import Path, PurePosixPath
import re
import sqlite3
import sys
import tarfile
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from training.m60_acquisition import Acquisition

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
MAX_OBJECT_CHARS = 1 << 20
CHUNK_CHARS = 1 << 16
POLICY = {
    "version": "alice.m60.stories-filter.v1", "allowed_models": ["GPT-4"],
    "minimum_chars": 240, "maximum_chars": 8000, "minimum_words": 50, "maximum_words": 1500,
    "minimum_sentences": 4, "maximum_paragraphs": 12, "maximum_sentence_word_count": 45,
    "maximum_identical_sentence_fraction": 0.0, "maximum_repeated_word_trigram_fraction": 0.16,
    "minimum_distinct_word_fraction": 0.23, "all_three_prompt_words_required": True,
    "rules_scope": "Surface structure/grammar/repetition and input-word checks, not a complete semantic or factual proof.",
    "source_split": "train-only", "max_EN_train_targets": 50_000_000,
    "validation_mapping_required": "All official validation hashes in the frozen source plan require an observed valid prompt/task mapping; otherwise this branch is excluded.",
}


class StorySourceError(ValueError):
    pass


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def text_hash(value):
    return hashlib.sha256(normalized(value).encode()).hexdigest()


def json_array_records(stream, *, chunk_chars=CHUNK_CHARS, max_object_chars=MAX_OBJECT_CHARS):
    """Incremental JSON array parser: bounded residual object, never read-all.

    Decoder offsets are advanced without copying the remaining buffer per item;
    compaction happens only at chunk boundaries. Raw record SHA binds exact JSON
    object characters inside the publisher member, not a reserialized object.
    """
    # Tar's streaming ExFileObject delegates seekable() to a _Stream lacking
    # that method on CPython3.12. A non-seeking bounded adapter avoids both the
    # broken probe and any temptation to read a140MB member into memory.
    class BoundedRaw(io.RawIOBase):
        def readable(self):
            return True

        def seekable(self):
            return False

        def readinto(self, target):
            block = stream.read(len(target))
            target[:len(block)] = block
            return len(block)

    buffered = io.BufferedReader(BoundedRaw(), buffer_size=CHUNK_CHARS)
    wrapper = io.TextIOWrapper(buffered, encoding="utf-8", errors="strict", newline="")
    decoder = json.JSONDecoder(parse_constant=lambda _: (_ for _ in ()).throw(StorySourceError("nonfinite JSON")))
    buffer, pos, eof = "", 0, False

    def more():
        nonlocal buffer, pos, eof
        buffer = buffer[pos:]
        pos = 0
        chunk = wrapper.read(chunk_chars)
        eof = not chunk
        buffer += chunk

    def whitespace():
        nonlocal pos
        while True:
            while pos < len(buffer) and buffer[pos].isspace():
                pos += 1
            if pos < len(buffer) or eof:
                return
            more()

    try:
        more()
        whitespace()
        if pos >= len(buffer) or buffer[pos] != "[":
            raise StorySourceError("Publisher JSON member is not an array")
        pos += 1
        first = True
        while True:
            whitespace()
            if pos < len(buffer) and buffer[pos] == "]":
                pos += 1
                whitespace()
                if pos < len(buffer) or not eof:
                    raise StorySourceError("Trailing data after JSON array")
                return
            if not first:
                if pos >= len(buffer) or buffer[pos] != ",":
                    raise StorySourceError("Missing JSON array separator")
                pos += 1
                whitespace()
                if pos < len(buffer) and buffer[pos] == "]":
                    raise StorySourceError("Trailing comma in publisher array")
            while True:
                try:
                    record, end = decoder.raw_decode(buffer, pos)
                    break
                except json.JSONDecodeError as error:
                    if eof:
                        raise StorySourceError("Truncated/invalid publisher JSON") from error
                    if len(buffer) - pos > max_object_chars:
                        raise StorySourceError("Publisher JSON object exceeds bound") from error
                    more()
            if end - pos > max_object_chars or not isinstance(record, dict):
                raise StorySourceError("Nonobject/oversized publisher record")
            raw_sha = hashlib.sha256(buffer[pos:end].encode()).hexdigest()
            pos = end
            first = False
            yield record, raw_sha
    finally:
        wrapper.detach().close()  # adapter leaves tarfile's member ownership intact


def archive_records(path, guard, stats):
    seen_members = set()
    last = 0.0
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            pure = PurePosixPath(member.name)
            if pure.is_absolute() or ".." in pure.parts or member.issym() or member.islnk():
                raise StorySourceError("Unsafe publisher tar member")
            if member.isdir():
                continue
            if not member.isfile():
                raise StorySourceError("Nonregular publisher member")
            if not re.fullmatch(r"(?:\./)?data\d+\.json", member.name):
                raise StorySourceError("Unqualified publisher member schema/name")
            if member.name in seen_members:
                raise StorySourceError("Repeated publisher member name")
            seen_members.add(member.name)
            stats["json_members"] += 1
            stats["uncompressed_member_bytes"] += member.size
            extracted = archive.extractfile(member)
            if extracted is None:
                raise StorySourceError("Cannot read publisher member")
            with extracted:
                for index, (record, record_sha) in enumerate(json_array_records(extracted)):
                    if time.monotonic() - last >= 1:
                        guard()
                        last = time.monotonic()
                    stats["records_seen"] += 1
                    yield member.name, index, record, record_sha


def generation(record):
    """Only actual publisher fields; do not infer model/run parameters."""
    instruction = record.get("instruction")
    if not isinstance(record.get("story"), str) or not isinstance(instruction, dict):
        return None
    if set(instruction) != {"prompt:", "words", "features"}:
        return None
    prompt, words, features = instruction["prompt:"], instruction["words"], instruction["features"]
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 100_000:
        return None
    if not isinstance(words, list) or len(words) != 3 or not all(isinstance(w, str) and 0 < len(w) <= 64 for w in words):
        return None
    if not isinstance(features, list) or len(features) > 12 or not all(isinstance(w, str) and 0 < len(w) <= 64 for w in features):
        return None
    if any(normalized(word) not in normalized(prompt) for word in words):
        return None
    task = {"verb": normalized(words[0]), "noun": normalized(words[1]), "adjective": normalized(words[2]),
            "features": sorted(set(normalized(x) for x in features))}
    family = hashlib.sha256(json.dumps(task, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return {"prompt": prompt, "prompt_id": text_hash(prompt), "task_family_id": family,
            "task": task, "source_model": record.get("source"),
            "published_generation_metadata": {key: value for key, value in record.items() if key != "story"},
            "absent_run_fields_not_invented": ["seed", "temperature", "API request id", "generation timestamp"]}


def _word_present(word, words):
    forms = {word, word + "s", word + "es", word + "ed", word + "d", word + "ing", word + "ly"}
    if word.endswith("e"):
        forms.add(word[:-1] + "ing")
    if word.endswith("y"):
        forms.update((word[:-1] + "ies", word[:-1] + "ied"))
    return bool(forms.intersection(words))


def quality_reason(story, meta):
    text = story.strip()
    if not POLICY["minimum_chars"] <= len(text) <= POLICY["maximum_chars"]:
        return "stories_length"
    if not text.endswith((".", "!", "?", '"', "”")) or text.count('"') % 2 or text.count("“") != text.count("”"):
        return "stories_incomplete_punctuation"
    if "<|" in text or re.search(r"https?://|www\.|@|```|\b(?:as an ai|language model)\b", text, re.I):
        return "stories_markup_privacy_or_model_boilerplate"
    if re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffd]", text) or re.search(r"\d{4,}", text):
        return "stories_control_or_identifier"
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text.casefold())
    if not POLICY["minimum_words"] <= len(words) <= POLICY["maximum_words"]:
        return "stories_word_count"
    if len(set(words)) / len(words) < POLICY["minimum_distinct_word_fraction"]:
        return "stories_low_lexical_diversity"
    if any(not _word_present(w, set(words)) for w in meta["task"].values() if isinstance(w, str)):
        return "stories_missing_prompt_word"
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+[\"“]?", text) if s.strip()]
    if len(sentences) < POLICY["minimum_sentences"] or any(len(re.findall(r"\b\w+\b", s)) > POLICY["maximum_sentence_word_count"] for s in sentences):
        return "stories_sentence_structure"
    if len({normalized(s) for s in sentences}) != len(sentences):
        return "stories_repeated_sentence"
    if len([p for p in text.split("\n\n") if p.strip()]) > POLICY["maximum_paragraphs"]:
        return "stories_paragraph_structure"
    trigrams = list(zip(words, words[1:], words[2:]))
    if 1 - len(set(trigrams)) / max(1, len(trigrams)) > POLICY["maximum_repeated_word_trigram_fraction"]:
        return "stories_artificial_repetition"
    if re.search(r"\b(?:he|she|it) were\b|\bthey was\b|\b(?:he|she|it) have\b|\bthey has\b|\b(?:could|would|should) to\b", text, re.I):
        return "stories_surface_grammar"
    return None


def validation_stories(path, *, sha_verified_terminal_record=False):
    buffer = ""
    with Path(path).open(encoding="utf-8", errors="strict") as stream:
        while block := stream.read(CHUNK_CHARS):
            buffer += block
            while "<|endoftext|>" in buffer:
                story, buffer = buffer.split("<|endoftext|>", 1)
                if story.strip():
                    yield story.strip()
            if len(buffer) > MAX_OBJECT_CHARS:
                raise StorySourceError("Validation story exceeds bound")
    if buffer.strip():
        if not sha_verified_terminal_record:
            raise StorySourceError("Official validation file has unterminated story")
        # Both exact publisher-hashed validation files omit their last separator.
        # The caller verified the COMPLETE file SHA first; this is not accepting
        # a truncated/unverified transport response as a complete control set.
        yield buffer.strip()


def _eval_prompts():
    import yaml
    path = ROOT / "data/m6_0/metadata/tinystories-evaluation-prompts.yaml"
    values = yaml.safe_load(path.read_text())
    if not isinstance(values, list) or not values or not all(isinstance(s, str) and len(s.strip()) >= 40 for s in values):
        raise StorySourceError("Unknown publisher evaluation-prompt schema")
    return tuple(normalized(s) for s in values)


def build_controls(*, attempt="v2"):
    plan_path = ROOT / "docs/evidence/m6_0/stories_source_plan.json"
    acquisition_path = ROOT / "docs/evidence/m6_0/stories_acquisition_receipt.json"
    acquired = json.loads(acquisition_path.read_text())
    if not acquired["passed"] or acquired["source_plan_sha256"] != sha(plan_path):
        raise StorySourceError("Acquisition/plan binding changed")
    acquisition = Acquisition()
    if not re.fullmatch(r"v[2-9][0-9]*", attempt):
        raise ValueError("Use an explicit new v2-or-later attempt namespace")
    output = ROOT / ("data/m6_0/stories_controls-" + attempt + ".sqlite")
    if output.exists():
        raise FileExistsError("Preserve existing synthetic controls")
    policy_path = ROOT / ("docs/evidence/m6_0/stories_filter_policy-" + attempt + ".json")
    with policy_path.open("x") as stream:
        json.dump({**POLICY, "producer_sha256": sha(Path(__file__))}, stream, indent=2)
        stream.write("\n")
    db = sqlite3.connect(output)
    db.executescript("""CREATE TABLE validation(exact TEXT PRIMARY KEY,versions TEXT,matches INTEGER DEFAULT 0);
        CREATE TABLE protected_groups(kind TEXT,identity TEXT,reason TEXT,PRIMARY KEY(kind,identity));""")
    sources = acquired["sources"]
    validation_counts, all_hashes, versions = Counter(), set(), {}
    for source in sources:
        if source["kind"] != "protected_validation_text":
            continue
        path = ROOT / source["local_path"]
        if sha(path) != source["expected_sha256"]:
            raise StorySourceError("Official validation source SHA changed")
        values = set()
        for story in validation_stories(path, sha_verified_terminal_record=True):
            key = text_hash(story)
            values.add(key)
            all_hashes.add(key)
            versions.setdefault(key, set()).add(source["key"])
            validation_counts[source["key"] + ":stories"] += 1
        validation_counts[source["key"] + ":distinct"] = len(values)
        acquisition.guard()
    db.executemany("INSERT INTO validation(exact,versions) VALUES(?,?)", [(k, json.dumps(sorted(v))) for k, v in versions.items()])
    db.commit()
    archive_source = next(s for s in sources if s["kind"] == "stories_archive")
    path = ROOT / archive_source["local_path"]
    if sha(path) != archive_source["expected_sha256"]:
        raise StorySourceError("Publisher archive SHA changed")
    stats, models, matched, unqualified_match = Counter(), Counter(), set(), set()
    prompts = _eval_prompts()
    started = time.monotonic()
    for member, index, record, record_sha in archive_records(path, acquisition.guard, stats):
        models[str(record.get("source"))] += 1
        meta = generation(record)
        if not meta:
            stats["unverified_generation_schema"] += 1
        story = record.get("story")
        if not isinstance(story, str):
            continue
        exact = text_hash(story)
        val_match = exact in all_hashes
        norm_story = normalized(story)
        norm_prompt = normalized(meta["prompt"]) if meta else ""
        eval_match = any(p in norm_story or p in norm_prompt for p in prompts) if meta else False
        if val_match:
            matched.add(exact)
            if not meta:
                unqualified_match.add(exact)
            db.execute("UPDATE validation SET matches=matches+1 WHERE exact=?", (exact,))
        if meta and (val_match or eval_match):
            for kind, identity in (("prompt", meta["prompt_id"]), ("task", meta["task_family_id"])):
                db.execute("INSERT OR IGNORE INTO protected_groups VALUES(?,?,?)", (kind, identity, "official_validation" if val_match else "publisher_evaluation_prompt"))
        if stats["records_seen"] % 10000 == 0:
            db.commit()
            progress = {"phase": "controls_scan", "records_seen": stats["records_seen"], "models": dict(models),
                        "matched_validation_hashes": len(matched), "validation_hashes": len(all_hashes),
                        "wall_s": time.monotonic() - started}
            tmp = ROOT / ("data/m6_0/stories_controls_progress-" + attempt + ".next.json")
            tmp.write_text(json.dumps(progress) + "\n")
            tmp.replace(ROOT / ("data/m6_0/stories_controls_progress-" + attempt + ".json"))
    db.commit()
    matched_counts = Counter()
    for exact in matched:
        for version in versions[exact]:
            matched_counts[version] += 1
    groups = db.execute("SELECT kind,COUNT(*) FROM protected_groups GROUP BY kind").fetchall()
    db.close()
    verified = matched == all_hashes and not unqualified_match
    result = {"schema": "alice.m60.stories-controls.v1", "passed": verified,
              "eligible_for_independent_sample_review": verified, "source_plan_sha256": sha(plan_path),
              "archive_source": archive_source, "archive_sha256": archive_source["expected_sha256"],
              "policy_path": str(policy_path.relative_to(ROOT)), "policy_sha256": sha(policy_path),
              "controls_path": str(output.relative_to(ROOT)), "controls_sha256": sha(output),
              "stats": dict(stats), "models": dict(models), "validation_counts": dict(validation_counts),
              "matched_distinct_validation_by_version": dict(matched_counts),
              "distinct_validation_total": len(all_hashes), "matched_distinct_validation_total": len(matched),
              "matched_stories_without_verifiable_task": len(unqualified_match), "protected_groups": dict(groups),
              "validation_mapping_verified": verified, "mapping_policy": POLICY["validation_mapping_required"],
              "wall_s": time.monotonic() - started, "qualified_new_targets": 0,
              "stop_reason": "Controls verified; independent review still required" if verified else "Branch excluded: official validation/task map cannot be verified completely; no blind synthetic admission."}
    with (ROOT / ("docs/evidence/m6_0/stories_controls_receipt-" + attempt + ".json")).open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    acquisition.close()
    print(json.dumps({"passed": verified, "matched": len(matched), "required": len(all_hashes), "models": dict(models),
                      "stop_reason": result["stop_reason"]}))


def story_records(path, source, guard, stats):
    qualification = source["qualification"]
    proof_path = Path(qualification["path"])
    if not proof_path.is_absolute():
        proof_path = ROOT / proof_path
    if sha(proof_path) != qualification["sha256"]:
        raise StorySourceError("Synthetic qualification receipt changed")
    proof = json.loads(proof_path.read_text())
    if not (proof.get("passed") and proof.get("validation_mapping_verified") and proof.get("independent_review_passed")):
        raise StorySourceError("Raw synthetic source has not passed controls and independent review")
    if source.get("revision") != REVISION or sha(path) != source["expected_sha256"] or source["expected_sha256"] != proof["archive_sha256"]:
        raise StorySourceError("Qualified synthetic source binding changed")
    controls = ROOT / proof["controls_path"]
    if sha(controls) != proof["controls_sha256"]:
        raise StorySourceError("Protected synthetic groups changed")
    db = sqlite3.connect("file:" + str(controls) + "?mode=ro&immutable=1", uri=True)
    try:
        for member, index, record, raw_sha in archive_records(path, guard, stats):
            base = {"id": f"m60:tinystories:{REVISION}:{member}:{index}", "domain": "en"}
            meta = generation(record)
            if meta is None:
                yield base, None, "stories_unverified_generation_provenance"
                continue
            if meta["source_model"] not in POLICY["allowed_models"]:
                yield base, None, "stories_not_verified_GPT4"
                continue
            story = record["story"].strip()
            if db.execute("SELECT 1 FROM validation WHERE exact=?", (text_hash(story),)).fetchone():
                yield base, None, "stories_official_validation"
                continue
            protected = any(db.execute("SELECT 1 FROM protected_groups WHERE kind=? AND identity=?", (kind, identity)).fetchone()
                            for kind, identity in (("prompt", meta["prompt_id"]), ("task", meta["task_family_id"])))
            if protected:
                yield base, None, "stories_protected_prompt_or_task_family"
                continue
            reason = quality_reason(story, meta)
            result = {**base, "group_id": "tinystories-task:" + meta["task_family_id"],
                      "source_task_id": "tinystories-prompt:" + meta["prompt_id"], "repository": "roneneldan/TinyStories",
                      "collection_id": "TinyStories-original-all-data-train-only",
                      "provenance_class": "synthetic_verified",
                      "requested_split": "train", "source_id": source["key"], "revision": REVISION,
                      "title": "Verified fictional short story " + raw_sha[:16], "source_url": source["url"],
                      "rights_category": "synthetic_verified", "license": "CDLA-Sharing-1.0",
                      "rights_evidence": source["rights_evidence"], "genre": "simple_synthetic_narrative",
                      "source_file_sha256": source["expected_sha256"], "source_member": member,
                      "source_record_index": index, "source_record_sha256": raw_sha,
                      "generation_provenance": meta, "qualification": qualification,
                      "changes": "Whitespace stripped at story boundary; exact published prompt/model/run fields retained; no generation or answer correction.",
                      "verification_limit": POLICY["rules_scope"]}
            yield result, story if reason is None else None, reason
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build-controls",))
    parser.add_argument("--attempt", default="v2")
    args = parser.parse_args()
    build_controls(attempt=args.attempt)
