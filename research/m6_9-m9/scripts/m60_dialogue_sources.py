"""Qualified public OASST1 messages as document-local CLM, never SFT exports.

freeze-plan reads already captured PRIMARY metadata only. prepare explicitly
fetches the three finite pinned inputs, installs a private CPU parquet decoder,
and extracts upstream validation tree IDs without reading validation text.
"""
from __future__ import annotations

from collections import Counter
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
from training.m60_acquisition import Acquisition

REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
PLAN = ROOT / "docs/evidence/m6_0/dialogue_source_plan.json"
DECODER_ROOT = Path("/tmp/alice-m60-parquet")
MAX_TREE_BYTES = 4 << 20
MAX_NODES = 2048
MAX_DEPTH = 32


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_new(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _uuid(value):
    return isinstance(value, str) and str(uuid.UUID(value)) == value


def _label(node, name):
    labels = node.get("labels")
    if not isinstance(labels, dict) or not isinstance(labels.get(name), dict):
        return None
    label = labels[name]
    value, count = label.get("value"), label.get("count")
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        return None
    return float(value) if type(count) is int and count > 0 else None


def node_reason(node, language):
    if node.get("lang") != language:
        return "dialogue_language_mismatch"
    if node.get("deleted") is not False or node.get("review_result") is not True:
        return "dialogue_not_positively_reviewed"
    if type(node.get("review_count")) is not int or node["review_count"] < 1:
        return "dialogue_no_human_review"
    if node.get("synthetic") is not False:
        return "dialogue_synthetic_or_unknown_origin"
    if not isinstance(node.get("text"), str) or not node["text"].strip():
        return "dialogue_empty_text"
    quality = _label(node, "quality")
    if quality is None or quality < 0.6:
        return "dialogue_low_or_unknown_quality"
    for label in ("spam", "pii", "lang_mismatch", "not_appropriate"):
        value = _label(node, label)
        if value is None or value > 0:
            return "dialogue_flagged_or_unknown_" + label
    return None


def _selected_path(tree, stats, guard):
    prompt = tree.get("prompt")
    if not isinstance(prompt, dict) or prompt.get("role") != "prompter":
        return None, "dialogue_invalid_root"
    language = prompt.get("lang")
    if language not in ("ru", "en"):
        return None, "dialogue_language"
    nodes, checks, stack = {}, {}, [(prompt, None, 0)]
    while stack:
        node, parent, depth = stack.pop()
        try:
            valid_id = _uuid(node.get("message_id"))
        except (ValueError, AttributeError):
            valid_id = False
        if not valid_id or node["message_id"] in nodes or depth > MAX_DEPTH or len(nodes) >= MAX_NODES:
            return None, "dialogue_invalid_tree_identity_or_bound"
        if parent is not None and node.get("parent_id", parent["message_id"]) != parent["message_id"]:
            return None, "dialogue_parent_mismatch"
        if parent is None and node["message_id"] != tree["message_tree_id"]:
            return None, "dialogue_tree_root_mismatch"
        if node.get("role") != ("prompter" if depth % 2 == 0 else "assistant"):
            return None, "dialogue_role_order"
        replies = node.get("replies")
        if not isinstance(replies, list) or any(not isinstance(x, dict) for x in replies):
            return None, "dialogue_invalid_replies"
        nodes[node["message_id"]] = node
        reason = node_reason(node, language)
        checks[node["message_id"]] = reason
        if reason:
            stats["nodes_rejected:" + reason] += 1
        stack.extend((child, node, depth + 1) for child in replies)
        if len(nodes) % 100 == 0:
            guard()
    stats["messages_seen"] += len(nodes)

    def preference(node):
        rank = node.get("rank")
        return (rank if type(rank) is int and rank >= 0 else 1 << 30,
                -(_label(node, "quality") or 0), node["message_id"])

    def choose(node):
        if checks[node["message_id"]]:
            return None
        if not node["replies"]:
            return [node] if node["role"] == "assistant" else None
        for child in sorted(node["replies"], key=preference):
            path = choose(child)
            if path:
                return [node, *path]
        return None

    path = choose(prompt)
    if path is None:
        return None, "dialogue_no_complete_reviewed_human_path"
    stats["selected_messages"] += len(path)
    stats["omitted_alternate_messages"] += len(nodes) - len(path)
    return path, None


def dialogue_records(path, source, guard, stats):
    """Yield (record, literal CLM text, rejection) with each selected node once.

    A whole tree is one related group, even though one ranked path is selected.
    Alternate paths are never expanded into repeated parent-target documents.
    Official validation tree IDs are mandatory and can never be requested train.
    """
    if source.get("revision") != REVISION or source.get("license") != "Apache-2.0" or source.get("rights_category") != "verified":
        raise ValueError("OASST1 must have pinned official source and Apache rights")
    if sha(path) != source["expected_sha256"]:
        raise ValueError("Pinned official dialogue payload SHA changed")
    ids_path = Path(source["validation_tree_ids_path"])
    if not ids_path.is_absolute():
        ids_path = ROOT / ids_path
    if sha(ids_path) != source["validation_tree_ids_sha256"]:
        raise ValueError("Official validation tree ID metadata changed")
    validation = json.loads(ids_path.read_text())
    if validation["source_revision"] != REVISION or not validation["upstream_validation_only"]:
        raise ValueError("Validation ID metadata revision/scope changed")
    val_ids = set(validation["message_tree_ids"])
    seen = set()
    last = 0.0
    with gzip.open(path, "rb") as stream:
        while line := stream.readline(MAX_TREE_BYTES + 1):
            if time.monotonic() - last >= 1:
                guard()
                last = time.monotonic()
            stats["trees_seen"] += 1
            base = {"id": "m60:oasst1:unparsed", "domain": "en"}
            if len(line) > MAX_TREE_BYTES:
                while not line.endswith(b"\n"):
                    line = stream.readline(MAX_TREE_BYTES + 1)
                    if not line:
                        break
                    guard()
                yield base, None, "dialogue_oversize_tree"
                continue
            try:
                tree = json.loads(line.decode("utf-8"), parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
                valid = isinstance(tree, dict) and _uuid(tree.get("message_tree_id"))
            except (ValueError, UnicodeError, RecursionError, AttributeError):
                valid = False
            if not valid:
                yield base, None, "dialogue_bad_json_or_tree_id"
                continue
            tree_id = tree["message_tree_id"]
            base["id"] = "m60:oasst1:" + REVISION + ":" + tree_id
            if tree_id in seen:
                yield base, None, "dialogue_duplicate_tree"
                continue
            seen.add(tree_id)
            if tree.get("tree_state") != "ready_for_export":
                yield base, None, "dialogue_not_ready"
                continue
            selected, reason = _selected_path(tree, stats, guard)
            if reason:
                yield base, None, reason
                continue
            language = selected[0]["lang"]
            chunks = []
            for node in selected:
                chunks.append(("USER" if node["role"] == "prompter" else "ASSISTANT") + ":\n" + node["text"].strip())
            text = "\n\n".join(chunks)
            group = "dialogue-tree:OpenAssistant/oasst1:" + tree_id
            record = {**base, "domain": language, "group_id": group, "message_tree_id": tree_id,
                      "source_id": source["key"], "title": "Public reviewed OASST1 dialogue " + tree_id,
                      "source_url": source["url"], "revision": REVISION, "rights_category": "verified",
                      "license": "Apache-2.0", "rights_evidence": source["rights_evidence"],
                      "source_file_sha256": source["expected_sha256"], "genre": "structured_dialogue_clm",
                      "selected_message_ids": [node["message_id"] for node in selected],
                      "upstream_split": "validation" if tree_id in val_ids else "train",
                      "validation_tree_ids_sha256": source["validation_tree_ids_sha256"],
                      "training_objective": "CLM all literal tokens including both roles; no SFT export",
                      "selection_policy": "One complete original root-to-leaf human path; rank, quality, message UUID preference; invalid nodes never bridged",
                      "changes": "Only selected text; USER/ASSISTANT literal role labels and boundary whitespace; no user IDs/timestamps/annotations in body",
                      "privacy_scope": "Publisher review labels + downstream generic quality/privacy/secret checks required; heuristic, not absolute guarantee."}
            if tree_id in val_ids:
                record["requested_split"] = "validation"
            stats["trees_emitted"] += 1
            yield record, text, None
    if not val_ids.issubset(seen):
        raise ValueError("Ready tree export misses official validation identities")
    stats["all_upstream_validation_ids_seen"] = len(val_ids)


def freeze_plan(output=PLAN):
    meta = ROOT / "data/m6_0/metadata"
    api = json.loads((meta / "oasst1-api.json").read_text())
    if api["sha"] != REVISION or api["cardData"]["license"] != "apache-2.0":
        raise ValueError("Official OASST1 metadata changed")
    entries = json.loads((meta / ("oasst1-tree-" + REVISION + ".json")).read_text())
    entries = {row["path"]: row for row in entries}
    sources = []
    for name, kind in (("2023-04-12_oasst_ready.trees.jsonl.gz", "dialogue"),
                       ("data/validation-00000-of-00001-134b8fd0c89408b6.parquet", "validation_tree_metadata")):
        row = entries[name]
        sources.append({"kind": kind, "key": name.rsplit("/", 1)[-1], "upstream_path": name,
                        "repository": "OpenAssistant/oasst1", "revision": REVISION,
                        "url": "https://huggingface.co/datasets/OpenAssistant/oasst1/resolve/" + REVISION + "/" + name,
                        "expected_bytes": row["size"], "expected_sha256": row["lfs"]["oid"],
                        "max_bytes": 64 << 20, "domains": ["ru", "en"], "rights_category": "verified",
                        "license": "Apache-2.0", "rights_evidence": {
                            "license_path": "data/m6_0/metadata/oasst1-LICENSE", "license_sha256": sha(meta / "oasst1-LICENSE"),
                            "readme_path": "data/m6_0/metadata/oasst1-README.md", "readme_sha256": sha(meta / "oasst1-README.md"),
                            "basis": "Publisher-released public volunteer-created/annotated conversation dataset under Apache2.0; no private user conversations accepted."}})
    pypi = json.loads((meta / "duckdb-1.4.2-pypi.json").read_text())
    wheels = [row for row in pypi["urls"] if "cp312-cp312" in row["filename"] and "manylinux" in row["filename"] and "x86_64" in row["filename"]]
    if len(wheels) != 1:
        raise ValueError("Expected one exact CPython3.12 x86_64 Linux wheel")
    wheel = wheels[0]
    decoder = {"kind": "software_dependency_not_corpus", "package": "duckdb", "version": "1.4.2",
               "key": wheel["filename"], "url": wheel["url"], "expected_bytes": wheel["size"],
               "expected_sha256": wheel["digests"]["sha256"], "max_bytes": 64 << 20,
               "license": "MIT", "license_path": "data/m6_0/metadata/duckdb-1.4.2-LICENSE",
               "license_sha256": sha(meta / "duckdb-1.4.2-LICENSE"), "target": str(DECODER_ROOT),
               "install": "CPython3.12 pip --no-index --no-deps --no-compile --target; no shared venv mutation"}
    result = {"schema": "alice.m60.dialogue-source-plan.v1", "created_unix": time.time(), "bulk_started": False,
              "sources": sources, "decoder": decoder, "total_planned_body_bytes": sum(s["expected_bytes"] for s in sources) + decoder["expected_bytes"],
              "metadata_sources_sha256": {p.name: sha(p) for p in (meta / "oasst1-api.json", meta / ("oasst1-tree-" + REVISION + ".json"), meta / "duckdb-1.4.2-pypi.json")},
              "split_policy": "Keep entire message trees together; all official validation tree IDs blocked from train, remaining tree groups assigned by M60 history/dedup splitter.",
              "selection": "One complete reviewed human path/tree, no repeated parent paths; quality>=0.6 and spam/PII/language/inappropriate labels zero with votes. Synthetic and deleted/unreviewed messages excluded.",
              "clm_sft_separation": "Plain CLM both-role documents only; no SFT targets or conversation-skill claim.",
              "future_SFT_overlap_policy": "This source and selected/alternate tree IDs must remain grouped when building any future SFT/evaluation set."}
    write_new(output, result)
    return result


def prepare():
    started = time.monotonic()
    cpu_start = resource.getrusage(resource.RUSAGE_SELF)
    plan = json.loads(PLAN.read_text())
    acquisition = Acquisition()
    local = {}
    for source in [plan["decoder"], *plan["sources"]]:
        local[source["kind"]] = acquisition.fetch(source["url"], source["key"], expected_bytes=source["expected_bytes"],
                                                 expected_sha256=source["expected_sha256"], max_bytes=source["max_bytes"])
    if DECODER_ROOT.exists():
        raise FileExistsError("Do not overwrite an existing isolated decoder directory")
    acquisition.guard(reserve_bytes=128 << 20)
    log = ROOT / "docs/evidence/m6_0/dialogue_dependency_install.txt"
    env = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONDONTWRITEBYTECODE": "1", "CUDA_VISIBLE_DEVICES": ""}
    command = [str(ROOT / ".venv/bin/python-m58"), "-m", "pip", "install", "--no-index", "--no-deps", "--no-compile",
               "--target", str(DECODER_ROOT), str(local["software_dependency_not_corpus"])]
    with log.open("x") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env, check=False)
    if result.returncode:
        raise ValueError("Isolated decoder installation failed")
    sys.path.insert(0, str(DECODER_ROOT))
    import duckdb
    if duckdb.__version__ != "1.4.2":
        raise ValueError("Unexpected parquet decoder version")
    connection = duckdb.connect(config={"threads": 1, "memory_limit": "128MB"})
    try:
        rows = connection.execute("SELECT DISTINCT message_tree_id FROM read_parquet(?) ORDER BY message_tree_id", [str(local["validation_tree_metadata"])]).fetchall()
    finally:
        connection.close()
    ids = [r[0] for r in rows]
    if not ids or any(not _uuid(value) for value in ids):
        raise ValueError("Invalid upstream validation tree identities")
    ids_path = ROOT / "data/m6_0/metadata/oasst1-validation-tree-ids.json"
    validation_source = next(s for s in plan["sources"] if s["kind"] == "validation_tree_metadata")
    write_new(ids_path, {"source_revision": REVISION, "upstream_validation_only": True,
                         "source_parquet_sha256": validation_source["expected_sha256"], "read_columns": ["message_tree_id"],
                         "decoded_text_columns": [], "message_tree_ids": ids})
    dialogue = next(s for s in plan["sources"] if s["kind"] == "dialogue")
    dialogue = {**dialogue, "local_path": str(local["dialogue"].relative_to(ROOT)),
                "validation_tree_ids_path": str(ids_path.relative_to(ROOT)), "validation_tree_ids_sha256": sha(ids_path)}
    cpu_end = resource.getrusage(resource.RUSAGE_SELF)
    cpu = cpu_end.ru_utime + cpu_end.ru_stime - cpu_start.ru_utime - cpu_start.ru_stime
    receipt = {"schema": "alice.m60.dialogue-preparation.v1", "passed": True, "source_plan_sha256": sha(PLAN),
               "dialogue_source": dialogue, "validation_tree_count": len(ids), "decoder": plan["decoder"],
               "pip_command": command, "pip_exit_code": result.returncode, "pip_log_sha256": sha(log),
               "decoder_installed_bytes": sum(p.stat().st_size for p in DECODER_ROOT.rglob("*") if p.is_file()),
               "preparation_wall_s": time.monotonic() - started, "own_CPU_core_s": cpu,
               "child_CPU_in_acquisition_ledger": True, "shared_venv_changed": False,
               "GPU_used": False, "corpus_targets_added": 0, "ready_for_root_CLM_qualification": True}
    write_new(ROOT / "docs/evidence/m6_0/dialogue_preparation_receipt.json", receipt)
    acquisition.close()
    print(json.dumps({"prepared": True, "validation_tree_count": len(ids), "local_dialogue": dialogue["local_path"],
                      "decoder_target": str(DECODER_ROOT), "corpus_targets_added": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze-plan", "prepare"))
    args = parser.parse_args()
    if args.command == "freeze-plan":
        plan = freeze_plan()
        print(json.dumps({"plan": str(PLAN.relative_to(ROOT)), "bulk_started": False, "body_budget": plan["total_planned_body_bytes"]}))
    else:
        prepare()
