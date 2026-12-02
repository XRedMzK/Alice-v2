"""Audit the independent lifecycle inventory against M7 fitting/development and prior holdouts."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unicodedata


PROJECT = Path(__file__).resolve().parents[1]
PANEL = PROJECT / "configs/m8/holdout.json"
RELEASES = {"m72": PROJECT, **{
    f"m7{i}": PROJECT / f"experiments/m7_{i}/workspace" for i in (3, 4)}}


def strings(data):
    if isinstance(data, str):
        yield data
    elif isinstance(data, dict):
        for item in data.values():
            yield from strings(item)
    elif isinstance(data, (list, tuple)):
        for item in data:
            yield from strings(item)


def fold(value):
    normal = unicodedata.normalize("NFKC", value).casefold().replace("ё", "е")
    return " ".join(re.findall(r"\w+", normal))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def string_digest(data):
    return digest(json.dumps(sorted(data), ensure_ascii=False).encode())


def audit_release(release, panel):
    workspace = RELEASES[release]
    sys.path.insert(0, str(workspace))
    from scripts import m72_exposure_audit as historical
    if Path(historical.__file__).resolve().parents[1] != workspace:
        raise ValueError("Expected the registered historical exposure enumerator")
    bridges = historical.data.RUN / "candidates"
    question_groups, _ = historical.question_groups(bridges)
    value_groups = historical.value_sets(bridges) if release == "m74" else historical.value_sets()
    earlier = json.loads((workspace / "configs/m7_2/holdout_inventory.json").read_bytes())
    question_groups["closed_questions"] = list(strings(earlier["questions"])) + list(earlier["ordinary"])
    value_groups["closed_values"] = list(strings(earlier["values"]))
    if release == "m72":
        # Earlier corpora and the public M8 probes also contain literal questions,
        # atomic labels and lists of values. Include their confirmed write targets.
        literals = []
        for rel in ("training/m70_data.py", "training/m71_data.py", "training/m8_panel.py",
                    "training/m8_runtime.py", "scripts/m8_fast_dev.py"):
            for node in ast.walk(ast.parse((PROJECT / rel).read_text())):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    literals.append(node.value)
        for rel in ("configs/m7_0/protocol.json", "configs/m7_1/protocol.json"):
            literals.extend(strings(json.loads((PROJECT / rel).read_bytes())))
        question_groups["earlier_protocol_and_public_probes"] = literals

    words = {fold(w) for w in strings(panel["values"])}
    questions = {fold(q) for q in (*strings(panel["questions"]), *panel["ordinary"])}
    mention = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(w) for w in sorted(words)) + r")(?!\w)")
    groups = {}
    collisions = set()
    for group, entries in {**question_groups, **value_groups}.items():
        refs = {fold(s) for s in entries}
        duplicate_questions = questions & refs
        exposed_values = {m.group() for text in refs for m in mention.finditer(text)}
        collisions.update(duplicate_questions | exposed_values)
        groups[group] = {"normalized_count": len(refs), "normalized_sha256": string_digest(refs),
                         "question_intersections": len(duplicate_questions),
                         "value_span_intersections": len(exposed_values)}
    return {"groups": groups, "collisions": sorted(collisions)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--release", choices=tuple(RELEASES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    panel = json.loads(PANEL.read_bytes())
    if args.release:
        print(json.dumps(audit_release(args.release, panel), ensure_ascii=False))
        return
    domain = {"name", "preference", "color", "fact", "place"}
    ops = {"current", "previous", "first", "timeline"}
    if set(panel["questions"]) != domain or set(panel["values"]) != domain or len(panel["ordinary"]) < 12:
        raise ValueError("Inventory domains or ordinary controls differ")
    if any(len(pool) < 24 for pool in panel["values"].values()) or any(
        set(families) != ops or min(map(len, families.values())) < 4 for families in panel["questions"].values()
    ):
        raise ValueError("Insufficient trajectory or question coverage")
    values = list(map(fold, strings(panel["values"])))
    questions = list(map(fold, (*strings(panel["questions"]), *panel["ordinary"])))
    if len(set(values)) != len(values) or len(set(questions)) != len(questions):
        raise ValueError("Duplicate lifecycle inventory entry")
    if any(f" {v} " in f" {q} " for v in values for q in questions):
        raise ValueError("A test query contains a holdout value")
    releases = {}
    for name, workspace in RELEASES.items():
        env = {**os.environ, "PYTHONPATH": str(workspace), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
        releases[name] = json.loads(subprocess.check_output(
            [sys.executable, __file__, "--release", name], cwd=workspace, env=env))
    collisions = sorted({item for report in releases.values() for item in report.pop("collisions")})
    summary = {"inventory_sha256": digest(PANEL.read_bytes()), "wordings": len(questions), "values": len(values),
               "scope": "Normalized complete wordings and whole-token value spans; Unicode NFKC, case, ё, spacing and punctuation folded.",
               "releases": releases, "passed": not collisions}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"inventory_sha256": summary["inventory_sha256"], "collisions": collisions,
                      "passed": summary["passed"]}, ensure_ascii=False))
    raise SystemExit(int(bool(collisions)))


if __name__ == "__main__":
    main()
