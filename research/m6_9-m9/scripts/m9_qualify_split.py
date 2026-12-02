"""Enumerate prior reader fitting/dev queries and check complete M9 holdout utterances before registration."""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "configs/m8/m74_baseline.json").is_file())
PANEL = Path(__file__).resolve().parents[1] / "configs/m9/v5/holdout.json"
WORKSPACES = {"m72": ROOT, **{f"m7{i}": ROOT / f"experiments/m7_{i}/workspace" for i in (3, 4)}}


def targets(panel, fold, strings):
    q = set(map(fold, strings(panel["questions"])))
    other = set(map(fold, [*strings(panel["controls"]), *panel["distractors"]]))
    # Exhaust the Cartesian product before sampling. This covers every realized
    # utterance for any registered entropy, including its actual observed value.
    writes = {fold(template.format(v=value, loc=panel["locative"].get(value, value))) for domain, templates in panel["statements"].items()
              for template in templates for value in panel["values"][domain]}
    values = set(map(fold, strings(panel["values"]))) | set(map(fold, panel["locative"].values()))
    wanted = {"query": q, "control": other, "observation": writes, "value": values}
    screen = json.loads((PANEL.parent / "intake-inputs.json").read_bytes())
    wanted["intake_raw"] = {fold(row["text"]) for row in screen}
    if len(wanted["intake_raw"]) != 300 or any(wanted["intake_raw"] & group for group in (q, other, writes)):
        raise ValueError("Intake screen duplicates another measurement prompt")
    return wanted


def groups(release, panel):
    workspace = WORKSPACES[release]
    sys.path.insert(0, str(workspace))
    from scripts import m72_exposure_audit as history
    if Path(history.__file__).resolve().parents[1] != workspace:
        raise ValueError("Exposure enumerator belongs to another historical release")
    sys.path.insert(0, str(ROOT / "scripts"))
    from m8_split_audit import fold, string_digest, strings
    bridges = history.data.RUN / "candidates"
    questions, _ = history.question_groups(bridges)
    values = history.value_sets(bridges) if release == "m74" else history.value_sets()
    prior = json.loads((workspace / "configs/m7_2/holdout_inventory.json").read_bytes())
    groups = {**questions, **values, "prior_closed": list(strings(prior))}
    if release == "m72":
        literals = []
        files = ["training/m70_data.py", "training/m71_data.py", "training/m8_panel.py", "training/m8_runtime.py",
                 "scripts/m8_fast_dev.py", *(str(p.relative_to(ROOT)) for p in ROOT.glob("tests/test_m9*.py"))]
        for f in files:
            literals.extend(n.value for n in ast.walk(ast.parse((ROOT / f).read_text()))
                            if isinstance(n, ast.Constant) and isinstance(n.value, str))
        for f in ("configs/m7_0/protocol.json", "configs/m7_1/protocol.json", "configs/m8/holdout.json",
                  "configs/m9/holdout.json", "configs/m9/v2/holdout.json", "configs/m9/v3/holdout.json", "configs/m9/v4/holdout.json"):
            literals.extend(strings(json.loads((ROOT / f).read_bytes())))
        for f in ("configs/m9/holdout.json", "configs/m9/v2/holdout.json", "configs/m9/v3/holdout.json",
                  "configs/m9/v4/holdout.json"):
            old = json.loads((ROOT / f).read_bytes())
            for domain, variants in old["statements"].items():
                literals.extend(template.format(v=value, loc=old.get("locative", {}).get(value, value))
                                for template in variants for value in old["values"][domain])
        supplemental = PANEL.parent / "development_exposure.json"
        if supplemental.exists():
            inventory = json.loads(supplemental.read_bytes())
            for source in inventory["sources"].values():
                literals.extend(source["strings"])
        for source in (*ROOT.glob("alice/runtime/m9*.py"), *ROOT.glob("training/m9_provenance_*.py"),
                       *ROOT.glob("scripts/m9_provenance_setup.py")):
            literals.extend(n.value for n in ast.walk(ast.parse(source.read_text()))
                            if isinstance(n, ast.Constant) and isinstance(n.value, str))
        for provenance in ROOT.glob("configs/m9/provenance*-v1/release.json"):
            literals.extend(strings(json.loads(provenance.read_bytes())))
        groups["previous_cases_and_public_tests"] = literals
    wanted = targets(panel, fold, strings)
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, sorted(wanted["value"]))) + r")(?!\w)")
    counts, collisions = {}, set()
    for name, data in groups.items():
        raw = list(data)
        refs = set(map(fold, raw))
        hits = {kind: cases & refs for kind, cases in wanted.items() if kind != "value"}
        hits["value"] = {m.group() for ref in refs for m in pattern.finditer(ref)}
        for kind in hits:
            collisions.update((kind, x) for x in hits[kind])
        counts[name] = {"normalized_count": len(refs), "normalized_sha256": string_digest(refs),
                        "intersections": {k: len(xs) for k, xs in hits.items()}}
    return {"references": counts, "intersections": sorted(collisions),
            "candidate_counts": {k: len(v) for k, v in wanted.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", choices=WORKSPACES, help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    panel = json.loads(PANEL.read_bytes())
    if args.release:
        print(json.dumps(groups(args.release, panel), ensure_ascii=False))
        return
    results = {}
    for name, workspace in WORKSPACES.items():
        env = dict(os.environ, PYTHONPATH=str(workspace), CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", HF_HUB_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        results[name] = json.loads(subprocess.check_output([sys.executable, __file__, "--release", name],
                                                           env=env, cwd=workspace))
    import hashlib
    passed = not any(r["intersections"] for r in results.values())
    summary = {"holdout_sha256": hashlib.sha256(PANEL.read_bytes()).hexdigest(),
               "scope": "NFKC-normalized complete end-to-end and 300 independent intake utterances, all end-to-end template/value combinations, full prior template/value combinations, and whole-word spans of each end-to-end private value. The intake-only screen estimates classification across natural vocabulary including common established labels. The requested public A/B scenario is reported separately.", "releases": results, "passed": passed}
    if args.output:
        args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": passed, "intersections": sorted({tuple(x) for r in results.values() for x in r["intersections"]})}, ensure_ascii=False))
    raise SystemExit(int(not passed))


if __name__ == "__main__":
    main()
