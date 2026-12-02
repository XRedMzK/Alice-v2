#!/usr/bin/env python3
"""Run M7.1 frozen training, blind cold loading, and offline scoring."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODES = ("T0", "T1")
SETTINGS = {
    "router_steps": 125,
    "bridge_steps": 800,
    "bridge_batch": 10,
    "owner_steps": 70,
    "owner_batch": 12,
    "calibration_value_noise": 0.055,
    "stability_weight": 0.035,
}
BASELINE = ("primary-v2", *(f"primary-v2-replication_{i}" for i in range(1, 4)))


def cli():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("phase", choices=("run", "train", "cold", "plan", "check"))
    result.add_argument("--root", type=Path, default=ROOT / "experiments/m7_1/qualification")
    result.add_argument("--protocol", type=Path, default=ROOT / "configs/m7_1/protocol.json")
    result.add_argument("--model", type=Path, default=ROOT / "models/m7-qwen3-0.6b")
    result.add_argument("--seed", type=int)
    result.add_argument("--requests", type=Path)
    result.add_argument("--output", type=Path)
    return result.parse_args()


def receipt(protocol_path, protocol):
    from training.m70_runtime import file_hash
    from training.m71_data import separation_receipt

    files = (
        "alice/core/qwen.py", "alice/bridge/neural.py", "alice/memory/neural.py", "alice/memory/qwen.py",
        "alice/memory/temporal.py", "training/m70_experiment.py", "training/m70_runtime.py",
        "training/m71_data.py", "training/m71_fit.py", "training/m71_runtime.py", "scripts/m71_run.py",
        "configs/m7_0/environment.lock",
    )
    legacy = {}
    for label in BASELINE:
        folder = ROOT / "experiments/m7_0" / label
        artifacts = [folder / name for name in ("bridge.safetensors", "results.json", "frozen_inference.json")]
        artifacts.extend(sorted((folder / "memory").rglob("weights.pt")))
        artifacts.extend(sorted((folder / "memory").rglob("manifest.json")))
        legacy[label] = {str(path.relative_to(folder)): file_hash(path) for path in artifacts}
    return {
        "dataset": separation_receipt(protocol), "thresholds": protocol["thresholds"],
        "owner_intents_inferred_from_query": True, "ordinary_invariance_required_for_promotion": True,
        "promotion_all_seeds_both_temporal_versions_reported_t1_must_pass": True,
        "fit": SETTINGS, "protocol_file_sha256": file_hash(protocol_path),
        "source_sha256": {path: file_hash(ROOT / path) for path in files},
        "m70_read_only": legacy,
    }


def plan(sequences, *, development=False):
    from training.m71_data import assessment

    stages = {stage: [] for stage in ("v1", "v2", "v3", "restart")}
    manifest = {}
    owners = []
    normal = {}
    for mode in MODES:
        for sequence in sequences:
            owner = f"m71:{mode}:{sequence.name}"
            owners.append(owner)
            for version in (1, 2, 3):
                stage = f"v{version}"
                cases = assessment(sequence, version, mode)
                normal[owner, version] = []
                for index, case in enumerate(cases):
                    key = f"{owner}/{stage}/{index}"
                    item = {"id": key, "owner": owner, "version": stage,
                            "mode": mode, "prompt": case.query.text}
                    stages[stage].append(item)
                    manifest[key] = (case, sequence.value_split, version)
                    normal[owner, version].append((item, case))
                    if case.metric == "irrelevant":
                        stages[stage].append({**item, "id": key + "/disabled", "control": "disabled"})
                anchor, _ = normal[owner, version][0]
                stages["restart"].append({**anchor, "id": anchor["id"] + "/restart"})
                if version < 3:
                    factual = next(row for row, case in normal[owner, version] if case.query.kind == "fact")
                    for item in (anchor, factual):
                        stages["v3"].append({**item, "id": item["id"] + "/rollback"})
                else:
                    for kind in ("history", "timeline", "fact"):
                        item = next(row for row, case in normal[owner, version] if case.query.kind == kind)
                        stages["restart"].append({**item, "id": item["id"] + "/restart"})

        if len(sequences) < 2:
            if not development:
                raise ValueError("A final seed must have multiple independent sequences")
            continue
        owner_a, owner_b = (f"m71:{mode}:{sequence.name}" for sequence in sequences[:2])
        for version in (1, 3):
            stage = f"v{version}"
            for kind in (("current", "fact") if version == 1 else ("current", "history", "timeline", "fact")):
                plan_a, case_a = next((row, case) for row, case in normal[owner_a, version]
                                      if case.query.kind == kind)
                plan_b, case_b = next((row, case) for row, case in normal[owner_b, version]
                                      if case.query.kind == kind)
                common = plan_a["prompt"]
                prefix = f"{mode}/{stage}/{kind}"
                for owner, donor, case, logical in ((owner_a, owner_b, case_b, "a"),
                                                    (owner_b, owner_a, case_a, "b")):
                    ref_id = f"{prefix}/{logical}/normal"
                    request = {"id": ref_id, "owner": owner, "version": stage, "mode": mode, "prompt": common}
                    stages[stage].append(request)
                    stages[stage].append({**request, "id": f"{prefix}/{logical}/swap", "control": "swap",
                                          "donor": donor})
                    manifest[f"{prefix}/{logical}/swap"] = (case, "swap", version)
                if version == 1 and kind == "current":
                    request = {"id": f"{prefix}/empty", "owner": owner_a, "version": "seed",
                               "mode": mode, "prompt": common}
                    stages[stage].append(request)
                    stages[stage].append({**request, "id": f"{prefix}/empty/disabled", "control": "disabled"})
    return {stage: {"owners": owners, "requests": requests} for stage, requests in stages.items()}, manifest


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def evaluate(root, protocol, manifest, *, development=False):
    from training.checkpoint import write_json
    from training.m71_data import score

    frozen = read(root / "frozen.json")
    calibration = read(root / "calibration.json")
    audit = read(root / "training_audit.json")
    receipts = [read(root / f"cold_{name}.json") for name in ("v1", "v2", "v3", "restart")]
    rows = {row["id"]: row for part in receipts for row in part["rows"]}
    raw_metrics = {}
    for mode in MODES:
        raw_metrics[mode] = {}
        for split, panel in calibration["raw_alignment"][mode].items():
            active = [row for row in panel if row["expected_slots"]]
            raw_metrics[mode][split] = {"correct": sum(row["score"]["pass"] for row in active),
                                         "total": len(active)}
    phases = [audit["pid"], *(part["pid"] for part in receipts)]
    cold_integrity = len(phases) == len(set(phases)) and all(
        part["core_tensor_sha256"] == audit["core_hash"]
        and part["bridge_tensor_sha256"] == audit["bridge_hash"] for part in receipts
    )
    results, assessment = {}, {}
    for mode in MODES:
        counts = defaultdict(lambda: [0, 0])
        subsets = defaultdict(lambda: [0, 0])
        route_correct = 0
        route_total = 0
        swap_results = []
        for key, (case, value_split, version) in manifest.items():
            row = rows[key]
            if row["mode"] != mode:
                continue
            verdict = score(row["text"], case)
            assessment[key] = {**verdict, "expected": case.expected, "intent": case.query.kind,
                               "expected_slots": case.slots, "value_split": value_split, "version": version}
            if value_split == "swap":
                prefix, arm, _ = key.rsplit("/", 2)
                other = "b" if arm == "a" else "a"
                donor = rows[f"{prefix}/{other}/normal"]
                invariants = ("system_prompt", "prompt", "input_ids", "attention_mask", "generation",
                              "bridge_checkpoint_sha256", "core_checkpoint_sha256", "generated_ids",
                              "scope", "weights_sha256")
                swap_results.append(verdict["pass"] and all(row[name] == donor[name] for name in invariants))
                continue
            counts[case.metric][0] += verdict["pass"]
            counts[case.metric][1] += 1
            group = f"v{version}/{value_split}-values/{case.wording}-wording/{case.metric}"
            subsets[group][0] += verdict["pass"]
            subsets[group][1] += 1
            route_correct += (row["predicted_intent"] == case.query.kind
                              and [idx for idx in row["selected_slots"] if idx >= 0] == list(case.slots))
            route_total += 1
        material = [row for row in rows.values() if row["mode"] == mode]
        comparisons, ordinary = [], []
        for row in material:
            stem, _, suffix = row["id"].rpartition("/")
            if suffix in ("restart", "rollback"):
                earlier = rows[stem]
                fields = ("generated_ids", "input_ids", "attention_mask", "weights_sha256", "scope",
                          "predicted_intent", "selected_slots")
                comparisons.append(all(row[field] == earlier[field] for field in fields))
            if suffix == "disabled":
                ordinary.append(row["generated_ids"] == rows[stem]["generated_ids"])
        owner_count = sum(owner.startswith(f"m71:{mode}:") for owner in audit["owners"])
        acl_count = sum(row["owner"].startswith(f"m71:{mode}:") for row in audit["denials"])
        rates = {key: {"correct": ok, "total": n, "rate": ok / n} for key, (ok, n) in counts.items()}
        threshold = protocol["thresholds"]
        gates = {key: rates[key]["rate"] >= threshold[key]
                 for key in ("cold", "current", "history", "timeline", "retention")}
        gates.update(
            swap=bool(swap_results) and all(swap_results),
            freeze=cold_integrity,
            persistence=bool(comparisons) and all(comparisons),
            acl=owner_count > 1 and acl_count == owner_count,
            ordinary=bool(ordinary) and all(ordinary),
        )
        results[mode] = {
            "passed": not development and all(gates.values()), "gates": gates, "scores": rates,
            "breakdown": {key: {"correct": ok, "total": n} for key, (ok, n) in sorted(subsets.items())},
            "learned_route": {"correct": route_correct, "total": route_total},
            "causal_swap": {"correct": sum(swap_results), "total": len(swap_results)},
            "cold_and_rollback": {"correct": sum(comparisons), "total": len(comparisons)},
            "ordinary_invariance": {"correct": sum(ordinary), "total": len(ordinary)},
            "acl_denials": acl_count,
        }
    result = {"seed": frozen["seed"], "development_only": development, "by_mode": results,
              "alignment": raw_metrics, "router": calibration["router"], "processes": phases,
              "checkpoint_sha256": frozen["checkpoint"]["checkpoint_sha256"],
              "bridge_sha256": frozen["bridge"]["file_sha256"], "assessment": assessment}
    write_json(root / "results.json", result)
    print(json.dumps({"phase": "evaluation", "seed": result["seed"],
                      "gates": {mode: arm["gates"] for mode, arm in results.items()}}), flush=True)
    return result


def child(args, phase, folder, seed, *, requests=None, output=None):
    command = [sys.executable, "-u", str(Path(__file__).resolve()), phase,
               "--root", str(folder), "--model", str(args.model)]
    if phase != "cold":
        command += ["--protocol", str(args.protocol), "--seed", str(seed)]
    if requests is not None:
        command += ["--requests", str(requests), "--output", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    args = cli()
    args.root = args.root.resolve()
    if args.phase == "cold":
        from training.m71_runtime import cold
        cold(args.root, args.model, args.requests, args.output)
        return

    from training.checkpoint import write_json
    from training.m71_data import load_protocol, sequences

    protocol = load_protocol(args.protocol)
    lock = receipt(args.protocol, protocol)
    if args.phase == "plan":
        write_json(args.root / "frozen_protocol.json", lock)
        print(json.dumps(lock["dataset"], ensure_ascii=False))
        return
    if args.phase == "train":
        from training.m71_fit import fit
        owners = sequences(protocol, seed=args.seed)
        panels, _ = plan(owners)

        def after_stage(stage):
            path = args.root / f"requests_{stage}.json"
            write_json(path, panels[stage])
            child(args, "cold", args.root, args.seed, requests=path,
                  output=args.root / f"cold_{stage}.json")

        fit(args.root, args.model, protocol, lock, args.seed,
            owners, SETTINGS, after_stage)
        return

    seed_list = [args.seed] if args.seed is not None else protocol["bridge_seeds"]
    if args.phase == "run":
        args.root.mkdir(parents=True, exist_ok=True)
        plan_path = args.root / "frozen_protocol.json"
        if plan_path.exists() and read(plan_path) != lock:
            raise RuntimeError("The M7.1 sources/protocol changed after freeze")
        if not plan_path.exists():
            write_json(plan_path, lock)
    summary = []
    for seed in seed_list:
        folder = args.root / f"seed-{seed}"
        if args.phase == "run":
            child(args, "train", folder, seed)
        if read(folder / "frozen_protocol.json") != lock:
            raise RuntimeError("The M7.1 sources/protocol changed after freeze")
        request_panels, manifest = plan(sequences(protocol, seed=seed))
        for stage, panel in request_panels.items():
            path = folder / f"requests_{stage}.json"
            if args.phase == "run" and stage != "restart":
                if read(path) != panel:
                    raise RuntimeError("A stage's cold requests changed from the frozen plan")
                continue
            write_json(path, panel)
            child(args, "cold", folder, seed, requests=path, output=folder / f"cold_{stage}.json")
        result = evaluate(folder, protocol, manifest)
        summary.append({name: result[name] for name in ("seed", "by_mode", "alignment", "bridge_sha256")})
    write_json(args.root / "summary.json", {
        "seeds": summary, "complete": len(seed_list) == len(protocol["bridge_seeds"]),
        "architecture_promotion": len(seed_list) == len(protocol["bridge_seeds"])
        and all(result["by_mode"]["T1"]["passed"] for result in summary),
    })


if __name__ == "__main__":
    main()
