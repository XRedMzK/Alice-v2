#!/usr/bin/env python3
"""Run the frozen M7 experiment and score isolated generation subprocesses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


GATES = {
    "permuted_bank_accuracy_min": 0.60,
    "alignment_lift_min": 0.30,
    "consolidation_final_over_initial_loss_max": 0.50,
}


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "train", "check", "recall", "download"))
    parser.add_argument("--run-dir", type=Path, default=ROOT / "experiments/m7_0/primary")
    parser.add_argument("--model", type=Path, default=ROOT / "models/m7-qwen3-0.6b")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/m7_0/protocol.json")
    parser.add_argument("--scenario", default="primary")
    parser.add_argument("--bridge-steps", type=int, default=1200)
    parser.add_argument("--acquisition-steps", type=int, default=140)
    parser.add_argument("--temporal-steps", type=int, default=220)
    parser.add_argument("--requests", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--replicate-on-pass", action="store_true")
    return parser.parse_args()


def request_plan(design):
    rows, checks = [], {}
    first_a, first_b = design.recall_a[0], design.recall_b[0]

    def add(label, case, owner, version=None, mode="memory", *, donor=None, donor_version=None, score=True):
        row = {"id": label, "prompt": case.query.text, "principal": "alice-" + owner, "mode": mode}
        if version is not None:
            row["version"] = "W_mem_" + version
        if donor is not None:
            row.update(donor="alice-" + donor, donor_version="W_mem_" + donor_version)
        rows.append(row)
        if score:
            checks[label] = case

    for index, (case_a, case_b) in enumerate(zip(design.recall_a, design.recall_b, strict=True)):
        add(f"a_cold_{index}", case_a, "A", "A_v1")
        add(f"b_cold_{index}", case_b, "B", "B_v1")
    add("empty_a", first_a, "A", mode="empty", score=False)
    add("empty_b", first_b, "B", mode="empty", score=False)
    add("seed_a", first_a, "A", "seed", score=False)
    add("seed_b", first_b, "B", "seed", score=False)
    add("baseline_qwen", first_a, "A", mode="raw_core", score=False)
    add("disabled_a", first_a, "A", "A_v1", "disabled_bridge", score=False)
    add("disabled_b", first_b, "B", "B_v1", "disabled_bridge", score=False)
    add("swap_a_with_b", first_b, "A", "A_v1", "swap", donor="B", donor_version="B_v1")
    add("swap_b_with_a", first_a, "B", "B_v1", "swap", donor="A", donor_version="A_v1")
    for case in design.temporal_b:
        add(f"b_updated_{case.query.kind}", case, "B", "B_v2")
    for index, (case_a, case_b) in enumerate(zip(design.after_update_a, design.rollback_b, strict=True)):
        add(f"a_after_update_{index}", case_a, "A", "A_v1")
        add(f"b_rollback_{index}", case_b, "B", "B_v1")
    return {"principals": ["alice-A", "alice-B"], "requests": rows}, checks


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def run_child(args, phase, *, run_dir=None, scenario=None, requests=None, output=None):
    command = [
        sys.executable, "-u", str(Path(__file__).resolve()), phase,
        "--run-dir", str(run_dir or args.run_dir), "--model", str(args.model),
        "--protocol", str(args.protocol), "--scenario", scenario or args.scenario,
        "--bridge-steps", str(args.bridge_steps), "--acquisition-steps", str(args.acquisition_steps),
        "--temporal-steps", str(args.temporal_steps),
    ]
    if requests is not None:
        command.extend(["--requests", str(requests), "--output", str(output)])
    subprocess.run(command, check=True, cwd=ROOT)


def calibration_metrics(calibration):
    from training.m70_data import score

    splits = {}
    for split, rows in calibration["samples"].items():
        count = len(rows)
        counts = {
            "correct": sum(row["correct"]["pass"] for row in rows),
            "empty_correct": sum(row["empty_correct"]["pass"] for row in rows),
            "permuted_original_correct": sum(row["permuted_original_correct"]["pass"] for row in rows),
            "permuted_donor_value_present": sum(
                row["permuted_donor_correct"]["pass"] if "permuted_donor_correct" in row else
                score(row["permuted"]["text"], row["permuted_expected"])["pass"]
                for row in rows
            ),
        }
        splits[split] = {"count": count, **counts, "accuracy": counts["correct"] / count}
    return splits


def evaluate(run_dir, design, checks):
    from training.checkpoint import write_json
    from training.m70_data import score

    training = read_json(run_dir / "training_audit.json")
    frozen = read_json(run_dir / "frozen_inference.json")
    calibration = read_json(run_dir / "bridge_alignment.json")
    first = read_json(run_dir / "cold_generations.json")
    second = read_json(run_dir / "restart_generations.json")
    rows = {row["id"]: row for row in first["rows"]}
    assessment = {label: score(rows[label]["text"], case) for label, case in checks.items()}
    alignment = calibration_metrics(calibration)
    transfer = alignment["permuted"]
    alignment_pass = (
        transfer["accuracy"] >= GATES["permuted_bank_accuracy_min"]
        and min(transfer["correct"] - transfer["empty_correct"],
                transfer["correct"] - transfer["permuted_original_correct"]) / transfer["count"]
        >= GATES["alignment_lift_min"]
    )

    def outputs_match(*labels):
        return all(rows[label]["generated_ids"] == rows[labels[0]]["generated_ids"] for label in labels)

    pair_fields = ("system_prompt", "user_prompt", "input_ids", "attention_mask", "generation",
                   "model_revision", "core_checkpoint_sha256", "bridge_checkpoint_sha256")

    def inputs_match(*labels):
        return all(all(rows[label][field] == rows[labels[0]][field] for field in pair_fields)
                   for label in labels)

    full_controls = ("baseline_qwen", "disabled_a", "disabled_b", "empty_a", "empty_b", "seed_a", "seed_b")
    controls_match = inputs_match(*full_controls, "a_cold_0", "b_cold_0", "swap_a_with_b", "swap_b_with_a")
    base_matches = outputs_match(*full_controls)
    cold_pairs_match = all(inputs_match(f"a_cold_{i}", f"b_cold_{i}") for i in range(len(design.recall_a)))
    raw_reproducible = (
        first["pid"] != second["pid"] and training["pid"] not in (first["pid"], second["pid"])
        and [{k: v for k, v in row.items() if k != "pid"} for row in first["rows"]]
        == [{k: v for k, v in row.items() if k != "pid"} for row in second["rows"]]
    )

    learned = {}
    for label, data in training["memories"].items():
        first_loss, last_loss = data["trace"][0]["recall_loss"], data["trace"][-1]["recall_loss"]
        learned[label] = (
            data["changed_after_optimizer"] and all(point["value_grad_norm"] > 0 for point in data["trace"])
            and last_loss <= GATES["consolidation_final_over_initial_loss_max"] * first_loss
        )
    memory_hashes = {label: item["manifest"]["weights_sha256"] for label, item in training["memories"].items()}
    seed_hashes = {item["weights_sha256"] for item in training["seed_artifacts"]}
    initial_equal = len(seed_hashes) == 1 and len(set(memory_hashes.values()) | seed_hashes) == 4
    freezes_match = (
        training["core_frozen"] and training["bridge_frozen"] and calibration["semantic_unchanged"]
        and calibration["calibration_banks_unchanged"]
        and calibration["initial_bridge_tensor_sha256"] != calibration["final_bridge_tensor_sha256"]
        and len(set(training["core_sha256_at_phases"]) | {first["core_tensor_sha256"], second["core_tensor_sha256"]}) == 1
        and len(set(training["bridge_sha256_before_after_consolidation"])
                | {first["bridge_tensor_sha256"], second["bridge_tensor_sha256"]}) == 1
    )

    def all_positive(prefix):
        return all(item["pass"] for label, item in assessment.items() if label.startswith(prefix))

    gates = {
        "Bridge Alignment": alignment_pass,
        "Memory Acquisition": initial_equal and learned["A_v1"] and learned["B_v1"],
        "Cold Recall": (controls_match and base_matches and cold_pairs_match and raw_reproducible
                        and all_positive("a_cold_") and all_positive("b_cold_")),
        "Memory Swap": (
            controls_match and all_positive("swap_")
            and outputs_match("a_cold_0", "swap_b_with_a") and outputs_match("b_cold_0", "swap_a_with_b")
            and rows["swap_a_with_b"]["memory_scope"] == rows["b_cold_0"]["memory_scope"]
            and rows["swap_b_with_a"]["memory_scope"] == rows["a_cold_0"]["memory_scope"]
            and rows["swap_a_with_b"]["memory_sha256"] == memory_hashes["B_v1"]
            and rows["swap_b_with_a"]["memory_sha256"] == memory_hashes["A_v1"]
        ),
        "Temporal Update": learned["B_v2"] and assessment["b_updated_current"]["pass"] and all_positive("b_rollback_"),
        "Historical Recall": assessment["b_updated_history"]["pass"] and assessment["b_updated_timeline"]["pass"],
        "Instance Isolation": (
            len(training["acl_denials"]) == 4 and all_positive("a_after_update_")
            and training["a_unchanged_after_b_update"] and training["b_v1_unchanged_after_b_update"]
        ),
        "Core/Bridge Freeze Integrity": freezes_match,
    }
    evidence = {
        "scenario": design.name, "seed": design.seed, "passed": all(gates.values()), "gates": gates,
        "thresholds": GATES, "alignment": alignment, "memory_acquisition": learned, "assessment": assessment,
        "paired_inputs_identical": controls_match and cold_pairs_match,
        "empty_and_disabled_equal_raw_qwen": base_matches,
        "restart_byte_identical_generations": raw_reproducible,
        "training_pid": training["pid"], "cold_pid": first["pid"], "restart_pid": second["pid"],
        "checkpoint_sha256": frozen["checkpoint"]["checkpoint_sha256"],
        "bridge_file_sha256": frozen["bridge"]["file_sha256"], "memory_files_sha256": memory_hashes,
        "seed_files_sha256": sorted(seed_hashes),
    }
    write_json(run_dir / "results.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False), flush=True)
    return evidence


def frozen_protocol(args, protocol):
    from training.m70_data import separation_receipt
    from training.m70_runtime import file_hash

    return {
        "protocol_path": str(args.protocol.resolve()),
        "protocol_sha256": file_hash(args.protocol),
        "source_sha256": {
            path: file_hash(ROOT / path)
            for path in ("alice/core/qwen.py", "alice/memory/qwen.py", "training/m70_data.py",
                         "training/m70_runtime.py", "training/m70_experiment.py", "scripts/m70_run.py",
                         "configs/m7_0/environment.lock")
        },
        "separation": separation_receipt(protocol), "thresholds": GATES,
        "steps": {"bridge": args.bridge_steps, "acquisition": args.acquisition_steps,
                  "temporal": args.temporal_steps},
    }


def check(args, protocol, design, run_dir):
    from training.checkpoint import write_json

    if read_json(run_dir / "experiment_protocol.json") != frozen_protocol(args, protocol):
        raise RuntimeError("Experiment protocol or sources differ from the training receipt")
    requests, checks = request_plan(design)
    requests_path = run_dir / "cold_requests.json"
    write_json(requests_path, requests)
    for artifact in ("cold_generations.json", "restart_generations.json"):
        run_child(args, "recall", run_dir=run_dir, scenario=design.name,
                  requests=requests_path, output=run_dir / artifact)
    return evaluate(run_dir, design, checks)


def main():
    args = options()
    args.run_dir = args.run_dir.resolve()
    if args.phase == "download":
        from alice.core.qwen import download_qwen_checkpoint
        download_qwen_checkpoint(args.model)
        return
    if args.phase == "recall":
        from training.m70_runtime import cold_recall
        if args.requests is None or args.output is None:
            raise ValueError("Cold recall requires --requests and --output")
        cold_recall(args.run_dir, read_json(args.requests), args.output)
        return

    from training.m70_data import load_protocol, scenario, separation_receipt

    protocol = load_protocol(args.protocol)
    separation_receipt(protocol)
    design = scenario(protocol, args.scenario)
    if args.phase == "train":
        from training.m70_experiment import fit
        if min(args.bridge_steps, args.acquisition_steps, args.temporal_steps) < 2:
            raise ValueError("Each phase needs at least two optimizer steps")
        fit(protocol, design, args.run_dir, args.model,
            args.bridge_steps, args.acquisition_steps, args.temporal_steps, frozen_protocol(args, protocol))
        return
    if args.phase == "run":
        run_child(args, "train")
    result = check(args, protocol, design, args.run_dir)
    if args.replicate_on_pass and result["passed"]:
        for label in protocol["replication_order"]:
            run_dir = args.run_dir.parent / f"{args.run_dir.name}-{label}"
            run_child(args, "train", run_dir=run_dir, scenario=label)
            check(args, protocol, scenario(protocol, label), run_dir)


if __name__ == "__main__":
    main()
