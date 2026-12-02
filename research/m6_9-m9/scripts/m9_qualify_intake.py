"""Measure the sealed 300-turn intake-only screen on a frozen normal backend without writing memory."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from scripts.m8_baseline import ROOT, check, read, sha
from scripts.m8_qualify import write_new


def verify_packet(config):
    inventory, keys = read(config / "intake-inputs.json"), read(config / "intake-key.json")
    review = read(config / "intake-review.json")
    for name, expected in review["files"].items():
        check(sha(ROOT / name) == expected, "External intake review record changed")
    check(sha(config / "intake-inputs.json") == review["inputs_sha256"]
          and sha(config / "intake-key.json") == review["key_sha256"], "Intake packet changed")
    ids = {item["id"] for item in inventory}
    check(ids == keys.keys() == review["final"].keys() and len(ids) == len(inventory) == 300, "Incomplete intake bank")
    check(all(set(row) == {"id", "text"} for row in inventory), "Labels are visible in input packet")
    groups = Counter()
    for eid, key in keys.items():
        target = [key["domain"], key["value"]] if key["domain"] is not None else None
        judgment = review["final"][eid]
        check(not judgment["ambiguous"] and judgment["write"] == target, "Disputed intake gold")
        groups[(bool(target), key["domain"] if target else key["category"])] += 1
    check(len(groups) == 15 and list(groups.values()).count(20) == 15
          and sum(value for (positive, _), value in groups.items() if positive) == 100, "Unbalanced intake groups")


def infer(seed, inputs, output):
    from alice.runtime.m9_neural import NeuralBackend
    rows = read(inputs)
    check(len(rows) == 300 and all(set(r) == {"id", "text"} for r in rows), "Invalid stimulus packet")
    with tempfile.TemporaryDirectory(prefix="m9-intake-screen-") as directory:
        backend = NeuralBackend(Path(directory), seed)
        before = backend.status()
        with output.open("x") as stream:
            for row in rows:
                # Identical path to the ordinary text turn, including capacity checks.
                backend.admit(row["text"])
                value = backend.observation(row["text"])
                record = [value.domain, value.value] if value and backend.can_encode(value.value) else None
                print(json.dumps({"id": row["id"], "record": record}, ensure_ascii=False), file=stream, flush=True)
        after = backend.status()
        check(before == after and before["seen"] == before["pending"] == 0, "Intake-only worker wrote memory")
        write_new(output.with_suffix(".receipt.json"), {"pid": os.getpid(), "seed": seed, "backend": backend.abi,
                  "input_sha256": sha(inputs), "output_sha256": sha(output), "source_sha256": sha(Path(__file__)),
                  "before": before, "after": after})


def score(run, seed):
    from scripts.m9_qualify import CONFIG, registration
    reg = registration(run / "registration.json")
    verify_packet(CONFIG)
    root = run / f"intake-{seed}"
    raw = root / "output.jsonl"
    receipt = read(raw.with_suffix(".receipt.json"))
    expected_abi = read(ROOT / "experiments/m8/qualification-v1/audit.json")["seeds"][str(seed)]["abi"]
    check(receipt["seed"] == seed and receipt["input_sha256"] == reg["files"]["configs/m9/v5/intake-inputs.json"]
          and receipt["output_sha256"] == sha(raw) and receipt["source_sha256"] == sha(Path(__file__))
          and receipt["backend"] == expected_abi,
          "Intake receipt does not bind this candidate")
    check(receipt["before"] == receipt["after"] and receipt["before"]["seen"] == receipt["before"]["pending"] == 0,
          "Intake-only run changed memory")
    rows = [json.loads(line) for line in raw.read_text().split("\n") if line]
    keys = read(CONFIG / "intake-key.json")
    check(len(rows) == 300 and [r["id"] for r in rows] == [i["id"] for i in read(CONFIG / "intake-inputs.json")]
          and {r["id"] for r in rows} == keys.keys(), "Input order, identity or coverage differs")
    groups, errors, totals = defaultdict(Counter), Counter(), Counter()
    for item in rows:
        key = keys[item["id"]]
        record = item["record"]
        target = [key["domain"], key["value"]] if key["domain"] else None
        positive = target is not None
        outcome = "correct" if record == target else ("false_write" if not positive else "missed" if not record
                                                        else "wrong_field" if record[0] != target[0] else "wrong_value")
        counts = groups[key["domain"] if positive else key["category"]]
        counts["total"] += 1
        counts[outcome] += 1
        totals["positive_total" if positive else "negative_total"] += 1
        if outcome == "correct":
            totals["positive_exact" if positive else "negative_exact"] += 1
        else:
            errors[outcome] += 1
    passed = totals["positive_total"] == 100 and totals["negative_total"] == 200
    passed &= totals["positive_exact"] >= 95 and totals["negative_exact"] == 200
    result = dict(seed=seed, registration_sha256=sha(run / "registration.json"), raw_sha256=sha(raw),
                  receipt_sha256=sha(raw.with_suffix(".receipt.json")), metrics=totals, groups=groups,
                  errors=errors, passed=bool(passed))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("run", "worker"))
    cli.add_argument("--seed", type=int, choices=(7201, 7202, 7203))
    cli.add_argument("--run", type=Path)
    cli.add_argument("--inputs", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.action == "worker":
        return infer(args.seed, args.inputs, args.output)
    from scripts.m9_qualify import CONFIG, SEEDS, registration
    run = args.run.resolve()
    registration(run / "registration.json")
    verify_packet(CONFIG)
    outcomes = []
    for seed in (args.seed,) if args.seed else SEEDS:
        root = run / f"intake-{seed}"
        root.mkdir(mode=0o700)
        command = [sys.executable, "-m", "scripts.m9_qualify_intake", "worker", "--seed", str(seed),
                   "--inputs", str(CONFIG / "intake-inputs.json"), "--output", str(root / "output.jsonl")]
        with (root / "worker.log").open("x") as stream:
            child = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1"))
        if child.returncode:
            write_new(root / "failure.json", {"seed": seed, "exit": child.returncode})
            outcomes.append(False)
            continue
        report = score(run, seed)
        write_new(root / "summary.json", report)
        outcomes.append(report["passed"])
        print(json.dumps({"seed": seed, "metrics": report["metrics"], "passed": report["passed"]}), flush=True)
    return int(not all(outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
