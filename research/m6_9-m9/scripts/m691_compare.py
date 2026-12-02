"""Apply frozen M6.9.1 gates and report paired A/B effect estimates."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.m69_compare import language
from training.m68_evaluation import ref, write_new
from training.m691_metrics import DEFINITIONS, PRESERVATION_CATEGORIES, PRIMARY, VERSION, paired_deltas, score_panel
from training.m691_protocol import CONFIG, checked_ref, fresh_path, load_freeze, read


ARMS = ("source", "control", "balanced")
PAIRS = (("source", "control"), ("source", "balanced"), ("control", "balanced"))


def _check(value, limit, *, minimum=False):
    passed = value is not None and math.isfinite(value) and (value >= limit if minimum else value <= limit)
    return {"value": value, "limit": limit, "operator": ">=" if minimum else "<=",
            "status": "PASS" if passed else "FAIL"}


def evaluate_gates(config, holdout, versus_source, language_delta):
    limits = config["selection"]
    checks = {
        rule: _check(holdout["rates"][metric]["accuracy"], limits[rule], minimum=rule.endswith("_min"))
        for rule, metric in PRIMARY.items()
    }
    checks.update({
        f"retention/{category}": _check(-versus_source[f"category/{category}/full_answer"]["accuracy_delta"],
                                        limits["other_grounding_full_drop_max"])
        for category in PRESERVATION_CATEGORIES
    })
    checks["language/macro_ce"] = _check(language_delta["macro_ce"]["delta"], limits["language_macro_ce_delta_max"])
    return checks


def _verify_grounding(panel, split, design, identity):
    raw = checked_ref(panel["records"])
    minimum_groups = 64 if split == "holdout" else 1
    if (panel["version"] != VERSION or panel["suite_sha256"] != identity
            or panel["groups"] != design[f"{split}_groups"] or panel["groups"] < minimum_groups):
        raise ValueError(f"Unexpected frozen {split} case identity or number of clusters")
    if (panel["bootstrap"]["seed"] != design["bootstrap_seed"]
            or panel["bootstrap"]["replicates"] != design["bootstrap_replicates"]):
        raise ValueError(f"Unexpected bootstrap settings for {split}")
    with raw.open(encoding="utf-8") as stream:
        independently_scored = score_panel((json.loads(line) for line in stream),
                                           seed=design["bootstrap_seed"],
                                           replicates=design["bootstrap_replicates"])
    if any(panel[key] != value for key, value in independently_scored.items()):
        raise ValueError(f"Saved rates disagree with raw {split} observations")


def _continuation_delta(before, after):
    result = {}
    for category in ("narrative", "real_text_continuation"):
        source, candidate = before[category], after[category]
        if ("cases" in source and source["cases"] != candidate["cases"]) or source.keys() != candidate.keys():
            raise ValueError(f"Continuation coverage changed for {category}")
        result[category] = {}
        for key, value in source.items():
            if isinstance(value, (int, float)) or value is None:
                other = candidate[key]
                result[category][key] = {"before": value, "after": other,
                                         "delta": other - value if value is not None and other is not None else None}
    return result


def _verify_panels(subjects, freeze, cfg):
    splits = ("dev", "holdout")
    panel_names = {"dev": "development", "holdout": "holdout"}
    for split in splits:
        digest = freeze[f"{split}_sha256"]
        for arm in ARMS:
            _verify_grounding(subjects[arm]["panels"][panel_names[split]], split, cfg["evaluation"], digest)
        panels = (subjects[arm]["panels"][panel_names[split]] for arm in ARMS)
        before, control, balanced = panels
        if before["strata"] != control["strata"] or before["strata"] != balanced["strata"]:
            raise ValueError(f"Evaluation group identities changed for {split}")
    if set(subjects["source"]["panels"]["development"]["strata"]) & set(subjects["source"]["panels"]["holdout"]["strata"]):
        raise ValueError("Development and holdout groups overlap")
    protocol = subjects["source"]["panels"]["continuation"]["protocol"]
    checked_ref(protocol)
    prompt_signatures = []
    for arm in ARMS:
        panel = subjects[arm]["panels"]["continuation"]
        if panel["protocol"] != protocol:
            raise ValueError("Continuation protocol changed between endpoint evaluations")
        raw = checked_ref(panel["records"])
        with raw.open(encoding="utf-8") as stream:
            prompt_signatures.append([tuple(row[key] for key in ("id", "mode", "seed", "prompt_ids"))
                                      for row in map(json.loads, stream)])
    before, control, balanced = prompt_signatures
    if not before or before != control or before != balanced:
        raise ValueError("Continuation prompts, seeds or order changed")


def _verify_training(evidence, subjects, config):
    trial_path = checked_ref(evidence["training"])
    trial = read(trial_path)
    plan = read(checked_ref(trial["plan"]))
    expected_steps = config["training"]["updates"]
    geometry = [config["training"][name] for name in ("batch_size", "sequence_length")]
    if (trial["status"] != "PASS" or trial["historical_m652_gate"] != "FAIL"
            or plan["config"] != ref(CONFIG) or plan["freeze"] != evidence["freeze"]
            or plan["geometry"] != geometry or plan["source"] != config["sources"]["m69"]
            or plan["planned_updates_per_arm"] != expected_steps or set(trial["arms"]) != {"A", "B"}):
        raise ValueError("Experiment arms do not share the registered training plan")
    for arm, label in (("A", "control"), ("B", "balanced")):
        checkpoint = subjects[label]["checkpoint"]
        endpoint = trial["arms"][arm]
        receipt = read(trial_path.parent / arm / "result.json")
        if (receipt["status"] != "PASS" or receipt["arm"] != arm or receipt["plan"] != trial["plan"]
                or receipt["origin"]["checkpoint"] != plan["source"] or receipt["checkpoint"] != checkpoint
                or endpoint["checkpoint"] != checkpoint or endpoint["optimizer_updates"] != expected_steps
                or receipt["physical_supervised_targets_by_source"] != plan["planned_targets_per_arm"]):
            raise ValueError(f"Checkpoint or realized training budgets differ for arm {arm}")
    for a, b in zip(plan["schedule"]["A"], plan["schedule"]["B"], strict=True):
        if any(a[key] != b[key] for key in ("language_replay_id", "assistant_replay_id", "supervised_targets")):
            raise ValueError("Replay examples or per-step supervised target budgets were not matched")


def compare(evaluation_path, freeze_path=None):
    evidence = read(evaluation_path)
    pinned_freeze = checked_ref(evidence["freeze"])
    if freeze_path is not None and freeze_path.absolute() != pinned_freeze:
        raise ValueError("Evaluation names another experiment freeze")
    freeze = load_freeze(pinned_freeze)
    config = read(CONFIG)
    runtime = evidence["runtime"]
    runtime_keys = ("backend", "precision", "torch_tf32", "Bridge", "Memory")
    if (evidence["kind"] != "alice.m691.evaluation.v1" or evidence["status"] != "PASS"
            or any(runtime[key] != config["runtime"][key] for key in runtime_keys)):
        raise ValueError("Expected a complete evaluation with the frozen BF16 chunk runtime")
    subjects = evidence["subjects"]
    if set(subjects) != set(ARMS) or subjects["source"]["checkpoint"] != config["sources"]["m69"]:
        raise ValueError("Expected M6.9 source and both registered experiment arms")
    for arm in ARMS:
        checked_ref(subjects[arm]["checkpoint"])
    _verify_training(evidence, subjects, config)
    _verify_panels(subjects, freeze, config)

    comparisons = {}
    for first, second in PAIRS:
        before, after = subjects[first]["panels"], subjects[second]["panels"]
        comparisons[f"{second}_minus_{first}"] = {
            "development": paired_deltas(before["development"], after["development"]),
            "holdout": paired_deltas(before["holdout"], after["holdout"]),
            "language": language(before["language"], after["language"]),
            "continuation": _continuation_delta(before["continuation"], after["continuation"]),
        }
    gates, failed = {}, {}
    for arm in ARMS[1:]:
        deltas = comparisons[f"{arm}_minus_source"]
        gates[arm] = evaluate_gates(config, subjects[arm]["panels"]["holdout"], deltas["holdout"],
                                    deltas["language"])
        failed[arm] = [key for key, check in gates[arm].items() if check["status"] == "FAIL"]
    return {
        "kind": "alice.m691.comparison.v1", "status": "FAIL" if failed["balanced"] else "PASS",
        "scale_decision": "FAIL" if failed["balanced"] else "PASS",
        "historical_m652_gate": freeze["historical_m652_gate"],
        "evaluation": ref(evaluation_path), "freeze": evidence["freeze"], "training": evidence["training"],
        "definitions": DEFINITIONS, "failed_gates": failed, "gates": gates,
        "subjects": {
            arm: {"checkpoint": details["checkpoint"], **{
                name: {key: val for key, val in panel.items() if key != "cluster_counts"}
                for name, panel in details["panels"].items()
            }} for arm, details in subjects.items()
        },
        "differences": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = fresh_path(args.output)
    result = compare(args.evaluation, args.freeze)
    write_new(output, result)
    print(json.dumps({key: result[key] for key in ("status", "failed_gates", "gates")}, indent=2))


if __name__ == "__main__":
    main()
