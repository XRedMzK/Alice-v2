"""Attribute verified raw recall errors to the signed acquired history, reader route or generated tokens."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.m7_4.workspace.training.m72_write import decode_observation
from scripts.m8_audit import Tokens, signed, verify_raw
from scripts.m8_baseline import check, read, sha


def registered_protocol(run):
    manifest = read(run / "registration.json")
    if "scripts/m9_qualify_reads.py" in manifest["files"]:
        check(sha(Path(__file__)) == manifest["files"]["scripts/m9_qualify_reads.py"],
              "Signed bank and owner-switch auditor differs from registration")
    archive = run / "registered-sources"
    evaluator = archive / "scripts/m9_qualify.py"
    config, = [archive / name for name in manifest["files"] if name.endswith("/holdout.json")]
    for source in (evaluator, config, config.with_name("protocol.json")):
        check(sha(source) == manifest["files"][str(source.relative_to(archive))], "Archived rules changed")
    spec = importlib.util.spec_from_file_location("_registered_m9_panel", evaluator)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CONFIG = config.parent
    return module, manifest["nonce"]


def acquired_history(primary, blind):
    heads = list(blind.glob("*/lifecycle.json"))
    if not heads:
        return []
    file, = heads
    key = (primary / ".controller.key").read_bytes()
    head = signed(file, key)
    published = []
    if head["version"]:
        directory = file.parent / "W_mem" / head["version"]
        bank = signed(directory / "manifest.json", key)
        check(bank["validated"] and bank["weights_sha256"] == sha(directory / "weights.safetensors")
              == head["weights_sha256"], "Invalid signed published weights")
        published = bank["events"]
    for entry in head["pending"]:
        check(sha(file.parent / "W_fast" / (entry["id"] + ".safetensors")) == entry["sha256"], "Invalid fast weights")
    facts = []
    for event in published + [e["id"] for e in head["pending"]]:
        episode = signed(primary / file.parent.name / "episodes" / (event + ".json"), key)
        check(hashlib.sha256(episode["event_id"].encode()).hexdigest() == event, "Conflicting signed event ID")
        facts.append(decode_observation(episode["observation"]))
    return facts


def assess(run, seed):
    panel, nonce = registered_protocol(run)
    tokens = Tokens(seed)
    totals, errors, routes = defaultdict(Counter), Counter(), Counter()
    switches = defaultdict(dict)
    owners = {}
    folder = run / f"seed-{seed}"
    for owner in ("private0", "private1"):
        primary = folder / (owner + "-store") / "neural"
        owners[owner] = sha(primary / ".controller.key")
        for epoch in range(len(panel.allocation(nonce, seed, owner))):
            base = folder / f"{owner}-{epoch + 1}"
            for stage in ("fast", "cold"):
                facts = acquired_history(primary, base / (stage + "-view") / "neural")
                rows = read(base / (stage + ".json"))["rows"]
                planned = panel.queries(nonce, seed, owner, epoch, stage)
                for row, (eid, text, expected, metrics, kind, op) in zip(rows, planned, strict=True):
                    check(row["request"] == {"text": text, "event_id": eid}, "Input differs from registration")
                    answer = row["reply"]
                    verify_raw(tokens, dict(answer, question=text), {"question": text})
                    indices = [i for i, (field, _) in enumerate(facts) if field == kind]
                    slots = {"current": indices[-1:], "previous": indices[-2:-1],
                             "first": indices[:1], "timeline": indices}[op]
                    physical_values = [facts[i][1] for i in slots]
                    right_field = answer["domain"] == kind
                    right_op = answer["operation"] == op
                    right_slots = answer["selected_slots"] == slots
                    valid = (bool(slots) and right_field and right_op and right_slots
                             and answer["generated_ids"] == tokens.outputs(physical_values))
                    clean = physical_values == expected
                    if op == "current":
                        switches[stage, kind, epoch, text][owner] = (expected, answer["input_ids"], clean and valid)
                    if slots and not valid:
                        if not right_field or not right_op or not right_slots:
                            errors["reader_route"] += 1
                            routes["field" if not right_field else "temporal_operation" if not right_op else "selected_slots"] += 1
                        else:
                            errors["neural_tokens"] += 1
                    for metric in metrics:
                        stats = totals[metric]
                        stats["registered"] += 1
                        if clean:
                            stats["clean_targets"] += 1
                            stats["clean_exact"] += valid
                        else:
                            stats["incomplete_or_contaminated_target"] += 1
                        if slots:
                            stats["physical_targets"] += 1
                            stats["physical_exact"] += valid
    ownership = {stage: {kind: {"matched_pairs": 0, "bidirectional_exact": 0}
                         for kind in ("preference", "name", "color", "place", "fact")} for stage in ("fast", "cold")}
    for (stage, kind, _, _), pair in switches.items():
        check(pair.keys() == {"private0", "private1"}, "Unpaired private owner question")
        left, right = pair["private0"], pair["private1"]
        check(left[0] != right[0] and left[1] == right[1], "Indistinguishable targets or owner-specific prompt")
        ownership[stage][kind]["matched_pairs"] += 1
        ownership[stage][kind]["bidirectional_exact"] += left[2] and right[2]
    isolation = (len(set(owners.values())) == 2
                 and all(entry["bidirectional_exact"] for stage in ownership.values() for entry in stage.values()))
    return dict(registration_sha256=sha(run / "registration.json"), seed=seed, metrics=totals, bank_errors=errors,
                routing_cause=routes, owner_controller_sha256=owners, exact_owner_switches=ownership,
                isolation_passed=bool(isolation))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=(7201, 7202, 7203))
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    seeds = (args.seed,) if args.seed is not None else (7201, 7202, 7203)
    reports = {str(seed): assess(args.run, seed) for seed in seeds}
    scoped_pass = all(r["isolation_passed"] for r in reports.values())
    result = dict(registration_sha256=sha(args.run / "registration.json"), seeds=reports,
                  all_three_present=len(reports) == 3, passed=len(reports) == 3 and scoped_pass)
    with args.output.open("x") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(result))
    return int(not scoped_pass)


if __name__ == "__main__":
    raise SystemExit(main())
