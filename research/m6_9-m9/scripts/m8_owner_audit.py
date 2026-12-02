"""Check every same-input owner comparison for exact cross-owner answer substitution."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from scripts.m8_audit import CONFIG, SEEDS, Tokens, check, read, sha, verify_plan, verify_raw
from scripts.m8_qualify import verify_registration
from training.checkpoint import write_json
from training.m8_panel import panel, probes


def substitutions(groups):
    comparisons, violations = 0, []
    for cases in groups.values():
        for own in cases:
            for other in cases:
                if own["owner"] == other["owner"] or own["target"] == other["target"]:
                    continue
                comparisons += 1
                if own["ids"] == other["target"]:
                    violations.append(dict(id=own["id"], owner=own["owner"], matched_owner=other["owner"],
                                           matched_request=other["id"]))
    return comparisons, violations


def inspect(run, seed, reg):
    inventory, protocol = read(CONFIG / "holdout.json"), read(CONFIG / "protocol.json")
    owners = panel(inventory, protocol, reg["nonce"], seed)
    tokens = Tokens(seed)
    summary = {}
    for epoch, stage in [*((e,s) for e in (1,2,3) for s in ("fast","cold")), (1,"rollback")]:
        label = f"{stage}-{epoch}"
        directory = run / f"seed-{seed}"
        plan, keys = probes(owners, inventory, reg["nonce"], seed, epoch, stage)
        raw = directory / (label + ".json")
        check(sha(raw) == read(directory / (label + ".exit.json"))["output_sha256"], "damaged raw worker output")
        rows = read(raw)["rows"]
        verify_plan([{k:r[k] for k in ("id","owner","question","source")} for r in rows], plan)
        groups = defaultdict(list)
        for request, row in zip(plan, rows, strict=True):
            info = keys[row["id"]]
            if "values" in info:
                verify_raw(tokens, row, request)
                key = (tuple(row["input_ids"]), row["source"], info["kind"], info["op"])
                groups[key].append(dict(owner=row["owner"], id=row["id"],
                                        ids=row["generated_ids"], target=tokens.outputs(info["values"])))
        total, failures = substitutions(groups)
        check(total > 0, "no discriminating same-input owner control")
        summary[label] = dict(directed_comparisons=total, substitutions=failures)
    return {"phases":summary, "passed":all(not s["substitutions"] for s in summary.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    reg = verify_registration(args.run / "registration.json")
    results = {str(seed):inspect(args.run, seed, reg) for seed in SEEDS}
    report = dict(registration_sha256=sha(args.run / "registration.json"), checker_sha256=sha(Path(__file__)),
                  seeds=results, passed=all(r["passed"] for r in results.values()))
    write_json(args.output or args.run / "owner-audit.json", report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
