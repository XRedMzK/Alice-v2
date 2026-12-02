"""Blind generation on development data using the production question reader and codec."""
import argparse
from collections import Counter
import json
from pathlib import Path

from training.m72_runtime import load_runtime


def main():
    from training.m72_data import scenarios, cases, score
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--bridges", type=Path, default=Path("experiments/m7_2"))
    parser.add_argument("--split", choices=("development", "canonical"), default="development")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    run = load_runtime(args.bridges / f"seed-{args.seed}", Path("models/m7-qwen3-0.6b"))
    counts, rows = Counter(), []
    for scenario in scenarios(args.split, args.seed):
        state = run.empty()
        for version, events in enumerate(scenario.versions, 1):
            state = run.acquire(state, events)
            for case in cases(scenario, version):
                out = run.generate(state, case.text)
                passed = (out["generated_ids"] == run.generate(None, case.text)["generated_ids"]
                          if case.metric == "ordinary" else score(case, out["text"]))
                counts[(case.metric, bool(passed))] += 1
                rows.append({"owner": scenario.owner, "version": version, "expected": case.expected,
                             "prompt": case.text, "metric": case.metric, "passed": bool(passed), **out})
            print(scenario.owner, version, sorted(counts.items()), flush=True)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
