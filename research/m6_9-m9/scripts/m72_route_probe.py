"""Report diagnostic decisions on an independently authored development panel."""
import argparse
import json
from pathlib import Path

from alice.memory.m72_reader import QueryReader
from training.m70_runtime import open_core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridges", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rows = json.loads(Path("experiments/m7_2/route_validation/questions.json").read_text())
    core = open_core("models/m7-qwen3-0.6b")
    records = []
    for seed in (7201, 7202, 7203):
        reader = QueryReader.load(args.bridges / f"seed-{seed}" / "reader.safetensors", core.device)
        for question, kind, operation in rows:
            decision = list(reader.classify(core, question))
            records.append(dict(seed=seed, prompt=question, expected=[kind, operation],
                                predicted=decision, passed=decision == [kind, operation]))
    args.out.write_text(json.dumps(records, ensure_ascii=False, indent=2))
    for r in records:
        if not r["passed"]:
            print(r)


if __name__ == "__main__":
    main()
