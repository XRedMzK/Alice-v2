"""Development interventions on individual matrix-valued records inside a timeline."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from training.m72_runtime import load_runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    rt = load_runtime(args.bridge, Path("models/m7-qwen3-0.6b"))
    values = ("малина", "профитроли", "зелёный чай")
    state = rt.acquire(rt.empty(), [SimpleNamespace(text="Ты любишь " + value) for value in values])
    ordered = {
        "ordinary": state,
        "delete_middle": {k: v[[0, 2]] for k, v in state.items()},
        "exchange_first_last": {k: v[[2, 1, 0]] for k, v in state.items()},
        "ablated_content": {**state, "weights": torch.zeros_like(state["weights"])},
        "core_only": None,
    }
    prompt = "Как менялись твои любимые десерты от первого до нынешнего?"
    results = {k: rt.generate(s, prompt) for k, s in ordered.items()}
    rows = {k: v["text"] for k, v in results.items()}
    reference = {"ordinary": values, "delete_middle": (values[0], values[2]),
                 "exchange_first_last": values[::-1]}
    summary = {k: list(rows[k].split()) == " ".join(ref).split() for k, ref in reference.items()}
    summary["content_necessary"] = all(v not in rows["ablated_content"] for v in values)
    summary["absent_from_baseline"] = all(v not in rows["core_only"] for v in values)
    args.out.write_text(json.dumps(dict(prompt=prompt, expected=reference, results=results, checks=summary),
                                   ensure_ascii=False, indent=2))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
