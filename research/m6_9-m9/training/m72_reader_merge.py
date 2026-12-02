"""Average independent calibration views of the same seed in a common parameter basis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from alice.core.qwen import QwenCoreAdapter
from alice.memory.m72_reader import QueryReader
from training.m72_questions import development_questions
from training.m72_reader import assess, digest, encode
from training.m72_reader_challenge import CHALLENGE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[7201, 7202, 7203])
    parser.add_argument("--views", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    if len(args.views) != len(set(args.views)) or len(args.views) < 2:
        raise ValueError("Pass at least two distinct calibration views")
    core = QwenCoreAdapter.from_pretrained()
    dev = development_questions()
    dev_data = encode(core, dev, 24, "factor")
    challenge_data = encode(core, CHALLENGE, 24, "factor")
    for seed in args.seeds:
        out = args.output / f"seed-{seed}"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "reader.safetensors").exists():
            raise FileExistsError("Use a fresh trial directory")
        models, receipts = [], []
        for view in args.views:
            run = view / f"seed-{seed}"
            receipt_path = run / "reader_fit.json"
            receipt = json.loads(receipt_path.read_text())
            weights = run / "reader.safetensors"
            if receipt["seed"] != seed or receipt["weights_sha256"] != digest(weights):
                raise ValueError("View seed or weight integrity failure")
            model = QueryReader.load(weights)
            if model.feature_style != "factor":
                raise ValueError("Each view must have the same factorized Qwen representation")
            models.append(model)
            receipts.append({"directory": str(run), "weights_sha256": receipt["weights_sha256"],
                             "receipt_sha256": digest(receipt_path)})
        combined = models[0]
        average = {key: torch.stack([m.state_dict()[key] for m in models]).mean(0)
                   for key in combined.state_dict()}
        combined.load_state_dict(average)
        combined.to(core.device).eval().requires_grad_(False)
        combined.save(out / "reader.safetensors")
        report = {"seed": seed, "recipe": "equal parameter averaging following a shared initialization",
                  "views": receipts, "weights_sha256": digest(out / "reader.safetensors"),
                  "source_sha256": digest(Path(__file__)), "development": assess(combined, dev, dev_data),
                  "development_challenge": assess(combined, CHALLENGE, challenge_data)}
        (out / "reader_fit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(seed, "dev", report["development"]["passed"], "challenge", report["development_challenge"]["passed"],
              flush=True)


if __name__ == "__main__":
    main()
