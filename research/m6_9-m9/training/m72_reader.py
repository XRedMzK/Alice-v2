"""Fit three independent, shared query readers on question-only calibration features."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from alice.core.qwen import QwenCoreAdapter
from alice.memory.m72_reader import DOMAINS, OPERATIONS, SYSTEMS, QueryReader, question_features


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(core, rows, batch_size, feature_style):
    questions = [row[0] for row in rows]
    features = torch.cat([question_features(core, questions[i:i + batch_size], feature_style)
                          for i in range(0, len(rows), batch_size)])
    domains = torch.tensor([DOMAINS.index(row[1]) for row in rows], device=core.device)
    ops = torch.tensor([OPERATIONS.index(row[2]) for row in rows], device=core.device)
    return features, domains, ops


def train_reader(seed, training, *, steps, feature_style="baseline"):
    features, domains, ops = training
    torch.manual_seed(seed)
    reader = QueryReader(feature_dim=features.shape[1], feature_style=feature_style).to(features.device)
    reader.center.copy_(features.mean(dim=0))
    std = features.std(dim=0, unbiased=False)
    reader.scale.copy_(1 / (std + std.median().clamp_min(1e-6)))
    optim = torch.optim.AdamW(reader.parameters(), lr=0.001, weight_decay=0.04)
    # Balance the comparatively few ordinary hard negatives and the two independent
    # classification targets. Sampling and initialization are independent per seed.
    domain_weights = domains.bincount(minlength=len(DOMAINS)).clamp_min(1).rsqrt()
    op_weights = ops.bincount(minlength=len(OPERATIONS)).clamp_min(1).rsqrt()
    for _ in range(steps):
        batch = torch.randint(len(features), size=(min(len(features), 160),), device=features.device)
        domain_scores, op_scores = reader(features[batch])
        loss = (F.cross_entropy(domain_scores, domains[batch], weight=domain_weights)
                + F.cross_entropy(op_scores, ops[batch], weight=op_weights))
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    return reader.eval().requires_grad_(False)


@torch.no_grad()
def assess(reader, rows, dataset):
    features, _, _ = dataset
    domains, ops = reader.decisions(*reader(features))
    predictions = []
    for (text, domain, op), d, t in zip(rows, domains.tolist(), ops.tolist(), strict=True):
        predictions.append({"question": text, "expected": [domain, op], "predicted": [DOMAINS[d], OPERATIONS[t]],
                            "pass": domain == DOMAINS[d] and op == OPERATIONS[t]})
    return {"passed": sum(p["pass"] for p in predictions), "count": len(rows), "predictions": predictions}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/m7_2"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[7201, 7202, 7203])
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--conditions", action="store_true")
    parser.add_argument("--ellipsis", action="store_true")
    parser.add_argument("--contrasts", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--features", choices=SYSTEMS, default="baseline")
    parser.add_argument("--batch-size", type=int, default=24)
    args = parser.parse_args()
    from training.m72_questions import training_questions, development_questions
    from training.m72_reader_challenge import CHALLENGE
    train, dev = list(training_questions()), list(development_questions())
    if args.augment:
        from training.m72_reader_augmentation import supplementary_training
        train.extend(supplementary_training())
    if args.contrasts:
        from training.m72_reader_contrasts import contrastive_training
        train.extend(contrastive_training())
    if args.ellipsis:
        from training.m72_reader_ellipsis import elliptical_training
        train.extend(elliptical_training())
    if args.conditions:
        from training.m72_reader_conditions import conditional_pairs
        train.extend(conditional_pairs())
    if {r[0] for r in train} & {r[0] for r in (*dev, *CHALLENGE)}:
        raise ValueError("Reader calibration wording overlaps development")
    locations = [args.output / f"seed-{seed}" for seed in args.seeds]
    if any((location / "reader.safetensors").exists() for location in locations):
        raise FileExistsError("Choose a new experiment directory to preserve trained readers")
    protocol_receipt = digest(Path("experiments/m7_2/protocol/preregistration.json"))
    core = QwenCoreAdapter.from_pretrained()
    manifest = core.checkpoint_manifest
    print(f"Extracting {len(train)} train and {len(dev)} development question features", flush=True)
    train_data = encode(core, train, args.batch_size, args.features)
    dev_data = encode(core, dev, args.batch_size, args.features)
    challenge_data = encode(core, CHALLENGE, args.batch_size, args.features)
    training_hash = hashlib.sha256(json.dumps(train, ensure_ascii=False).encode()).hexdigest()
    files = ["alice/memory/m72_reader.py", "training/m72_reader.py", "training/m72_questions.py",
             "training/m72_reader_challenge.py"]
    if args.augment:
        files.append("training/m72_reader_augmentation.py")
    if args.contrasts:
        files.append("training/m72_reader_contrasts.py")
    if args.ellipsis:
        files.append("training/m72_reader_ellipsis.py")
    if args.conditions:
        files.append("training/m72_reader_conditions.py")
    for location, seed in zip(locations, args.seeds, strict=True):
        location.mkdir(exist_ok=True, parents=True)
        reader = train_reader(seed, train_data, steps=args.steps, feature_style=args.features)
        training_result = assess(reader, train, train_data)
        validation = assess(reader, dev, dev_data)
        challenge = assess(reader, CHALLENGE, challenge_data)
        reader.save(location / "reader.safetensors")
        result = {"seed": seed, "features": args.features, "augmented": args.augment, "contrasts": args.contrasts,
                  "ellipsis": args.ellipsis, "conditions": args.conditions, "steps": args.steps, "batch_size_features": args.batch_size,
                  "core_checkpoint": manifest["checkpoint_sha256"], "train_set_sha256": training_hash,
                  "preregistration_sha256": protocol_receipt,
                  "source_sha256": {path: digest(Path(path)) for path in files},
                  "weights_sha256": digest(location / "reader.safetensors"),
                  "training": {k: training_result[k] for k in ("passed", "count")}, "development": validation,
                  "development_challenge": challenge}
        (location / "reader_fit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print(seed, result["training"], f"dev {validation['passed']}/{validation['count']}",
              f"challenge {challenge['passed']}/{challenge['count']}", flush=True)


if __name__ == "__main__":
    main()
