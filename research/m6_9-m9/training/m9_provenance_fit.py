"""Refit the separately versioned speech-act head on the public synthetic development corpus."""
import argparse
import hashlib
import json
from pathlib import Path

from safetensors.torch import save_file
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from alice.runtime.m9_provenance import BASE, Encoder
from training.m9_provenance_data import rows
from training.m9_provenance_roles import rows as role_examples


def encode(encoder, part, binding):
    samples = rows(part)
    if binding:
        samples.extend(role_examples(part))
    batches = [encoder.features(samples[index:index + 16], binding=binding) for index in range(0, len(samples), 16)]
    return torch.cat(batches), torch.tensor([row["target"] for row in samples], dtype=torch.float32)


def fit(features, targets):
    mean = features.mean(0)
    scale = features.std(0).clamp_min(.01)
    inputs = (features - mean) / scale
    weight = torch.zeros(features.size(1), requires_grad=True)
    bias = torch.zeros((), requires_grad=True)
    optim = torch.optim.LBFGS([weight, bias], lr=.8, max_iter=120, line_search_fn="strong_wolfe")

    def loss():
        optim.zero_grad()
        balanced = (1 - targets).sum() / targets.sum()
        objective = binary_cross_entropy_with_logits(inputs @ weight + bias, targets, pos_weight=balanced)
        objective = objective + .08 * weight.square().sum()
        objective.backward()
        return objective

    optim.step(loss)
    effective_weight = weight.detach() / scale
    return {"weight": effective_weight.contiguous(), "bias": (bias.detach() - effective_weight @ mean).view(1)}


def score(values, labels, threshold):
    accepted = values >= threshold
    return {"positive_correct": int((accepted & (labels == 1)).sum()),
            "positive_total": int((labels == 1).sum()),
            "negative_correct": int((~accepted & (labels == 0)).sum()),
            "negative_total": int((labels == 0).sum())}


def train(base, output, *, binding=False):
    torch.set_num_threads(3)
    torch.manual_seed(9405)
    output.mkdir(parents=True, exist_ok=False)
    encoder = Encoder(base)
    datasets = {part: encode(encoder, part, binding) for part in ("train", "cal", "test")}
    state = fit(*datasets["train"])
    checkpoint = output / "head.safetensors"
    save_file(state, str(checkpoint))
    scores = {part: x @ state["weight"] + state["bias"] for part, (x, _) in datasets.items()}
    calibration = scores["cal"][datasets["cal"][1] == 1]
    threshold = float(torch.quantile(calibration, .005))
    result = {"threshold": threshold, "head_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
              "splits": {part: score(values, datasets[part][1], threshold) for part, values in scores.items()}}
    (output / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New output directory")
    parser.add_argument("--base", default=BASE, type=Path)
    parser.add_argument("--binding", action="store_true", help="Fit the separately calibrated source-span head")
    args = parser.parse_args()
    print(json.dumps(train(args.base, args.output, binding=args.binding), indent=2))
