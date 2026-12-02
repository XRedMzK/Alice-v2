"""Native Core's short numerical training fixture, not a language corpus.

The private data generator creates periodic next-token sequences. Success proves
gradient/update/checkpoint plumbing, not RU/EN/code capability or distillation.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import importlib.metadata
from pathlib import Path

import torch
from torch.nn import functional as F


def is_native(config):
    return config.get("task", {}).get("kind", "synthetic") == "native_lm"


def native_config(config):
    from alice.native.config import NativeConfig
    return NativeConfig.from_dict(config["native_model"])


def canonical_native_config(value):
    from alice.native.config import NativeConfig
    return asdict(NativeConfig.from_dict(value))


def build_model(config):
    from alice.native.model import AliceNativeCore
    return AliceNativeCore(native_config(config))


def parameter_count(config):
    # NativeConfig's closed-form count is checked against real parameters in
    # tests. It needs no model allocations or backend/kernel initialization.
    return native_config(config).parameter_count()


def minimum_allocation_bytes(config):
    count = parameter_count(config)
    options, task, model = config["training"], config["task"], config["native_model"]
    batch, length = options["batch_size"], task["sequence_length"]
    # FP32 params, grads and two Adam moments. This is a lower bound, not an
    # activation/workspace upper bound; measured preflight remains mandatory.
    return count * 16 + batch * length * (model["hidden_size"] * 4 + model["vocab_size"] * 4)


def make_datasets(config):
    task, data = config["task"], config["data"]
    generator = torch.Generator(device="cpu").manual_seed(data["seed"])
    length, vocabulary = task["sequence_length"], task["pattern_vocab_size"]
    # A shared known transition law with independent sampled windows. Windows
    # can repeat in this intentionally small fixture; it is not a holdout corpus.
    def sequences(count):
        starts = torch.randint(vocabulary, (count, 1), generator=generator)
        tokens = (starts + torch.arange(length + 1).unsqueeze(0)) % vocabulary
        return tokens[:, :-1].clone(), tokens[:, 1:].clone()
    train_x, train_y = sequences(data["train_samples"])
    validation_x, validation_y = sequences(data["validation_samples"])
    return train_x, train_y, validation_x, validation_y


def loss(logits, targets):
    if logits.ndim != 3 or targets.ndim != 2 or logits.shape[:2] != targets.shape:
        raise ValueError("Native LM expects logits[B,T,V] and next-token targets[B,T]")
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1))


def adamw_groups(model, weight_decay):
    """Keep recurrent decay/time parameters and normalization gains un-decayed."""
    groups = {"decay": [], "no_decay": []}
    names = {"decay": [], "no_decay": []}
    seen = set()
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in seen:
            continue
        seen.add(id(parameter))
        no_decay = parameter.ndim < 2 or bool(getattr(parameter, "_no_weight_decay", False))
        group = "no_decay" if no_decay else "decay"
        groups[group].append(parameter)
        names[group].append(name)
    optimizer_groups, manifest = [], []
    for name in ("decay", "no_decay"):
        if groups[name]:
            decay = 0.0 if name == "no_decay" else weight_decay
            optimizer_groups.append({"params": groups[name], "weight_decay": decay})
            manifest.append({"name": name, "weight_decay": decay, "parameter_names": names[name]})
    return optimizer_groups, manifest


def dependency_fingerprint():
    versions = {}
    for name in ("flash-linear-attention", "transformers", "triton", "einops"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    source_hashes = {}
    try:
        import fla
        package_root = Path(fla.__file__).resolve().parent
        for relative in ("ops/attnres/naive.py", "ops/kda/naive.py", "layers/kda.py"):
            source = package_root / relative
            if source.is_file():
                source_hashes[relative] = hashlib.sha256(source.read_bytes()).hexdigest()
    except ImportError:
        pass
    return {"versions": versions, "fla_source_sha256": source_hashes}
