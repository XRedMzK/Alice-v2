"""Strict, dependency-light YAML configuration for the engine verification task."""

from __future__ import annotations

import copy
import math
from pathlib import Path

import yaml


DEFAULT_CONFIG = {
    "engine_version": "0.1",
    "task": {"kind": "synthetic", "sequence_length": 16, "pattern_vocab_size": 16,
             "autocast_bf16": True, "validation_batch_size": 4},
    "native_model": {},
    "text_data": {},
    "online_data": {},
    "clm_data": {},
    "initialization": {},
    "early_stopping": {
        "enabled": False, "evaluate_every": 200, "patience": 3, "min_steps": 600,
        "exact_min_delta": 0.0, "char_min_delta": 0.002, "length_min_delta": 0.0,
        "max_new_tokens": 48, "success_exact_threshold": None,
        "success_length_threshold": None, "success_consecutive": 2, "success_min_steps": 400,
    },
    "experiment": {
        "name": "synthetic",
        "output_dir": "experiments",
        "seed": 42,
        "device": "cpu",
        "deterministic": True,
    },
    "training": {
        "max_steps": 200,
        "batch_size": 64,
        "gradient_accumulation_steps": 1,
        "learning_rate": 0.01,
        "weight_decay": 0.0,
        "gradient_clip_norm": None,
        "warmup_steps": 0,
        "checkpoint_every": 50,
        "validate_every": 10,
        "log_every": 1,
        "quality_threshold": None,
    },
    "model": {"input_dim": 8, "hidden_dim": 32, "output_dim": 2, "dropout": 0.1},
    "data": {"train_samples": 1024, "validation_samples": 256, "seed": 123},
    "resources": {
        "max_vram_gib": 28.0,
        "min_free_vram_gib": 0.25,
        "sample_interval_s": 0.05,
    },
}


class _UniqueSafeLoader(yaml.SafeLoader):
    """Reject duplicate YAML keys instead of silently discarding user values."""


def _unique_mapping(loader, node, deep=False):
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ValueError("Configuration keys must be strings")
        if key in result:
            raise ValueError(f"Duplicate configuration key: {key}")
        result[key] = loader.construct_object(value_node, deep=deep)
    return result


_UniqueSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _unique_mapping
)


def load_config(path: str | Path) -> dict:
    """Read safe YAML and return a complete, validated configuration."""
    with Path(path).open(encoding="utf-8") as handle:
        parsed = yaml.load(handle, Loader=_UniqueSafeLoader)
    return validate_config(parsed)


def validate_config(config: dict) -> dict:
    """Fill documented defaults, reject unknown fields and invalid scalar types.

    The input is never mutated. The engine creates ``output_dir/name`` as the
    experiment directory, so ``name`` must be a single safe path component.
    """
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a mapping")
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown, key=str)}")
    result = copy.deepcopy(DEFAULT_CONFIG)
    for key, value in config.items():
        if key in ("native_model", "text_data", "online_data", "clm_data", "initialization"):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a mapping")
            result[key] = copy.deepcopy(value)
            continue
        if isinstance(DEFAULT_CONFIG[key], dict):
            if not isinstance(value, dict):
                raise ValueError(f"{key} must be a mapping")
            extra = set(value) - set(DEFAULT_CONFIG[key])
            if extra:
                raise ValueError(f"Unknown keys in {key}: {sorted(extra, key=str)}")
            result[key].update(copy.deepcopy(value))
        else:
            result[key] = copy.deepcopy(value)
    if result["engine_version"] != "0.1":
        raise ValueError("engine_version must be the string '0.1'")

    def integer(section, key, minimum=1, maximum=None):
        value = result[section][key]
        if type(value) is not int or value < minimum or (maximum is not None and value > maximum):
            raise ValueError(f"{section}.{key} must be an integer in [{minimum}, {maximum or 'unbounded'}]")

    def number(section, key, minimum=0.0, maximum=None, strict_min=False):
        value = result[section][key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{section}.{key} must be a finite number")
        if value < minimum or (strict_min and value == minimum) or (maximum is not None and value > maximum):
            raise ValueError(f"{section}.{key} is outside its allowed range")
        result[section][key] = float(value)

    task = result["task"]
    if task["kind"] not in ("synthetic", "native_lm", "text_sft", "online_sft", "causal_lm"):
        raise ValueError("task.kind must be synthetic, native_lm, text_sft, online_sft or causal_lm")
    for key in ("sequence_length", "pattern_vocab_size", "validation_batch_size"):
        integer("task", key)
    if task["pattern_vocab_size"] < 2:
        raise ValueError("task.pattern_vocab_size must be at least 2")
    if type(task["autocast_bf16"]) is not bool:
        raise ValueError("task.autocast_bf16 must be boolean")
    if task["kind"] in ("native_lm", "text_sft", "online_sft", "causal_lm"):
        from .native_task import canonical_native_config
        result["native_model"] = canonical_native_config(result["native_model"])
        if task["kind"] == "native_lm" and task["pattern_vocab_size"] > result["native_model"]["vocab_size"]:
            raise ValueError("task.pattern_vocab_size exceeds native vocabulary")
        if task["sequence_length"] > result["native_model"]["max_position_embeddings"]:
            raise ValueError("task.sequence_length exceeds native context limit")
    elif result["native_model"]:
        raise ValueError("native_model configuration requires a native task")
    if task["kind"] == "text_sft":
        from .text_task import bind_config
        result["text_data"] = bind_config(result["text_data"], result["native_model"]["vocab_size"])
        counts = result["text_data"]["split_counts"]
        result["data"]["train_samples"] = counts["train"]
        result["data"]["validation_samples"] = counts["validation"]
    elif result["text_data"]:
        raise ValueError("text_data configuration requires task.kind=text_sft")
    if task["kind"] == "online_sft":
        from .online_task import bind_config
        result["online_data"] = bind_config(result["online_data"], result["native_model"]["vocab_size"])
        result["data"]["train_samples"] = result["online_data"]["max_samples"]
        result["data"]["validation_samples"] = result["online_data"]["dev_samples"]
    elif result["online_data"]:
        raise ValueError("online_data configuration requires task.kind=online_sft")
    if task["kind"] == "causal_lm":
        from .causal_task import bind_config
        result["clm_data"] = bind_config(result["clm_data"], result["native_model"]["vocab_size"], task["sequence_length"])
        result["data"]["train_samples"] = result["clm_data"]["split_counts"]["train"]
        result["data"]["validation_samples"] = result["clm_data"]["split_counts"]["validation"]
    elif result["clm_data"]:
        raise ValueError("clm_data configuration requires task.kind=causal_lm")

    experiment = result["experiment"]
    for key in ("name", "output_dir"):
        if not isinstance(experiment[key], str) or not experiment[key].strip() or "\x00" in experiment[key]:
            raise ValueError(f"experiment.{key} must be a nonempty string without NUL")
    name = experiment["name"]
    if name in (".", "..") or "/" in name or "\\" in name or Path(name).is_absolute():
        raise ValueError("experiment.name must be a single safe path component")
    if experiment["device"] not in ("cpu", "cuda:0"):
        raise ValueError("experiment.device must be 'cpu' or 'cuda:0' (one GPU)")
    if type(experiment["deterministic"]) is not bool:
        raise ValueError("experiment.deterministic must be boolean")
    integer("experiment", "seed", 0, 2**32 - 1)
    for key in ("max_steps", "batch_size", "gradient_accumulation_steps", "checkpoint_every", "validate_every", "log_every"):
        integer("training", key)
    if task["kind"] != "causal_lm" and result["training"]["gradient_accumulation_steps"] != 1:
        raise ValueError("Gradient accumulation currently requires task.kind=causal_lm")
    number("training", "learning_rate", strict_min=True)
    number("training", "weight_decay")
    if result["training"]["gradient_clip_norm"] is not None:
        number("training", "gradient_clip_norm", strict_min=True)
    integer("training", "warmup_steps", 0)
    if result["training"]["warmup_steps"] >= result["training"]["max_steps"]:
        raise ValueError("training.warmup_steps must be less than max_steps")
    if result["training"]["quality_threshold"] is not None:
        number("training", "quality_threshold")
    early = result["early_stopping"]
    if type(early["enabled"]) is not bool:
        raise ValueError("early_stopping.enabled must be boolean")
    for key in ("evaluate_every", "patience", "max_new_tokens", "success_consecutive"):
        integer("early_stopping", key)
    for key in ("min_steps", "success_min_steps"):
        integer("early_stopping", key, 0)
    for key in ("exact_min_delta", "char_min_delta", "length_min_delta"):
        number("early_stopping", key, maximum=1.0)
    for key in ("success_exact_threshold", "success_length_threshold"):
        if early[key] is not None:
            number("early_stopping", key, maximum=1.0)
    if (early["success_exact_threshold"] is None) != (early["success_length_threshold"] is None):
        raise ValueError("Both early-stopping success thresholds must be supplied together")
    if early["enabled"] and task["kind"] != "online_sft":
        raise ValueError("Autoregressive early stopping requires task.kind=online_sft")
    if task["kind"] == "online_sft":
        if result["training"]["max_steps"] * result["training"]["batch_size"] > result["online_data"]["max_samples"]:
            raise ValueError("Online stream capacity is smaller than the fixed training sample budget")
        if early["max_new_tokens"] >= result["native_model"]["max_position_embeddings"]:
            raise ValueError("Early-stopping generation reserve exceeds native context")
    if result["initialization"]:
        if task["kind"] != "online_sft":
            raise ValueError("Explicit stage initialization requires task.kind=online_sft")
        result["initialization"] = _bind_initialization(result)
    for key in ("input_dim", "hidden_dim", "output_dim"):
        integer("model", key)
    number("model", "dropout", maximum=1.0)
    if result["model"]["dropout"] == 1.0:
        raise ValueError("model.dropout must be less than 1")
    for key in ("train_samples", "validation_samples"):
        integer("data", key)
    integer("data", "seed", 0, 2**32 - 1)
    if result["training"]["batch_size"] > result["data"]["train_samples"]:
        raise ValueError("training.batch_size must not exceed data.train_samples")
    number("resources", "max_vram_gib", maximum=28.0, strict_min=True)
    number("resources", "min_free_vram_gib")
    if result["resources"]["min_free_vram_gib"] > result["resources"]["max_vram_gib"]:
        raise ValueError("resources.min_free_vram_gib must not exceed max_vram_gib")
    number("resources", "sample_interval_s", strict_min=True)
    return result


def _bind_initialization(config):
    """Pin a previous own-core candidate; never import a donor model class."""
    from alice.artifacts.native_candidate import read_candidate
    from alice.native.config import NativeConfig
    from alice.native.tokenizer import NativeTokenizer
    value = config["initialization"]
    defaults = {"candidate_dir": None, "weights_sha256": None,
                "tokenizer_sha256": None, "arch_hash": None}
    if set(value) - defaults.keys():
        raise ValueError("Unknown initialization fields")
    bound = {**defaults, **value}
    if not isinstance(bound["candidate_dir"], str) or not bound["candidate_dir"].strip():
        raise ValueError("initialization.candidate_dir is required")
    data = config["online_data"]
    tokenizer = NativeTokenizer(data["tokenizer_path"], data["tokenizer_manifest_path"])
    bundle = read_candidate(bound["candidate_dir"], tokenizer,
                            config=NativeConfig.from_dict(config["native_model"]))
    actual = {"weights_sha256": bundle.manifest["weights_sha256"],
              "tokenizer_sha256": bundle.manifest["tokenizer_sha256"],
              "arch_hash": bundle.manifest["architecture_hash"]}
    for key, digest in actual.items():
        if bound[key] is not None and bound[key] != digest:
            raise ValueError(f"Stage initialization {key} mismatch")
        bound[key] = digest
    bound["candidate_dir"] = str(bundle.directory)
    return bound
