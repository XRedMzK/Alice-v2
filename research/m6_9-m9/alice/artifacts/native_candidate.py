"""Explicit, immutable runtime exports of trusted local M0 text checkpoints.

Exporting does not activate a candidate. Runtime uses tensor-only core.pt; the
engine's pickle (optimizer/RNG) is read only by this offline export operation.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from alice.native.config import NativeConfig
from alice.native.model import AliceNativeCore
from training.checkpoint import atomic_write, load_checkpoint, write_json
from .native_bootstrap import ROOT, NativeBootstrap, file_hash, load_bootstrap


def read_candidate(directory, tokenizer, *, config=None):
    config = config or NativeConfig()
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format_version") != 1 or manifest.get("kind") != "alice_native_trained_candidate":
        raise ValueError("Unknown trained candidate format")
    required = {"weights_sha256", "architecture", "architecture_hash", "architecture_json_sha256",
                "tokenizer_sha256", "tokenizer_vocab_size", "tensor_manifest", "parameters"}
    if not required <= manifest.keys():
        raise ValueError("Incomplete trained candidate manifest")
    if directory.stat().st_uid != os.getuid() or manifest.get("owner_uid") != os.getuid():
        raise ValueError("Candidate must belong to the local OS user")
    if manifest.get("architecture") != config.architecture_manifest() or manifest.get("architecture_hash") != config.architecture_hash():
        raise ValueError("Candidate architecture or mixer interface differs")
    if manifest.get("architecture_json_sha256") != file_hash(ROOT / "alice-v2-refactored.json"):
        raise ValueError("Candidate source architecture JSON differs")
    if manifest.get("tokenizer_sha256") != tokenizer.artifact_hash or manifest.get("tokenizer_vocab_size") != tokenizer.vocab_size:
        raise ValueError("Candidate tokenizer differs")
    path = directory / "core.pt"
    if path.resolve().parent != directory or file_hash(path) != manifest.get("weights_sha256"):
        raise ValueError("Candidate weights checksum/path mismatch")
    return NativeBootstrap(directory, manifest)


def export_candidate(checkpoint, directory, tokenizer, *, config=None, expected_task=None):
    """Export once; only use operator-owned local engine checkpoints."""
    config = config or NativeConfig()
    checkpoint, directory = Path(checkpoint).resolve(), Path(directory).resolve()
    if directory.exists():
        raise ValueError("Candidate directory exists; choose a new version (never overwritten)")
    if checkpoint.stat().st_uid != os.getuid():
        raise ValueError("Engine checkpoint must belong to the local OS user")
    checkpoint_hash = file_hash(checkpoint)
    state = load_checkpoint(checkpoint)
    source = state.get("config", {})
    if not isinstance(source, dict):
        raise ValueError("Engine checkpoint config must be a mapping")
    task = source.get("task", {})
    kind = task.get("kind") if isinstance(task, dict) else None
    if expected_task is not None and kind != expected_task:
        raise ValueError("Engine checkpoint task differs from requested export")
    if kind not in ("text_sft", "online_sft", "causal_lm") or type(state.get("step")) is not int or state["step"] < 1:
        raise ValueError("Expected a completed text_sft, online_sft or causal_lm engine checkpoint")
    text = source.get("clm_data" if kind == "causal_lm" else "online_data" if kind == "online_sft" else "text_data", {})
    required = {"manifest_sha256", "tokenizer_sha256"}
    if kind == "text_sft":
        required.add("response_mode")
    if not isinstance(text, dict) or not required <= text.keys():
        raise ValueError("Engine checkpoint text provenance is incomplete")
    if NativeConfig.from_dict(source.get("native_model", {})) != config:
        raise ValueError("Engine checkpoint architecture differs")
    if text.get("tokenizer_sha256") != tokenizer.artifact_hash:
        raise ValueError("Engine checkpoint tokenizer differs")
    with torch.device("meta"):
        model = AliceNativeCore(config)
    model.load_state_dict(state["model"], strict=True, assign=True)
    if config.tie_word_embeddings:
        if not torch.equal(state["model"]["embed_tokens.weight"], state["model"]["lm_head.weight"]):
            raise ValueError("Tied embedding aliases differ")
        model.tie_weights()
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Non-finite candidate weights")
    if file_hash(checkpoint) != checkpoint_hash:
        raise ValueError("Engine checkpoint changed during export")
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
    try:
        weights = staging / "core.pt"
        atomic_write(weights, lambda handle: torch.save(model.state_dict(), handle))
        manifest = {
            "format_version": 1, "kind": "alice_native_trained_candidate", "owner_uid": os.getuid(),
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "architecture": config.architecture_manifest(), "architecture_hash": config.architecture_hash(),
            "architecture_json_sha256": file_hash(ROOT / "alice-v2-refactored.json"),
            "tensor_manifest": model.tensor_manifest(), "parameters": model.parameter_counts(),
            "weights_sha256": file_hash(weights), "tokenizer_sha256": tokenizer.artifact_hash,
            "tokenizer_vocab_size": tokenizer.vocab_size, "language_training_performed": True,
            "training_scope": ("bounded document-local causal language-model pilot; no general assistant capability claim" if kind == "causal_lm" else
                               "bounded fresh online symbolic training; no general language capability claim"
                               if kind == "online_sft" else "limited M3 symbolic task SFT; no general language capability claim"),
            "training_task": kind,
            "source_checkpoint": str(checkpoint), "source_checkpoint_sha256": checkpoint_hash,
            "training_step": state["step"], "training_seed": source["experiment"]["seed"],
            "data_manifest_sha256": text["manifest_sha256"], "response_mode": text.get("response_mode", "answer_only"),
            "bridge": "disabled", "neural_memory": "disabled", "automatically_activated": False,
        }
        if kind == "online_sft":
            manifest["online_stream_examples"] = state.get("data_state", {}).get("emitted_count")
        if kind == "causal_lm":
            if source.get("initialization") or state.get("initial_model_sha256") is None:
                raise ValueError("Causal LM export requires a recorded random initialization origin")
            manifest.update(initialization="random",initial_model_sha256=state["initial_model_sha256"],
                supervised_tokens=state["completed_supervised_tokens"],processed_positions=state["completed_input_tokens"],
                content_targets=state["completed_supervised_tokens"]-state["completed_eos_tokens"],eos_targets=state["completed_eos_tokens"],
                target_raw_utf8_bytes=state["completed_target_raw_bytes"],response_mode="all_nonpadding_next_tokens",
                memory_compatibility={"previous_Bridge_compatible":False,"previous_banks_compatible":False,
                    "reason":"Core weights SHA changed; the previous semantic ABI is not automatically transferable",
                    "Bridge_retraining_required":True,"bank_reencoding_required":True,"automatic_migration_performed":False})
        write_json(staging / "manifest.json", manifest)
        # A new directory only; no default bootstrap pointer or registry is edited.
        if directory.exists():
            raise ValueError("Candidate directory appeared during export")
        os.rename(staging, directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return read_candidate(directory, tokenizer, config=config)


def load_candidate(directory, tokenizer, *, device="cpu", config=None):
    bundle = read_candidate(directory, tokenizer, config=config)
    return bundle, load_bootstrap(bundle, device=device)
