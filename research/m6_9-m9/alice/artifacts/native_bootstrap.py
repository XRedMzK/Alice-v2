"""Create once and strictly load a versioned random Native Core bootstrap.

Checksums provide local integrity. This operator-owned bootstrap is not a signed
training-candidate quality verdict, and exposes no online activation mechanism.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch

from alice.native.config import NativeConfig
from alice.native.model import AliceNativeCore
from training.checkpoint import atomic_write, write_json

ROOT = Path(__file__).resolve().parents[2]


class BootstrapError(ValueError):
    pass


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(4 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class NativeBootstrap:
    directory: Path
    manifest: dict

    @property
    def weights_ref(self):
        return {"component": "W_core", "checkpoint_ref": str(self.directory / "core.pt"),
                "version": self.manifest["weights_sha256"],
                "arch_hash": self.manifest["architecture_hash"],
                "tokenizer_hash": self.manifest["tokenizer_sha256"],
                "interface_schema": "alice.native.text.v1"}


def _read(directory, tokenizer, config):
    directory = Path(directory).resolve()
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise BootstrapError("Bootstrap is missing/incomplete; existing directory is never overwritten") from exc
    if manifest.get("format_version") != 1 or manifest.get("kind") != "alice_native_random_bootstrap":
        raise BootstrapError("Unknown bootstrap format or origin")
    if manifest.get("owner_uid") != os.getuid() or directory.stat().st_uid != os.getuid():
        raise BootstrapError("Bootstrap must belong to the trusted local OS user")
    if manifest.get("architecture_hash") != config.architecture_hash():
        raise BootstrapError("Incompatible architecture; use a new version/directory or explicit migration")
    if manifest.get("architecture") != config.architecture_manifest():
        raise BootstrapError("Architecture or mixer interface version differs")
    if manifest.get("tokenizer_sha256") != tokenizer.artifact_hash or manifest.get("tokenizer_vocab_size") != tokenizer.vocab_size:
        raise BootstrapError("Bootstrap tokenizer differs; use an explicitly versioned model")
    if manifest.get("architecture_json_sha256") != file_hash(ROOT / "alice-v2-refactored.json"):
        raise BootstrapError("Source architecture JSON differs from the bootstrap")
    path = directory / "core.pt"
    if not path.is_file() or path.resolve().parent != directory or file_hash(path) != manifest.get("weights_sha256"):
        raise BootstrapError("Bootstrap weights checksum/path mismatch")
    return NativeBootstrap(directory, manifest)


def ensure_bootstrap(directory, tokenizer, *, config: NativeConfig | None = None, seed=42):
    """Initialize once, preserving all earlier versions on incompatibility."""
    config = config or NativeConfig()
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise BootstrapError("Bootstrap seed must be an unsigned 32-bit integer")
    if tokenizer.vocab_size > config.vocab_size:
        raise BootstrapError("Tokenizer exceeds the configured Core vocabulary")
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (directory.parent / f".{directory.name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if directory.exists():
            existing = _read(directory, tokenizer, config)
            if existing.manifest["seed"] != seed:
                raise BootstrapError("Bootstrap seed differs; existing weights remain unchanged")
            return existing
        staging = Path(tempfile.mkdtemp(prefix=f".{directory.name}-", dir=directory.parent))
        try:
            with torch.random.fork_rng(devices=[]):
                # Only CPU initialization is used; do not change CUDA RNG.
                torch.random.default_generator.manual_seed(seed)
                model = AliceNativeCore(config)
            weights = staging / "core.pt"
            atomic_write(weights, lambda handle: torch.save(model.state_dict(), handle))
            manifest = {"format_version": 1, "kind": "alice_native_random_bootstrap",
                        "seed": seed, "owner_uid": os.getuid(),
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                        "architecture": config.architecture_manifest(),
                        "architecture_hash": config.architecture_hash(),
                        "architecture_json_sha256": file_hash(ROOT / "alice-v2-refactored.json"),
                        "tensor_manifest": model.tensor_manifest(),
                        "parameters": model.parameter_counts(),
                        "weights_sha256": file_hash(weights),
                        "tokenizer_sha256": tokenizer.artifact_hash,
                        "tokenizer_vocab_size": tokenizer.vocab_size,
                        "language_training_performed": False, "bridge": "disabled", "neural_memory": "disabled"}
            write_json(staging / "manifest.json", manifest)
            del model
            os.replace(staging, directory)
            parent_fd = os.open(directory.parent, os.O_DIRECTORY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return _read(directory, tokenizer, config)


def load_bootstrap(bundle: NativeBootstrap, *, device="cpu"):
    config = NativeConfig.from_dict(bundle.manifest["architecture"]["config"])
    if file_hash(bundle.directory / "core.pt") != bundle.manifest["weights_sha256"]:
        raise BootstrapError("Bootstrap weights changed after validation")
    state = torch.load(bundle.directory / "core.pt", map_location="cpu", weights_only=True)
    with torch.device("meta"):
        model = AliceNativeCore(config)
    no_decay = {name for name, parameter in model.named_parameters()
                if getattr(parameter, "_no_weight_decay", False)}
    try:
        model.load_state_dict(state, strict=True, assign=True)
    except RuntimeError as exc:
        raise BootstrapError(f"Native tensor layout mismatch: {exc}") from exc
    if config.tie_word_embeddings:
        model.lm_head.weight = model.embed_tokens.weight
    for name, parameter in model.named_parameters():
        if name in no_decay:
            parameter._no_weight_decay = True
    if model.tensor_manifest() != bundle.manifest["tensor_manifest"]:
        raise BootstrapError("Native tensor manifest differs from loaded weights")
    if model.parameter_counts() != bundle.manifest["parameters"]:
        raise BootstrapError("Native parameter accounting differs from bootstrap")
    model.to(device)
    model.eval()
    return model
