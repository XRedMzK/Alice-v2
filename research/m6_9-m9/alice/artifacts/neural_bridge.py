"""Explicit immutable W_bridge artifacts, separate from Core and memory banks.

The local trusted controller supplies a checksum-bound evaluation receipt.
Capabilities and private OS-owned files enforce the existing local trust
boundary; this is not a remote signed evaluator service. Export never edits
W_core, W_mem, W_fast or an active-version pointer.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import tempfile

import torch

from alice.bridge.neural import (BRIDGE_VERSION, HOOK_SCHEMA, BridgeConfig,
                                 GatedMemoryBridge)
from alice.memory.neural import (MemoryABI, MemoryAccessError, MemoryAuthority,
                                 MemoryCompatibilityError)
from training.checkpoint import atomic_write, write_json


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def bridge_tensor_hash(bridge):
    """Stable tensor-content hash for a receipt before torch.save serialization."""
    if not isinstance(bridge, GatedMemoryBridge):
        raise MemoryCompatibilityError("Expected independent GatedMemoryBridge")
    digest = hashlib.sha256(BRIDGE_VERSION.encode())
    for name, tensor in sorted(bridge.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(_canonical([name, list(value.shape), str(value.dtype)]))
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _owned(path, *, private=False):
    if path.is_symlink() or path.stat().st_uid != os.getuid():
        raise MemoryAccessError("Bridge artifact must be owned by the local OS user")
    if private and path.stat().st_mode & 0o077:
        raise MemoryAccessError("Bridge artifact must have private OS permissions")


def _check_abi(bridge, abi):
    if (not isinstance(abi, MemoryABI) or bridge.config.memory_dim != abi.dim
            or bridge.config.insertion_layers != abi.layers or abi.hook_schema != HOOK_SCHEMA
            or bridge.semantic.fingerprint() != abi.semantic_hash):
        raise MemoryCompatibilityError("Bridge semantic/dimension/hook ABI differs")
    if any(parameter.requires_grad for parameter in bridge.semantic.parameters()):
        raise MemoryCompatibilityError("Bridge semantic encoders must be frozen")


def _authorize(authority, grant, operation):
    if not isinstance(authority, MemoryAuthority):
        raise MemoryAccessError("Bridge artifact access requires the trusted authority")
    authority.verify_grant(grant, operation, "public")


def export_bridge(bridge, directory, abi, authority, grant, evaluation):
    """Publish a synthetic-only, independently evaluated Bridge version once.

    ``evaluation`` is trusted host input with passed=True, evidence_sha256,
    scope='mechanical_regression', capability_success (separate boolean),
    training_scope='synthetic_only', tensor_sha256=bridge_tensor_hash(bridge).
    The final serialization checksum is bound into the manifest and receipt.
    """
    _authorize(authority, grant, "publish")  # Before inspecting module or paths.
    _check_abi(bridge, abi)
    content_hash = bridge_tensor_hash(bridge)
    if (not isinstance(evaluation, dict) or evaluation.get("passed") is not True
            or evaluation.get("training_scope") != "synthetic_only"
            or evaluation.get("scope") != "mechanical_regression"
            or type(evaluation.get("capability_success")) is not bool
            or evaluation.get("tensor_sha256") != content_hash
            or not _hex(evaluation.get("evidence_sha256"))):
        raise MemoryAccessError("Shared Bridge requires a synthetic-only tensor-bound evaluation receipt")
    requested = Path(directory)
    if requested.is_symlink():
        raise MemoryAccessError("Bridge artifact path cannot be a symlink")
    directory = requested.resolve()
    if directory.exists():
        raise MemoryCompatibilityError("Immutable Bridge directory already exists")
    version = directory.name
    if (not version or len(version) > 100 or version in (".", "..")
            or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-" for char in version)):
        raise MemoryCompatibilityError("Invalid independent Bridge version")
    state = {name: value.detach().cpu().clone() for name, value in bridge.state_dict().items()}
    if any(not bool(torch.isfinite(tensor).all()) for tensor in state.values()):
        raise MemoryCompatibilityError("Non-finite Bridge candidate")
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".bridge-staged-", dir=directory.parent))
    try:
        weights = staging / "bridge.pt"
        atomic_write(weights, lambda handle: torch.save(state, handle))
        weights_hash = _sha(weights)
        receipt = {**evaluation, "weights_sha256": weights_hash}
        metadata = {"format_version": 1, "component": "W_bridge", "version": version,
                    "owner_uid": os.getuid(), "scope": "public", "bridge_version": BRIDGE_VERSION,
                    "status": "research_candidate", "activation": "explicit_selection_only",
                    "capability_success": receipt["capability_success"],
                    "abi": abi.manifest(), "architecture": bridge.architecture_manifest(),
                    "architecture_hash": bridge.architecture_hash(), "tensors": bridge.tensor_manifest(),
                    "weights_sha256": weights_hash, "tensor_sha256": content_hash,
                    "evaluation": receipt}
        key = secrets.token_bytes(32)
        atomic_write(staging / ".controller.key", lambda handle: handle.write(key))
        signed = {**metadata, "signature": hmac.new(key, _canonical(metadata), hashlib.sha256).hexdigest()}
        write_json(staging / "manifest.json", signed)
        if content_hash != bridge_tensor_hash(bridge):
            raise MemoryCompatibilityError("Bridge changed during immutable export")
        os.rename(staging, directory)
        return metadata
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def load_bridge(directory, abi, authority, grant, *, device="cpu"):
    """Load tensor-only weights after access, owner, receipt and ABI checks."""
    _authorize(authority, grant, "read")  # No artifact existence oracle before ACL.
    requested = Path(directory)
    _owned(requested, private=True)
    directory = requested.resolve()
    key_path, manifest_path, weights = directory / ".controller.key", directory / "manifest.json", directory / "bridge.pt"
    for path in (key_path, manifest_path, weights):
        _owned(path, private=True)
        if path.resolve().parent != directory:
            raise MemoryAccessError("Bridge artifact path escaped its immutable directory")
    key = key_path.read_bytes()
    if len(key) != 32:
        raise MemoryAccessError("Invalid private Bridge controller key")
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(metadata, dict):
        raise MemoryCompatibilityError("Invalid Bridge manifest")
    signature = metadata.pop("signature", None)
    expected = hmac.new(key, _canonical(metadata), hashlib.sha256).hexdigest()
    if not isinstance(signature, str) or not hmac.compare_digest(signature, expected):
        raise MemoryAccessError("Bridge manifest signature differs")
    if (metadata.get("format_version") != 1 or metadata.get("component") != "W_bridge"
            or metadata.get("bridge_version") != BRIDGE_VERSION or metadata.get("scope") != "public"
            or metadata.get("owner_uid") != os.getuid() or metadata.get("version") != directory.name
            or not isinstance(abi, MemoryABI) or metadata.get("abi") != abi.manifest()):
        raise MemoryCompatibilityError("Bridge version/owner/core/tokenizer/semantic ABI differs")
    if _sha(weights) != metadata.get("weights_sha256"):
        raise MemoryCompatibilityError("Bridge weights checksum differs")
    receipt = metadata.get("evaluation", {})
    if (receipt.get("passed") is not True or receipt.get("training_scope") != "synthetic_only"
            or receipt.get("scope") != "mechanical_regression"
            or type(receipt.get("capability_success")) is not bool
            or metadata.get("status") != "research_candidate"
            or metadata.get("activation") != "explicit_selection_only"
            or metadata.get("capability_success") != receipt.get("capability_success")
            or receipt.get("weights_sha256") != metadata["weights_sha256"]
            or receipt.get("tensor_sha256") != metadata.get("tensor_sha256")
            or not _hex(receipt.get("evidence_sha256"))):
        raise MemoryAccessError("Bridge lacks an accepted tensor-bound synthetic evaluation")
    architecture = metadata.get("architecture", {})
    bridge = GatedMemoryBridge(BridgeConfig.from_dict(architecture.get("config", {})))
    expected_state = bridge.state_dict()
    state = torch.load(weights, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.keys() != expected_state.keys():
        raise MemoryCompatibilityError("Bridge tensor names differ")
    for name, tensor in state.items():
        if (not isinstance(tensor, torch.Tensor) or tensor.shape != expected_state[name].shape
                or tensor.dtype != expected_state[name].dtype
                or metadata.get("tensors", {}).get(name) != {"shape": list(tensor.shape), "dtype": str(tensor.dtype)}
                or not bool(torch.isfinite(tensor).all())):
            raise MemoryCompatibilityError("Bridge tensor shape/dtype/finite manifest differs")
    bridge.load_state_dict(state, strict=True)
    _check_abi(bridge, abi)
    if (bridge_tensor_hash(bridge) != metadata.get("tensor_sha256")
            or bridge.architecture_manifest() != architecture
            or bridge.architecture_hash() != metadata.get("architecture_hash")):
        raise MemoryCompatibilityError("Bridge loaded architecture/semantic/tensor hash differs")
    bridge.memory_abi = abi
    return bridge.to(device).eval(), metadata
