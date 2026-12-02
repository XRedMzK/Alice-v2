"""Closed dispatch for the engine's versioned deterministic online tasks.

The manifest selects only repository-owned implementations below. It cannot
name a Python module or execute code. M3.2 bindings remain byte-for-byte the
same dictionaries returned by their original stream implementation.
"""
from __future__ import annotations

import json
from pathlib import Path


_BACKENDS = {
    ("alice_online_sft", "alice.m32.fresh-orbit-stream.v1"): "m32",
    ("alice_explicit_recall_online", "alice.m42.explicit-facts-stream.v1"): "m42",
}


def backend_name(manifest_path):
    if not isinstance(manifest_path, (str, Path)) or not str(manifest_path).strip():
        raise ValueError("online_data.manifest_path must name an existing local file")
    path = Path(manifest_path)
    if not path.is_file():
        raise ValueError("online_data.manifest_path must name an existing local file")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("generator"), dict):
        raise ValueError("Expected a recognized versioned online-task manifest")
    identity = manifest.get("kind"), manifest["generator"].get("version")
    if any(not isinstance(value, str) for value in identity):
        raise ValueError("Unknown online-task manifest kind/generator version")
    selected = _BACKENDS.get(identity)
    if selected is None:
        raise ValueError("Unknown online-task manifest kind/generator version")
    return selected


def stream_backend(manifest_path):
    if backend_name(manifest_path) == "m32":
        from . import m32_stream
        return m32_stream
    from . import m42_stream
    return m42_stream


def evaluation_backend(manifest_path):
    if backend_name(manifest_path) == "m32":
        from . import m32_evaluation
        return m32_evaluation
    from . import m42_evaluation
    return m42_evaluation


def bind_config(value, native_vocab):
    if not isinstance(value, dict):
        raise ValueError("online_data must be a mapping")
    return stream_backend(value.get("manifest_path")).bind_config(value, native_vocab)
