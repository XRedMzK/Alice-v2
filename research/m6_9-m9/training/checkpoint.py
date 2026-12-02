"""Atomic local checkpoint persistence and explicit RNG capture."""
from __future__ import annotations

import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch


def atomic_write(path: Path, writer) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            writer(handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        directory_fd = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_checkpoint(path: Path, state: dict) -> None:
    atomic_write(path, lambda handle: torch.save(state, handle))


def write_json(path: Path, value: dict) -> None:
    payload = (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    atomic_write(path, lambda handle: handle.write(payload))


def capture_rng(device: torch.device) -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
    }


def restore_rng(state: dict, device: torch.device) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        if state["torch_cuda"] is None:
            raise ValueError("CUDA checkpoint has no CUDA RNG state")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def load_checkpoint(path: Path) -> dict:
    # Pickle is necessary for Python/NumPy RNG states. Accept only the user's
    # own, trusted local engine checkpoints; never load downloaded checkpoints.
    value = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(value, dict) or value.get("format_version") != 1:
        raise ValueError("Unsupported training checkpoint format")
    return value
