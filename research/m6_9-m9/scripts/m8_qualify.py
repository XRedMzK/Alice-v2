"""Freeze the lifecycle candidate and run its registered single-GPU qualification."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import time

from scripts.m8_baseline import ROOT, read, sha
from training.m8_panel import panel, probes, writes

DEFAULT = ROOT / "experiments/m8/qualification-v1"
CONFIG = ROOT / "configs/m8"
PINNED = [
    "scripts/m8_audit.py", "scripts/m8_split_audit.py", "experiments/m8/holdout_separation.json",
    "alice/memory/m72_reader.py", "scripts/m8_qualify.py", "scripts/m8_worker.py", "scripts/m8_memory.py",
    "scripts/m74_memory.py", "scripts/m8_baseline.py", "scripts/m8_m74_replay.py",
    "training/m8_panel.py", "training/m8_runtime.py", "training/m70_runtime.py",
    "training/checkpoint.py", "alice/core/qwen.py", "alice/memory/m8_store.py",
    "alice/memory/m8_neural.py", "alice/memory/m72_codec.py", "alice/memory/m72_storage.py",
    "alice/memory/neural.py", "alice/runtime/session.py",
    "configs/m8/holdout.json", "configs/m8/protocol.json", "configs/m8/m74_baseline.json",
    "experiments/m7_4/evidence-sha256.json", "experiments/m7_4/workspace/training/m72_runtime.py",
    "experiments/m7_4/workspace/training/m72_write.py", "experiments/m7_4/workspace/alice/memory/m74_reader.py",
    "experiments/m7_4/workspace/scripts/m72_eval.py",
]


def write_new(path, obj):
    with path.open("x", encoding="utf8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def sources():
    return {p: sha(ROOT / p) for p in PINNED}


def register(directory):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / "registration.json"
    if path.exists():
        verify_registration(path)
        return
    if any(directory.iterdir()):
        raise ValueError("Register in an empty qualification directory")
    nonce = secrets.token_hex(32)
    write_new(path, {"id": read(CONFIG / "protocol.json")["id"], "nonce": nonce,
                     "nonce_sha256": hashlib.sha256(bytes.fromhex(nonce)).hexdigest(),
                     "sources": sources(), "baseline": read(CONFIG / "m74_baseline.json")})


def verify_registration(path):
    reg = read(path)
    if (reg["sources"] != sources() or reg["baseline"] != read(CONFIG / "m74_baseline.json")
            or reg["nonce_sha256"] != hashlib.sha256(bytes.fromhex(reg["nonce"])).hexdigest()):
        raise ValueError("Registered model, code, inventory or entropy changed")
    return reg


def blind_view(memory, target, include_fast):
    """Copy just the active version and pending tensors, excluding every validator/episode file."""
    shutil.copy2(memory / ".controller.key", target / ".controller.key")
    for owner in sorted(p for p in memory.iterdir() if p.is_dir()):
        head = owner / "lifecycle.json"
        if not head.is_file():
            continue
        new = target / owner.name
        new.mkdir(mode=0o700)
        shutil.copy2(head, new / head.name)
        ref = read(head)
        if ref["version"]:
            bank = owner / "W_mem" / ref["version"]
            destination = new / "W_mem" / ref["version"]
            destination.mkdir(parents=True, mode=0o700)
            for name in ("manifest.json", "weights.safetensors"):
                shutil.copy2(bank / name, destination / name)
        if include_fast:
            for pending in ref["pending"]:
                name = pending["id"] + ".safetensors"
                (new / "W_fast").mkdir(mode=0o700, exist_ok=True)
                shutil.copy2(owner / "W_fast" / name, new / "W_fast" / name)
        elif ref["pending"] or any((owner / "W_fast").glob("*.safetensors")):
            raise ValueError("Cold assessment requires actual cleanup in the primary memory store")


def execute(directory, seed, phase, action, jobs):
    from contextlib import ExitStack
    plan = directory / (phase + ".input.json")
    write_new(plan, dict(action=action, jobs=jobs))
    env = {**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "1",
           "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE":"1"}
    memory = directory / "memory"
    output = directory / (phase + ".json")
    expected = -signal.SIGKILL if action == "crash" else 0
    print(f"{seed} {phase}", flush=True)
    start = time.monotonic()
    with ExitStack() as stack:
        if action == "read":
            view = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="alice-m8-read-")))
            blind_view(memory, view, include_fast=phase.startswith("fast-"))
            memory = view
        with (directory / (phase + ".log")).open("x") as log:
            result = subprocess.run([sys.executable, "-m", "scripts.m8_worker", "--seed", str(seed),
                                     "--plan", str(plan), "--store", str(memory), "--output", str(output)],
                                    env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    write_new(directory / (phase + ".exit.json"), {"returncode": result.returncode,
              "seconds": time.monotonic() - start, "output_sha256": sha(output) if output.exists() else None})
    if result.returncode != expected or not output.exists():
        raise RuntimeError(f"Worker {seed}/{phase} exited {result.returncode}, see {phase}.log")


def run(directory, seed):
    reg = verify_registration(directory / "registration.json")
    root = directory / f"seed-{seed}"
    root.mkdir()
    inventory, protocol = read(CONFIG / "holdout.json"), read(CONFIG / "protocol.json")
    owners = panel(inventory, protocol, reg["nonce"], seed)
    for epoch in (1, 2, 3):
        events = writes(owners, epoch)
        execute(root, seed, f"acquire-{epoch}", "acquire", events)
        questions, _ = probes(owners, inventory, reg["nonce"], seed, epoch, "fast")
        execute(root, seed, f"fast-{epoch}", "read", questions)
        if epoch == 2:
            execute(root, seed, "crash-2", "crash", {"public-B": []})
        execute(root, seed, f"commit-{epoch}", "commit", events)
        questions, _ = probes(owners, inventory, reg["nonce"], seed, epoch, "cold")
        execute(root, seed, f"cold-{epoch}", "read", questions)
    first = read(root / "commit-1.json")["owners"]
    execute(root, seed, "restore", "restore", {k: v["after"]["version"] for k, v in first.items()})
    questions, _ = probes(owners, inventory, reg["nonce"], seed, 1, "rollback")
    execute(root, seed, "rollback-1", "read", questions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run", "reproduce"))
    parser.add_argument("--run", default=DEFAULT, type=Path)
    parser.add_argument("--registration", type=Path, help="original registration for a byte-bound reproduction")
    parser.add_argument("--seed", type=int, choices=(7201, 7202, 7203))
    args = parser.parse_args()
    target = args.run.resolve()
    if args.action == "register":
        register(target)
        print(sha(target / "registration.json"))
        return
    if args.action == "reproduce":
        if not args.registration:
            parser.error("--registration is required for reproduction")
        verify_registration(args.registration)
        target.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(args.registration, target / "registration.json")
    for seed in [args.seed] if args.seed else read(CONFIG / "protocol.json")["seeds"]:
        run(target, seed)


if __name__ == "__main__":
    main()
