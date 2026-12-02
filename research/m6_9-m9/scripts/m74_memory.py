#!/usr/bin/env python3
"""Write, query or roll back the local owner's persistent Alice V3 memory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = ROOT / "experiments/m7_4/workspace"
RUN = WORKSPACE / "experiments/m7_2"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_components(bridges, seed):
    # A separately copied approved component is compatible by content; an
    # absolute path alone proves nothing about which model will be loaded.
    final = RUN / "final"
    receipt = json.loads((final / "candidate.json").read_bytes())
    if receipt["id"] != "alice-promotion-independent-v3" or receipt["registration_sha256"] != sha(RUN / "protocol/preregistration.json"):
        raise ValueError("Bridge registration is incompatible with Alice V3")
    bindings = json.loads((final / "candidate-files.json").read_bytes())
    files = bindings["bridges"][str(seed)]
    canonical = json.dumps(files, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != receipt["bridges_sha256"][str(seed)]:
        raise ValueError("Invalid V3 candidate component manifest")
    folder = bridges / f"seed-{seed}"
    for name, wanted in files.items():
        if Path(name).name != name or sha(folder / name) != wanted:
            raise ValueError(f"Bridge or Reader ABI differs from the registered V3 seed {seed} ({name})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True,
                        help="personal memory directory, relative to the caller or absolute")
    parser.add_argument("--bridges", type=Path, default=RUN / "candidates",
                        help="directory containing registered V3 seed components (default: V3 candidates)")
    parser.add_argument("--seed", choices=(7201, 7202, 7203), type=int, default=7201)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("write", help="acquire one confirmed atomic statement").add_argument("observation")
    commands.add_parser("ask", help="generate an answer from authorized memory").add_argument("question")
    commands.add_parser("rollback", help="restore a saved personal revision").add_argument("revision")
    args = parser.parse_args()
    store = args.store.expanduser().resolve()
    bridges = args.bridges.expanduser().resolve()
    try:
        check_components(bridges, args.seed)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.exit(2, f"Alice V3 component check failed: {exc}\n")
    argument = getattr(args, {"ask":"question", "write":"observation", "rollback":"revision"}[args.command])
    # Resolve caller paths before changing the runtime working directory.
    os.chdir(WORKSPACE)
    python = WORKSPACE / ".venv/bin/python"
    env = {**os.environ, "PYTHONPATH": str(WORKSPACE)}
    os.execve(python, [str(python), "-m", "scripts.m73_memory", "--store", str(store),
                      "--bridges", str(bridges), "--seed", str(args.seed), args.command, argument], env)


if __name__ == "__main__":
    main()
