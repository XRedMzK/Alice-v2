"""Ordinary Alice dialogue with automatic memory acquisition and maintenance."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sqlite3
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, type=Path, help="private instance directory")
    parser.add_argument("--seed", type=int, default=7201, choices=(7201, 7202, 7203))
    parser.add_argument("--idle-seconds", type=float, default=30)
    parser.add_argument("--sleep-seconds", type=float, default=15, help="minimum time in IDLE before work")
    parser.add_argument("--context-turns", type=int, default=4)
    parser.add_argument("--jsonl", action="store_true", help="one JSON request and one JSON reply per line")
    args = parser.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from alice.runtime.m9_context import private_dir
    from alice.runtime.m9_executive import Executive, Policy
    from alice.runtime.m9_neural import NeuralBackend

    def emit(payload):
        print(json.dumps(payload, ensure_ascii=False, allow_nan=False), flush=True)

    policy = Policy(idle_seconds=args.idle_seconds, sleep_seconds=args.sleep_seconds,
                    context_turns=args.context_turns)
    root = private_dir(args.store)
    backend = NeuralBackend(root / "neural", args.seed)
    with Executive(root, backend, policy) as alice:
        if args.jsonl:
            emit({"type": "ready", "pid": os.getpid()})
        else:
            print("Alice готова. /status показывает режим и очередь, /exit завершает диалог.", flush=True)
        for line in sys.stdin:
            line = line.rstrip("\n")
            if not line.strip():
                continue
            try:
                if args.jsonl:
                    message = json.loads(line)
                    if message == {"status": True}:
                        emit({"type": "status", **alice.status()})
                    elif (isinstance(message, dict) and "text" in message
                          and not set(message) - {"text", "event_id"}):
                        emit({"type": "reply", **alice.chat(message["text"], message.get("event_id"))})
                    else:
                        raise ValueError("Expected text and optional event_id, or a status request")
                elif line.strip() == "/exit":
                    break
                elif line.strip() == "/status":
                    emit(alice.status())
                else:
                    print(alice.chat(line)["text"], flush=True)
            except (ValueError, RuntimeError, OSError, sqlite3.Error) as exc:
                if args.jsonl:
                    emit({"type": "error", "error": type(exc).__name__, "detail": str(exc)})
                else:
                    print(str(exc), file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
