"""Acquire confirmed memories, consolidate, read and restore as the local OS user."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alice.memory.m8_store import LifecycleStore, confirm_observation
from alice.memory.neural import MemoryAuthority
from alice.runtime.session import LocalSession


def open_store(path, runtime):
    authority = MemoryAuthority(LocalSession.create())
    return LifecycleStore(path, authority, runtime.abi, mem_layout=runtime.empty_mem(),
                          fast_layout=runtime.empty_fast())


def grants(store, session):
    return tuple(store.authority.grant(session, session.user_scope, op)
                 for op in ("read", "write", "publish"))


def acquire(store, runtime, write, event_id, observation, *, source, origin):
    event = confirm_observation(store.authority, write, event_id=event_id, observation=observation,
                                source_id=source, origin=origin)
    return store.acquire(write, event, observation, runtime.encode_fast)


def main():
    from training.m8_runtime import load_runtime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(7201, 7202, 7203), default=7201)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("acquire", help="confirm a single observation under a stable source event ID")
    write.add_argument("event_id")
    write.add_argument("observation")
    commands.add_parser("consolidate")
    commands.add_parser("status")
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--source", choices=("fast", "mem", "combined"), default="combined")
    commands.add_parser("rollback").add_argument("version")
    args = parser.parse_args()
    rt = load_runtime(args.seed)
    store = open_store(args.store, rt)
    read, write, publish = grants(store, store.authority.local_session)
    if args.command == "acquire":
        result = acquire(store, rt, write, args.event_id, args.observation,
                         source=args.event_id, origin="local_confirmed")
    elif args.command == "consolidate":
        result = store.consolidate(write, publish, rt.consolidate, rt.validate)
        if not result["passed"]:
            print(json.dumps(result, ensure_ascii=False), file=sys.stderr)
            return 1
    elif args.command == "ask":
        print(store.recall(read, args.question, rt.generate, source=args.source)["text"])
        return 0
    elif args.command == "rollback":
        result = store.rollback(publish, args.version, expected_active=store.status(read)["version"])
    else:
        result = store.status(read)
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
