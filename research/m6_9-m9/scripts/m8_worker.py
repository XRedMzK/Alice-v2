"""Isolated lifecycle qualification worker. Does not import the fixture allocator or scorer."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import signal

from safetensors.torch import save_file
from alice.memory.neural import MemoryAccessError
from scripts.m8_baseline import read, sha
from scripts.m8_memory import acquire, grants, open_store
from training.checkpoint import write_json
from training.m8_runtime import load_runtime


def denials(store, sessions):
    names = sorted(sessions)
    if len(names) < 2:
        return []
    output = []
    for index, owner in enumerate(names):
        session = sessions[owner]
        target = sessions[names[(index + 1) % len(names)]]
        own_read = store.authority.grant(session, session.user_scope)
        target_read = store.authority.grant(target, target.user_scope)
        for op in ("read", "write", "publish", "authorize_read"):
            try:
                if op == "authorize_read":
                    store.authorize_read(own_read, store.load(target_read, source="mem"))
                else:
                    store.authority.grant(session, target.user_scope, op)
            except MemoryAccessError:
                denied = True
            else:
                denied = False
            output.append(dict(owner=owner, target=target.principal_id, op=op, denied=denied))
    return output


def run(args):
    plan = read(args.plan)
    action, jobs = plan["action"], plan["jobs"]
    rt = load_runtime(args.seed)
    store = open_store(args.store, rt)
    names = sorted({j["owner"] for j in jobs} if action == "read" else jobs)
    sessions = {owner: store.authority.issue_verified_session(owner) for owner in names}
    access = {k: grants(store, s) for k, s in sessions.items()}
    result = dict(pid=os.getpid(), session_ids={k:s.session_id for k,s in sessions.items()},
                  abi=rt.abi, signatures=rt.signatures(), generation=rt.config["generation"],
                  input_sha256=sha(args.plan), acl=denials(store, sessions), rows=[], owners={})
    if action == "read":
        files = sorted(str(p.relative_to(args.store)) for p in args.store.rglob("*") if p.is_file())
        view = dict(files=files, archive_files=sum("episodes" in p or "evaluation.json" in p for p in files),
                    fast_files=sum("/W_fast/" in p for p in files), mem_files=sum("/W_mem/" in p and p.endswith(".safetensors") for p in files))
        if view["archive_files"]:
            raise ValueError("Blind worker received episode material")
        view["sha256"] = {p: sha(args.store / p) for p in files if p != ".controller.key"}
        result["view"] = view
        for prompt in jobs:
            if set(prompt) != {"id", "owner", "question", "source"}:
                raise ValueError("Unexpected input to blind inference")
            read_grant = access[prompt["owner"]][0]
            status = store.status(read_grant)
            if prompt["source"] == "off":
                output = rt.generate(None, None, prompt["question"])
            else:
                output = store.recall(read_grant, prompt["question"], rt.generate, source=prompt["source"])
            result["rows"].append({**prompt, **output, **status})
    else:
        for owner, payload in jobs.items():
            r, w, p = access[owner]
            entry = {"before": store.status(r)}
            result["owners"][owner] = entry

            def apply(event):
                return acquire(store, rt, w, event["event_id"], event["observation"],
                               source=event["event_id"], origin="synthetic_verified")

            if action == "acquire":
                entry["receipts"] = [apply(e) for e in payload]
                entry["replays"] = [apply(e) for e in payload]
                state = store.load(r, source="fast")
                store.authorize_read(r, state)
                target = args.output.parent / "fast-snapshots" / args.output.stem / (owner + ".safetensors")
                target.parent.mkdir(exist_ok=True, parents=True)
                save_file(state.fast, str(target))
                entry["snapshot"] = str(target.relative_to(args.output.parent))
                entry["snapshot_sha256"] = sha(target)
            elif action == "commit":
                entry["commit"] = store.consolidate(w, p, rt.consolidate, rt.validate)
                entry["replays"] = [apply(e) for e in payload]
            elif action == "crash":
                def kill_at_staging(name):
                    if name == "candidate_staged":
                        result["marker"] = name
                        write_json(args.output, result)
                        os.kill(os.getpid(), signal.SIGKILL)

                store.consolidate(w, p, rt.consolidate, rt.validate, failpoint=kill_at_staging)
                raise RuntimeError("Injected interruption was missed")
            elif action == "restore":
                entry["restore"] = store.rollback(p, payload, expected_active=entry["before"]["version"])
            else:
                raise ValueError("Unknown lifecycle action")
            entry["after"] = store.status(r)
    if action != "read":
        result["after_signatures"] = rt.signatures()
    write_json(args.output, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("store", "plan", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
