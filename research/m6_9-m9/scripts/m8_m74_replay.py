"""Run the M8 cold reader on the signed M7.4 bank snapshots and registered queries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from alice.memory.m72_storage import EventStore
from alice.memory.neural import MemoryAuthority
from alice.runtime.session import LocalSession
from scripts.m8_baseline import LOCK, ROOT, check, read, sha
from training.m8_runtime import load_runtime


PHASES = ("cold-1", "cold-2", "cold-3", "cold-restart")
COMPARE = ("input_ids", "generated_ids", "domain", "operation", "selected_slots",
           "scope", "version", "weights_sha256", "disabled")


def run(seed, output):
    lock = read(LOCK)
    package = ROOT / lock["package"]
    check(not output.is_relative_to(package), "Outputs must be outside the M7.4 release")
    manifest = package / "evidence-sha256.json"
    check(sha(manifest) == lock["evidence_sha256"], "M7.4 evidence root differs")
    pins = read(manifest)["local_files_sha256"]
    folder = package / "workspace/experiments/m7_2/final/evaluation" / f"seed-{seed}"

    def registered(name):
        path = folder / name
        check(sha(path) == pins[str(path.relative_to(ROOT))], f"Unbound regression input {name}")
        return read(path)

    # Plans contain only a version, owner, optional memory ablation and visible question.
    # The original raw generations are opened for comparison after all new answers exist.
    # Use the already published legacy ABI when authenticating an older signed bank.
    original_write = registered("acquire-1.json")
    rt = load_runtime(seed)
    live_signature = rt.signatures()
    check(original_write["loaded"] == live_signature, "M8 Core/Bridge differ from the legacy snapshot")
    auth = MemoryAuthority(LocalSession.create())
    memory_root = folder / "memory"
    check((memory_root / ".controller.key").is_file(), "Trusted M7.4 signature key unavailable")
    store = EventStore(memory_root, auth, original_write["abi"], layout=rt.empty_mem())
    rows = []
    for phase in PHASES:
        plan = registered(f"{phase}-input.json")
        grants = {}
        for owner in plan["owners"]:
            session = auth.issue_verified_session(owner)
            grants[owner] = auth.grant(session, session.user_scope, "read")
        for item in plan["commands"]:
            if "restore" in item:
                continue  # Snapshot selection here leaves the released active pointer intact.
            grant = grants[item["source"]]
            state, ref = store.load_event(grant, item["version"])
            store.authorize_read(grant, state)
            result = rt.generate(None if item["disabled"] else state.tensors, None, item["text"])
            rows.append(dict(phase=phase, id=item["id"], question=item["text"], scope=ref["scope"],
                             version=ref["version"], weights_sha256=ref["weights_sha256"],
                             disabled=item["disabled"], **result))
    expected = {(phase, row["id"]): row for phase in PHASES for row in registered(f"{phase}.json")["rows"]}
    actual_ids = {(row["phase"], row["id"]) for row in rows}
    check(len(actual_ids) == len(rows) and actual_ids == set(expected), "M7.4 query coverage differs")
    errors = []
    for row in rows:
        original = expected[row["phase"], row["id"]]
        differences = [key for key in COMPARE if row[key] != original[key]]
        if differences:
            errors.append({"phase": row["phase"], "id": row["id"], "fields": differences})
    output.mkdir(parents=True, exist_ok=True)
    raw = output / f"seed-{seed}.jsonl"
    with raw.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = {"seed": seed, "rows": len(rows), "identical": len(rows)-len(errors),
              "differences": errors, "raw_sha256": sha(raw), "frozen": live_signature,
              "m8_abi": rt.abi, "script_sha256": sha(Path(__file__)), "passed": not errors}
    (output / f"seed-{seed}-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
    return result["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=(7201, 7202, 7203))
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/m8/m74-replay")
    args = parser.parse_args()
    raise SystemExit(0 if run(args.seed, args.output.resolve()) else 1)


if __name__ == "__main__":
    main()
