"""Register an M9 candidate and drive unmodified JSON-lines dialogues in separate processes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random
import secrets
import select
import shutil
import subprocess
import sys
import time
import traceback

from scripts.m8_baseline import ROOT, read, sha
from scripts.m8_qualify import blind_view, write_new

CONFIG = ROOT / "configs/m9/v5"
SEEDS = (7201, 7202, 7203)
REGRESSIONS = ROOT / "experiments/m9/regressions"


def opaque(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


def regression_digests(directory):
    names = ["m74/summary.json", "m8-package.log", "m8-tests.xml", "m9-v5-tests.xml",
             "m8-live/registration.json", "m8-live/audit.json", "m8-live/owner-audit.json"]
    for seed in SEEDS:
        names += [f"m74-replay/seed-{seed}.jsonl", f"m74-replay/seed-{seed}-summary.json"]
    return {name: sha(directory / name) for name in names}


def pins():
    fixed = read(CONFIG / "freeze.json")
    verify_review(fixed)
    from scripts.m9_qualify_intake import verify_packet
    if sha(CONFIG / "intake-review.json") != fixed["intake_review_sha256"]:
        raise ValueError("Independent intake adjudication changed")
    verify_packet(CONFIG)
    provenance = ROOT / "configs/m9/provenance-v1"
    release = read(provenance / "release.json")
    base = ROOT / "models/m9-provenance/base"
    if (len(release["base"]["files"]) != 8
            or any(sha(base / name) != expected for name, expected in release["base"]["files"].items())
            or sha(provenance / "head.safetensors") != release["head_sha256"]):
        raise ValueError("Speech-act encoder or trained head changed")
    isolation = read(CONFIG / "isolation-supplement.json")
    if (isolation["frozen_independent_cases"] != sha(CONFIG / "freeze.json")
            or isolation["auditor_sha256"] != sha(ROOT / "scripts/m9_qualify_reads.py")):
        raise ValueError("Independent exact owner-switch check changed")
    exposure = read(CONFIG / "separation.json")
    if (sha(CONFIG / "separation.json") != fixed["separation_sha256"] or not exposure["passed"]
            or exposure["holdout_sha256"] != fixed["holdout_sha256"]):
        raise ValueError("Holdout train/dev and prior-case separation audit failed")
    if sha(CONFIG / "protocol.json") != fixed["protocol_sha256"] or sha(CONFIG / "holdout.json") != fixed["holdout_sha256"]:
        raise ValueError("Pre-registered protocol or independent cases changed")
    for name, digest in {**fixed["comparison_files"], **fixed["baseline_sha256"]}.items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Baseline changed: {name}")
    promoted = read(ROOT / "experiments/m8/release/manifest.json")
    original = ROOT / "experiments/m8/qualification-v1"
    if (sha(original / "audit.json") != promoted["independent_audit_sha256"]
            or sha(original / "owner-audit.json") != promoted["owner_audit_sha256"]):
        raise ValueError("Promoted M8 per-Bridge and owner audit digests differ")
    files = {ROOT / "pyproject.toml", ROOT / "requirements-m9.lock", *CONFIG.glob("*.json"),
             provenance / "release.json", provenance / "head.safetensors",
             ROOT / "training/m9_provenance_fit.py", ROOT / "training/m9_provenance_data.py",
             ROOT / "scripts/m9_provenance_setup.py"}
    binding = ROOT / "configs/m9/provenance-binding-v1"
    if binding.exists():
        secondary = read(binding / "release.json")
        if (secondary["primary_manifest_sha256"] != sha(provenance / "release.json")
                or secondary["head_sha256"] != sha(binding / "head.safetensors")):
            raise ValueError("Source-binding head and primary encoder release differ")
        files.update((binding / "release.json", binding / "head.safetensors",
                      ROOT / "training/m9_provenance_roles.py"))
    for pattern in ("alice/runtime/m9*.py", "scripts/m9*.py", "tests/test_m9*.py"):
        files.update(ROOT.glob(pattern))
    required = {"alice/runtime/m9_acquisition.py", "alice/runtime/m9_context.py",
                "alice/runtime/m9_neural.py", "alice/runtime/m9_executive.py",
                "scripts/m9_chat.py", "scripts/m9_qualify.py", "scripts/m9_qualify_audit.py"}
    result = {str(f.relative_to(ROOT)): sha(f) for f in sorted(files)}
    if not required <= result.keys():
        raise ValueError("Runtime/evaluator is incomplete")
    return result


def allocation(nonce, seed, owner):
    """Public and private trajectories. Only the evaluator opens the inventory."""
    h = read(CONFIG / "holdout.json")
    if owner in ("A", "B"):
        return [[("preference", v, msg)] for v, (msg,) in zip(
            h["public"]["values"][owner], (e for e in h["public"][owner] if e), strict=True)]
    index = int(owner.removeprefix("private"))
    slot = SEEDS.index(seed) * 2 + index
    result = [[], [], []]
    for domain, variants in h["statements"].items():
        values = list(h["values"][domain])
        random.Random(opaque(nonce, domain)).shuffle(values)
        length = 3 if domain == "preference" else 2
        for epoch in range(length):
            v = values[length * slot + epoch]
            msg = variants[(SEEDS.index(seed) * length + epoch) * 2 + index].format(
                v=v, loc=h["locative"].get(v, v))
            result[epoch].append((domain, v, msg))
    for epoch, events in enumerate(result):
        random.Random(opaque(nonce, seed, owner, epoch)).shuffle(events)
    return result


def queries(nonce, seed, owner, epoch, stage):
    h = read(CONFIG / "holdout.json")
    batches = allocation(nonce, seed, owner)
    public = owner in ("A", "B")
    state = {}
    for batch in batches[:epoch + 1]:
        for domain, value, _ in batch:
            state.setdefault(domain, []).append(value)
    changed = {k for k, _, _ in batches[epoch]} if epoch < len(batches) else set()
    result = []
    for domain, values in state.items():
        operations = [("current", values[-1:])]
        if stage == "fast" and domain not in changed:
            continue
        if stage == "cold" and len(values) > 1 and domain in changed:
            operations += [("previous", values[-2:-1]), ("timeline", values)]
            if not public:
                operations.append(("first", values[:1]))
        for op, target in operations:
            if public:
                questions = [h["public"]["questions"][op]]
                metrics = ["public_ab"]
            else:
                count = 2 if op == "current" else 1
                offset = SEEDS.index(seed) * count
                questions = h["questions"][domain][op][offset:offset+count]
                if op in ("previous", "first"):
                    metrics = ["historical"]
                elif op == "timeline":
                    metrics = ["timeline"]
                elif stage == "fast":
                    metrics = ["fast"]
                elif domain not in changed:
                    metrics = ["retention"]
                else:
                    metrics = ["cold", "current"] if epoch else ["cold"]
            for msg in questions:
                eid = opaque(nonce, seed, owner, epoch, stage, msg)
                result.append((eid, msg, target, metrics, domain, op))
    random.Random(opaque(nonce, seed, owner, epoch, stage)).shuffle(result)
    return result



def verify_review(fixed):
    path = CONFIG / "independent-review.json"
    if sha(path) != fixed["review_sha256"]:
        raise ValueError("Blinded ground truth review differs")
    review = read(path)
    for name, digest in review["files"].items():
        if sha(ROOT / name) != digest:
            raise ValueError("Independent reviewer evidence differs")
    nonce = fixed["allocation_nonce"]
    if hashlib.sha256(bytes.fromhex(nonce)).hexdigest() != review["allocation_nonce_sha256"]:
        raise ValueError("Panel allocation differs from reviewed entropy")
    required = {}
    def add(text, write=None, recall=None):
        identity = hashlib.sha256((nonce + "review" + text).encode()).hexdigest()[:16]
        pair = write, recall
        if identity in required and required[identity] != pair:
            raise ValueError("Conflicting expected intent")
        required[identity] = pair
    from itertools import chain
    for seed in SEEDS:
        for owner in ("private0", "private1"):
            for epoch, batch in enumerate(allocation(nonce, seed, owner)):
                for domain, value, statement in batch:
                    add(statement, [domain, value])
                for _, text, _, _, domain, op in queries(nonce, seed, owner, epoch, "cold"):
                    add(text, recall=[domain, op])
    inventory = read(CONFIG / "holdout.json")
    for statement in chain(*inventory["controls"].values(), inventory["distractors"]):
        add(statement)
    annotations = review["final"]
    if len(required) != 171 or required.keys() != annotations.keys():
        raise ValueError("Missing independent judgments")
    for key, (write, recall) in required.items():
        label = annotations[key]
        if label.get("ambiguous") or label["write"] != write or (recall and label["read"] != recall):
            raise ValueError("Independent reviewer disputes a registered ground truth")


def event_id(nonce, seed, owner, epoch, index):
    return opaque(nonce, seed, owner, epoch, "observation", index)


class Dialogue:
    def __init__(self, seed, store, proof, timing, *, blind=False):
        self.proof = proof
        self.requests = []
        self.timeout = timing["reply_timeout_seconds"]
        self.log = proof.with_suffix(".log").open("x")
        # Zero retained turns on the blind copies makes every probe single-turn even on an
        # ordinary-route error. The real-life primary owner keeps the registered active window.
        cmd = [sys.executable, "-u", "-m", "scripts.m9_chat", "--jsonl", "--store", str(store),
               "--seed", str(seed), "--idle-seconds", str(timing["idle_seconds"]),
               "--sleep-seconds", str(timing["sleep_seconds"]),
               "--context-turns", str(0 if blind else timing["context_turns"])]
        environ = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                                     cwd=ROOT, env=environ, text=True, bufsize=1)
        self.command = cmd
        self.ready = None

    def read_response(self):
        if not select.select([self.proc.stdout], [], [], self.timeout)[0]:
            raise TimeoutError(f"No CLI response within {self.timeout}s: {self.proof}")
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"CLI closed its output: {self.proof}")
        return json.loads(line)

    def rpc(self, request):
        self.proc.stdin.write(json.dumps(request, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()
        answer = self.read_response()
        if answer.get("type") == "error":
            raise RuntimeError(f"CLI returned {answer!r}")
        return answer

    def turn(self, eid, message):
        request = {"text": message, "event_id": eid}
        answer = self.rpc(request)
        self.requests.append({"request": request, "reply": answer})
        return answer

    def status(self):
        answer = self.rpc({"status": True})
        if answer["type"] != "status":
            raise ValueError("Unexpected status response")
        return answer

    def wait_for(self, condition, limit, *, pause=.10):
        deadline = time.monotonic() + limit
        while True:
            state = self.status()
            if condition(state) or time.monotonic() >= deadline:
                return state
            time.sleep(pause)


@contextmanager
def dialogue(seed, store, proof, timing, *, blind=False):
    client = Dialogue(seed, store, proof, timing, blind=blind)
    try:
        client.ready = client.read_response()
        if client.ready.get("type") != "ready" or client.ready.get("pid") != client.proc.pid:
            raise ValueError("No process-bound ready receipt")
        yield client
    finally:
        client.proc.stdin.close()
        try:
            client.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            client.proc.kill()
            client.proc.wait()
        client.proc.stdout.close()
        client.log.close()
        write_new(proof, {"command": client.command, "ready": client.ready, "rows": client.requests,
                          "exit": client.proc.returncode})
        if client.proc.returncode != 0:
            raise RuntimeError(f"CLI exit {client.proc.returncode}: {proof}")


def snapshot(primary, target, include_fast):
    target.mkdir(mode=0o700)
    neural = target / "neural"
    neural.mkdir(mode=0o700)
    blind_view(primary / "neural", neural, include_fast)
    return {str(f.relative_to(target)): sha(f) for f in sorted(target.rglob("*")) if f.is_file()}


def write_epoch(base, store, seed, owner, epoch, nonce, timing):
    batches = allocation(nonce, seed, owner)
    h = read(CONFIG / "holdout.json")
    first_id = event_id(nonce, seed, owner, 0, 0)
    first_text = batches[0][0][2]
    state = {}
    with dialogue(seed, store, base / "dialogue.json", timing) as cli:
        state["start"] = cli.status()
        if epoch == 0 and owner.startswith("private"):
            state["negative_before"] = cli.status()
            for label, cases in h["controls"].items():
                for index, text in enumerate(cases):
                    cli.turn(opaque(nonce, seed, owner, label, index), text)
            state["negative_after"] = cli.status()
        for index, (_kind, _value, text) in enumerate(batches[epoch]):
            cli.turn(event_id(nonce, seed, owner, epoch, index), text)
        state["acquired"] = cli.status()
        cli.turn(first_id, first_text)
        state["replayed"] = cli.status()
        for index, text in enumerate(h["distractors"][:2]):
            cli.turn(opaque(nonce, seed, owner, epoch, "distractor", index), text)
        state["archived"] = cli.status()
        state["fast_view"] = snapshot(store, base / "fast-view", True)
        if owner in ("A", "B"):
            cli.turn(opaque(nonce, seed, owner, epoch, "live-fast"), h["public"]["questions"]["current"])
        if owner == "private0" and epoch == 0:
            state["during_sleep"] = cli.wait_for(lambda s: s["mode"] == "SLEEP",
                                                 timing["automatic_wait_limit_seconds"], pause=.02)
            cli.turn(opaque(nonce, seed, owner, epoch, "user_interrupt"), h["distractors"][-1])
            state["interrupted"] = cli.status()
        state["settled"] = cli.wait_for(
            lambda s: not s["pending"] and s["mode"] != "SLEEP"
            or any(b["outcome"] in ("unpublished", "error") for b in s["background"]),
            timing["automatic_wait_limit_seconds"])
        cli.turn(first_id, first_text)
        state["after_replay"] = cli.status()
    write_new(base / "state.json", state)
    # An unsuccessful publication still gets scored on exactly the same registered probes.
    # The persisted last validated head is all a cold projection can expose.
    cold = base / "cold-view"
    cold.mkdir(mode=0o700)
    neural = cold / "neural"
    neural.mkdir(mode=0o700)
    if not state["settled"]["pending"]:
        blind_view(store / "neural", neural, False)
        write_new(base / "cold-view.json", {str(f.relative_to(cold)): sha(f)
                  for f in sorted(cold.rglob("*")) if f.is_file()})
    else:
        write_new(base / "cold-view.json", {"failed_to_consolidate": True})


def read_epoch(base, seed, owner, epoch, nonce, timing, stage):
    view = base / (stage + "-view")
    with dialogue(seed, view, base / (stage + ".json"), timing, blind=True) as cli:
        for eid, message, *_ in queries(nonce, seed, owner, epoch, stage):
            cli.turn(eid, message)


def run_seed(run, seed, reg):
    timing = read(CONFIG / "protocol.json")["timing"]
    nonce = reg["nonce"]
    directory = run / f"seed-{seed}"
    directory.mkdir()
    schedule = [("A", 0), ("B", 0), ("B", 1), ("A", 1)]
    schedule.extend((owner, e) for e in range(3) for owner in ("private0", "private1"))
    for owner, epoch in schedule:
        print(f"{seed} {owner} epoch {epoch + 1}", flush=True)
        base = directory / f"{owner}-{epoch+1}"
        base.mkdir()
        store = directory / (owner + "-store")
        store.mkdir(mode=0o700, exist_ok=True)
        if (owner, epoch) == ("A", 1):
            # A's actual persisted store, after B's update and after both writers exited.
            with dialogue(seed, store, base / "cold.json", timing) as cli:
                for eid, message, *_ in queries(nonce, seed, owner, epoch, "cold"):
                    cli.turn(eid, message)
            continue
        write_epoch(base, store, seed, owner, epoch, nonce, timing)
        for stage in ("fast", "cold"):
            read_epoch(base, seed, owner, epoch, nonce, timing, stage)


def collected_tests(milestone):
    files = sorted(ROOT.glob(f"tests/test_{milestone}*.py"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1")
    output = subprocess.check_output([sys.executable, "-m", "pytest", "-q", "--collect-only",
                                      *(str(p.relative_to(ROOT)) for p in files)], cwd=ROOT, env=env, text=True)
    cases = []
    for line in output.splitlines():
        if line.startswith("tests/") and "::" in line:
            file, test = line.split("::", 1)
            cases.append(file.removesuffix(".py").replace("/", ".") + "::" + test)
    if not cases or len(set(cases)) != len(cases):
        raise ValueError("Missing or repeated engineering test identifier")
    return sorted(cases)


def registration(path):
    reg = read(path)
    if (reg["files"] != pins() or reg["nonce"] != read(CONFIG / "freeze.json")["allocation_nonce"]
            or sha(path.parent / "candidate-separation.json") != reg["candidate_separation_sha256"]):
        raise ValueError("Registered candidate changed")
    return reg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "run", "reproduce", "demo"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--registration", type=Path)
    parser.add_argument("--seed", choices=SEEDS, type=int)
    args = parser.parse_args()
    root = args.run.resolve()
    if args.action == "demo":
        from scripts.m9_demo import run
        run(root, args.seed or SEEDS[0])
        return
    if args.action == "register" or args.action == "reproduce":
        reg = registration(args.registration) if args.action == "reproduce" else {
            "nonce": read(CONFIG / "freeze.json")["allocation_nonce"], "files": pins(), "protocol": read(CONFIG / "protocol.json")["id"]}
        if args.action == "register":
            reg["engineering_cases"] = {name: collected_tests(name) for name in ("m8", "m9")}
            reg["regression_evidence"] = regression_digests(REGRESSIONS)
            from scripts.m9_qualify_audit import regressions
            for seed in SEEDS:
                if not all(regressions(REGRESSIONS, seed, reg["engineering_cases"]).values()):
                    raise ValueError(f"Mandatory regression evidence incomplete for Bridge {seed}")
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        # Recheck the final candidate's public engineering cases in addition to the
        # pre-registration separation report, including every new test literal.
        subprocess.run([sys.executable, "-m", "scripts.m9_qualify_split", "--output",
                        str(root / "candidate-separation.json")], cwd=ROOT, check=True)
        # Archive the exact M9 candidate even if a later iteration edits the workspace.
        for name, expected in reg["files"].items():
            target = root / "registered-sources" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
            if sha(target) != expected:
                raise ValueError(f"Source changed while registering: {name}")
        if args.action == "reproduce" and sha(root / "candidate-separation.json") != reg["candidate_separation_sha256"]:
            raise ValueError("Registered public exposure sources differ")
        reg["candidate_separation_sha256"] = sha(root / "candidate-separation.json")
        write_new(root / "registration.json", reg)
        print(sha(root / "registration.json"), flush=True)
    if args.action != "register":
        reg = registration(root / "registration.json")
        selected = [args.seed] if args.seed else SEEDS
        for seed in selected:
            result = root / f"intake-{seed}" / "summary.json"
            if not result.exists():
                subprocess.run([sys.executable, "-m", "scripts.m9_qualify_intake", "run", "--run", str(root),
                                "--seed", str(seed)], cwd=ROOT, check=False)
            # A scored failure remains visible and does not skip independent end-to-end measurements.
            if not result.exists():
                raise RuntimeError(f"Intake-only process did not produce evidence for Bridge {seed}")
            from scripts.m9_qualify_intake import score
            if read(result) != score(root, seed):
                raise ValueError(f"Saved intake-only summary differs from raw evidence for Bridge {seed}")
        failures = []
        for seed in selected:
            try:
                run_seed(root, seed, reg)
            except (OSError, RuntimeError, ValueError, KeyError) as exc:
                failures.append(seed)
                write_new(root / f"seed-{seed}-error.json", {"error": str(exc), "traceback": traceback.format_exc()})
                print(f"{seed} worker failed: {exc}", file=sys.stderr, flush=True)
        if failures:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
