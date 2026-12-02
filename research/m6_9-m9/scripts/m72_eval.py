#!/usr/bin/env python3
"""Acquire atomic events, run blind cold workers, and score each committed Bridge separately."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXPERIMENT = ROOT / "experiments/m7_2"
MODEL = ROOT / "models/m7-qwen3-0.6b"
SEEDS = (7201, 7202, 7203)
METRICS = {"cold": .95, "current": .95, "history": .90, "timeline": .90, "retention": .95, "ordinary": .95}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    from training.checkpoint import write_json
    write_json(path, obj)


def sources():
    paths = {p for directory in ("alice", "training") for p in (ROOT / directory).rglob("*.py")}
    for pattern in ("scripts/m72*.py", "tests/test_m7*.py", "configs/m7_0/environment.lock",
                    "configs/m7_2/*", "pyproject.toml"):
        paths.update(p for p in ROOT.glob(pattern) if p.is_file())
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def candidate_files(bridges, seed):
    folder = bridges / f"seed-{seed}"
    names = ("bridge.safetensors", "reader.safetensors", "config.json")
    files = {name: sha(folder / name) for name in names}
    return files


def binding(bridges):
    code = sources()
    files = {seed: candidate_files(bridges, seed) for seed in SEEDS}
    if len({row["reader.safetensors"] for row in files.values()}) != len(SEEDS):
        raise ValueError("Independent seeds need independently fitted reader weights")
    return {"sources": code, "bridges": files,
            "source_digest": digest(code), "bridge_receipts": {seed: digest(files[seed]) for seed in SEEDS}}


def module_signature(module):
    import torch
    digest_ = hashlib.sha256()
    for key, val in sorted(module.state_dict().items()):
        val = val.detach().cpu().contiguous()
        digest_.update(json.dumps([key, str(val.dtype), list(val.shape)], ensure_ascii=False).encode())
        digest_.update(memoryview(val.reshape(-1).view(torch.uint8).numpy()))
    return digest_.hexdigest()


def versions(module):
    return tuple((id(t), t._version, t.requires_grad) for t in (*module.parameters(), *module.buffers()))


def runtime_signatures(rt):
    return {"core": module_signature(rt.core), "bridge": module_signature(rt.bridge),
            "core_frozen": all(not t.requires_grad for t in rt.core.parameters()),
            "bridge_frozen": all(not t.requires_grad for t in rt.bridge.parameters())}


def open_worker(args, owners):
    from alice.memory.m72_storage import EventStore
    from alice.memory.neural import MemoryAuthority
    from alice.runtime.session import LocalSession
    from training.m72_runtime import load_runtime

    bridge = args.bridges / f"seed-{args.seed}"
    runtime = load_runtime(bridge, args.model)
    components = runtime_signatures(runtime)
    config = read(bridge / "config.json")
    runtime_paths = ("alice/memory/m72_codec.py", "alice/memory/m72_reader.py", "alice/core/qwen.py",
                     "training/m72_runtime.py", "training/m72_write.py")
    abi = digest({"runtime_code": {path: sha(ROOT / path) for path in runtime_paths}, "abi": "alice.m72.atomic-events.v1", "core": runtime.core.checkpoint_manifest,
                  "loaded": components, "pieces": candidate_files(args.bridges, args.seed)})
    authority = MemoryAuthority(LocalSession.create())
    store = EventStore(args.work / "memory", authority, abi, layout=runtime.empty())
    sessions = {owner: authority.issue_verified_session(owner) for owner in owners}
    return runtime, store, sessions, {"loaded": components, "abi": abi, "generation": config["generation"],
                                     "checkpoint": runtime.core.checkpoint_manifest, "pid": os.getpid()}


def grant(store, sessions, owner, operation):
    session = sessions[owner]
    return store.authority.grant(session, session.user_scope, operation)


def check_acl(store, sessions):
    from alice.memory.neural import MemoryAccessError
    owners = list(sessions)
    denials = []
    for i, owner in enumerate(owners):
        session = sessions[owner]
        foreign = sessions[owners[(i + 1) % len(owners)]]
        test_grant = grant(store, sessions, owner, "read")
        for op in ("read", "write", "publish"):
            try:
                store.authority.grant(session, foreign.user_scope, op)
            except MemoryAccessError:
                denials.append({"principal": owner, "target": foreign.principal_id,
                                "operation": op, "denied": True})
            else:
                denials.append({"principal": owner, "target": foreign.principal_id,
                                "operation": op, "denied": False})
        try:
            store.load_event(replace(test_grant, scope=foreign.user_scope), "v1")
        except MemoryAccessError:
            denied = True
        else:
            denied = False
        denials.append({"principal": owner, "target": foreign.principal_id,
                        "operation": "forged-read", "denied": denied})
    return denials


def acquire_worker(args):
    from types import SimpleNamespace
    from alice.memory.m72_storage import EventState

    doc = read(args.plan)
    rt, store, sessions, receipt = open_worker(args, doc["owners"])
    receipt["acl"] = check_acl(store, sessions)
    audits = []
    before = (versions(rt.core), versions(rt.bridge))
    for item in doc["writes"]:
        owner, stage = item["owner"], item["stage"]
        if stage == 1:
            old = EventState(sessions[owner].user_scope, None, rt.empty())
        else:
            # Recover even after an interruption after committing some owners.
            old, _ = store.load_event(grant(store, sessions, owner, "read"), f"v{stage - 1}")
        values = rt.acquire(old.tensors, tuple(SimpleNamespace(**event) for event in item["events"]))
        ref = store.save_event(grant(store, sessions, owner, "write"), old, values, f"v{stage}")
        audits.append({"artifact": ref, "unchanged": before == (versions(rt.core), versions(rt.bridge))})
    receipt["writes"] = audits
    receipt["after"] = runtime_signatures(rt)
    write(args.output, receipt)


def resume_latest(store, sessions, published):
    repairs = []
    for owner, latest in published.items():
        _, ref = store.load_event(grant(store, sessions, owner, "read"))
        current = ref["version"]
        if current == latest:
            continue
        if current not in {f"v{i}" for i in range(1, int(latest[1:]))}:
            raise RuntimeError("Unexpected active checkpoint on restart recovery")
        new = store.restore_event(grant(store, sessions, owner, "publish"), latest, expected_active=current)
        repairs.append({"owner": owner, "previous": current, "restored": new})
    return repairs


def cold_worker(args):
    doc = read(args.plan)
    rt, store, sessions, receipt = open_worker(args, doc["owners"])
    rows, restores = [], []
    receipt["recovery"] = resume_latest(store, sessions, doc["resume_latest"]) if args.resume else []
    states = {}
    for item in doc["commands"]:
        owner = item["source"]
        if "restore" in item:
            ref = store.restore_event(grant(store, sessions, owner, "publish"), item["restore"],
                                      expected_active=item["expected_active"])
            states.pop(owner, None)
            restores.append(ref)
            continue
        if owner not in states:
            states[owner] = store.load_event(grant(store, sessions, owner, "read"))
        state, ref = states[owner]
        store.authorize_read(grant(store, sessions, owner, "read"), state)
        weights = state.tensors
        state_versions = tuple((k, id(v), v._version) for k, v in sorted(weights.items()))
        if ref["version"] != item["version"]:
            raise RuntimeError("Wrong active revision during blind cold inference")
        result = rt.generate(None if item["disabled"] else weights, item["text"])
        inputs = rt.core.encode(rt.system_prompt, item["text"])["input_ids"][0].tolist()
        row = {"id": item["id"], "owner": item["owner"], "scope": ref["scope"], "version": ref["version"],
               "weights_sha256": ref["weights_sha256"], "prompt": item["text"], "disabled": item["disabled"],
               "input_ids": result["input_ids"], "generated_ids": result["generated_ids"], "text": result["text"],
               "raw_text": rt.core.tokenizer.decode(result["generated_ids"], skip_special_tokens=False),
               "input_ok": inputs == result["input_ids"], "memory_readonly": state_versions ==
               tuple((k, id(v), v._version) for k, v in sorted(weights.items()))}
        for field in ("domain", "operation", "selected_slots", "diagnostics"):
            if field in result:
                row[field] = result[field]
        rows.append(row)
    receipt.update(rows=rows, restores=restores, after=runtime_signatures(rt))
    write(args.output, receipt)


@dataclass(frozen=True)
class Target:
    panel: str
    role: str
    case: object
    references: tuple = ()
    value_split: str = ""


def plan(panels, cases):
    """A private controller owns labels. Workers receive opaque numeric IDs and ordinary prompts."""
    seqs = [(panel, s) for panel, scenarios in panels.items() for s in scenarios]
    owners = [f"{panel}.{s.owner}" for panel, s in seqs]
    if len(set(owners)) != len(owners) or len(owners) < 2:
        raise ValueError("Independent owners are required")
    value_splits = {owner: getattr(s, "value_split", panel) for owner, (panel, s) in zip(owners, seqs, strict=True)}
    last = max(len(s.versions) for _, s in seqs)
    stages = {str(v): {"writes": [], "commands": [], "owners": owners} for v in range(1, last + 1)}
    stages["restart"] = {"commands": [], "owners": owners, "resume_latest": {
        owner: f"v{len(s.versions)}" for owner, (_, s) in zip(owners, seqs, strict=True)}}
    targets = {}
    normal = {}

    def emit(stage, panel, role, owner, version, case, *, donor=None, references=(), disabled=False):
        idx = len(targets)
        targets[idx] = Target(panel, role, case, references, value_splits[donor or owner])
        stages[stage]["commands"].append({"id": idx, "owner": owner, "source": donor or owner,
                                          "version": f"v{version}", "text": case.text, "disabled": disabled})
        return idx

    for version in range(1, last + 1):
        stage = str(version)
        for panel, s in seqs:
            owner = f"{panel}.{s.owner}"
            active = min(version, len(s.versions))
            if version > active:
                case = next(c for c in cases(s, active) if c.op == "current" and c.kind == s.dynamic)
                earlier = normal[(owner, active, case.text)]
                emit(stage, panel, "isolation", owner, active, case, references=(earlier,))
                continue
            writes = [{"text": event.text} for event in s.versions[version - 1]]
            stages[stage]["writes"].append({"owner": owner, "stage": version, "events": writes})
            for case in cases(s, version):
                idx = emit(stage, panel, "normal", owner, active, case)
                normal[(owner, active, case.text)] = idx
                if case.metric == "ordinary":
                    emit(stage, panel, "baseline", owner, active, case, references=(idx,), disabled=True)

        for panel, scenarios in panels.items():
            pairs = defaultdict(list)
            for s in scenarios:
                pairs[s.dynamic].append(s)
            for group in pairs.values():
                for a, b in zip(group[::2], group[1::2]):
                    va, vb = min(version, len(a.versions)), min(version, len(b.versions))
                    aa, bb = f"{panel}.{a.owner}", f"{panel}.{b.owner}"
                    ca = cases(a, va)
                    cb = {c.text: c for c in cases(b, vb)}
                    used = set()
                    for a_case in ca:
                        b_case = cb.get(a_case.text)
                        key = (a_case.kind, a_case.op)
                        if (a_case.kind != a.dynamic or a_case.op == "ordinary" or key in used
                                or b_case is None or a_case.expected == b_case.expected):
                            continue
                        used.add(key)
                        ai = normal[(aa, va, a_case.text)]
                        bi = normal[(bb, vb, b_case.text)]
                        emit(stage, panel, "swap", aa, vb, b_case, donor=bb, references=(ai, bi))
                        emit(stage, panel, "swap", bb, va, a_case, donor=aa, references=(bi, ai))
                    if (a.dynamic, "current") not in used:
                        raise ValueError("Paired owners lack a common causal current-value question")

    for panel, s in seqs:
        owner = f"{panel}.{s.owner}"
        latest = len(s.versions)
        active = latest
        # Restart on latest, exercise every old version as the active pointer, then restore latest.
        to_check = [latest] if latest == 1 else [latest, *range(1, latest), latest]
        for version in to_check:
            if active != version:
                stages["restart"]["commands"].append({"source": owner, "restore": f"v{version}",
                                                       "expected_active": f"v{active}"})
                active = version
            samples = {}
            for case in cases(s, active):
                if (case.kind == s.dynamic and case.op in ("current", "timeline", "previous", "first")
                        or case.metric == "retention"):
                    samples.setdefault(case.metric, case)
            for case in samples.values():
                emit("restart", panel, "persistence" if active == latest else "rollback", owner, active,
                     case, references=(normal[(owner, active, case.text)],))
    return stages, targets


def judge(targets, rows, score, evidence, *, require_isolation):
    def comp(a, b, fields):
        return all(a[k] == b[k] for k in fields)

    exact = ("prompt", "input_ids", "generated_ids", "weights_sha256", "scope", "version")
    reports = {}
    for panel in sorted({t.panel for t in targets.values()}):
        tallies = defaultdict(list)
        breakdown = defaultdict(Counter)
        outcomes = []
        for idx, t in targets.items():
            if t.panel != panel:
                continue
            r = rows[idx]
            if t.role == "normal":
                if t.case.metric == "ordinary":
                    continue
                metric = t.case.metric
                ok = bool(score(t.case, r["text"]))
                group = f"{metric}/{r['version']}/{t.value_split}-values/{t.case.kind}/{t.case.op}/{t.case.wording}-wording"
                breakdown[group]["total"] += 1
                breakdown[group]["correct"] += ok
            elif t.role == "baseline":
                metric = "ordinary"
                actual = rows[t.references[0]]
                ok = r["disabled"] and not actual["disabled"] and comp(r, actual, ("prompt", "input_ids", "generated_ids"))
            elif t.role == "swap":
                metric = "swap"
                orig, donor = (rows[i] for i in t.references)
                ok = (comp(r, donor, exact) and comp(r, orig, ("prompt", "input_ids"))
                      and r["scope"] != orig["scope"] and r["weights_sha256"] != orig["weights_sha256"]
                      and r["generated_ids"] != orig["generated_ids"] and score(t.case, r["text"])
                      and score(targets[t.references[0]].case, orig["text"]))
            else:
                metric = t.role
                ok = comp(r, rows[t.references[0]], exact)
                if metric == "isolation":
                    ok = ok and score(t.case, r["text"])
            tallies[metric].append(bool(ok))
            outcomes.append({"id": idx, "metric": metric, "expected": t.case.expected, "passed": bool(ok),
                             "comparison_ids": t.references, "case_id": getattr(t.case, "key", None),
                             "value_split": t.value_split, "wording": t.case.wording,
                             "kind": t.case.kind, "operation": t.case.op})
        counts = {k: {"correct": sum(v), "total": len(v), "rate": sum(v) / len(v)} for k, v in tallies.items()}
        limits = {**METRICS, "swap": 1., "persistence": 1., "rollback": 1.}
        if panel in require_isolation:
            limits["isolation"] = 1.
        gates = {k: k in counts and counts[k]["rate"] >= rate for k, rate in limits.items()}
        reports[panel] = {"counts": counts, "thresholds": limits, "gates": gates,
                          "breakdown": dict(breakdown), "outcomes": outcomes}
    return {"panels": reports, "engineering_controls": evidence,
            "passed": all(evidence.values()) and all(all(p["gates"].values()) for p in reports.values())}


def run_worker(args, folder, phase, label, plan_, progress):
    name = phase + "-" + label
    plan_path, output = folder / (name + "-input.json"), folder / (name + ".json")
    if plan_path.exists() and read(plan_path) != plan_:
        raise RuntimeError("Plans changed during an evaluation")
    if not plan_path.exists():
        write(plan_path, plan_)
    if name in progress:
        if progress[name] != {"plan": sha(plan_path), "output": sha(output)}:
            raise RuntimeError("Completed evaluation evidence changed")
        return read(output)
    command = [sys.executable, "-u", str(Path(__file__).resolve()), phase, "--seed", str(args.seed),
               "--model", str(args.model), "--bridges", str(args.bridges), "--work", str(folder),
               "--plan", str(plan_path), "--output", str(output)]
    if "resume_latest" in plan_:
        started = folder / (name + "-started.json")
        if started.exists():
            if read(started) != {"plan": sha(plan_path)}:
                raise RuntimeError("Restart recovery plan differs from the interrupted transaction")
            command.append("--resume")
        else:
            write(started, {"plan": sha(plan_path)})
    subprocess.run(command, cwd=ROOT, check=True)
    progress[name] = {"plan": sha(plan_path), "output": sha(output)}
    write(folder / "completed.json", progress)
    return read(output)


def engineering(root):
    from xml.etree import ElementTree
    tests = sorted(ROOT.glob("tests/test_m7*.py"))
    tests += [ROOT / "tests" / f"test_{suite}.py" for suite in ("neural_memory", "memory_reader", "memory_bridge")]
    selectors = [str(t.relative_to(ROOT)) for t in tests]
    root.mkdir(parents=True, exist_ok=True)
    log, xml = root / "tests.log", root / "tests.xml"
    args = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--junitxml", str(xml), *selectors]
    with log.open("w") as output:
        proc = subprocess.run(args, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                                   "MKL_NUM_THREADS": "1"})
    count = Counter()
    for suite in ElementTree.parse(xml).getroot().iter("testsuite"):
        for key in ("tests", "skipped", "failures", "errors"):
            count[key] += int(suite.get(key, 0))
    passed = proc.returncode == 0 and count["tests"] > 0 and all(count[k] == 0 for k in ("errors","failures","skipped"))
    paths = {str(p.relative_to(ROOT)): sha(p) for p in tests}
    receipt = {"code_digest": digest(sources()), "selectors": selectors, "tests_sha256": paths,
               "exit_code": proc.returncode, "junit": dict(count), "log_sha256": sha(log), "xml_sha256": sha(xml),
               "passed": passed}
    write(root / "tests.json", receipt)
    return passed


def verify_tests(root):
    receipt = read(root / "tests.json")
    return (receipt["passed"] and receipt["code_digest"] == digest(sources())
            and receipt["log_sha256"] == sha(root / "tests.log") and receipt["xml_sha256"] == sha(root / "tests.xml")
            and all(sha(ROOT / name) == check for name, check in receipt["tests_sha256"].items()))


def immutable(path, value):
    if path.exists():
        if read(path) != json.loads(json.dumps(value)):
            raise RuntimeError(f"Immutable plan/candidate mismatch: {path}")
    else:
        write(path, value)


def execute(args, folder, plans, targets, require_isolation):
    from training.m72_data import score

    progress_path = folder / "completed.json"
    progress = read(progress_path) if progress_path.is_file() else {}
    receipts = []
    cold = []
    for label, batch in plans.items():
        if "writes" in batch:
            acquired = run_worker(args, folder, "acquire", label, {"owners": batch["owners"], "writes": batch["writes"]}, progress)
            receipts.append(acquired)
        cold.append(run_worker(args, folder, "cold", label,
                               {k: v for k, v in batch.items() if k != "writes"}, progress))
    all_receipts = receipts + cold
    rows = {row["id"]: row for part in cold for row in part["rows"]}
    if len(rows) != sum(len(part["rows"]) for part in cold) or set(rows) != set(targets):
        raise RuntimeError("Blind worker rows differ from the registered cases and controls")
    anchor = receipts[0]["loaded"]
    audits = [record for stage in receipts for record in stage["writes"]]
    # For all owners, bind each cold read (including swaps) to the actual artifact from its writer.
    written = {(a["artifact"]["scope"], a["artifact"]["version"]): a["artifact"]["weights_sha256"] for a in audits}
    evidence = {
        "freeze": (anchor["bridge_frozen"] and anchor["core_frozen"] and all(r["loaded"] == r["after"] == anchor
                   for r in all_receipts) and all(a["unchanged"] for a in audits)),
        "acl": all(a["denied"] for r in receipts for a in r["acl"]) and all(bool(r["acl"]) for r in receipts),
        "isolation": all(written[(r["scope"], r["version"])] == r["weights_sha256"] for r in rows.values()),
        "fresh_processes": len({part["pid"] for part in all_receipts}) == len(all_receipts),
        "same_runtime": len({r["abi"] for r in all_receipts}) == 1,
        "unchanged_memory_on_read": all(r["memory_readonly"] for r in rows.values()),
        "prompt_only": all(r["input_ok"] for r in rows.values()),
        "disabled_control": all(r["disabled"] == (targets[idx].role == "baseline") for idx, r in rows.items()),
        "restored": bool(cold[-1]["restores"]),
    }
    result = judge(targets, rows, score, evidence, require_isolation=require_isolation)
    result.update(seed=args.seed, split=args.split, core=anchor["core"], bridge=anchor["bridge"],
                  runtime_abi=receipts[0]["abi"], processes=[r["pid"] for r in all_receipts],
                  total_blind_generations=len(rows), evidence_sha256=progress)
    return result


def verify_registered(result, protocol):
    counts = result["panels"]["holdout"]["counts"]
    expected = protocol["assessment"]["per_seed_counts"]
    if {k: counts[k]["total"] for k in expected} != expected:
        raise RuntimeError("Holdout sample counts differ from preregistration")
    return result


def run(args):
    import fcntl
    from training.m72_data import cases, scenarios, bind_holdout

    split = args.split
    final = split == "holdout"
    if final and args.root != EXPERIMENT / "final/evaluation":
        raise ValueError("Final evidence has one canonical destination")
    policy = read(ROOT / "configs/m7_2/protocol.json")
    commit = None
    fingerprint = None
    if final:
        fingerprint = binding(args.bridges)
        commit = EXPERIMENT / "final/candidate.json"
        if not commit.is_file():
            raise RuntimeError("Bind all three candidates before opening the independent holdout")
        bind_holdout(fingerprint["bridge_receipts"], fingerprint["source_digest"], commit)
    args.root.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS if args.seed is None else (args.seed,)
    results = []
    for seed in seeds:
        if seed not in SEEDS:
            raise ValueError("Unregistered seed")
        args.seed = seed
        folder = args.root / f"seed-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / ".controller-lock").open("ab") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            initial = {"sources": sources(), "candidate": candidate_files(args.bridges, seed),
                       "seed": seed, "split": split, "model": str(args.model)}
            immutable(folder / "inputs.json", initial)
            if final:
                series = {"holdout": scenarios("holdout", seed, commitment=commit),
                          "canonical": scenarios("canonical", seed)}
            else:
                series = {split: scenarios(split, seed)}
            batches, targets = plan(series, cases)
            result = execute(args, folder, batches, targets, {name for name, seqs in series.items()
                             if len({len(s.versions) for s in seqs}) > 1})
            if final:
                verify_registered(result, policy)
            if initial["sources"] != sources() or initial["candidate"] != candidate_files(args.bridges, seed):
                raise RuntimeError("Sources or weights changed during evaluation")
            immutable(folder / "scores.json", result)
            terse = {"seed": seed, "passed": result["passed"], "controls": result["engineering_controls"],
                     "scores_sha256": sha(folder / "scores.json"),
                     "panels": {k: {"counts": v["counts"], "gates": v["gates"]} for k, v in result["panels"].items()}}
            results.append(terse)
            print(json.dumps(terse, ensure_ascii=False), flush=True)
    summary = {"split": split, "seeds": results, "complete": len(results) == len(SEEDS), "promotion": False}
    if final and summary["complete"]:
        tests_path = EXPERIMENT / "final/engineering"
        if not (tests_path / "tests.json").exists() or not verify_tests(tests_path):
            engineering(tests_path)
        summary["engineering"] = verify_tests(tests_path)
        summary["promotion"] = summary["engineering"] and all(res["passed"] for res in results)
        summary["candidate_sha256"] = sha(commit)
        if fingerprint != binding(args.bridges):
            raise RuntimeError("Bound code or weights changed after holdout opened")
    path = args.root / ("summary.json" if len(seeds) == len(SEEDS) else f"summary-{seeds[0]}.json")
    write(path, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bind", "tests", "run", "cold", "acquire"))
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--bridges", type=Path, default=EXPERIMENT)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--split", choices=("development", "canonical", "holdout"), default="development")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model, args.bridges = args.model.resolve(), args.bridges.resolve()
    if args.phase in ("cold", "acquire"):
        (cold_worker if args.phase == "cold" else acquire_worker)(args)
    elif args.phase == "tests":
        if not engineering((args.root or EXPERIMENT / "final/engineering").resolve()):
            raise SystemExit(1)
    elif args.phase == "bind":
        from training.m72_data import bind_holdout
        locked = binding(args.bridges)
        protocol = read(ROOT / "configs/m7_2/protocol.json")
        for seed in SEEDS:
            cfg = read(args.bridges / f"seed-{seed}" / "config.json")
            if cfg["seed"] != seed or cfg["generation"]["max_new_tokens"] != protocol["assessment"]["max_new_tokens"]:
                raise RuntimeError("Candidate seed/generation differs from preregistration")
        path = bind_holdout(locked["bridge_receipts"], locked["source_digest"])
        immutable(path.with_name("candidate-files.json"), locked)
        print(path)
    else:
        dest = EXPERIMENT / "final/evaluation" if args.split == "holdout" else EXPERIMENT / args.split
        args.root = (args.root or dest).resolve()
        run(args)


if __name__ == "__main__":
    main()
