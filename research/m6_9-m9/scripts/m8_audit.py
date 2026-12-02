"""Reconstruct the M8 lifecycle qualification from registered inputs, tensors and raw tokens on CPU."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import hmac
import json
import os
from pathlib import Path

from safetensors import safe_open
from transformers import AutoTokenizer

from training.m8_panel import DOMAINS, panel, probes, writes


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/m8"
PROMOTED = ROOT / "experiments/m7_4/workspace/experiments/m7_2"
SEEDS = (7201, 7202, 7203)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def signed(path, key):
    check(not path.is_symlink() and path.stat().st_uid == os.getuid(), f"foreign file {path}")
    fields = read(path)
    sig = fields.pop("signature")
    check(hmac.compare_digest(sig, hmac.new(key, canonical(fields), hashlib.sha256).hexdigest()),
          f"invalid signature {path}")
    return fields


def bound(path, base):
    result = (base / path).resolve()
    check(result.is_relative_to(base.resolve()), "evidence path outside run")
    return result


class Tokens:
    def __init__(self, seed):
        model = ROOT / "models/m7-qwen3-0.6b"
        config = read(PROMOTED / "candidates" / f"seed-{seed}" / "config.json")
        self.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
        self.system = config["system_prompt"]
        self.eos = self.tokenizer.eos_token_id
        self.newline = self.tokenizer.encode("\n", add_special_tokens=False)

    def inputs(self, question):
        text = self.tokenizer.apply_chat_template(
            [{"role": "system", "content": self.system}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return self.tokenizer.encode(text, add_special_tokens=False)

    def outputs(self, values):
        result = []
        for index, value in enumerate(values):
            if index:
                result.extend(self.newline)
            result.extend(self.tokenizer.encode(value, add_special_tokens=False))
        return result + [self.eos]


def verify_plan(planned, expected):
    check(planned == expected, "blind plan differs from registered panel allocation")
    fields = {"question", "id", "owner", "source"}
    check(all(set(row) == fields for row in planned), "answers or routes in blind request")
    check(len({row["id"] for row in planned}) == len(planned), "duplicate request ID")


def verify_raw(tokens, row, request):
    check(all(row[k] == v for k, v in request.items()), "output/request pairing mismatch")
    check(row["input_ids"] == tokens.inputs(request["question"]), "unclean input IDs")
    ids = row["generated_ids"]
    check(type(ids) is list and 0 < len(ids) <= 64 and all(type(t) is int for t in ids),
          "invalid free-generation sequence")
    for key, skip in (("text", True), ("raw_text", False)):
        check(row[key] == tokens.tokenizer.decode(ids, skip_special_tokens=skip), f"incorrect decoded {key}")


def score_reads(tokens, rows, expected, keys, *, restored=None):
    verify_plan([{k: row[k] for k in ("question", "id", "owner", "source")} for row in rows], expected)
    ordinary = {}
    for row in rows:
        info = keys[row["id"]]
        if row["source"] == "off":
            ordinary[info["pair"]] = row["generated_ids"]
    totals, correct, errors = Counter(), Counter(), []
    for row, request in zip(rows, expected, strict=True):
        verify_raw(tokens, row, request)
        info = keys[row["id"]]
        target = (tokens.outputs(info["values"]) if "values" in info else ordinary[info["pair"]])
        if restored is not None:
            prior = restored[row["owner"], row["question"]]
            check(prior["weights_sha256"] == row["weights_sha256"] and prior["version"] == row["version"]
                  and prior["input_ids"] == row["input_ids"], "wrong pre-update checkpoint or prompt")
            if info["public"]:
                check(prior["generated_ids"] == target, "incorrect original public A/B")
            target = prior["generated_ids"]
        passed = row["generated_ids"] == target
        for metric in info["metrics"]:
            totals[metric] += 1
            correct[metric] += passed
        if not passed:
            errors.append(dict(id=row["id"], owner=row["owner"], question=row["question"],
                               metrics=info["metrics"], expected_ids=target, generated_ids=row["generated_ids"]))
    return totals, correct, errors


def check_isolation(tokens, rows, keys, owner_pairs):
    # Each pair must switch answers on an identical present-tense question.
    # Check independently in both directions for the changed field of this pair.
    n = 0
    for left, right, field in owner_pairs:
        candidates = defaultdict(dict)
        for row in rows:
            info = keys[row["id"]]
            if (row["owner"] in (left, right) and info.get("kind") == field
                    and info["op"] == "current" and row["source"] in ("mem", "fast")):
                candidates[row["question"]][row["owner"]] = row
        successes = 0
        for questions in candidates.values():
            if set(questions) != {left, right}:
                continue
            a, b = questions[left], questions[right]
            check(a["input_ids"] == b["input_ids"], "owner entered model input")
            target_a = tokens.outputs(keys[a["id"]]["values"])
            target_b = tokens.outputs(keys[b["id"]]["values"])
            check(target_a != target_b, "non-discriminating owner control")
            successes += a["generated_ids"] == target_a and b["generated_ids"] == target_b
        check(successes > 0, f"no successful bidirectional owner switch: {left}, {right}, {field}")
        n += successes
    return n


def check_bank(path, width, domains, *, expected_hash=None):
    if expected_hash is not None:
        check(sha(path) == expected_hash, f"tensor file hash differs {path}")
    shapes = {"weights": (len(domains), 64, width), "boundary": (len(domains), 64),
              "domains": (len(domains),)}
    with safe_open(path, framework="np") as f:
        check(set(f.keys()) == set(shapes), "tensor inventory differs")
        for name, shape in shapes.items():
            t = f.get_tensor(name)
            check(t.shape == shape and str(t.dtype) == ("int64" if name == "domains" else "float32"),
                  f"unexpected tensor layout {path} {name}")
            if name == "domains":
                check(t.tolist() == [DOMAINS.index(d) for d in domains], "wrong stored fields or order")
            else:
                import numpy as np
                check(np.isfinite(t).all(), "nonfinite weight")


def baseline(seed, signatures, abi):
    lock = read(CONFIG / "m74_baseline.json")
    base = ROOT / "experiments/m8/baseline"
    summary = read(base / "summary.json")
    check(summary["promotion"] and summary["baseline_sha256"] == sha(CONFIG / "m74_baseline.json")
          and summary["evidence_sha256"] == lock["evidence_sha256"]
          and summary["junit"] == dict(tests=107, failures=0, errors=0, skipped=0)
          and summary["raw_rows_recounted"] == 996 and summary["acl_denials"] == 216,
          "M7.4 frozen regression failed")
    for name, wanted in summary["files_sha256"].items():
        check(sha(bound(name, base)) == wanted, "M7.4 regression evidence mismatch")
    replay = ROOT / "experiments/m8/m74-replay"
    result = read(replay / f"seed-{seed}-summary.json")
    path = replay / f"seed-{seed}.jsonl"
    check(result["raw_sha256"] == sha(path) and result["frozen"] == signatures and result["passed"]
          and result["m8_abi"] == abi and result["script_sha256"] == sha(ROOT / "scripts/m8_m74_replay.py"), "regression replay mismatch")
    raw = [json.loads(line) for line in path.read_bytes().splitlines()]
    original = PROMOTED / "final/evaluation" / f"seed-{seed}"
    expected = {}
    for phase in ("cold-1", "cold-2", "cold-3", "cold-restart"):
        for item in read(original / f"{phase}.json")["rows"]:
            expected[phase, item["id"]] = item
    check(len(raw) == len(expected) == result["identical"] and
          set(expected) == {(r["phase"], r["id"]) for r in raw}, "regression replay coverage")
    for r in raw:
        item = expected[r["phase"], r["id"]]
        for key in ("input_ids", "generated_ids", "domain", "operation", "selected_slots", "scope",
                    "version", "weights_sha256", "disabled"):
            check(r[key] == item[key], f"M7.4 regression row {r['id']} differs at {key}")
    return len(raw)


def status(version=None, weights=None, pending=0, seen=0, revision=0):
    return dict(version=version, weights_sha256=weights, pending=pending, seen=seen, fast_revision=revision)


class SeedAudit:
    def __init__(self, run, protocol, inventory, nonce, seed):
        self.seed, self.nonce, self.protocol, self.inv = seed, nonce, protocol, inventory
        self.base = run / f"seed-{seed}"
        self.memory = self.base / "memory"
        self.key = (self.memory / ".controller.key").read_bytes()
        self.owners = panel(inventory, protocol, nonce, seed)
        self.status = {owner: status() for owner in self.owners}
        self.first, self.events, self.first_rows = {}, defaultdict(list), {}
        self.pids, self.sessions = set(), set()
        self.totals, self.correct, self.errors = Counter(), Counter(), []
        self.checked, self.fast_hashes = Counter(), {}
        self.signatures = read(PROMOTED / "final/evaluation" / f"seed-{seed}/acquire-1.json")["loaded"]
        self.generation = read(PROMOTED / "candidates" / f"seed-{seed}/config.json")["generation"]
        self.tokens = Tokens(seed)
        self.abi = None

    def partition(self, owner):
        return self.memory / digest(("user/" + owner).encode())

    def phase(self, label, action, jobs, *, crash=False):
        path = self.base / f"{label}.input.json"
        plan, receipt = read(path), read(self.base / f"{label}.json")
        check(plan["action"] == action and plan["jobs"] == jobs, f"{label} allocation mismatch")
        exit_receipt = read(self.base / f"{label}.exit.json")
        check(sha(self.base / f"{label}.json") == exit_receipt["output_sha256"], f"{label} damaged output")
        rc = exit_receipt["returncode"]
        check(rc == (-9 if crash else 0), f"unexpected {label} exit {rc}")
        names = sorted({j["owner"] for j in jobs} if action == "read" else jobs)
        check(set(receipt["session_ids"]) == set(names), f"{label} missing owner sessions")
        sessions = list(receipt["session_ids"].values())
        check(len(set(sessions)) == len(sessions) and self.sessions.isdisjoint(sessions)
              and receipt["pid"] not in self.pids, f"{label} reused a session/process")
        self.pids.add(receipt["pid"])
        self.sessions.update(sessions)
        self.abi = self.abi or receipt["abi"]
        check(receipt["abi"] == self.abi and receipt["signatures"] == self.signatures
              and receipt["generation"] == self.generation and receipt["input_sha256"] == sha(path),
              f"{label} input or model binding")
        if action != "read" and not crash:
            check(receipt["after_signatures"] == self.signatures, f"{label} mutated Core or Bridge")
        expected_acl = [(name, names[(idx + 1) % len(names)], op)
                        for idx, name in enumerate(names) if len(names) > 1
                        for op in ("read", "write", "publish", "authorize_read")]
        actual = [(a["owner"], a["target"], a["op"]) for a in receipt["acl"] if a["denied"] is True]
        check(sorted(expected_acl) == sorted(actual) and len(actual) == len(receipt["acl"]), f"{label} ACL")
        self.checked["acl_denials"] += len(actual)
        return receipt

    def acquire(self, epoch, jobs):
        receipt = self.phase(f"acquire-{epoch}", "acquire", jobs)
        for owner, submitted in jobs.items():
            row = receipt["owners"][owner]
            before = self.status[owner].copy()
            check(row["before"] == before, "acquisition parent")
            check(len(row["receipts"]) == len(row["replays"]) == len(submitted), "duplicate coverage")
            for event, ack in zip(submitted, row["receipts"]):
                before.update(pending=before["pending"] + 1, seen=before["seen"] + 1,
                              fast_revision=before["fast_revision"] + 1)
                check(ack == dict(before, idempotent=False), "acquisition acknowledgement")
                identity = digest(event["event_id"].encode())
                archive = self.partition(owner) / "episodes" / f"{identity}.json"
                item = signed(archive, self.key)
                check(item == dict(scope="user/" + owner, event_id=event["event_id"],
                                   key_id=digest(event["observation"].encode()), principal_id=owner,
                                   source_id=event["event_id"], origin="synthetic_verified",
                                   training_scope="owner_only", observation=event["observation"]), "episode provenance")
                self.events[owner].append(identity)
            check(row["after"] == before and all(r == dict(before, idempotent=True) for r in row["replays"]),
                  "pre-commit replay changed state")
            self.checked["replays_before_commit"] += len(submitted)
            self.status[owner] = before
            snapshot = bound(row["snapshot"], self.base)
            domains = [k for k, _ in self.owners[owner][1][epoch - 1]]
            check_bank(snapshot, 1024, domains, expected_hash=row["snapshot_sha256"])
            from safetensors.torch import load_file, save
            bank = load_file(str(snapshot))
            for i, e in enumerate(submitted):
                relative = self.partition(owner).name + "/W_fast/" + digest(e["event_id"].encode()) + ".safetensors"
                self.fast_hashes[relative] = digest(save({k: v[i:i+1].contiguous() for k, v in bank.items()}))
            self.checked["fast_events"] += len(domains)

    def commit(self, epoch, jobs):
        receipt = self.phase(f"commit-{epoch}", "commit", jobs)
        for owner, items in jobs.items():
            row = receipt["owners"][owner]
            old, new, ack = self.status[owner], row["after"], row["commit"]
            check(row["before"] == old and row["replays"] == [dict(new, idempotent=True)] * len(items),
                  "commit parent or post-commit replay")
            self.checked["replays_after_commit"] += len(items)
            if not items:
                check(old == new and ack["passed"] and not ack["changed"] and ack["consolidated"] == 0,
                      "idle owner changed")
                continue
            check(old["pending"] == len(items), "missing pending events")
            self.totals["consolidation"] += int(not owner.startswith("public-"))
            if ack["passed"] is not True:
                check(new == old and not ack["changed"], "failed commit lost fast memory")
                self.errors.append({"owner":owner, "epoch":epoch, "failed":"consolidation"})
                continue
            check(ack["changed"] and ack["consolidated"] == len(items), "bad consolidation acknowledgement")
            self.correct["consolidation"] += int(not owner.startswith("public-"))
            path = self.partition(owner) / "W_mem" / new["version"]
            ref = signed(path / "manifest.json", self.key)
            check(ref["parent"] == old["version"] and ref["events"] == self.events[owner]
                  and ref["scope"] == "user/" + owner and ref["abi"] == self.abi and ref["validated"]
                  and ref["owner_uid"] == os.getuid(), "signed version provenance")
            check(ref["version"] == new["version"] == "v-" + digest(canonical([
                ref["scope"], self.abi, ref["parent"], ref["events"], ref["weights_sha256"]])), "version ID")
            check(new == status(ref["version"], ref["weights_sha256"], 0, old["seen"], old["fast_revision"] + 1)
                  and all(ack[k] == v for k,v in new.items()), "invalid committed revision")
            facts = [e for batch in self.owners[owner][1][:epoch] for e in batch]
            check_bank(path / "weights.safetensors", 384, [k for k,_ in facts], expected_hash=new["weights_sha256"])
            if old["version"]:
                from safetensors.numpy import load_file
                import numpy as np
                prior = load_file(self.partition(owner) / "W_mem" / old["version"] / "weights.safetensors")
                candidate = load_file(path / "weights.safetensors")
                check(all(np.array_equal(candidate[k][:len(v)], v) for k,v in prior.items()), "mutated prior matrices")
            evaluation = read(path / "evaluation.json")
            check(sha(path / "evaluation.json") == ref["evidence_sha256"] and evaluation == ack["evaluation"]
                  and evaluation["passed"] and len(evaluation["reads"]) == len(facts), "candidate validation evidence")
            for index, (probe, (domain, value)) in enumerate(zip(evaluation["reads"], facts)):
                verify_raw(self.tokens, probe, {"question": probe["question"]})
                check(probe["expected_ids"] == probe["generated_ids"] == self.tokens.outputs([value])
                      and probe["passed"] and probe["event"] == index + 1 and probe["domain"] == domain
                      and probe["selected_slots"] == [index], "failed pre-publication readback")
            self.checked["validated_versions"] += 1
            self.status[owner] = new
            if epoch == 1:
                self.first[owner] = new

    def reads(self, epoch, stage):
        prompts, keys = probes(self.owners, self.inv, self.nonce, self.seed, epoch, stage)
        label = f"{stage}-{epoch}"
        receipt = self.phase(label, "read", prompts)
        verify_plan(read(self.base / f"{label}.input.json")["jobs"], prompts)
        view = receipt["view"]
        files = set(view["files"])
        check(len(files) == len(view["files"]) and ".controller.key" in files
              and set(view["sha256"]) == files - {".controller.key"} and view["archive_files"] == 0,
              "incomplete blind view")
        allowed = {self.partition(owner).name: owner for owner in self.owners}
        expected_files = {".controller.key"}
        for part, owner in allowed.items():
            state = self.status[owner]
            expected_files.add(part + "/lifecycle.json")
            if state["version"]:
                prefix = f'{part}/W_mem/{state["version"]}/'
                expected_files.update(prefix + f for f in ("weights.safetensors", "manifest.json"))
            pending_ids = self.events[owner][-state["pending"]:] if state["pending"] else ()
            expected_files.update(part + "/W_fast/" + id_ + ".safetensors" for id_ in pending_ids)
        check(files == expected_files, "read view differs from exact authorized active/pending files")
        fast_count = long_count = 0
        for path, actual in view["sha256"].items():
            parts = Path(path).parts
            check(parts and parts[0] in allowed and len(actual) == 64, "unexpected blind filesystem path")
            if parts[1:] == ("lifecycle.json",):
                continue
            if len(parts) == 3 and parts[1] == "W_fast":
                check(stage == "fast" and actual == self.fast_hashes[path], "fast snapshot differs from inference")
                fast_count += 1
                continue
            check(len(parts) == 4 and parts[1] == "W_mem"
                  and parts[-1] in ("manifest.json", "weights.safetensors")
                  and sha(bound(path, self.memory)) == actual, "unexpected material in recall view")
            long_count += parts[-1] == "weights.safetensors"
        check(view["fast_files"] == fast_count == sum(s["pending"] for s in self.status.values())
              and view["mem_files"] == long_count, "incorrect cold/fast read view")
        for row in receipt["rows"]:
            check(all(row[k] == v for k,v in self.status[row["owner"]].items()), "wrong owner revision at read")
        if stage == "cold" and epoch == 1:
            self.first_rows = {(r["owner"], r["question"]):r for r in receipt["rows"] if r["source"] == "mem"}
        totals, correct, errors = score_reads(self.tokens, receipt["rows"], prompts, keys,
                                              restored=self.first_rows if stage == "rollback" else None)
        self.totals.update(totals)
        self.correct.update(correct)
        self.errors.extend(errors)
        paired = [owner for owner in self.owners if not owner.startswith("public-")]
        pairs = [(a,b,self.owners[a][0]) for a,b in zip(paired[::2], paired[1::2])]
        if stage != "fast" or epoch == 1:
            pairs.append(("public-A", "public-B", "preference"))
        self.checked["owner_switches"] += check_isolation(self.tokens, receipt["rows"], keys, pairs)
        self.checked["blind_rows"] += len(receipt["rows"])

    def run(self):
        for epoch in (1, 2, 3):
            jobs = writes(self.owners, epoch)
            self.acquire(epoch, jobs)
            self.reads(epoch, "fast")
            if epoch == 2:
                crash_plan = {"public-B": []}
                crash = self.phase("crash-2", "crash", crash_plan, crash=True)
                check(crash["marker"] == "candidate_staged"
                      and crash["owners"]["public-B"]["before"] == self.status["public-B"], "crash checkpoint")
                self.checked["process_crashes"] += 1
            self.commit(epoch, jobs)
            self.reads(epoch, "cold")
        jobs = {o:s["version"] for o,s in self.first.items()}
        restore = self.phase("restore", "restore", jobs)
        for owner, version in jobs.items():
            row = restore["owners"][owner]
            before = self.status[owner]
            new = {**before, "version":version, "weights_sha256":self.first[owner]["weights_sha256"]}
            check(row["before"] == before and row["after"] == row["restore"] == new, "rollback CAS")
            self.status[owner] = new
            partition = self.partition(owner)
            head = signed(partition / "lifecycle.json", self.key)
            check(head["version"] == version and head["scope"] == "user/" + owner and head["abi"] == self.abi
                  and head["weights_sha256"] == new["weights_sha256"] and not head["pending"] and not head["cleanup"]
                  and set(head["seen"]) == set(self.events[owner])
                  and not list((partition / "W_fast").glob("*.safetensors")), "rollback head/physical cleanup")
        self.reads(1,"rollback")
        self.checked["m74_raw_rows"] = baseline(self.seed, self.signatures, self.abi)
        limits = {**self.protocol["thresholds"], "public":1., "rollback":1.}
        rates = {m: dict(correct=self.correct[m], total=self.totals[m], threshold=t,
                         passed=self.totals[m] > 0 and self.correct[m] >= t*self.totals[m])
                 for m,t in limits.items()}
        return dict(seed=self.seed, metrics=rates, checks=dict(self.checked), errors=self.errors,
                    processes=len(self.pids), sessions=len(self.sessions), signatures=self.signatures,
                    abi=self.abi, passed=all(r["passed"] for r in rates.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", type=Path, help="alternate path for an independent recount")
    args = parser.parse_args()
    run = args.run.resolve()
    reg = read(run / "registration.json")
    required = {"configs/m8/protocol.json", "configs/m8/holdout.json", "configs/m8/m74_baseline.json",
                "training/m8_panel.py", "training/m8_runtime.py", "alice/memory/m8_neural.py",
                "alice/memory/m8_store.py", "scripts/m8_worker.py", "scripts/m8_audit.py"}
    check(required <= set(reg["sources"]), "incomplete source/fixture binding")
    for name, wanted in reg["sources"].items():
        check(sha(bound(name,ROOT)) == wanted, f"registration mismatch: {name}")
    check(reg["baseline"] == read(CONFIG / "m74_baseline.json") and len(bytes.fromhex(reg["nonce"])) == 32
          and digest(bytes.fromhex(reg["nonce"])) == reg["nonce_sha256"], "entropy or baseline differs")
    split = read(ROOT / "experiments/m8/holdout_separation.json")
    check(split["passed"] and split["inventory_sha256"] == sha(CONFIG / "holdout.json"),
          "failed holdout exposure audit")
    protocol, inv = read(CONFIG / "protocol.json"), read(CONFIG / "holdout.json")
    check(tuple(protocol["seeds"]) == SEEDS, "seed coverage")
    result = {"registration_sha256": sha(run / "registration.json"), "seeds": {}}
    for seed in SEEDS:
        try:
            summary = SeedAudit(run, protocol, inv, reg["nonce"], seed).run()
        except (KeyError, ValueError, OSError, IndexError) as exc:
            summary = {"seed":seed, "passed":False, "evidence_error":f"{type(exc).__name__}: {exc}"}
        result["seeds"][str(seed)] = summary
    result["passed"] = all(s["passed"] for s in result["seeds"].values())
    from training.checkpoint import write_json
    write_json(args.output or run / "audit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
