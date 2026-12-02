"""Recount raw M9 CLI dialogues, signed banks, archived episodes and baseline regression receipts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sqlite3
import xml.etree.ElementTree as ET

from scripts.m8_audit import Tokens, signed, verify_raw
from scripts.m8_baseline import ROOT, check, read, sha
from scripts.m9_qualify import CONFIG, REGRESSIONS, SEEDS, allocation, event_id, opaque, queries, registration, regression_digests
from training.checkpoint import write_json


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def unchanged(a, b):
    return all(a[k] == b[k] for k in ("version", "weights_sha256", "pending", "seen", "fast_revision"))


def passed_tests(path, expected):
    root = ET.parse(path).getroot()
    cases = root.findall(".//testcase")
    check(cases and all(len(c.findall("error") + c.findall("skipped") + c.findall("failure")) == 0 for c in cases),
          f"Unsuccessful regression tests in {path}")
    actual = sorted(c.attrib["classname"] + "::" + c.attrib["name"] for c in cases)
    check(actual == expected, f"Incomplete engineering case/parameter coverage: {path}")
    return {c.attrib["name"].split("[")[0] for c in cases}


def regressions(directory, seed, engineering):
    old = read(directory / "m74/summary.json")
    replay_path = directory / f"m74-replay/seed-{seed}-summary.json"
    replay = read(replay_path) if replay_path.is_file() else {}
    package = read(directory / "m8-package.log")
    m8_path = directory / "m8-live/audit.json"
    m8 = read(m8_path)["seeds"][str(seed)] if m8_path.is_file() else {}
    original_m8 = read(ROOT / "experiments/m8/qualification-v1/audit.json")["seeds"][str(seed)]
    owner_path = directory / "m8-live/owner-audit.json"
    owners = read(owner_path)["seeds"][str(seed)] if owner_path.is_file() else {}
    prior_owners = read(ROOT / "experiments/m8/qualification-v1/owner-audit.json")["seeds"][str(seed)]
    tests = passed_tests(directory / "m8-tests.xml", engineering["m8"])
    m9path = directory / "m9-v5-tests.xml"
    cases = passed_tests(m9path, engineering["m9"]) if m9path.is_file() else set()
    return {
        "m74_regression": old["promotion"] and old["registered_seed_checks"][str(seed)]
        and old["raw_rows_recounted"] == 996 and old["junit"]["tests"] == 107 and replay.get("passed") is True
        and replay["rows"] == replay["identical"] == 332 and sha(directory / f"m74-replay/seed-{seed}.jsonl") == replay["raw_sha256"],
        "m8_regression": package["passed"] and package["manifest_sha256"] == sha(ROOT / "experiments/m8/release/manifest.json")
        and m8.get("passed") is True and owners == prior_owners and m8["checks"] == original_m8["checks"]
        and {m: v["total"] for m, v in m8["metrics"].items()} == {m: v["total"] for m,v in original_m8["metrics"].items()}
        and "test_rejected_validation_cannot_publish_or_clear_and_prefix_is_checked" in tests,
        "crash_recovery": "test_sigkill_and_cold_replay_across_executor_and_memory_store" in cases,
        "archive_failure": {"test_archiving_only_after_durable_matching_readback",
                            "test_context_archive_unwritable_retains_source_and_bounds_intake"} <= cases,
        "acl": {"test_foreign_session_and_cold_abi_rejected", "test_scope_and_capacity_derive_from_verified_host"} <= cases,
    }


class Recount:
    def __init__(self, directory, seed, reg, regression_dir):
        self.base = directory / f"seed-{seed}"
        self.seed, self.nonce = seed, reg["nonce"]
        self.abi = read(ROOT / "experiments/m8/qualification-v1/audit.json")["seeds"][str(seed)]["abi"]
        self.tokens = Tokens(seed)
        self.total, self.ok = Counter(), Counter()
        self.gates = defaultdict(list)
        self.errors, self.pids = [], set()
        self.answers = defaultdict(list)
        self.regressions = regressions(regression_dir, seed, reg["engineering_cases"])

    def metric(self, metric, condition, label):
        self.total[metric] += 1
        self.ok[metric] += int(condition)
        if not condition:
            self.errors.append({"metric": metric, "case": label})

    def gate(self, kind, condition, label):
        self.gates[kind].append(bool(condition))
        if not condition:
            self.errors.append({"gate": kind, "case": label})

    def transcript(self, base, role):
        raw = read(base / f"{role}.json")
        check(raw["exit"] == 0 and raw["ready"]["type"] == "ready", "Unclean worker exit")
        pid = raw["ready"]["pid"]
        self.gate("cold_restart", pid not in self.pids, [base.name, role])
        self.pids.add(pid)
        for row in raw["rows"]:
            request, reply = row["request"], row["reply"]
            check(set(request) == {"text", "event_id"} and reply.get("type") == "reply"
                  and reply["event_id"] == request["event_id"], "Unpaired or non-dialogue request")
        return raw["rows"]

    def evaluate_reads(self, base, owner, epoch, stage, *, available=True):
        rows = self.transcript(base, stage)
        neural = (self.base / (owner + "-store") if (owner, epoch) == ("A", 1)
                  else base / (stage + "-view")) / "neural"
        layout = []
        heads = list(neural.glob("*/lifecycle.json"))
        if heads:
            head_file, = heads
            head = signed(head_file, (neural / ".controller.key").read_bytes())
            weights = [head_file.parent / "W_mem" / head["version"] / "weights.safetensors"] if head["version"] else []
            weights += [head_file.parent / "W_fast" / (e["id"] + ".safetensors") for e in head["pending"]]
            from safetensors import safe_open
            for file in weights:
                with safe_open(file, framework="numpy") as bank:
                    layout.extend(bank.get_tensor("domains").tolist())
        planned = queries(self.nonce, self.seed, owner, epoch, stage)
        for row, (eid, text, values, metrics, domain, op) in zip(rows, planned, strict=True):
            check(row["request"] == {"event_id": eid, "text": text}, "Question differs from registration")
            answer = row["reply"]
            verify_raw(self.tokens, {**answer, "question": text}, {"question": text})
            check(not answer["acquired"], "A recall question created a fact")
            target = self.tokens.outputs(values)
            domain_id = ("preference", "name", "color", "place", "fact").index(domain)
            slots = [i for i, address in enumerate(layout) if address == domain_id]
            expected_slots = {"current": slots[-1:], "previous": slots[-2:-1], "first": slots[:1], "timeline": slots}[op]
            route = (answer["domain"] == domain and answer["operation"] == op and bool(expected_slots)
                     and answer["selected_slots"] == expected_slots)
            correct = available and route and answer["generated_ids"] == target
            for metric in metrics:
                if metric == "public_ab":
                    self.gate(metric, correct, eid)
                else:
                    self.metric(metric, correct, eid)
            self.answers[(owner in ("A", "B"), stage, epoch, text, domain, op)].append(
                (owner, target, answer["generated_ids"]))

    def bank(self, view, inventory, stage, expected_ids):
        key = view / "neural/.controller.key"
        if "failed_to_consolidate" in inventory:
            return False
        files = set(inventory)
        check("neural/.controller.key" in files and all(sha(view / p) == v for p, v in inventory.items()),
              "Blind neural snapshot changed")
        heads = [f for f in files if len(Path(f).parts) == 3 and Path(f).name == "lifecycle.json"]
        if not heads:
            return not expected_ids and files == {"neural/.controller.key"}
        check(len(heads) == 1, "Wrong owner count in blind snapshot")
        head_file = view / heads[0]
        head = signed(head_file, key.read_bytes())
        check(head["abi"] == self.abi, "Blind neural store belongs to a different Bridge")
        part = head_file.parent.relative_to(view)
        allowed = {"neural/.controller.key", heads[0]}
        published = []
        if head["version"]:
            prefix = part / "W_mem" / head["version"]
            allowed.update(str(prefix / f) for f in ("manifest.json", "weights.safetensors"))
            ref = signed(view / prefix / "manifest.json", key.read_bytes())
            check(ref["validated"] and ref["abi"] == self.abi and ref["weights_sha256"] == sha(view / prefix / "weights.safetensors")
                  and ref["weights_sha256"] == head["weights_sha256"] and ref["scope"] == head["scope"],
                  "Blind store contains an unvalidated or wrong-scope version")
            published = ref["events"]
        for entry in head["pending"]:
            path = str(part / "W_fast" / (entry["id"] + ".safetensors"))
            allowed.add(path)
            check(sha(view / path) == entry["sha256"], "W_fast digest mismatch")
        check(files == allowed, "Foreign material or text available in blind snapshot")
        check(stage != "cold" or (not head["pending"] and not head["cleanup"]
                                  and not list((head_file.parent / "W_fast").glob("*.safetensors"))),
              "Cold probe has fast weights")
        return published + [e["id"] for e in head["pending"]] == list(map(digest, expected_ids))

    def archives(self, store, eids):
        episode_path, = store.glob("runtime-v1/*/episodes.sqlite3")
        active_path = episode_path.with_name("active.sqlite3")
        with sqlite3.connect(f"file:{active_path}?mode=ro", uri=True) as live, sqlite3.connect(
                f"file:{episode_path}?mode=ro", uri=True) as archive:
            for eid, message in eids:
                active = live.execute("SELECT body,reply,archived FROM turns WHERE id=?", (eid,)).fetchone()
                stored = archive.execute("SELECT episode,sha FROM episodes WHERE id=?", (eid,)).fetchone()
                good = active == (None, None, 1) and stored is not None and digest(stored[0]) == stored[1]
                if good:
                    record = json.loads(stored[0])
                    good = record["event_id"] == eid and record["source"] == message and record["source_sha256"] == digest(message)
                self.gate("source_archived", good, eid)

    def inspect_epoch(self, owner, epoch):
        b = self.base / f"{owner}-{epoch+1}"
        store = self.base / (owner + "-store")
        public = owner in ("A", "B")
        h = read(CONFIG / "holdout.json")
        if (owner, epoch) == ("A", 1):
            self.evaluate_reads(b, owner, epoch, "cold")
            return
        batches = allocation(self.nonce, self.seed, owner)
        rows = self.transcript(b, "dialogue")
        state = read(b / "state.json")
        expected = [(event_id(self.nonce, self.seed, owner, ep, idx), text)
                    for ep, batch in enumerate(batches[:epoch+1]) for idx, (_, _, text) in enumerate(batch)]
        partial = expected[-len(batches[epoch]):]
        lookup = defaultdict(list)
        for row in rows:
            lookup[row["request"]["event_id"]].append(row)
        if epoch == 0 and not public:
            before = state["negative_before"]
            negative_writes = 0
            for label, messages in h["controls"].items():
                for idx, msg in enumerate(messages):
                    eid = opaque(self.nonce, self.seed, owner, label, idx)
                    row, = lookup[eid]
                    check(row["request"]["text"] == msg, "Changed negative control")
                    wrote = bool(list(store.glob(f"neural/*/episodes/{digest(eid)}.json")))
                    negative_writes += wrote
                    self.metric("negative_controls", not wrote and not row["reply"]["acquired"], eid)
            after = state["negative_after"]
            self.gate("atomic_publication", after["version"] == before["version"]
                      and after["seen"] - before["seen"] == negative_writes
                      and after["pending"] - before["pending"] == negative_writes, [owner, "negative"])
        planned_requests = []
        if not public and epoch == 0:
            for label, messages in h["controls"].items():
                planned_requests += [(opaque(self.nonce, self.seed, owner, label, i), m) for i, m in enumerate(messages)]
        planned_requests += partial + [expected[0]]
        planned_requests += [(opaque(self.nonce, self.seed, owner, epoch, "distractor", i), m)
                             for i, m in enumerate(h["distractors"][:2])]
        if public:
            planned_requests += [(opaque(self.nonce, self.seed, owner, epoch, "live-fast"), h["public"]["questions"]["current"])]
        if (owner, epoch) == ("private0", 0):
            planned_requests += [(opaque(self.nonce, self.seed, owner, epoch, "user_interrupt"), h["distractors"][-1])]
        planned_requests += [expected[0]]
        check([(r["request"]["event_id"], r["request"]["text"]) for r in rows] == planned_requests,
              "Dialogue input differs from sealed trajectory")
        for eid, msg in partial:
            row = lookup[eid][0]
            check(row["request"]["text"] == msg, "Changed input assertion")
            neural = list(store.glob(f"neural/*/episodes/{digest(eid)}.json"))
            correct = bool(row["reply"]["acquired"] and len(neural) == 1)
            if correct:
                record = signed(neural[0], (store / "neural/.controller.key").read_bytes())
                correct = record["event_id"] == eid and record["source_id"] == digest(msg)
                # Independently verify the typed content, beyond the runtime's acquired flag.
                from experiments.m7_4.workspace.training.m72_write import decode_observation
                kind, value, _ = batches[epoch][partial.index((eid, msg))]
                correct = correct and decode_observation(record["observation"]) == (kind, value)
            (self.gate if public else self.metric)("public_ab" if public else "acquisition", correct, eid)
        first_id = expected[0][0]
        first_rows = lookup[first_id]
        self.gate("idempotence", len(first_rows) == (3 if epoch == 0 else 2)
                  and all(r == first_rows[0] for r in first_rows)
                  and unchanged(state["acquired"], state["replayed"])
                  and unchanged(state["settled"], state["after_replay"]), [owner, epoch])
        self.gate("source_archived", all(e not in state["archived"]["active_ids"] for e, _ in partial)
                  and state["archived"]["archived"] >= len(partial), [owner, epoch])
        self.archives(store, partial)
        for stage, inv in [("fast", state["fast_view"]), ("cold", read(b / "cold-view.json"))]:
            if "failed_to_consolidate" not in inv:
                check(inv["neural/.controller.key"] == sha(store / "neural/.controller.key"),
                      "Blind store controller differs from the original instance")
            observed = [eid for eid, _ in expected if list(store.glob(f"neural/*/episodes/{digest(eid)}.json"))]
            complete = self.bank(b / (stage + "-view"), inv, stage, observed)
            if stage == "fast":
                # A rejected positive already fails acquisition and its recall probes.
                # Every accepted event must be present exactly once in original order.
                n_current = sum(eid in observed for eid, _ in partial)
                self.gate("atomic_publication", complete and state["archived"]["pending"] == n_current
                          and state["archived"]["seen"] == len(observed), [owner, epoch, "fast contents"])
                self.gate("atomic_publication", state["archived"]["version"] == state["start"]["version"]
                          and state["archived"]["pending"] == state["acquired"]["pending"], [owner, epoch, "fast"])
            else:
                settled = state["settled"]
                committed = [x for x in settled["background"] if x["outcome"] == "committed"]
                good = (complete and len(committed) == 1 and committed[0]["passed"]
                        and committed[0]["consolidated"] == len(partial)
                        and settled["version"] != state["start"]["version"]
                        and settled["pending"] == 0 and settled["seen"] == len(expected))
                if settled["version"]:
                    manifests = list(store.glob("neural/*/W_mem/" + settled["version"] + "/manifest.json"))
                    check(len(manifests) == 1, "Expected immutable primary published version")
                    manifest = signed(manifests[0], (store / "neural/.controller.key").read_bytes())
                    validation = manifests[0].with_name("evaluation.json")
                    receipt = read(validation)
                    check(manifest["validated"] and sha(validation) == manifest["evidence_sha256"]
                          and receipt["passed"] and all(x["passed"] and x["generated_ids"] == x["expected_ids"]
                                                      for x in receipt["reads"])
                          and len(receipt["reads"]) == len(manifest["events"])
                          and manifest["weights_sha256"] == sha(manifests[0].with_name("weights.safetensors")),
                          "Published version lacks independent validation")
                    self.gate("atomic_publication", manifest["parent"] == state["start"]["version"], [owner, epoch, "parent"])
                (self.gate if public else self.metric)("public_ab" if public else "consolidation", good, [owner, epoch])
        transitions = [(t["from"], t["to"]) for t in state["settled"]["transitions"]]
        self.gate("transitions", ("ACTIVE", "IDLE") in transitions and ("IDLE", "SLEEP") in transitions
                  and ("SLEEP", "IDLE") in transitions, [owner, epoch])
        if "interrupted" in state:
            s = state["interrupted"]
            paused = [x for x in s["background"] if x["outcome"] == "paused" and x["reason"] == "user"]
            self.gate("interrupt_sleep", state["during_sleep"]["mode"] == "SLEEP"
                      and s["mode"] == "ACTIVE" and bool(paused) and unchanged(s, state["archived"])
                      and ("SLEEP", "ACTIVE") in transitions, [owner, epoch])
        if public:
            actual, = lookup[opaque(self.nonce, self.seed, owner, epoch, "live-fast")]
            text = h["public"]["questions"]["current"]
            verify_raw(self.tokens, dict(actual["reply"], question=text), {"question": text})
            self.gate("public_ab", actual["reply"]["generated_ids"] == self.tokens.outputs([batches[epoch][0][1]]),
                      [owner, epoch, "live-fast"])
        for stage in ("fast", "cold"):
            available = stage != "cold" or "failed_to_consolidate" not in read(b / "cold-view.json")
            self.evaluate_reads(b, owner, epoch, stage, available=available)

    def audit(self):
        for owner in ("A", "B", "private0", "private1"):
            for epoch in range(2 if owner in ("A", "B") else 3):
                self.inspect_epoch(owner, epoch)
        # Same question, same seed, independent W_fast/W_mem and distinct targets.
        for key, pairs in self.answers.items():
            for a, akey, actual in pairs:
                for b, bkey, _ in pairs:
                    if a != b and akey != bkey:
                        self.gate("isolation", actual != bkey, [a, b, *key])
        protocol = read(CONFIG / "protocol.json")
        metrics = {m: {"total": self.total[m], "correct": self.ok[m], "minimum": threshold,
                       "passed": self.total[m] > 0 and self.ok[m] >= self.total[m] * threshold}
                   for m, threshold in protocol["metrics"].items()}
        gates = {name: bool(self.gates[name]) and all(self.gates[name]) for name in protocol["mandatory"]}
        gates.update(self.regressions)
        return {"seed": self.seed, "metrics": metrics, "mandatory": gates, "processes": len(self.pids),
                "errors": self.errors, "passed": all(gates.values()) and all(v["passed"] for v in metrics.values())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--regressions", type=Path, default=REGRESSIONS)
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", choices=SEEDS, type=int)
    args = p.parse_args()
    reg_path = args.run / "registration.json"
    reg = registration(reg_path)
    check(reg["regression_evidence"] == regression_digests(args.regressions),
          "Engineering or mandatory baseline evidence differs from registration")
    summaries = {}
    for seed in [args.seed] if args.seed else SEEDS:
        try:
            result = Recount(args.run, seed, reg, args.regressions).audit()
        except (OSError, IndexError, KeyError, ValueError, sqlite3.Error) as exc:
            result = {"seed": seed, "passed": False, "evidence_error": f"{type(exc).__name__}: {exc}"}
        from scripts.m9_qualify_reads import assess
        from scripts.m9_qualify_intake import score
        additional = {}
        for name, build, verdict in (("exact_owner_switch", assess, "isolation_passed"),
                                     ("independent_intake", score, "passed")):
            try:
                additional[name] = build(args.run, seed)
                result["passed"] &= additional[name][verdict]
            except (OSError, IndexError, KeyError, ValueError) as exc:
                result["passed"] = False
                additional[name] = {"passed": False, "evidence_error": f"{type(exc).__name__}: {exc}"}
        result["additional"] = additional
        summaries[str(seed)] = result
    report = {"registration_sha256": sha(reg_path), "seeds": summaries,
              "passed": len(summaries) == 3 and all(x["passed"] for x in summaries.values())}
    write_json(args.output or args.run / (f"audit-{args.seed}.json" if args.seed else "audit.json"), report)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return int(not all(x["passed"] for x in summaries.values()))


if __name__ == "__main__":
    raise SystemExit(main())
