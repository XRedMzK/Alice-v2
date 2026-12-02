#!/usr/bin/env python3
"""Cross frozen M7.0 Bridges and content without moving a trained memory."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.memory.neural import MemoryAccessError, MemoryAuthority, MemoryCompatibilityError, MemoryStore
from alice.memory.qwen import QwenMemoryABI
from alice.runtime.session import LocalSession
from scripts.m70_run import evaluate, read_json, request_plan
from training.checkpoint import write_json
from training.m70_data import DEFAULT_PROTOCOL, load_protocol, replay_cases, scenario, score
from training.m70_experiment import Encoder, consolidate, open_bank
from training.m70_runtime import file_hash, generation_manifest, load_frozen, seed_all


BASELINE = ROOT / "experiments/m7_0"
MATCHED_IDS = ("a_cold_0", "b_cold_0", "b_updated_current", "b_updated_history", "b_updated_timeline")


def pin_source(run):
    artifacts = ("bridge.safetensors", "frozen_inference.json", "experiment_protocol.json",
                 "bridge_alignment.json", "cold_generations.json", "results.json")
    receipt = read_json(run / "experiment_protocol.json")
    if file_hash(DEFAULT_PROTOCOL) != receipt["protocol_sha256"] or any(
        file_hash(ROOT / path) != sha for path, sha in receipt["source_sha256"].items()
    ):
        raise RuntimeError("M7.0 recipe no longer matches its frozen receipt")
    return {name: file_hash(run / name) for name in artifacts}


def freeze_plan(peer):
    baseline = BASELINE / "primary-v2"
    alternate = BASELINE / ("primary-v2-" + peer)
    first = read_json(baseline / "frozen_inference.json")
    second = read_json(alternate / "frozen_inference.json")
    if first["checkpoint"] != second["checkpoint"] or first["environment"] != second["environment"]:
        raise ValueError("The pilot needs a common Core and environment")
    if {k: v for k, v in first["bank"].items() if k != "seed"} != {
        k: v for k, v in second["bank"].items() if k != "seed"
    }:
        raise ValueError("The pilot needs common memory capacity and temperature")
    seed = first["bank"]["seed"]
    donor_seed = second["bank"]["seed"]
    if (first["bridge"]["config"]["initialization_seed"] != seed
            or second["bridge"]["config"]["initialization_seed"] != donor_seed):
        raise ValueError("Bridge seed is inconsistent with the M7.0 artifact")
    steps = read_json(baseline / "experiment_protocol.json")["steps"]
    if steps != read_json(alternate / "experiment_protocol.json")["steps"]:
        raise ValueError("The pilot needs the same M7.0 consolidation schedule")
    if not read_json(baseline / "results.json")["passed"] or read_json(alternate / "results.json")["passed"]:
        raise ValueError("The pilot compares a successful source with a failed source")
    pins = {str(run): pin_source(run) for run in (baseline, alternate)}
    arms = [
        {"name": f"b{bridge_seed}-{content}", "source": str(source), "bridge_seed": bridge_seed,
         "content": content, "reuse_reference": source == baseline and content == "primary"}
        for source, bridge_seed in ((baseline, seed), (alternate, donor_seed))
        for content in ("primary", peer)
    ]
    primary_requests, _ = request_plan(scenario(load_protocol()))
    primary_prompts = {row["id"]: row["prompt"] for row in primary_requests["requests"]}
    return {
        "schema": "alice.m7.1.crossover-pilot.v1",
        "protocol_sha256": file_hash(DEFAULT_PROTOCOL),
        "script_sha256": file_hash(Path(__file__)),
        "source_artifacts_sha256": pins,
        "held_constant": {"w_mem_seed": seed, "bank": first["bank"], "generation": first["generation"],
                          "system_prompt": first["system_prompt"], "steps": steps},
        "diagnostic_scope": "2x2 local pilot; content includes events and held-out question wording",
        "paired_content_probe": {label: primary_prompts[label] for label in MATCHED_IDS},
        "arms": arms,
    }


def check_pins(plan):
    if file_hash(DEFAULT_PROTOCOL) != plan["protocol_sha256"] or file_hash(Path(__file__)) != plan["script_sha256"]:
        raise RuntimeError("Crossover source or protocol changed after the freeze")
    for path, expected in plan["source_artifacts_sha256"].items():
        if pin_source(Path(path)) != expected:
            raise RuntimeError(f"Read-only M7.0 source artifacts changed: {path}")


def train(out, plan, arm):
    check_pins(plan)
    source = Path(arm["source"])
    constants = plan["held_constant"]
    protocol = load_protocol()
    design = scenario(protocol, arm["content"])
    seed_all(constants["w_mem_seed"])
    config, core, bridge, abi = load_frozen(source)
    out.mkdir(parents=True, exist_ok=False)
    for name in ("bridge.safetensors", "bridge_alignment.json"):
        shutil.copyfile(source / name, out / name)
    if file_hash(out / "bridge.safetensors") != abi.bridge_weights_sha256:
        raise RuntimeError("Copied Bridge bytes differ from the source ABI")
    settings = constants["bank"]
    inference = {**config, "bank": settings, "generation": constants["generation"],
                 "system_prompt": constants["system_prompt"]}
    inference["generation_manifest"] = generation_manifest(inference)
    write_json(out / "frozen_inference.json", inference)

    authority = MemoryAuthority(LocalSession.create())
    store = MemoryStore(out / "memory", authority)
    session_a, session_b = (authority.issue_verified_session(f"alice-{label}") for label in ("A", "B"))
    encoder = Encoder(core, inference["system_prompt"], bridge)

    def grant(session, operation):
        return authority.grant(session, session.user_scope, operation)

    def receipt(event):
        return {"event_id": event.event_id, "text": event.text, "sha256": event.text_sha256}

    def confirmed(session, event):
        return authority.confirm_event(grant(session, "write"), event_id=event.event_id,
                                       key_id=event.records[0].kind,
                                       source_id="sha256:" + event.text_sha256)

    banks = [open_bank(bridge, settings, session) for session in (session_a, session_b)]
    seed_artifacts = [store.save(grant(session, "write"), bank, abi, "W_mem_seed")
                      for session, bank in zip((session_a, session_b), banks, strict=True)]
    if len({ref["weights_sha256"] for ref in seed_artifacts}) != 1:
        raise RuntimeError("The new A and B seeds differ")

    steps = constants["steps"]
    memory = {}
    for label, session, bank, event in (
        ("A_v1", session_a, banks[0], design.acquisition_a),
        ("B_v1", session_b, banks[1], design.acquisition_b),
    ):
        memory[label] = consolidate(core, encoder, authority, session, bank, [confirmed(session, event)],
                                    event.cases, steps["acquisition"], abi)
        memory[label]["manifest"] = store.save(grant(session, "write"), bank, abi, "W_mem_" + label)

    previous_b, b_v1 = store.load(grant(session_b, "read"), "W_mem", abi, "W_mem_B_v1")
    previous_b.to("cuda")
    _, temporal_cases = replay_cases(protocol, design)
    memory["B_v2"] = consolidate(
        core, encoder, authority, session_b, previous_b,
        [confirmed(session_b, design.update_b), confirmed(session_b, design.acquisition_b)],
        temporal_cases, steps["temporal"], abi, preserve_current=True,
    )
    memory["B_v2"]["manifest"] = store.save(grant(session_b, "write"), previous_b, abi, "W_mem_B_v2")

    denials = []
    for requester, foreign, version in (
        (session_a, session_b, "W_mem_B_v1"), (session_b, session_a, "W_mem_A_v1"),
    ):
        try:
            authority.grant(requester, foreign.user_scope, "read")
        except MemoryAccessError as error:
            denials.append({"check": "foreign_scope_grant", "detail": str(error)})
        else:
            raise RuntimeError("Unexpected cross-owner grant")
        try:
            store.load(grant(requester, "read"), "W_mem", abi, version)
        except FileNotFoundError:
            denials.append({"check": "foreign_version_on_own_scope", "detail": version})
        else:
            raise RuntimeError("Foreign version found in requester's scope")
    other = next(Path(path) for path in plan["source_artifacts_sha256"] if Path(path) != source)
    foreign_abi = QwenMemoryABI.from_manifest(read_json(other / "frozen_inference.json")["memory_abi"])
    try:
        store.load(grant(session_b, "read"), "W_mem", foreign_abi, "W_mem_B_v2")
    except MemoryCompatibilityError as error:
        foreign_abi_denial = str(error)
    else:
        raise RuntimeError("A memory artifact loaded under the other Bridge's ABI")

    _, a_after = store.load(grant(session_a, "read"), "W_mem", abi, "W_mem_A_v1")
    _, b_after = store.load(grant(session_b, "read"), "W_mem", abi, "W_mem_B_v1")
    first_core, final_core = config["core_tensor_sha256"], core.weight_sha256()
    first_bridge, final_bridge = abi.bridge_tensor_sha256, bridge_tensor_hash(bridge)
    if (first_core, first_bridge) != (final_core, final_bridge):
        raise RuntimeError("Consolidation modified a frozen component")
    write_json(out / "training_audit.json", {
        "pid": os.getpid(), "arm": arm, "steps": {**steps, "bridge": 0},
        "seed": constants["w_mem_seed"], "core_frozen": not any(p.requires_grad for p in core.parameters()),
        "bridge_frozen": not any(p.requires_grad for p in bridge.parameters()),
        "core_sha256_at_phases": [first_core, final_core],
        "bridge_sha256_before_after_consolidation": [first_bridge, final_bridge],
        "seed_artifacts": seed_artifacts, "memories": memory, "acl_denials": denials,
        "foreign_abi_rejection": foreign_abi_denial,
        "confirmed_events": [receipt(event) for event in
                             (design.acquisition_a, design.acquisition_b, design.update_b)],
        "a_unchanged_after_b_update": a_after == memory["A_v1"]["manifest"],
        "b_v1_unchanged_after_b_update": b_after == b_v1, "archive_replay_training_only": True,
    })


def add_matched_prompt_probe(requests, prompts):
    """Keep assessment prompts identical across differently worded content designs."""
    rows = {row["id"]: row for row in requests["requests"]}
    for label, prompt in prompts.items():
        requests["requests"].append({**rows[label], "id": "matched_" + label, "prompt": prompt})


def summarize_arm(run, arm):
    results = read_json(run / "results.json")
    raw = {row["id"]: row["text"] for row in read_json(run / "cold_generations.json")["rows"]}
    assessment = {label: row["pass"] for label, row in results["assessment"].items()}
    _, cases = request_plan(scenario(load_protocol(), arm["content"]))
    matched = {key: raw[key if arm["content"] == "primary" else "matched_" + key]
               for key in MATCHED_IDS}
    return {
        **arm, "artifact_dir": str(run), "result_sha256": file_hash(run / "results.json"),
        "bridge_sha256": results["bridge_file_sha256"], "memory_sha256": results["memory_files_sha256"],
        "w_mem_seed_sha256": results["seed_files_sha256"],
        "gates": results["gates"], "correct_scored": sum(assessment.values()),
        "total_scored": len(assessment), "assessment": assessment,
        "key_answers": {key: raw[key] for key in MATCHED_IDS},
        "matched_prompt_answers": matched,
        "matched_prompt_assessment": {key: score(text, cases[key])["pass"] for key, text in matched.items()},
        "incorrect": {key: raw[key] for key, passed in assessment.items() if not passed},
        "restart_byte_identical_generations": results["restart_byte_identical_generations"],
    }


def run(out, peer):
    if out.is_relative_to(BASELINE):
        raise ValueError("Choose a new M7.1 output directory outside the M7.0 baseline")
    out.mkdir(parents=True, exist_ok=False)
    path = out / "frozen_plan.json"
    plan = freeze_plan(peer)
    write_json(path, plan)
    results = []
    for arm in plan["arms"]:
        if arm["reuse_reference"]:
            results.append(summarize_arm(Path(arm["source"]), arm))
            continue

        arm_out = out / arm["name"]
        with (out / f'{arm["name"]}.log').open("w") as log:
            subprocess.run(
                [sys.executable, "-u", str(Path(__file__)), "train", "--output", str(out),
                 "--arm", arm["name"]], check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
            )
            design = replace(scenario(load_protocol(), arm["content"]),
                             seed=plan["held_constant"]["w_mem_seed"])
            requests, checks = request_plan(design)
            if arm["content"] != "primary":
                add_matched_prompt_probe(requests, plan["paired_content_probe"])
            requests_file = arm_out / "cold_requests.json"
            write_json(requests_file, requests)
            for artifact in ("cold_generations.json", "restart_generations.json"):
                subprocess.run(
                    [sys.executable, str(ROOT / "scripts/m70_run.py"), "recall", "--run-dir", str(arm_out),
                     "--requests", str(requests_file), "--output", str(arm_out / artifact)],
                    check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                )
            evaluate(arm_out, design, checks)
        results.append(summarize_arm(arm_out, arm))
        print(json.dumps({"phase": "arm_complete", **results[-1]}, ensure_ascii=False), flush=True)

    check_pins(plan)
    seed_shas = {tuple(arm["w_mem_seed_sha256"]) for arm in results}
    if len(seed_shas) != 1:
        raise RuntimeError("The pilot arms did not hold W_mem_seed fixed")
    breakdown = {}
    for content in ("primary", peer):
        matching_arms = [arm for arm in results if arm["content"] == content]
        a, b = matching_arms
        if a["assessment"].keys() != b["assessment"].keys():
            raise RuntimeError("Paired Bridge arms must evaluate the same requests within each content")
        breakdown[content] = {
            "bridge_seeds": [a["bridge_seed"], b["bridge_seed"]],
            "passes_both": sum(a["assessment"][key] and b["assessment"][key] for key in a["assessment"]),
            "passes_only_first": [key for key, val in a["assessment"].items() if val and not b["assessment"][key]],
            "passes_only_second": [key for key, val in b["assessment"].items() if val and not a["assessment"][key]],
            "fails_both": [key for key, val in a["assessment"].items() if not val and not b["assessment"][key]],
        }
    receipt = {"frozen_plan_sha256": file_hash(path), "arms": results,
               "paired_by_content": breakdown,
               "historical_peer_reference": str(BASELINE / ("primary-v2-" + peer) / "results.json")}
    write_json(out / "results.json", receipt)
    print(json.dumps({"phase": "pilot_complete", "paired_by_content": breakdown}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "run", "train"))
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/m7_1/crossover")
    parser.add_argument("--peer", choices=("replication_1", "replication_2", "replication_3"),
                        default="replication_3")
    parser.add_argument("--arm")
    args = parser.parse_args()
    path = args.output.resolve()
    if args.phase == "plan":
        print(json.dumps(freeze_plan(args.peer), ensure_ascii=False, indent=2))
    elif args.phase == "run":
        run(path, args.peer)
    else:
        plan = read_json(path / "frozen_plan.json")
        arm = next((arm for arm in plan["arms"] if arm["name"] == args.arm), None)
        if arm is None or arm["reuse_reference"]:
            parser.error("Choose a named new arm from the frozen plan")
        train(path / arm["name"], plan, arm)


if __name__ == "__main__":
    main()
