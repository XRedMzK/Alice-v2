#!/usr/bin/env python3
"""Compare R0 and R1 on the same M7.1 T0 tensors, prompts, and frozen Bridge."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.memory.neural import AssociativeBank, MemoryAuthority, MemoryStore
from alice.memory.qwen import project_query
from alice.memory.temporal import open_temporal_bank
from alice.runtime.session import LocalSession
from training.checkpoint import write_json
from training.m70_runtime import encode_query, file_hash, open_core
from training.m71_runtime import json_read, load_artifacts

STAGES = ("v1", "v2", "v3")
TEMPERATURE = 96.0


def panel(folder):
    """Keep every normal, scored owner question in its original published stage."""
    rows = []
    for stage in STAGES:
        for row in json_read(folder / f"requests_{stage}.json")["requests"]:
            if (row["mode"] == "T0" and row.get("control", "normal") == "normal"
                    and row["version"] == stage and row["id"].startswith(f'{row["owner"]}/{stage}/')
                    and row["id"].rsplit("/", 1)[-1].isdigit()):
                rows.append(row)
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The qualified T0 panel must contain unique ordinary owner requests")
    return {"owners": sorted({row["owner"] for row in rows}), "requests": rows}


def inputs(args, seed):
    return args.qualification / f"seed-{seed}", args.output / f"seed-{seed}"


def freeze(args):
    lock = json_read(args.qualification / "frozen_protocol.json")
    if lock["protocol_file_sha256"] != file_hash(args.protocol):
        raise ValueError("Reader control must use the qualified M7.1 data protocol")
    if any(file_hash(ROOT / name) != sha for name, sha in lock["source_sha256"].items()):
        raise ValueError("Qualified M7.1 source changed")
    sources = {}
    for seed in args.seeds:
        source, output = inputs(args, seed)
        source_files = ["bridge.safetensors", "frozen.json", "training_audit.json", "results.json"]
        source_files += [f"{prefix}_{stage}.json" for stage in STAGES for prefix in ("requests", "cold")]
        source_files += [str(path.relative_to(source)) for path in
                         sorted((source / "memory").rglob("manifest.json"))]
        source_files += [str(path.relative_to(source)) for path in
                         sorted((source / "memory").rglob("weights.pt"))]
        sources[str(seed)] = {name: file_hash(source / name) for name in source_files}
        output.mkdir()
        write_json(output / "blind_requests.json", panel(source))
    write_json(args.output / "frozen_control.json", {
        "schema": "alice.m7.1.reader-control.v1",
        "temperature": TEMPERATURE,
        "readers": ["R0 qualified frozen semantic projection with per-version WRITE prototypes",
                    "R1 qualified learned router with unchanged T0 artifact"],
        "selection": "all normal scored T0 owner requests at v1/v2/v3",
        "protocol_sha256": file_hash(args.protocol),
        "script_sha256": file_hash(Path(__file__)),
        "m71_source_sha256": sources,
        "blind_sha256": {str(seed): file_hash(inputs(args, seed)[1] / "blind_requests.json") for seed in args.seeds},
    })


def pin_control(args, *, final=False):
    lock = json_read(args.output / "frozen_control.json")
    if (lock["temperature"] != TEMPERATURE or lock["script_sha256"] != file_hash(Path(__file__))
            or set(lock["blind_sha256"]) != {str(seed) for seed in args.seeds}):
        raise ValueError("Reader control differs from its frozen design")
    for seed in args.seeds:
        source, output = inputs(args, seed)
        if file_hash(output / "blind_requests.json") != lock["blind_sha256"][str(seed)]:
            raise ValueError("Blind request artifact changed")
        names = lock["m71_source_sha256"][str(seed)]
        if not final:
            names = {name: sha for name, sha in names.items() if name in ("frozen.json", "bridge.safetensors")}
        if any(file_hash(source / name) != sha for name, sha in names.items()):
            raise ValueError("Qualification artifacts were modified")
    return lock


def pair_ids(requests):
    return sorted({(row["owner"], row["version"]) for row in requests["requests"]})


def owner_sessions(source, requests):
    authority = MemoryAuthority(LocalSession.create())
    store = MemoryStore(source / "memory", authority)
    return store, {owner: authority.issue_verified_session(owner) for owner in requests["owners"]}


def prepare_prototypes(args):
    from training.m70_experiment import Encoder
    from training.m71_data import load_protocol, sequences, training_cases

    lock = pin_control(args)
    if file_hash(args.protocol) != lock["protocol_sha256"]:
        raise ValueError("WRITE data differs from the frozen qualification protocol")
    protocol = load_protocol(args.protocol)
    core = open_core(args.model)
    for seed in args.seeds:
        source, output = inputs(args, seed)
        frozen, bridge, abis, _ = load_artifacts(core, source)
        requests = json_read(output / "blind_requests.json")
        store, sessions = owner_sessions(source, requests)
        fixtures = {f"m71:T0:{seq.name}": seq for seq in sequences(protocol, seed=seed)}
        encoder = Encoder(core, frozen["system_prompt"], bridge)
        eval_questions = {row["prompt"] for row in requests["requests"]}
        entries, tensors = [], {}
        for i, (owner, version) in enumerate(pair_ids(requests)):
            bank, ref = open_temporal_bank(store, bridge, sessions[owner], abis["T0"], version, device="cpu")
            grouped = defaultdict(list)
            for case in training_cases(fixtures[owner], int(version[1:]), "T0"):
                if case.wording != "write" or case.query.text in eval_questions or len(case.slots) != 1:
                    raise ValueError("Only isolated single-slot WRITE queries may anchor R0")
                grouped[case.slots[0]].append(case)
            active_indices = bank.active.nonzero().flatten().tolist()
            if sorted(grouped) != active_indices:
                raise ValueError("Every actual active T0 slot needs a WRITE prototype")
            keys = torch.zeros_like(bank.keys)
            for slot, cases in grouped.items():
                centroid = encoder.query_embeddings(cases).mean(dim=0)
                keys[slot].copy_(F.normalize(centroid, dim=0).cpu())
            label = f"keys.{i}"
            tensors[label] = keys.contiguous()
            entries.append({"owner": owner, "version": version, "tensor": label, "active_slots": active_indices,
                            "source_weights_sha256": ref["weights_sha256"], "source_scope": ref["scope"],
                            "write_query_counts": {str(slot): len(cases) for slot, cases in grouped.items()}})
        key_path = output / "write_prototypes.safetensors"
        save_file(tensors, key_path)
        write_json(output / "write_prototypes.json", {
            "sha256": file_hash(key_path), "locked_bridge_sha256": frozen["bridge"]["file_sha256"],
            "temporal_abi": abis["T0"].manifest(), "banks": entries, "pid": os.getpid(),
        })
        print(json.dumps({"phase": "keys", "seed": seed, "banks": len(entries),
                          "prompts": len(requests["requests"])}), flush=True)


class R0Hook:
    """Hold one real cosine-softmax read and the same T0 Bridge input layout."""

    def __init__(self, bridge, bank, lengths, anchor):
        self.bridge = bridge
        self.bank = bank
        self.lengths = lengths
        self.anchor = anchor
        self.slots = None
        self.cosines = self.weights = self.query = self.retrieved = None
        self.delta_norms = {}
        self.prefill_mask = None

    def __call__(self, layer, hidden):
        if self.slots is None:
            if layer != self.bridge.config.insertion_layers[0]:
                raise ValueError("R0 requires a pre-insertion query at the first hook")
            self.query = project_query(self.bridge, hidden, self.lengths, self.anchor)
            self.retrieved = self.bank(self.query)
            padding = torch.zeros_like(self.retrieved)
            self.slots = torch.cat((padding, self.retrieved, padding, padding), dim=1)
            self.cosines = (F.normalize(self.query.float(), dim=-1)
                            @ F.normalize(self.bank.keys.float(), dim=-1).T)[0, 0]
            logits = self.cosines * self.bank.temperature
            self.weights = logits.masked_fill(~self.bank.active, -torch.inf).softmax(dim=-1)

        positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
        keep = (positions >= self.lengths[:, None] - 1) & self.bank.active.any()
        delta = self.bridge(layer, hidden, self.slots) * keep[..., None]
        if self.prefill_mask is None:
            self.prefill_mask = keep[0].tolist()
        if layer not in self.delta_norms:
            self.delta_norms[layer] = float(delta.float().norm())
        return delta

    def trace(self):
        return {
            "active_mask": self.bank.active.tolist(),
            "cosines": self.cosines.tolist(),
            "weights": self.weights.tolist(),
            "prefill_injection_mask": self.prefill_mask,
            "top_slot": int(self.weights.argmax()),
            "query_norm": float(self.query.float().norm()),
            "value_norm": float(self.retrieved.float().norm()),
            "first_pass_delta_norm_by_layer": self.delta_norms,
        }


def copied_bank(original, keys):
    """CPU/GPU local ephemeral ablation bank, never written through MemoryStore."""
    if (keys.shape != original.keys.shape or keys.dtype != original.keys.dtype
            or not torch.isfinite(keys).all() or not bool(original.active.any())):
        raise ValueError("Malformed active R0 prototype tensor")
    bank = AssociativeBank(original.capacity, original.dim, temperature=TEMPERATURE, scope=original.scope)
    bank.to(original.values.device)
    with torch.no_grad():
        bank.keys.copy_(keys)
        bank.values.copy_(original.values)
        bank.active.copy_(original.active)
    return bank.eval().requires_grad_(False)


def blind_generate(args):
    pin_control(args)
    core = open_core(args.model)
    for seed in args.seeds:
        source, output = inputs(args, seed)
        frozen, bridge, abis, generation = load_artifacts(core, source)
        requests = json_read(output / "blind_requests.json")
        provenance = json_read(output / "write_prototypes.json")
        key_path = output / "write_prototypes.safetensors"
        if (file_hash(key_path) != provenance["sha256"] or provenance["temporal_abi"] != abis["T0"].manifest()
                or provenance["locked_bridge_sha256"] != frozen["bridge"]["file_sha256"]
                or provenance["pid"] == os.getpid()):
            raise ValueError("R0 diagnostic artifact provenance differs")
        keys = load_file(key_path)
        store, sessions = owner_sessions(source, requests)
        banks = {}
        for item in provenance["banks"]:
            owner, version = item["owner"], item["version"]
            original, ref = open_temporal_bank(store, bridge, sessions[owner], abis["T0"], version,
                                               device=core.device)
            if (original.active.nonzero().flatten().tolist() != item["active_slots"]
                    or ref["weights_sha256"] != item["source_weights_sha256"] or ref["scope"] != item["source_scope"]):
                raise ValueError("R0 prototypes do not match the original signed owner/version")
            banks[owner, version] = copied_bank(original, keys[item["tensor"]]), ref
        if sorted(banks) != pair_ids(requests):
            raise ValueError("Diagnostic banks do not cover every blinded owner/version")
        rows = []
        for item in requests["requests"]:
            bank, ref = banks[item["owner"], item["version"]]
            encoded, anchor = encode_query(core, frozen["system_prompt"], item["prompt"])
            hook = R0Hook(bridge, bank, encoded["attention_mask"].sum(dim=1), anchor)
            generated = core.generate(**encoded, bridge_hook=hook, generation=generation)[0].tolist()
            rows.append({**item, "system_prompt": frozen["system_prompt"], "artifact": ref["version"],
                         "scope": ref["scope"], "weights_sha256": ref["weights_sha256"],
                         "core_checkpoint_sha256": frozen["checkpoint"]["checkpoint_sha256"],
                         "bridge_checkpoint_sha256": frozen["bridge"]["file_sha256"],
                         "generation": generation.manifest(), "input_ids": encoded["input_ids"][0].tolist(),
                         "attention_mask": encoded["attention_mask"][0].tolist(), "anchor_mask": anchor[0].tolist(),
                         "generated_ids": generated, "text": core.tokenizer.decode(generated, skip_special_tokens=True),
                         "raw_text": core.tokenizer.decode(generated, skip_special_tokens=False), "r0_trace": hook.trace()})
        if core.weight_sha256() != frozen["core_tensor_sha256"] or bridge_tensor_hash(bridge) != frozen["bridge"]["tensor_sha256"]:
            raise RuntimeError("R0 diagnostic altered a frozen network")
        write_json(output / "r0_generated.json", {"seed": seed, "pid": os.getpid(), "rows": rows})
        print(json.dumps({"phase": "r0_generation", "seed": seed, "rows": len(rows)}), flush=True)


def compare(args):
    from scripts.m71_run import plan
    from training.m71_data import load_protocol, score, sequences

    lock = pin_control(args, final=True)
    if file_hash(args.protocol) != lock["protocol_sha256"]:
        raise ValueError("Offline scoring protocol changed")
    protocol = load_protocol(args.protocol)
    overall = {}
    invariants = ("system_prompt", "prompt", "input_ids", "attention_mask", "weights_sha256", "scope",
                  "generation", "bridge_checkpoint_sha256", "core_checkpoint_sha256", "artifact")
    for seed in args.seeds:
        source, output = inputs(args, seed)
        _, cases = plan(sequences(protocol, seed=seed))
        r0_rows = json_read(output / "r0_generated.json")["rows"]
        r1_rows = {row["id"]: row for stage in STAGES for row in json_read(source / f"cold_{stage}.json")["rows"]}
        counts = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
        rows = []
        for r0 in r0_rows:
            key = r0["id"]
            r1 = r1_rows[key]
            case, value_split, version = cases[key]
            if any(r0[field] != r1[field] for field in invariants):
                raise RuntimeError("Matched R0/R1 request, memory or model bytes differ")
            if case.query.text != r0["prompt"]:
                raise RuntimeError("R0 and R1 assessment wording differs")
            left, right = score(r0["text"], case)["pass"], score(r1["text"], case)["pass"]
            r0_slot = (r0["r0_trace"]["top_slot"],)
            r1_slot = tuple(slot for slot in r1["selected_slots"] if slot >= 0)
            disabled = r1_rows.get(key + "/disabled")
            buckets = ["overall", case.metric, f"{value_split}-values/{case.wording}-wording",
                       f"v{version}/{value_split}-values/{case.wording}-wording/{case.metric}",
                       f'{r0["owner"]}/v{version}/{case.metric}']
            if case.metric != "irrelevant":
                buckets.append("memory_queries")
            for bucket in buckets:
                row = counts[bucket]
                for i, datum in enumerate((left, right, r0_slot == case.slots, r1_slot == case.slots,
                                           left and right, True)):
                    row[i] += datum
            rows.append({"id": key, "expected": case.expected, "expected_slots": case.slots,
                         "metric": case.metric, "version": version, "value_split": value_split,
                         "wording": case.wording, "r0_correct": left, "r1_correct": right,
                         "r0_top_slot": r0_slot[0], "r1_selected_slots": r1_slot,
                         "r0_text": r0["text"], "r1_text": r1["text"],
                         "same_as_bridge_disabled": None if disabled is None else {
                             "R0": r0["generated_ids"] == disabled["generated_ids"],
                             "R1": r1["generated_ids"] == disabled["generated_ids"],
                         }})
        schema = ("r0_correct", "r1_correct", "r0_top_slot_correct", "r1_slots_correct", "both_correct", "total")
        metrics = {key: dict(zip(schema, row, strict=True)) for key, row in sorted(counts.items())}
        ordinary = [row["same_as_bridge_disabled"] for row in rows if row["same_as_bridge_disabled"] is not None]
        metrics["ordinary_invariance"] = {
            "r0_same_as_disabled": sum(item["R0"] for item in ordinary),
            "r1_same_as_disabled": sum(item["R1"] for item in ordinary),
            "total": len(ordinary),
        }
        write_json(output / "comparison.json", {"seed": seed, "counts": metrics, "rows": rows})
        overall[str(seed)] = metrics
    write_json(args.output / "results.json", {
        "seeds": list(args.seeds),
        "frozen_control_sha256": file_hash(args.output / "frozen_control.json"),
        "by_seed": overall,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("run", "keys", "blind", "compare"))
    parser.add_argument("--qualification", type=Path, default=ROOT / "experiments/m7_1/qualification")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/m7_1/reader_control")
    parser.add_argument("--protocol", type=Path, default=ROOT / "configs/m7_1/protocol.json")
    parser.add_argument("--model", type=Path, default=ROOT / "models/m7-qwen3-0.6b")
    parser.add_argument("--seeds", nargs="+", type=int, default=(7101, 7102, 7103))
    args = parser.parse_args()
    for path_name in ("qualification", "output", "protocol", "model"):
        setattr(args, path_name, getattr(args, path_name).resolve())
    if args.phase == "keys":
        prepare_prototypes(args)
    elif args.phase == "blind":
        blind_generate(args)
    elif args.phase == "compare":
        compare(args)
    else:
        if args.output.is_relative_to(args.qualification) or args.output.is_relative_to(ROOT / "experiments/m7_0"):
            parser.error("Choose a new output directory outside baseline runs")
        args.output.mkdir(parents=True, exist_ok=False)
        freeze(args)
        for phase in ("keys", "blind"):
            command = [sys.executable, "-u", str(Path(__file__)), phase,
                       "--qualification", str(args.qualification), "--output", str(args.output),
                       "--model", str(args.model), "--seeds", *map(str, args.seeds)]
            if phase == "keys":
                command.extend(("--protocol", str(args.protocol)))
            subprocess.run(command, cwd=ROOT, check=True)
        compare(args)


if __name__ == "__main__":
    main()
