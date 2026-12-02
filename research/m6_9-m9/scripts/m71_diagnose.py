#!/usr/bin/env python3
"""Read-only causal ablations of the four frozen M7.0 Core/Bridge/memory runs."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from safetensors.torch import save
from torch.nn import functional as F

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import BridgeConfig, GatedMemoryBridge
from alice.core.qwen import QwenGenerationConfig
from alice.memory.neural import AssociativeBank, MemoryAuthority, MemoryStore
from alice.memory.qwen import QwenMemoryReader, project_query
from alice.runtime.session import LocalSession
from scripts.m70_run import read_json, request_plan
from training.checkpoint import atomic_write, write_json
from training.m70_data import load_protocol, replay_cases, scenario, score
from training.m70_runtime import encode_query, environment, file_hash, generation_manifest, load_frozen, make_abi


RUNS = ("primary-v2", "primary-v2-replication_1", "primary-v2-replication_2", "primary-v2-replication_3")
VALIDATION_FILES = ("bridge.safetensors", "frozen_inference.json", "experiment_protocol.json",
                    "training_audit.json", "cold_generations.json", "results.json")


@dataclass(frozen=True)
class Intervention:
    name: str
    active: tuple[int, ...]
    forced: int | None = None
    permuted: bool = False
    disabled: bool = False


def interventions(active, expected):
    if expected not in active:
        raise ValueError("Diagnostic gold slot must exist in the authorized bank")
    return (
        Intervention("A_normal", active),
        Intervention("B_oracle", active, expected),
        *(Intervention(f"C_only_{index}", (index,)) for index in active),
        *(Intervention(f"D_exclude_{index}", tuple(slot for slot in active if slot != index))
          for index in active if index != expected),
        Intervention("E_bridge_off", (), disabled=True),
        Intervention("F_permute_values", active, permuted=True),
    )


class ForcedReader(QwenMemoryReader):
    """Diagnostic-only intervention after authorization and before Bridge."""

    def __init__(self, prototype, session, bank, index):
        super().__init__(prototype.bridge, prototype.authority, session, bank, abi=prototype.abi)
        self.index = index

    def begin(self, prefix_lengths, *, anchor_mask=None):
        super().begin(prefix_lengths, anchor_mask=anchor_mask)
        value = self.bank.values[self.index].expand(len(self._lengths), 1, -1)
        self._inference_slots = torch.cat((torch.zeros_like(value), value), dim=1)


class GenerateTrace:
    def __init__(self, bridge, reader, prefix, anchor):
        self.bridge, self.reader, self.prefix, self.anchor = bridge, reader, prefix, anchor
        self.query, self.hidden = None, None
        self.delta = {layer: [] for layer in bridge.config.insertion_layers}

    def __call__(self, layer, hidden):
        if self.hidden is None:
            self.hidden = hidden[0, : self.prefix[0]].detach().cpu().contiguous()
            if self.reader is None:
                self.query = project_query(self.bridge, hidden, self.prefix, self.anchor)
        delta = torch.zeros_like(hidden) if self.reader is None else self.reader(layer, hidden)
        summary = torch.stack((delta.float().norm(), delta[0, -1].float().norm()))
        self.delta[layer].append(summary)
        return delta

    def summary(self, bank, intervention):
        query = self.query if self.reader is None else self.reader._query
        cosine = (query @ F.normalize(bank.keys.float(), dim=-1).T)[0, 0]
        slots = self.reader._inference_slots if self.reader is not None else None
        weights = torch.zeros_like(cosine)
        if intervention.forced is not None:
            weights[intervention.forced] = 1
        elif intervention.active:
            indices = list(intervention.active)
            weights[indices] = (cosine[indices] * bank.temperature).softmax(-1)
        return {
            "query_projection": query[0, 0].tolist(),
            "slot_metrics": [
                {"slot": index, "cosine": float(cosine[index]), "read_weight": float(weights[index]),
                 "norm": float(bank.values[index].norm())}
                for index in bank.active.nonzero().squeeze(-1).tolist()
            ],
            "retrieved_norm": float(slots[0, 1].norm()) if slots is not None else 0.0,
            "delta_l2": {
                str(layer): [{"all_positions": whole, "last_position": last} for whole, last in torch.stack(values).tolist()]
                for layer, values in self.delta.items()
            },
        }


def prepare_reader(prototype, session, intervention):
    if intervention.disabled:
        return None, prototype.bank
    if intervention.name == "A_normal":
        return prototype, prototype.bank
    bank = AssociativeBank(prototype.bank.capacity, prototype.bank.dim,
                           temperature=prototype.bank.temperature, scope=prototype.bank.scope)
    bank.to(prototype.bank.values.device).requires_grad_(False).eval()
    bank.load_state_dict(prototype.bank.state_dict(), strict=True)
    if intervention.permuted:
        indices = list(intervention.active)
        bank.values[indices] = bank.values[indices].roll(1, dims=0)
    if intervention.name[0] in ("C", "D"):
        bank.active.zero_()
        bank.active[list(intervention.active)] = True
    if intervention.forced is not None:
        return ForcedReader(prototype, session, bank, intervention.forced), bank
    return QwenMemoryReader(prototype.bridge, prototype.authority, session, bank, abi=prototype.abi), bank


def token_probabilities(core, reader, encoded, anchor, continuation_ids):
    """Score competing sequences in a separate teacher-forced forward."""
    ids = encoded["input_ids"][0].tolist()
    prefix = len(ids)
    width = prefix + max(map(len, continuation_ids.values())) - 1
    inputs, masks = [], []
    for candidate in continuation_ids.values():
        seq = ids + candidate[:-1]
        inputs.append(seq + [core.tokenizer.pad_token_id] * (width - len(seq)))
        masks.append([1] * len(seq) + [0] * (width - len(seq)))
    device = encoded["input_ids"].device
    if reader is not None:
        reader.begin([prefix] * len(inputs), anchor_mask=anchor.expand(len(inputs), -1))
    logits = core(
        torch.tensor(inputs, device=device), torch.tensor(masks, device=device),
        bridge_hook=reader, logits_to_keep=width - prefix + 1,
    ).logits.float()
    result = {}
    for row, (name, tokens) in enumerate(continuation_ids.items()):
        scores = logits[row, : len(tokens)]
        expected_ids = torch.tensor(tokens, device=device)
        expected = scores.gather(1, expected_ids[:, None]).squeeze(-1)
        top_value, top_ids = scores.max(1)
        normalizer = scores.logsumexp(1)
        logp = (expected - normalizer).tolist()
        top_prob = (top_value - normalizer).exp().tolist()
        ranks = (1 + (scores > expected[:, None]).sum(1)).tolist()
        top_ids = top_ids.tolist()
        result[name] = {
            "token_ids": tokens,
            "per_token_log_probability": logp,
            "per_token_probability": (expected - normalizer).exp().tolist(),
            "per_token_rank": ranks,
            "top_token_ids_under_candidate_prefix": top_ids,
            "top_token_probability": top_prob,
            "first_non_argmax_position": next((i for i, (x, y) in enumerate(zip(tokens, top_ids, strict=True))
                                              if x != y), None),
            "mean_log_probability": sum(logp) / len(tokens),
        }
    return result


@torch.no_grad()
def diagnose_query(core, reader, session, settings, case, baseline, active, expected):
    encoded, anchor = encode_query(core, settings["system_prompt"], case.query.text)
    if encoded["input_ids"][0].tolist() != baseline["input_ids"] or encoded["attention_mask"][0].tolist() != baseline["attention_mask"]:
        raise RuntimeError(f"Diagnostic prompt differs from the frozen prompt: {baseline['id']}")
    prefix = [encoded["input_ids"].shape[1]]
    generation = QwenGenerationConfig(**settings["generation"])
    eos = core.tokenizer.convert_tokens_to_ids("<|im_end|>")
    canonical = core.tokenizer.encode(case.answer, add_special_tokens=False) + [eos]
    candidates = {
        "canonical_expected": canonical,
        "historical_baseline_continuation": baseline["generated_ids"],
    }
    if not baseline["generated_ids"]:
        raise ValueError("A historical generation must have nonempty token IDs")
    methods, hidden = {}, None
    for intervention in interventions(active, expected):
        diagnostic_reader, bank = prepare_reader(reader, session, intervention)
        if diagnostic_reader is not None:
            diagnostic_reader.begin(prefix, anchor_mask=anchor)
        trace = GenerateTrace(reader.bridge, diagnostic_reader, prefix, anchor)
        outputs = core.generate(**encoded, bridge_hook=trace, generation=generation)[0].tolist()
        if hidden is None:
            hidden = trace.hidden
        elif not torch.equal(hidden, trace.hidden):
            raise RuntimeError("Pre-insertion hidden state changed under a later-stage intervention")
        text = core.tokenizer.decode(outputs, skip_special_tokens=True)
        read_trace = trace.summary(reader.bank, intervention)
        if diagnostic_reader is not None:
            read_trace["slot_metrics"] = [
                {**metric, "value_norm_in_intervention": float(bank.values[metric["slot"]].norm())}
                for metric in read_trace["slot_metrics"]
            ]
        if intervention.permuted:
            read_trace["value_origin_by_slot"] = dict(zip(active, active[-1:] + active[:-1], strict=True))
        methods[intervention.name] = {
            "active_slots": list(intervention.active), "oracle_only": intervention.name[0] in ("B", "C", "D"),
            "free_generated_ids": outputs, "raw_text": core.tokenizer.decode(outputs, skip_special_tokens=False),
            "free_text": text, "assessment": score(text, case),
            **read_trace,
            "candidate_token_probabilities": token_probabilities(core, diagnostic_reader, encoded, anchor, candidates),
        }
    if methods["A_normal"]["free_generated_ids"] != baseline["generated_ids"]:
        raise RuntimeError(f"Normal diagnostics did not reproduce M7.0 generation: {baseline['id']}")
    if methods["B_oracle"]["free_generated_ids"] != methods[f"C_only_{expected}"]["free_generated_ids"]:
        raise RuntimeError("Oracle override and an equivalent physical one-slot view diverged")
    return {
        "prompt": case.query.text, "input_ids": baseline["input_ids"], "attention_mask": baseline["attention_mask"],
        "core_token_anchor_mask": anchor[0].tolist(), "baseline_generated_ids": baseline["generated_ids"],
        "kind": case.query.kind, "evaluation_targets": case.expected, "canonical_completion": case.answer,
        "expected_slot": expected, "methods": methods,
    }, hidden


def attribute(trace):
    methods = trace["methods"]
    normal, oracle = methods["A_normal"], methods["B_oracle"]
    expected = trace["expected_slot"]
    largest = max(normal["slot_metrics"], key=lambda item: item["read_weight"])["slot"]
    failed = not normal["assessment"]["pass"]
    rescued = failed and oracle["assessment"]["pass"]
    teacher = oracle["candidate_token_probabilities"]["canonical_expected"]
    return {
        "normal_failed": failed,
        "top_slot": largest,
        "gold_slot": expected,
        "gold_read_weight": next(item["read_weight"] for item in normal["slot_metrics"] if item["slot"] == expected),
        "top_slot_mismatch": largest != expected,
        "causal_routing_failure_oracle_rescue": rescued,
        "correct_slot_value_to_answer_failure": failed and not rescued,
        "precombined_timeline_decode_failure": failed and trace["kind"] == "timeline" and not oracle["assessment"]["pass"],
        "gold_path_first_non_argmax_token": teacher["first_non_argmax_position"],
        "gold_path_mean_log_probability": teacher["mean_log_probability"],
        "restored_by_competitor_exclusion": [
            key for key, method in methods.items() if failed and key.startswith("D_") and method["assessment"]["pass"]
        ],
    }


def run_state(run):
    paths = (
        *(run / filename for filename in VALIDATION_FILES),
        *sorted((run / "memory").rglob("weights.pt")),
        *sorted((run / "memory").rglob("manifest.json")),
    )
    return {str(path.relative_to(run)): file_hash(path) for path in paths}


def subsequent_bridge(run, core, core_hash):
    from safetensors.torch import load_file

    config = read_json(run / "frozen_inference.json")
    receipt = config["bridge"]
    if (environment() != config["environment"] or core.checkpoint_manifest != config["checkpoint"]
            or core_hash != config["core_tensor_sha256"] or core.environment_manifest() != config["adapter_environment"]
            or generation_manifest(config) != config["generation_manifest"]):
        raise RuntimeError(f"Historical Core or runtime fingerprint differs for {run}")
    bridge_path = run / "bridge.safetensors"
    if file_hash(bridge_path) != receipt["file_sha256"]:
        raise RuntimeError(f"Historical Bridge bytes changed for {run}")
    bridge = GatedMemoryBridge(BridgeConfig.from_dict(receipt["config"]))
    bridge.load_state_dict(load_file(bridge_path), strict=True)
    bridge.eval().requires_grad_(False).to(core.device)
    abi = make_abi(core, bridge, receipt)
    abi.verify_core(core)
    if abi.manifest() != config["memory_abi"] or bridge_tensor_hash(bridge) != receipt["tensor_sha256"]:
        raise RuntimeError(f"Historical Bridge or Memory ABI differs for {run}")
    return config, bridge, abi


def diagnose_run(run, target, protocol, settings, core, bridge, abi, only):
    target.mkdir(exist_ok=False, parents=True)
    inputs_before = run_state(run)
    results = read_json(run / "results.json")
    design = scenario(protocol, results["scenario"])
    _, cases = request_plan(design)
    previous = read_json(run / "cold_generations.json")
    owner_sessions = {}
    authority = MemoryAuthority(LocalSession.create())
    store = MemoryStore(run / "memory", authority)
    readers = {}
    temporal_order = [record.kind for record in replay_cases(protocol, design)[0]]

    saved_traces, hidden_bank, cache, aliases = {}, {}, {}, {}
    for baseline in previous["rows"]:
        row_id = baseline["id"]
        if row_id not in cases or only == "failures" and results["assessment"][row_id]["pass"]:
            continue
        case = cases[row_id]
        key = (baseline["memory_scope"], baseline["memory_version"])
        owner = key[0].removeprefix("user/")
        if owner not in owner_sessions:
            owner_sessions[owner] = authority.issue_verified_session(owner)
        session = owner_sessions[owner]
        if key not in readers:
            readers[key] = QwenMemoryReader.load(bridge, store, session, abi, key[1], device=core.device)
        reader = readers[key]
        if reader.reference["weights_sha256"] != baseline["memory_sha256"]:
            raise RuntimeError(f"Historical memory hash differs for {row_id}")
        active = tuple(reader.bank.active.nonzero().squeeze(-1).tolist())
        roles = dict(zip(active, temporal_order if key[1] == "W_mem_B_v2" else ["current"], strict=True))
        expected = next(index for index, role in roles.items() if role == case.query.kind)
        cache_key = (*key, tuple(baseline["input_ids"]), tuple(baseline["generated_ids"]), case.answer, case.forbidden)
        if cache_key in cache:
            aliases[row_id] = cache[cache_key]
            continue
        row, hidden = diagnose_query(core, reader, session, settings, case, baseline, active, expected)
        hidden_bank[row_id] = hidden
        row.update(memory_scope=key[0], memory_version=key[1], weights_sha256=reader.reference["weights_sha256"],
                   m70_assessment=results["assessment"][row_id], hidden_tensor=row_id, slot_roles=roles)
        row["attribution"] = attribute(row)
        saved_traces[row_id] = row
        cache[cache_key] = row_id

    failures = {key: row["attribution"] for key, row in saved_traces.items() if row["attribution"]["normal_failed"]}
    counts = Counter()
    for row_id, row in saved_traces.items():
        counts["decoded_requests"] += 1
        counts["ablated_generations"] += len(row["methods"])
        for field, value in row["attribution"].items():
            if type(value) is bool and value:
                counts[field] += 1
        if row["attribution"]["normal_failed"]:
            methods = row["methods"]
            print(f'{design.seed} {row_id} {methods["A_normal"]["free_text"]!r} '
                  f'oracle={methods["B_oracle"]["free_text"]!r} '
                  f'gold_weight={row["attribution"]["gold_read_weight"]:.4f}', flush=True)
    if run_state(run) != inputs_before or bridge_tensor_hash(bridge) != abi.bridge_tensor_sha256:
        raise RuntimeError("Diagnostics modified baseline artifacts or Bridge tensors")
    summary = {
        "run": run.name, "seed": design.seed, "unique": len(saved_traces), "deduplicated_aliases": len(aliases),
        "counts": dict(counts), "failures": failures, "baseline_files_sha256": inputs_before,
        "bridge_tensor_sha256": abi.bridge_tensor_sha256, "memory_abi": abi.manifest(),
    }
    if hidden_bank:
        atomic_write(target / "pre_bridge_hidden.safetensors",
                     lambda handle: handle.write(save(hidden_bank)))
    write_json(target / "traces.json", {"records": saved_traces, "aliases": aliases})
    write_json(target / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "experiments/m7_0")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/m7_1/diagnostics")
    parser.add_argument("--panel", choices=("all", "failures"), default="all")
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=RUNS)
    args = parser.parse_args()
    protocol = load_protocol()
    args.output.mkdir(exist_ok=False, parents=True)
    first = args.baseline / args.runs[0]
    settings, core, bridge, abi = load_frozen(first)
    original_core = core.weight_sha256()
    summaries = []
    for index, name in enumerate(args.runs):
        run = args.baseline / name
        if index:
            settings, bridge, abi = subsequent_bridge(run, core, original_core)
        summary = diagnose_run(run, args.output / name, protocol, settings, core, bridge, abi, args.panel)
        summaries.append(summary)
        print(f'{name} completed: {summary["counts"]}', flush=True)
    if core.weight_sha256() != original_core or any(parameter.requires_grad for parameter in core.parameters()):
        raise RuntimeError("Diagnostics modified the frozen Core")
    write_json(args.output / "summary.json", {
        "schema": "alice.m7.1.m70-read-only-diagnostics.v1", "core_tensor_sha256": original_core,
        "source_sha256": file_hash(Path(__file__)), "panel": args.panel, "runs": summaries,
        "oracle_used_for_recall_gate": False, "training_steps": 0,
    })


if __name__ == "__main__":
    main()
