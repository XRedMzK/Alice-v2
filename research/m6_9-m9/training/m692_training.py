"""Train paired CE or paired CE + value ranking with identical batches."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import monotonic

from training.m691_protocol import cache_manifest, checked_ref, read, ref
from training.m691_training import (
    GEOMETRY, M69_CHECKPOINT, M69_TENSORS, ROOT, _configure_cuda, _m69_source,
    _monitor, _runtime, _same_cache, _start_monitor,
)
from training.m69_training import (
    ASSISTANT_REPLAY, CLM_REPLAY, SOURCES, _assistant_rows, _batch, _digest,
    _language_rows, _loss_by_source, _lr,
)

EXPERIMENTS = ROOT / "experiments/m6_9_2"
CANDIDATE_KIND = "alice.m692.contrastive-binding-model.v1"
PAIRS_PER_STEP = 3
RANK_ROWS = 2 * PAIRS_PER_STEP


@dataclass(frozen=True)
class Packet:
    ids: object
    ce_labels: object
    ranked_labels: object
    value_mask: object
    eos_positions: object


def _language_group(rows):
    views = defaultdict(list)
    missing = []
    if len({case.group_id for case in rows}) != 1:
        raise ValueError("Expected one complete group per language and update")
    for case in rows:
        if case.value is None:
            missing.append(case)
        else:
            views[case.view].append(case)
    if len(missing) != 1 or len(views) != 3 or "base" not in views:
        raise ValueError("A group must contain three paired contexts and one absence")
    for pair in views.values():
        if (len(pair) != 2 or pair[0].context != pair[1].context or pair[0].facts != pair[1].facts
                or pair[0].query_key == pair[1].query_key or pair[0].prompt == pair[1].prompt
                or len(pair[0].facts) != 2 or pair[0].value == pair[1].value):
            raise ValueError("Each context must be queried about both keys in separate documents")
    return views["base"], [pair for view, pair in views.items() if view != "base"], missing[0]


def _contexts(cases, step):
    if len(cases) != 14 or {case.language for case in cases[:7]} != {"ru"} or {case.language for case in cases[7:]} != {"en"}:
        raise ValueError("Expected separate seven-row RU and EN groups")
    groups = [_language_group(rows) for rows in (cases[:7], cases[7:])]
    auxiliary = groups[step % 2][1][(step // 2) % 2]
    positives = [*groups[0][0], *groups[1][0], *auxiliary]
    missing = [group[2] for group in groups]
    return positives, missing


def _ranked_doc(tokenizer, case, value):
    from training.m68_data import encode_document

    if not case.answer.startswith(case.value):
        raise ValueError("The factual value must start its formatted answer")
    suffix = case.answer[len(case.value):]
    messages = [{"role": "user", "content": case.prompt}, {"role": "assistant", "content": value + suffix}]
    doc = encode_document(tokenizer, messages)
    start = doc["prompt_tokens"] - 1
    tokens = tokenizer.encode_user_text(value)
    stop = start + len(tokens)
    eos = start + doc["response_tokens"]
    if (not tokens or stop > eos or doc["labels"][start:stop].tolist() != tokens
            or doc["labels"][eos] != tokenizer.eos_token_id):
        raise ValueError("Value, answer suffix and EOS must have separate token masks")
    return (case.case_id, doc["input_ids"], doc["labels"]), (start, stop, eos)


def _packet(tokenizer, positives, missing, replay):
    import numpy as np

    from training.m68_data import encode_document

    if len(positives) != RANK_ROWS or len(missing) != 2 or len(replay) != 2:
        raise ValueError("Expected six positive and six negative ranked rows, two absence rows and two replay rows")
    ranked = [(case, case.value) for case in positives]
    ranked.extend((case, next(value for key, value in case.facts if key != case.query_key)) for case in positives)
    values, positions = zip(*(_ranked_doc(tokenizer, case, value) for case, value in ranked), strict=True)
    for correct, wrong, correct_span, wrong_span in zip(
            values[:RANK_ROWS], values[RANK_ROWS:], positions[:RANK_ROWS], positions[RANK_ROWS:], strict=True):
        cutoff = correct_span[0] + 1
        if correct_span[0] != wrong_span[0] or not np.array_equal(correct[1][:cutoff], wrong[1][:cutoff]):
            raise ValueError("The correct/wrong scores must use the same prompt for each question")
    absent = []
    for case in missing:
        doc = encode_document(tokenizer, case.messages)
        absent.append((case.case_id, doc["input_ids"], doc["labels"]))
    ids, labels = _batch([*values, *absent, *replay], GEOMETRY[1], tokenizer.pad_token_id)
    ce_labels = labels.copy()
    ce_labels[RANK_ROWS:2 * RANK_ROWS] = -100
    mask = np.zeros_like(labels, dtype=bool)
    for row, (start, stop, _) in enumerate(positions):
        mask[row, start:stop] = True
    eos = np.asarray([p[2] for p in positions], dtype=np.int64)
    return Packet(ids, ce_labels, labels, mask, eos)


def value_logprobs(logits, labels, mask):
    """Per-row mean token log probability for the labeled value, excluding EOS."""
    import torch

    lengths = mask.sum(-1)
    scores = logits[mask].float().log_softmax(-1).gather(1, labels[mask].unsqueeze(-1))
    token_scores = torch.zeros_like(labels, dtype=torch.float32).masked_scatter(mask, scores.reshape(-1))
    return token_scores.sum(-1) / lengths.clamp_min(1)


def ranking_loss(logits, labels, mask, margin):
    """Scores match row i against its alternate value in row i+RANK_ROWS."""
    from torch.nn import functional as F

    scores = value_logprobs(logits[:2 * RANK_ROWS], labels[:2 * RANK_ROWS], mask[:2 * RANK_ROWS])
    correct, wrong = scores.split(RANK_ROWS)
    gap = correct - wrong
    return F.softplus(margin - gap).mean(), correct, wrong


def _protocol(frozen, seed, updates, arm, rank_weight):
    configuration = read(checked_ref(frozen["config"]))["training"]
    if (seed not in (configuration["seed"], configuration["replicate_seed"])
            or updates not in (configuration["updates"], configuration["calibration_updates"])
            or not 2 <= updates <= 128 or arm not in {"A", "B"}
            or (arm == "A" and (rank_weight != 0 or updates != configuration["updates"]))
            or (arm == "B" and rank_weight not in configuration["calibration_weights"])
            or (updates == configuration["calibration_updates"] and seed != configuration["seed"])
            or configuration["batch_size"] != GEOMETRY[0] or configuration["sequence_length"] != GEOMETRY[1]):
        raise ValueError("Run is outside the frozen contrastive pilot design")
    return {**configuration, "seed": seed, "updates": updates,
            "warmup_updates": min(configuration["warmup_updates"], updates // 4)}


def prepare(freeze_path, seed, updates, arm, rank_weight):
    from alice.native.tokenizer import NativeTokenizer
    from training.m69_grounding import suite_sha256
    from training.m692_data import build_training_cases

    from training.m692_protocol import load_freeze

    frozen = load_freeze(freeze_path)
    if frozen["sources"]["m69"] != M69_CHECKPOINT or frozen["historical_m652_gate"] != "FAIL":
        raise ValueError("Expected the fixed M6.9 initializer and open historical mixed-dispatch gate")
    protocol = _protocol(frozen, seed, updates, arm, rank_weight)
    tokenizer_ref = frozen["sources"]["tokenizer"]
    tokenizer = NativeTokenizer(checked_ref(tokenizer_ref))
    records = build_training_cases(tokenizer, groups_per_language=128, seed=protocol["data_seed"])
    if len(records) != 128 * 14 or suite_sha256(records) != frozen["training_sha256"]:
        raise ValueError("Training examples or ordering differ from the frozen dataset")
    replay = zip(_language_rows(protocol, tokenizer_ref), _assistant_rows(protocol, tokenizer_ref), strict=True)
    permutation = list(range(128))
    random.Random(seed + 2).shuffle(permutation)
    batches, schedule = [], []
    for step, (index, replay_rows) in enumerate(zip(permutation[:updates], replay, strict=True)):
        cases = records[index * 14:(index + 1) * 14]
        positives, absence = _contexts(cases, step)
        packet = _packet(tokenizer, positives, absence, replay_rows)
        masks = (packet.ce_labels[:-2], packet.ce_labels[-2:-1], packet.ce_labels[-1:])
        h = hashlib.sha256()
        for array in (packet.ids, packet.ce_labels, packet.ranked_labels, packet.value_mask, packet.eos_positions):
            h.update(array.tobytes())
        schedule.append({
            "groups": sorted({case.group_id for case in cases}),
            "positive_ids": [case.case_id for case in positives], "absence_ids": [case.case_id for case in absence],
            "language_replay_id": replay_rows[0][0], "assistant_replay_id": replay_rows[1][0],
            "targets": {source: int((label != -100).sum()) for source, label in zip(SOURCES, masks, strict=True)},
            "eos_targets": int((packet.ce_labels == tokenizer.eos_token_id).sum()),
            "positive_value_tokens": int(packet.value_mask[:RANK_ROWS].sum()),
            "negative_value_tokens": int(packet.value_mask[RANK_ROWS:2 * RANK_ROWS].sum()),
            "packet_sha256": h.hexdigest(),
        })
        batches.append(packet)
    plan = {
        "kind": "alice.m692.contrastive-binding-plan.v1", "freeze": ref(freeze_path), "config": frozen["config"],
        "source": M69_CHECKPOINT, "source_model_tensor_sha256": M69_TENSORS, "tokenizer": tokenizer_ref,
        "geometry": list(GEOMETRY), "training_sha256": frozen["training_sha256"], "protocol": protocol,
        "eos_token_id": tokenizer.eos_token_id,
        "arm": arm, "seed": seed, "updates": updates, "rank_weight": rank_weight,
        "language_replay": ref(CLM_REPLAY), "assistant_replay": ref(ASSISTANT_REPLAY),
        "seen_groups": sorted({group for row in schedule for group in row["groups"]}),
        "planned_targets_per_source": {source: sum(row["targets"][source] for row in schedule) for source in SOURCES},
        "schedule": schedule, "schedule_sha256": _digest(schedule), "Bridge": False, "Memory": False,
    }
    return frozen, protocol, batches, plan


def _cache():
    path = Path(os.environ["TRITON_CACHE_DIR"]).absolute()
    if path.resolve() != path or not path.is_relative_to(ROOT / ".scratch"):
        raise ValueError("Use a working archived Triton cache copy under .scratch")
    manifest = cache_manifest(path)
    if not manifest["count"]:
        raise ValueError("The working Triton cache is empty")
    return {"path": str(path.relative_to(ROOT)), **manifest}


def _admit(path, frozen, plan, runtime, cache):
    receipt = read(path)
    source = receipt.get("models", {}).get("m69", {})
    grad = source.get("gradient_probe", {})
    precision = receipt.get("precision", {})
    if (ref(path) != frozen["diagnosis"] or receipt.get("status") != "PASS"
            or receipt.get("checkpoint_refs", {}).get("m69") != plan["source"]
            or receipt.get("geometry") != list(GEOMETRY) or receipt.get("fla", {}).get("commit") != runtime["fla_commit"]
            or receipt.get("torch") != runtime["torch"] or receipt.get("cuda") != runtime["torch_cuda"]
            or precision.get("dispatch") != runtime["dispatch"] or precision.get("autocast") != runtime["precision"]
            or precision.get("tf32_torch") is not False
            or receipt.get("historical_m652_gate") != "FAIL" or source.get("status") != "PASS"
            or not grad.get("all_finite") or not grad.get("all_padded_position_gradients_zero")
            or not grad.get("train_eval_supervised_logit_parity", {}).get("equal")
            or not receipt.get("pinned_autotune_records_unchanged")):
        raise ValueError("A matching positive query-sensitivity and BF16 chunk admission is required")
    _same_cache(frozen["training_autotune"], cache)


def _selection(path, freeze_ref, protocol, arm, weight):
    main_ranking = arm == "B" and protocol["updates"] != protocol["calibration_updates"]
    if not main_ranking and path is not None:
        raise ValueError("A CE or calibration arm does not use a dev selection receipt")
    if not main_ranking:
        return None
    if path is None:
        raise ValueError("A main ranking arm requires the frozen dev weight selection")
    receipt = read(path)
    if (receipt.get("kind") != "alice.m692.rank-selection.v1" or receipt.get("status") != "PASS"
            or receipt.get("freeze") != freeze_ref or receipt.get("rank_weight") != weight):
        raise ValueError("Ranking weight differs from the frozen dev selection")
    return ref(path)


def _grad_norm(loss, parameters):
    import torch

    gradients = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    norms = [gradient.detach().float().norm() for gradient in gradients if gradient is not None]
    return float(torch.stack(norms).norm()) if norms else 0.0


def _checkpoint(model, output, plan, plan_ref, update, *, endpoint):
    import torch

    from training.checkpoint import save_checkpoint
    from training.m51_engine import tensor_hash

    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    if any(not bool(torch.isfinite(weight).all()) for weight in state.values()):
        raise FloatingPointError("Nonfinite contrastive checkpoint")
    digest = tensor_hash(model)
    if digest == M69_TENSORS:
        raise RuntimeError("Checkpoint unexpectedly matches the untrained initializer")
    path = output / ("endpoint.pt" if endpoint else f"step-{update:03d}.pt")
    save_checkpoint(path, {"format_version": 1, "checkpoint_kind": CANDIDATE_KIND,
                           "arm": plan["arm"], "seed": plan["seed"], "rank_weight": plan["rank_weight"],
                           "source": M69_CHECKPOINT, "plan": plan_ref, "optimizer_updates": update,
                           "model": state, "model_tensor_sha256": digest})
    return ref(path), digest


def train(freeze_path, qualification, output, seed, updates, arm, rank_weight, selection=None):
    import torch

    from training.checkpoint import write_json
    from training.native_task import adamw_groups

    frozen, protocol, packets, plan = prepare(freeze_path, seed, updates, arm, rank_weight)
    selection_ref = _selection(selection, plan["freeze"], protocol, arm, rank_weight)
    runtime, cache = _runtime(), _cache()
    _admit(qualification, frozen, plan, runtime, cache)
    _configure_cuda(seed)
    output.mkdir(parents=True)
    plan.update(qualification=ref(qualification), selection=selection_ref, runtime=runtime, autotune_before=cache)
    write_json(output / "plan.json", plan)
    plan_ref = ref(output / "plan.json")
    monitor = _monitor(protocol)
    started = monotonic()
    result = {"status": "FAIL", "freeze": plan["freeze"], "plan": plan_ref, "arm": arm, "seed": seed,
              "rank_weight": rank_weight, "optimizer_updates": 0, "checkpoints": {}, "historical_m652_gate": "FAIL",
              "gradient_checks": [],
              "physical_supervised_targets_by_source": dict.fromkeys(SOURCES, 0), "CUDA_optimizer_s": 0.0}
    try:
        _start_monitor(monitor, protocol)
        model, origin = _m69_source("cuda:0")
        model.train()
        result["origin"] = origin
        kda = [layer.mixer.layer for kind, layer in zip(model.config.layer_types, model.layers, strict=True)
               if kind == "kda"]
        if model.bridge_reader is not None or any(not layer.training or layer.mode != "chunk" for layer in kda):
            raise RuntimeError("Paired objective must use qualified chunk KDA without Bridge")
        groups, _ = adamw_groups(model, 0.1)
        optimizer = torch.optim.AdamW(groups, lr=protocol["peak_lr"], foreach=False)
        parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
        eos_token = plan["eos_token_id"]
        with (output / "metrics.jsonl").open("x", encoding="utf-8") as journal:
            for step, packet in enumerate(packets, 1):
                stats = monitor.snapshot()
                if (monotonic() - started >= protocol["wall_budget_s"] or stats["memory_limit_exceeded"]
                        or stats["telemetry_status"] != "nvml"):
                    raise RuntimeError("Contrastive pilot reached its time, VRAM or telemetry guard")
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                ids = torch.as_tensor(packet.ids, device="cuda")
                ce_labels = torch.as_tensor(packet.ce_labels, device="cuda")
                value_labels = torch.as_tensor(packet.ranked_labels, device="cuda")
                mask = torch.as_tensor(packet.value_mask, device="cuda")
                eos_positions = torch.as_tensor(packet.eos_positions, device="cuda")
                lr = _lr(step - 1, protocol)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids)
                source_losses = _loss_by_source(logits, ce_labels)
                ce = sum(protocol["loss_weights"][name] * value for name, value in source_losses.items())
                rank, correct, wrong = ranking_loss(logits, value_labels, mask, protocol["rank_margin"])
                loss = ce if arm == "A" else ce + rank_weight * rank
                with torch.no_grad():
                    eos_ll = logits[torch.arange(2 * RANK_ROWS, device="cuda"), eos_positions].float().log_softmax(-1)[:, eos_token]
                    gap = correct - wrong
                    lengths = mask[:2 * RANK_ROWS].sum(-1)
                    objective = {"ce": float(ce), "ranking": float(rank), "value_ll_correct": float(correct.mean()),
                                 "value_ll_wrong": float(wrong.mean()), "value_margin_mean": float(gap.mean()),
                                 "value_ll_correct_total": float((correct * lengths[:RANK_ROWS]).mean()),
                                 "value_ll_wrong_total": float((wrong * lengths[RANK_ROWS:]).mean()),
                                 "margin_positive": int((gap > 0).sum()), "margin_denominator": RANK_ROWS,
                                 "eos_ll_correct": float(eos_ll[:RANK_ROWS].mean()),
                                 "eos_ll_wrong": float(eos_ll[RANK_ROWS:].mean())}
                if not all(math.isfinite(value) for value in objective.values()):
                    raise FloatingPointError("Nonfinite CE, ranking, value or EOS scores")
                if step in protocol["monitor_steps"] or step in (updates // 2, updates):
                    ce_norm, rank_norm = _grad_norm(ce, parameters), _grad_norm(rank, parameters)
                    if not math.isfinite(ce_norm) or not math.isfinite(rank_norm) or ce_norm <= 0 or rank_norm <= 0:
                        raise FloatingPointError("CE/ranking gradients must be finite and nonzero")
                    objective.update(ce_gradient_norm=ce_norm, rank_gradient_norm=rank_norm,
                                     weighted_rank_over_ce=rank_weight * rank_norm / ce_norm)
                    result["gradient_checks"].append({"update": step, **{key: objective[key] for key in (
                        "ce_gradient_norm", "rank_gradient_norm", "weighted_rank_over_ce",
                    )}})
                loss.backward()
                gradient_norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True))
                optimizer.step()
                end.record()
                end.synchronize()
                result["optimizer_updates"] = step
                seconds = begin.elapsed_time(end) / 1000
                result["CUDA_optimizer_s"] += seconds
                for name, count in plan["schedule"][step - 1]["targets"].items():
                    result["physical_supervised_targets_by_source"][name] += count
                journal.write(json.dumps({"update": step, "lr": lr, "gradient_norm": gradient_norm, "step_CUDA_s": seconds,
                                          "source_loss": {k: float(v.detach()) for k, v in source_losses.items()},
                                          **objective, **plan["schedule"][step - 1]}, allow_nan=False) + "\n")
                journal.flush()
                del logits, loss, source_losses, ce, rank, correct, wrong
                if step == updates or (updates >= 48 and step == updates // 2):
                    checkpoint, digest = _checkpoint(model, output, plan, plan_ref, step, endpoint=step == updates)
                    result["checkpoints"][str(step)] = checkpoint
                    if step == updates:
                        result.update(endpoint=checkpoint, model_tensor_sha256=digest)
        if result["physical_supervised_targets_by_source"] != plan["planned_targets_per_source"]:
            raise ValueError("Realized supervision differs from the frozen plan")
        _same_cache(cache, _cache())
        result["status"] = "PASS"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result.update(resources=monitor.stop(), GPU=monitor.gpu_info, wall_s=monotonic() - started,
                      autotune_after=_cache(), physical_supervised_targets=sum(result["physical_supervised_targets_by_source"].values()))
        write_json(output / "result.json", result)
    return result


def load_candidate(path, device):
    """Load an exact local midpoint or endpoint of the registered experiment."""
    import torch

    from training.m51_engine import tensor_hash
    from training.m52_models import build_model

    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS):
        raise ValueError("Expected a local M6.9.2 checkpoint")
    result = read(path.parent / "result.json")
    identity = ref(path)
    if result["status"] != "PASS" or identity not in result["checkpoints"].values():
        raise ValueError("The successful arm receipt must identify the checkpoint")
    plan = read(checked_ref(result["plan"]))
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    fields = ("arm", "seed", "rank_weight", "source")
    if (saved["checkpoint_kind"] != CANDIDATE_KIND or saved["plan"] != result["plan"]
            or any(saved[key] != plan[key] for key in fields)
            or result["checkpoints"][str(saved["optimizer_updates"])] != identity):
        raise ValueError("Checkpoint tensor metadata differs from the experiment plan")
    model = build_model("A", {})
    model.load_state_dict(saved["model"], strict=True)
    model.set_bridge_reader(None)
    digest = tensor_hash(model)
    if digest != saved["model_tensor_sha256"]:
        raise ValueError("W_core tensor digest differs")
    return model.to(device), {"checkpoint": identity, "model_tensor_sha256": digest,
                              "freeze": plan["freeze"], "optimizer_updates": saved["optimizer_updates"],
                              **{key: saved[key] for key in fields}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=("A", "B"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--rank-weight", type=float, default=0.0)
    parser.add_argument("--selection", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.resolve() != output or not output.is_relative_to(EXPERIMENTS) or output.exists():
        parser.error("Choose a new run directory under experiments/m6_9_2")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.prepare_only:
        from training.checkpoint import write_json

        _, _, _, plan = prepare(args.freeze, args.seed, args.updates, args.arm, args.rank_weight)
        output.mkdir(parents=True)
        write_json(output / "plan.json", plan)
        result = {"status": "PASS", "optimizer_updates": 0, "plan": ref(output / "plan.json")}
    else:
        result = train(args.freeze, args.qualification, output, args.seed, args.updates,
                       args.arm, args.rank_weight, args.selection)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
