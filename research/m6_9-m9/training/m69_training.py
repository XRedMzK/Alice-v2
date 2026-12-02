"""Bounded, single-endpoint grounding pilot on the selected M6.8 Core."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from training.m67_common import ROOT, checked, read, ref

PROTOCOL = ROOT / "configs/m6_9/pilot_protocol_v1.json"
M68_CANDIDATE = ROOT / "configs/m6_8/candidate_manifest_v1.json"
TOKENIZER = ROOT / "models/m3_tokenizer/tokenizer.json"
CLM_REPLAY = ROOT / "data/m6_8/replay-v1/manifest.json"
ASSISTANT_REPLAY = ROOT / "data/m6_8/sft-v3/manifest.json"
EXPERIMENTS = ROOT / "experiments/m6_9"
PILOT_KIND = "alice.m69.pilot-model.v1"
ASSISTANT_CATEGORIES = {"daily", "ending", "explanation", "instruction", "multiturn",
                        "narrative", "paraphrase", "rp", "summary", "writing"}
SOURCES = ("grounding", "language_replay", "assistant_replay")


def _digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _checkpoint_source(checkpoint):
    selected = read(M68_CANDIDATE)
    if selected["component"] != "W_core" or not selected["development_admitted"]:
        raise ValueError("Selected M6.8 Core candidate required")
    identity = selected["checkpoint"]
    if Path(checkpoint).absolute() != ROOT / identity["path"]:
        raise ValueError("Checkpoint must be the selected M6.8 Core")
    return selected


def _lr(step, protocol):
    warmup = protocol["warmup_updates"]
    progress = (step - warmup) / (protocol["updates"] - warmup - 1)
    scale = ((step + 1) / warmup if step < warmup
             else 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)
    return protocol["peak_lr"] * scale


def _cycle_categories(groups, count, seed):
    if not groups or any(not items for items in groups.values()):
        raise ValueError("Replay categories must be nonempty")
    rng = random.Random(seed)
    queues = {category: rng.sample(items, len(items)) for category, items in sorted(groups.items())}
    positions = dict.fromkeys(queues, 0)
    selected = []
    while len(selected) < count:
        progressed = False
        for category, queue in queues.items():
            index = positions[category]
            if index < len(queue):
                selected.append(queue[index])
                positions[category] += 1
                progressed = True
            if len(selected) == count:
                break
        if not progressed:
            raise ValueError("Qualified replay pool is too small for a distinct-example pilot")
    return selected


def _language_rows(protocol, tokenizer_ref):
    import numpy as np

    manifest = read(CLM_REPLAY)
    if (manifest["kind"] != "alice.m68.document-local-replay.v1"
            or manifest["split"] != "train" or not manifest["qualified"]
            or manifest["tokenizer"] != tokenizer_ref or manifest["cross_document_packing"]):
        raise ValueError("Qualified document-local, train-only M6.8 CLM replay required")
    metadata = [json.loads(line) for line in checked(manifest["metadata"]).read_text().splitlines()]
    with np.load(checked(manifest["payload"]), allow_pickle=False) as payload:
        length = protocol["sequence_length"]
        inputs, labels = payload["input_ids"][:, :length], payload["labels"][:, :length]
    if len(metadata) != len(inputs) or inputs.shape != labels.shape:
        raise ValueError("CLM replay arrays do not match the frozen metadata")
    groups = defaultdict(list)
    for index, item in enumerate(metadata):
        if index != item["index"]:
            raise ValueError("CLM replay row order changed")
        if (labels[index] != -100).sum() >= length // 4:
            groups[item["category"]].append(index)
    if set(groups) != set(manifest["targets_by_category"]):
        raise ValueError("A qualified CLM replay category has no eligible window")
    selected = _cycle_categories(groups, protocol["updates"], protocol["seed"])
    return [(f"clm-{index}", inputs[index], labels[index]) for index in selected]


def _assistant_rows(protocol, tokenizer_ref):
    from training.m68_data import SFTCorpus

    corpus = SFTCorpus(ASSISTANT_REPLAY.parent, split="train")
    if any(corpus.manifest["tokenizer"][key] != tokenizer_ref[key] for key in ("path", "sha256")):
        raise ValueError("Assistant replay uses a different tokenizer")
    groups = defaultdict(list)
    for index, item in enumerate(corpus.records):
        if item["split"] != "train":
            raise ValueError("Assistant replay contains a row outside train")
        if item["category"] in ASSISTANT_CATEGORIES and item["positions"] <= protocol["sequence_length"]:
            groups[item["language"], item["category"]].append(index)
    selected = _cycle_categories(groups, protocol["updates"], protocol["seed"] + 1)
    for index in selected:
        item = corpus.get_document(index)
        yield item["record_id"], item["input_ids"], item["labels"]


def _grounding_groups(protocol, tokenizer):
    from training.m68_data import encode_document
    from training.m69_grounding import build_cases

    groups_by_language = {"ru": defaultdict(list), "en": defaultdict(list)}
    for case in build_cases("train", groups_per_language=protocol["updates"]):
        encoded = encode_document(tokenizer, case.messages)
        row = (case.case_id, encoded["input_ids"], encoded["labels"])
        groups_by_language[case.language][case.group_id].append(row)
    rng = random.Random(protocol["seed"] + 2)
    groups = []
    for language in ("ru", "en"):
        items = list(groups_by_language[language].values())
        if len(items) != protocol["updates"] or any(len(group) != 7 for group in items):
            raise ValueError("The frozen pilot requires complete seven-case grounding groups")
        rng.shuffle(items)
        groups.append(items)
    return [russian + english for russian, english in zip(*groups, strict=True)]


def _batch(rows, length, pad):
    import numpy as np

    inputs = np.full((len(rows), length), pad, dtype="<i8")
    labels = np.full_like(inputs, -100)
    for index, (_, ids, targets) in enumerate(rows):
        if len(ids) != len(targets) or not 0 < len(ids) <= length or not (targets != -100).any():
            raise ValueError("Replay or grounding row has an invalid context or target mask")
        inputs[index, :len(ids)] = ids
        labels[index, :len(targets)] = targets
    return inputs, labels


def _plan_batches(protocol, tokenizer, tokenizer_ref):
    grounding = _grounding_groups(protocol, tokenizer)
    language = _language_rows(protocol, tokenizer_ref)
    assistant = _assistant_rows(protocol, tokenizer_ref)
    batches, schedule = [], []
    for cases, clm, sft in zip(grounding, language, assistant, strict=True):
        rows = [*cases, clm, sft]
        inputs, labels = _batch(rows, protocol["sequence_length"], tokenizer.pad_token_id)
        batches.append((inputs, labels))
        masks = (labels[:-2], labels[-2:-1], labels[-1:])
        schedule.append({
            "grounding_case_ids": [case[0] for case in cases],
            "language_replay_id": clm[0],
            "assistant_replay_id": sft[0],
            "supervised_targets": {name: int((mask != -100).sum())
                                   for name, mask in zip(SOURCES, masks, strict=True)},
            "eos_targets": int((labels == tokenizer.eos_token_id).sum()),
            "nonpadding_inputs": int((inputs != tokenizer.pad_token_id).sum()),
            "batch_sha256": hashlib.sha256(inputs.tobytes() + labels.tobytes()).hexdigest(),
        })
    return batches, schedule


def _loss_by_source(logits, labels):
    from torch.nn import functional as F

    parts = ((logits[:-2], labels[:-2]), (logits[-2:-1], labels[-2:-1]),
             (logits[-1:], labels[-1:]))
    values = {}
    for name, (source_logits, targets) in zip(SOURCES, parts, strict=True):
        valid = targets.ne(-100)
        values[name] = F.cross_entropy(source_logits[valid].float(), targets[valid])
    return values


def _check_qualification(receipt, plan, shape):
    batch, length = shape
    origin = receipt.get("origin", {})
    if (receipt.get("same_chunk_bf16_passed") is not True
            or receipt.get("training_forward_backward", {}).get("passed") is not True
            or receipt.get("pilot_geometry") != {"batch": batch, "length": length}
            or origin.get("checkpoint") != plan["source"]
            or origin.get("model_tensor_sha256") != plan["source_model_tensor_sha256"]):
        raise ValueError("Same-chunk BF16 CUDA qualification for the source and pilot geometry required")


def prepare(checkpoint):
    from alice.native.tokenizer import NativeTokenizer

    selected = _checkpoint_source(checkpoint)
    checked(selected["checkpoint"])
    tokenizer_ref = selected["tokenizer"]
    tokenizer = NativeTokenizer(checked(tokenizer_ref))
    protocol = read(PROTOCOL)
    batches, schedule = _plan_batches(protocol, tokenizer, tokenizer_ref)
    counts = {name: sum(step["supervised_targets"][name] for step in schedule) for name in SOURCES}
    plan = {
        "kind": protocol["kind"],
        "protocol": ref(PROTOCOL),
        "source": selected["checkpoint"],
        "source_model_tensor_sha256": selected["model_tensor_sha256"],
        "tokenizer": tokenizer_ref,
        "precision": "CUDA BF16 autocast, FP32 weights and loss, TF32 off",
        "Bridge": False,
        "Memory": False,
        "optimizer_inherited": False,
        "scheduler_inherited": False,
        "selection": protocol["selection"],
        "training_splits": {"grounding": "train", "language_replay": "train", "assistant_replay": "train"},
        "training_code": [ref(path) for path in (
            Path(__file__), ROOT / "training/m69_grounding.py", ROOT / "training/m68_data.py",
            ROOT / "alice/native/model.py", ROOT / "alice/native/config.py",
        )],
        "language_replay": ref(CLM_REPLAY),
        "assistant_replay": ref(ASSISTANT_REPLAY),
        "planned_targets": counts,
        "planned_grounding_examples": sum(len(step["grounding_case_ids"]) for step in schedule),
        "schedule_sha256": _digest(schedule),
        "schedule": schedule,
    }
    return protocol, batches, plan


def train(checkpoint, output, protocol, batches, plan):
    import numpy as np
    import torch

    from scripts.m68_evaluate import load_candidate
    from training.checkpoint import save_checkpoint, write_json
    from training.m51_engine import tensor_hash
    from training.native_task import adamw_groups, dependency_fingerprint
    from training.resources import ResourceMonitor

    qualification = read(checked(plan["cuda_qualification"]))
    _check_qualification(qualification, plan, batches[0][0].shape)
    dependencies = dependency_fingerprint()
    if (qualification.get("dependencies") != dependencies
            or qualification.get("native_model_sha256") != ref(ROOT / "alice/native/model.py")["sha256"]
            or qualification.get("torch") != torch.__version__
            or qualification.get("torch_cuda") != torch.version.cuda):
        raise ValueError("Training runtime differs from the same-chunk CUDA qualification")
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = protocol["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    monitor = ResourceMonitor(device, protocol["max_vram_gib"], protocol["minimum_free_vram_gib"])
    counts = dict.fromkeys(SOURCES, 0)
    result = {"kind": "alice.m69.pilot-result.v1", "status": "FAIL", "optimizer_updates": 0,
              "CUDA_optimizer_s": 0.0, "eos_targets": 0, "processed_positions": 0,
              "nonpadding_inputs": 0, "supervised_targets_by_source": counts,
              "plan": ref(output / "plan.json"), "dependencies": dependencies,
              "torch": torch.__version__, "torch_cuda": torch.version.cuda}
    try:
        monitor.start()
        torch.cuda.set_per_process_memory_fraction(
            protocol["allocator_cap_gib"] * 1024**3 / monitor.gpu_info["total_memory_bytes"], device)
        model, source = load_candidate(checkpoint, device)
        if source["model_tensor_sha256"] != plan["source_model_tensor_sha256"]:
            raise ValueError("Training initializer differs from the frozen M6.8 candidate")
        result["source"] = source
        model.train()
        if model.bridge_reader is not None:
            raise RuntimeError("Grounding pilot requires Core with Bridge disabled")
        groups, _ = adamw_groups(model, 0.1)
        optimizer = torch.optim.AdamW(groups, lr=protocol["peak_lr"], foreach=False)
        weights = protocol["loss_weights"]
        with (output / "metrics.jsonl").open("x") as journal:
            for step, (inputs, labels) in enumerate(batches):
                if time.monotonic() - start >= protocol["wall_budget_s"]:
                    raise TimeoutError("Fixed grounding pilot wall budget reached")
                snapshot = monitor.snapshot()
                if snapshot["memory_limit_exceeded"] or snapshot["gpu_memory_used_bytes"] is None:
                    raise RuntimeError("Grounding pilot CUDA memory guard triggered")
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                ids, targets = torch.as_tensor(inputs, device=device), torch.as_tensor(labels, device=device)
                learning_rate = _lr(step, protocol)
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids)
                row = plan["schedule"][step]
                for name, count in row["supervised_targets"].items():
                    counts[name] += count
                result["eos_targets"] += row["eos_targets"]
                result["processed_positions"] += inputs.size
                result["nonpadding_inputs"] += row["nonpadding_inputs"]
                losses = _loss_by_source(logits, targets)
                value = sum(weights[name] * losses[name] for name in SOURCES)
                scalar = float(value.detach())
                if not math.isfinite(scalar):
                    raise FloatingPointError("Nonfinite grounding pilot loss")
                value.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
                optimizer.step()
                end.record()
                end.synchronize()
                seconds = begin.elapsed_time(end) / 1000
                result["optimizer_updates"] += 1
                result["CUDA_optimizer_s"] += seconds
                journal.write(json.dumps({
                    "update": step + 1, "lr": learning_rate, "gradient_norm": norm, "loss": scalar,
                    "source_loss": {name: float(loss.detach()) for name, loss in losses.items()},
                    "step_CUDA_s": seconds, **row,
                }, allow_nan=False) + "\n")
                journal.flush()
                del logits, losses, value, ids, targets
        if result["optimizer_updates"] != protocol["updates"] or counts != plan["planned_targets"]:
            raise ValueError("Completed pilot accounting differs from the frozen training schedule")
        if monitor.snapshot()["memory_limit_exceeded"]:
            raise RuntimeError("Grounding pilot exceeded the CUDA memory cap")
        model.to("cpu")
        state = model.state_dict()
        if any(not bool(torch.isfinite(value).all()) for value in state.values()):
            raise FloatingPointError("Nonfinite parameters in completed grounding pilot")
        digest = tensor_hash(model)
        if digest == source["model_tensor_sha256"]:
            raise ValueError("Pilot failed to update Core parameters")
        path = output / "pilot.pt"
        save_checkpoint(path, {
            "format_version": 1, "checkpoint_kind": PILOT_KIND,
            "model": state, "model_tensor_sha256": digest, "origin": source,
            "plan": result["plan"], "optimizer_updates": result["optimizer_updates"],
        })
        result.update(status="PASS", checkpoint=ref(path), model_tensor_sha256=digest)
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result.update(resources=monitor.stop(), gpu=monitor.gpu_info,
                      physical_supervised_targets=sum(counts.values()), wall_s=time.monotonic() - start)
        write_json(output / "result.json", result)
    return result


def load_pilot(path, device):
    """Strict model-only import of a finished pilot for matched evaluation."""
    import torch

    from training.m51_engine import tensor_hash
    from training.m52_models import build_model

    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS) or path.name != "pilot.pt":
        raise ValueError("Owned literal M6.9 pilot path required")
    result = read(path.parent / "result.json")
    if result["status"] != "PASS" or result["checkpoint"] != ref(path):
        raise ValueError("Completed M6.9 pilot checkpoint receipt required")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved["checkpoint_kind"] != PILOT_KIND or saved["plan"] != result["plan"]
            or saved["optimizer_updates"] != result["optimizer_updates"]):
        raise ValueError("M6.9 pilot checkpoint schema/receipt differs")
    plan = read(checked(saved["plan"]))
    source = saved["origin"]
    if (source["checkpoint"] != plan["source"]
            or source["model_tensor_sha256"] != plan["source_model_tensor_sha256"]):
        raise ValueError("M6.9 pilot checkpoint initializer differs from its plan")
    model = build_model("A", {})
    model.load_state_dict(saved["model"], strict=True)
    model.set_bridge_reader(None)
    digest = tensor_hash(model)
    if digest != saved["model_tensor_sha256"] or digest != result["model_tensor_sha256"]:
        raise ValueError("M6.9 pilot Core tensor digest differs")
    return model.to(device), {
        "checkpoint": result["checkpoint"], "checkpoint_kind": PILOT_KIND,
        "model_tensor_sha256": digest, "origin": source, "plan": saved["plan"],
        "optimizer_loaded": False, "production_activated": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cuda-qualification", type=Path,
                        help="Passing same-chunk BF16 receipt for the source and pilot geometry.")
    parser.add_argument("--prepare-only", action="store_true", help="Write the frozen CPU plan and exit.")
    args = parser.parse_args()
    output = args.output.absolute()
    if output.resolve() != output or output.parent != EXPERIMENTS:
        parser.error("Choose a fresh run directory directly under experiments/m6_9")
    if output.exists():
        parser.error("Run directory already exists")
    if not args.prepare_only and args.cuda_qualification is None:
        parser.error("Training requires --cuda-qualification")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from training.checkpoint import write_json

    began = time.monotonic()
    protocol, batches, plan = prepare(args.checkpoint)
    if args.cuda_qualification is not None:
        plan["cuda_qualification"] = ref(args.cuda_qualification)
    output.mkdir(exist_ok=False, parents=True)
    write_json(output / "plan.json", plan)
    if args.prepare_only:
        print(json.dumps({"status": "PASS", "updates_planned": len(batches),
                          "planned_targets": plan["planned_targets"], "optimizer_updates": 0,
                          "preparation_wall_s": time.monotonic() - began, "plan": ref(output / "plan.json")}))
        return
    result = train(args.checkpoint, output, protocol, batches, plan)
    print(json.dumps({key: result[key] for key in ("status", "optimizer_updates", "checkpoint",
          "physical_supervised_targets", "CUDA_optimizer_s", "wall_s", "resources")}))


if __name__ == "__main__":
    main()
