"""Matched M6.9.1 CUDA experiment from the frozen M6.9 model-only endpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import monotonic

from training.m67_common import ROOT, checked, read, ref, sha
from training.m691_protocol import EXPERIMENTS, cache_manifest, fla_origin, load_freeze
from training.m69_training import (
    ASSISTANT_REPLAY, CLM_REPLAY, SOURCES, _assistant_rows, _batch,
    _digest, _language_rows, _loss_by_source, _lr, load_pilot,
)

M69_SOURCE = ROOT / "experiments/m6_9/pilot-v1/pilot.pt"
M69_CHECKPOINT = {
    "path": str(M69_SOURCE.relative_to(ROOT)),
    "sha256": "d6c3b211578c70d26b903faa9ed9c4da9661c34824795407879b11627dbc1cf3",
    "bytes": 551900967,
}
M69_TENSORS = "9c2545367de5054f6fb38de304d9d38b99cc29de32cce70619e8b7bd5957566b"
FLA_COMMIT = "f2ca71c0afb3254b564471e152e73ba5d1cddcaa"
ARMS = ("A", "B")
GEOMETRY = (16, 256)
CANDIDATE_KIND = "alice.m691.key-binding-model.v1"


def _protocol(config):
    value = config["training"]
    if (type(value["seed"]) is not int or not 0 <= value["seed"] < 2**32 - 2
            or type(value["updates"]) is not int or not 2 < value["updates"] <= 128
            or type(value["warmup_updates"]) is not int
            or not 0 < value["warmup_updates"] < value["updates"] - 1
            or value["batch_size"] != GEOMETRY[0]
            or value["sequence_length"] != GEOMETRY[1]
            or not 0 < value["peak_lr"] <= 1e-4 or not 0 < value["wall_budget_s"] <= 600
            or not 0 < value["minimum_free_vram_gib"] <= value["allocator_cap_gib"]
            <= value["max_vram_gib"] <= 28
            or set(value["loss_weights"]) != set(SOURCES)
            or not all(math.isfinite(weight) and weight > 0 for weight in value["loss_weights"].values())
            or not math.isclose(sum(value["loss_weights"].values()), 1.0)):
        raise ValueError("Invalid bounded M6.9.1 training protocol")
    return value


def _frozen(freeze_path):
    freeze_ref = ref(freeze_path)
    frozen = load_freeze(checked(freeze_ref))
    config = read(checked(frozen["config"]))
    digest = frozen["holdout_sha256"]
    if (len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest)
            or frozen["sources"]["m69"] != M69_CHECKPOINT or config["m69_model_tensor_sha256"] != M69_TENSORS):
        raise ValueError("A frozen M6.9.1 holdout digest is required before CUDA work")
    return freeze_ref, frozen, _protocol(config)


def _m69_source(device):
    checked(M69_CHECKPOINT)
    model, origin = load_pilot(M69_SOURCE, device)
    if origin["checkpoint"] != M69_CHECKPOINT or origin["model_tensor_sha256"] != M69_TENSORS:
        raise ValueError("The frozen M6.9 model-only initializer differs")
    return model, origin


def _group_packets(cases, count):
    if len(cases) != count * 14 or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("Expected one complete RU and EN group per update with unique case IDs")
    groups = [cases[i:i + 14] for i in range(0, len(cases), 14)]
    for group in groups:
        for language, part in (("ru", group[:7]), ("en", group[7:])):
            if any(case.language != language for case in part) or len({case.group_id for case in part}) != 1:
                raise ValueError("The training dataset has an incomplete or unordered language group")
    return groups


def _batch_plan(protocol, tokenizer, tokenizer_ref, cases_by_arm):
    import numpy as np

    from training.m68_data import encode_document

    count = protocol["updates"]
    pairs = [_group_packets(cases_by_arm[arm], count) for arm in ARMS]
    permutation = list(range(count))
    random.Random(protocol["seed"] + 2).shuffle(permutation)
    replay = list(zip(_language_rows(protocol, tokenizer_ref), _assistant_rows(protocol, tokenizer_ref), strict=True))
    batches, schedule = {arm: [] for arm in ARMS}, {arm: [] for arm in ARMS}
    length = protocol["sequence_length"]
    for step, index in enumerate(permutation):
        arrays_by_arm = []
        matched_ids = []
        for arm, groups in zip(ARMS, pairs, strict=True):
            cases = groups[index]
            matched_ids.append([case.group_id for case in cases])
            rows = []
            for case in cases:
                example = encode_document(tokenizer, case.messages)
                rows.append((case.case_id, example["input_ids"], example["labels"]))
            clm, assistant = replay[step]
            ids, labels = _batch([*rows, clm, assistant], length, tokenizer.pad_token_id)
            if ids.shape != GEOMETRY:
                raise ValueError("Matched training must use the qualified B16 by T256 geometry")
            arrays_by_arm.append((ids, labels))
            batches[arm].append((ids, labels))
            masks = (labels[:-2], labels[-2:-1], labels[-1:])
            schedule[arm].append({
                "grounding_case_ids": [row[0] for row in rows],
                "language_replay_id": clm[0], "assistant_replay_id": assistant[0],
                "supervised_targets": {kind: int((mask != -100).sum())
                                       for kind, mask in zip(SOURCES, masks, strict=True)},
                "eos_targets": int((labels == tokenizer.eos_token_id).sum()),
                "nonpadding_inputs": int((ids != tokenizer.pad_token_id).sum()),
                "batch_sha256": hashlib.sha256(ids.tobytes() + labels.tobytes()).hexdigest(),
            })
        (left_ids, left), (right_ids, right) = arrays_by_arm
        if (matched_ids[0] != matched_ids[1]
                or not np.array_equal((left[:-2] != -100).sum(axis=1), (right[:-2] != -100).sum(axis=1))
                or not np.array_equal(left == tokenizer.eos_token_id, right == tokenizer.eos_token_id)
                or not np.array_equal(left_ids == tokenizer.pad_token_id, right_ids == tokenizer.pad_token_id)
                or not np.array_equal(left[-2:], right[-2:]) or not np.array_equal(left_ids[-2:], right_ids[-2:])):
            raise ValueError("A/B packets must match groups, target counts by row and replay token-for-token")
    counts = {key: sum(step["supervised_targets"][key] for step in schedule["A"]) for key in SOURCES}
    return batches, schedule, counts


def prepare(freeze_path):
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_data import build_training_cases
    from training.m69_grounding import suite_sha256

    freeze, frozen, protocol = _frozen(freeze_path)
    tokenizer_ref = frozen["sources"]["tokenizer"]
    tokenizer = NativeTokenizer(checked(tokenizer_ref))
    cases = {arm: build_training_cases(arm, tokenizer, groups_per_language=protocol["updates"]) for arm in ARMS}
    training_digests = {arm: suite_sha256(records) for arm, records in cases.items()}
    if training_digests != frozen["training_sha256"]:
        raise ValueError("Training examples match neither the frozen A/B dataset digests nor their ordering")
    batches, schedule, counts = _batch_plan(protocol, tokenizer, tokenizer_ref, cases)
    plan = {
        "kind": "alice.m691.key-binding-training-plan.v1", "config": frozen["config"], "freeze": freeze,
        "training_sha256": training_digests,
        "source": M69_CHECKPOINT, "source_model_tensor_sha256": M69_TENSORS, "tokenizer": tokenizer_ref,
        "geometry": list(GEOMETRY), "Bridge": False, "Memory": False,
        "training_code": [ref(path) for path in (
            Path(__file__), ROOT / "training/m691_data.py", ROOT / "training/m69_training.py",
            ROOT / "alice/native/model.py", ROOT / "alice/native/config.py",
        )],
        "language_replay": ref(CLM_REPLAY), "assistant_replay": ref(ASSISTANT_REPLAY),
        "planned_targets_per_arm": counts, "planned_updates_per_arm": protocol["updates"],
        "optimizer": {"name": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.1,
                      "clip_norm": 1.0, "foreach": False, "inherited": False},
        "schedule_sha256": _digest(schedule), "schedule": schedule,
    }
    return protocol, batches, plan


def _autotune_snapshot():
    path = Path(os.environ.get("TRITON_CACHE_DIR", ".")).absolute()
    scratch = ROOT / ".scratch"
    if path.resolve() != path or not (path.is_relative_to(scratch) or path.is_relative_to(EXPERIMENTS)):
        raise ValueError("Use a working archive copy under .scratch or experiments/m6_9_1")
    manifest = cache_manifest(path)
    if not manifest["count"]:
        raise ValueError("Training requires a populated Triton archive copy")
    return {"path": str(path.relative_to(ROOT)), **manifest}


def _runtime():
    import torch

    from training.native_task import dependency_fingerprint

    dependencies = dependency_fingerprint()
    commit = fla_origin()["commit"]
    previous = read(M69_SOURCE.parent / "result.json")
    if (commit != FLA_COMMIT or dependencies != previous["dependencies"]
            or torch.__version__ != previous["torch"] or torch.version.cuda != previous["torch_cuda"]
            or os.environ.get("TRITON_F32_DEFAULT") is not None
            or os.environ.get("NVIDIA_TF32_OVERRIDE") is not None
            or os.environ["CUBLAS_WORKSPACE_CONFIG"] != ":4096:8"):
        raise ValueError("The installed FLA, Torch or CUDA runtime differs from M6.9")
    return {
        "dispatch": "chunk", "precision": "bf16", "weights": "fp32", "loss": "fp32",
        "torch_matmul_tf32": False, "torch_cudnn_tf32": False, "deterministic_algorithms": True,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "dependencies": dependencies,
        "fla_commit": commit, "native_model_sha256": sha(ROOT / "alice/native/model.py"),
        "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "triton_fp32_default": os.environ.get("TRITON_F32_DEFAULT"),
        "nvidia_tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"),
    }


def _same_cache(old, current):
    if ((old.get("path") is not None and old["path"] != current["path"])
            or any(current["records"].get(path) != record for path, record in old["records"].items())):
        raise ValueError("The qualified Triton archive path or stored autotune entries changed")


def _configure_cuda(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _monitor(protocol):
    from training.resources import ResourceMonitor

    return ResourceMonitor("cuda:0", protocol["max_vram_gib"], protocol["minimum_free_vram_gib"])


def _start_monitor(monitor, protocol):
    import torch

    monitor.start()
    torch.cuda.set_per_process_memory_fraction(
        protocol["allocator_cap_gib"] * 1024**3 / monitor.gpu_info["total_memory_bytes"])


def qualify(freeze_path, output):
    import torch

    from scripts.m69_kda_numerics import PROTOCOL, PROTOCOL_SHA, metric
    from scripts.m69_kda_qualify import same_chunk_backward
    from training.checkpoint import write_json
    from training.m51_engine import tensor_hash
    from training.m68_inference import full_prefix

    if sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("The historical numerical tolerance digest differs")
    freeze, frozen, protocol = _frozen(freeze_path)
    prior_cache = _autotune_snapshot()
    _same_cache(frozen["training_autotune"], prior_cache)
    runtime = _runtime()
    _configure_cuda(protocol["seed"])
    monitor = _monitor(protocol)
    result = {"status": "FAIL", "freeze": freeze, "runtime": runtime, "source": M69_CHECKPOINT,
              "source_model_tensor_sha256": M69_TENSORS, "historical_m652_gate": "FAIL",
              "geometry": list(GEOMETRY), "autotune_before": prior_cache, "optimizer_updates": 0}
    output.mkdir(parents=True)
    try:
        _start_monitor(monitor, protocol)
        model, origin = _m69_source("cuda:0")
        model.eval()
        ids = torch.randint(7, model.config.vocab_size, GEOMETRY, device="cuda",
                            generator=torch.Generator(device="cuda").manual_seed(6505))
        tolerance = read(PROTOCOL)
        gradient = same_chunk_backward(model, ids, tolerance)
        actual = full_prefix(model, ids)
        cut = GEOMETRY[1] // 2
        future = ids.clone()
        future[:, cut:] = 7 + (future[:, cut:] - 7 + 271) % (model.config.vocab_size - 7)
        changed = full_prefix(model, future)
        causality = metric(changed[:, :cut], actual[:, :cut], tolerance, exact=True)
        isolated = ids.clone()
        isolated[0] = 7 + (isolated[0] - 7 + 137) % (model.config.vocab_size - 7)
        alternative = full_prefix(model, isolated)
        batch = metric(alternative[1:], actual[1:], tolerance, exact=True)
        result.update(origin=origin, gradient=gradient, causality=causality, batch_isolation=batch,
                      positive_controls={"causality": not torch.equal(changed[:, cut:], actual[:, cut:]),
                                         "batch": not torch.equal(alternative[0], actual[0])},
                      same_model_tensors=tensor_hash(model) == M69_TENSORS)
        if (not all(row["passed"] for row in (gradient, causality, batch))
                or not all(result["positive_controls"].values()) or not result["same_model_tensors"]
                or monitor.snapshot()["memory_limit_exceeded"]):
            raise RuntimeError("The frozen M6.9 source failed its same-chunk BF16 CUDA qualification")
        _same_cache(prior_cache, _autotune_snapshot())
        result["status"] = "PASS"
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result.update(resources=monitor.stop(), GPU=monitor.gpu_info, autotune_after=_autotune_snapshot())
        write_json(output / "result.json", result)
    return result


def _admit(qualification, plan, runtime, cache):
    if (qualification.get("status") != "PASS" or qualification.get("freeze") != plan["freeze"]
            or qualification.get("source") != plan["source"]
            or qualification.get("source_model_tensor_sha256") != plan["source_model_tensor_sha256"]
            or qualification.get("geometry") != plan["geometry"]
            or qualification.get("runtime") != runtime
            or qualification.get("historical_m652_gate") != "FAIL"
            or not all(qualification.get(key, {}).get("passed") is True
                       for key in ("gradient", "causality", "batch_isolation"))):
        raise ValueError("Training requires a matching same-chunk BF16 qualification")
    _same_cache(qualification["autotune_after"], cache)


def _run_arm(arm, output, protocol, packets, plan, plan_ref):
    import torch

    from training.checkpoint import save_checkpoint, write_json
    from training.m51_engine import tensor_hash
    from training.native_task import adamw_groups

    _configure_cuda(protocol["seed"])
    monitor = _monitor(protocol)
    output.mkdir()
    start = monotonic()
    result = {"kind": "alice.m691.key-binding-arm.v1", "status": "FAIL", "arm": arm,
              "plan": plan_ref, "optimizer_updates": 0, "CUDA_optimizer_s": 0.0,
              "physical_supervised_targets_by_source": dict.fromkeys(SOURCES, 0),
              "processed_positions": 0, "nonpadding_inputs": 0, "eos_targets": 0}
    try:
        _start_monitor(monitor, protocol)
        model, origin = _m69_source("cuda:0")
        model.train()
        result["origin"] = origin
        kda = [layer.mixer.layer for kind, layer in zip(model.config.layer_types, model.layers, strict=True)
               if kind == "kda"]
        if (model.bridge_reader is not None or model.config.backend not in {"auto", "fla"}
                or any(not layer.training or layer.mode != "chunk" for layer in kda)):
            raise RuntimeError("The source must use chunk KDA with Bridge disabled")
        groups, _ = adamw_groups(model, 0.1)
        optimizer = torch.optim.AdamW(groups, lr=protocol["peak_lr"], foreach=False)
        weights = protocol["loss_weights"]
        with (output / "metrics.jsonl").open("x") as journal:
            for step, (inputs, targets) in enumerate(packets):
                if monotonic() - start >= protocol["wall_budget_s"]:
                    raise TimeoutError("This M6.9.1 arm reached its fixed wall budget")
                snapshot = monitor.snapshot()
                if snapshot["memory_limit_exceeded"] or snapshot["telemetry_status"] != "nvml":
                    raise RuntimeError("CUDA memory cap or telemetry check failed")
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                ids = torch.as_tensor(inputs, device="cuda")
                labels = torch.as_tensor(targets, device="cuda")
                lr = _lr(step, protocol)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(ids)
                row = plan["schedule"][arm][step]
                for name, count in row["supervised_targets"].items():
                    result["physical_supervised_targets_by_source"][name] += count
                result["processed_positions"] += inputs.size
                result["nonpadding_inputs"] += row["nonpadding_inputs"]
                result["eos_targets"] += row["eos_targets"]
                losses = _loss_by_source(logits, labels)
                loss = sum(weights[name] * losses[name] for name in SOURCES)
                scalar = float(loss.detach())
                if not math.isfinite(scalar):
                    raise FloatingPointError("Nonfinite M6.9.1 training loss")
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
                optimizer.step()
                end.record()
                end.synchronize()
                seconds = begin.elapsed_time(end) / 1000
                result["CUDA_optimizer_s"] += seconds
                result["optimizer_updates"] += 1
                journal.write(json.dumps({"update": step + 1, "lr": lr, "loss": scalar, "gradient_norm": norm,
                                          "source_loss": {key: float(value.detach()) for key, value in losses.items()},
                                          "step_CUDA_s": seconds, **row}, allow_nan=False) + "\n")
                journal.flush()
                del logits, loss, losses, ids, labels
        if (result["optimizer_updates"] != plan["planned_updates_per_arm"]
                or result["physical_supervised_targets_by_source"] != plan["planned_targets_per_arm"]
                or monitor.snapshot()["memory_limit_exceeded"]):
            raise RuntimeError("The completed arm differs from the matched budget or memory cap")
        del optimizer
        model.zero_grad(set_to_none=True)
        model.cpu()
        state = model.state_dict()
        if any(not bool(torch.isfinite(weight).all()) for weight in state.values()):
            raise FloatingPointError("Nonfinite M6.9.1 endpoint parameters")
        digest = tensor_hash(model)
        if digest == M69_TENSORS:
            raise RuntimeError("The endpoint matches the untrained initializer")
        path = output / "candidate.pt"
        save_checkpoint(path, {"format_version": 1, "checkpoint_kind": CANDIDATE_KIND, "arm": arm,
                               "model": state, "model_tensor_sha256": digest, "source": M69_CHECKPOINT,
                               "plan": plan_ref, "optimizer_updates": result["optimizer_updates"]})
        result.update(status="PASS", checkpoint=ref(path), model_tensor_sha256=digest)
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result.update(resources=monitor.stop(), GPU=monitor.gpu_info, wall_s=monotonic() - start,
                      physical_supervised_targets=sum(result["physical_supervised_targets_by_source"].values()))
        write_json(output / "result.json", result)
    return result


def train(freeze_path, qualification_path, output):
    import torch

    from training.checkpoint import write_json

    protocol, batches, plan = prepare(freeze_path)
    qualification_ref = ref(qualification_path)
    qualification = read(checked(qualification_ref))
    runtime = _runtime()
    cache = _autotune_snapshot()
    _admit(qualification, plan, runtime, cache)
    output.mkdir(parents=True)
    plan.update(runtime=runtime, qualification=qualification_ref, autotune_before=cache)
    write_json(output / "plan.json", plan)
    plan_ref = ref(output / "plan.json")
    result = {"status": "FAIL", "plan": plan_ref, "arms": {}, "historical_m652_gate": "FAIL"}
    try:
        for arm in ARMS:
            arm_cache = _autotune_snapshot()
            _same_cache(cache, arm_cache)
            receipt = _run_arm(arm, output / arm, protocol, batches[arm], plan, plan_ref)
            result["arms"][arm] = {key: receipt[key] for key in (
                "checkpoint", "model_tensor_sha256", "optimizer_updates", "physical_supervised_targets", "wall_s",
            )}
            arm_after = _autotune_snapshot()
            _same_cache(arm_cache, arm_after)
            result["arms"][arm]["autotune_added"] = sorted(arm_after["records"].keys() - arm_cache["records"].keys())
            torch.cuda.empty_cache()
        _same_cache(cache, _autotune_snapshot())
        result["status"] = "PASS"
    except BaseException as error:
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["autotune_after"] = _autotune_snapshot()
        write_json(output / "result.json", result)
    return result


def load_candidate(path, device):
    """Load a strictly verified local W_core endpoint from a completed A/B run."""
    import torch

    from training.m51_engine import tensor_hash
    from training.m52_models import build_model

    path = Path(path).absolute()
    if (path.resolve() != path or not path.is_relative_to(EXPERIMENTS)
            or path.parent.name not in ARMS or path.name != "candidate.pt"):
        raise ValueError("Select a literal M6.9.1 candidate.pt checkpoint")
    result = read(path.parent / "result.json")
    pair = read(path.parent.parent / "result.json")
    identity = ref(path)
    if (result["status"] != "PASS" or pair["status"] != "PASS"
            or result["checkpoint"] != identity or pair["arms"][result["arm"]]["checkpoint"] != identity
            or pair["plan"] != result["plan"]):
        raise ValueError("The complete paired run and a matching successful arm receipt are required")
    plan = read(checked(result["plan"]))
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved["checkpoint_kind"] != CANDIDATE_KIND or saved["arm"] != path.parent.name
            or saved["plan"] != result["plan"] or saved["source"] != M69_CHECKPOINT
            or saved["optimizer_updates"] != plan["planned_updates_per_arm"]):
        raise ValueError("The checkpoint schema, source or training schedule differs")
    model = build_model("A", {})
    model.load_state_dict(saved["model"], strict=True)
    model.set_bridge_reader(None)
    digest = tensor_hash(model)
    if digest != saved["model_tensor_sha256"] or digest != result["model_tensor_sha256"]:
        raise ValueError("The endpoint W_core tensor digest differs")
    return model.to(device), {"checkpoint": identity, "arm": saved["arm"], "source": saved["source"],
                              "model_tensor_sha256": digest, "plan": saved["plan"], "freeze": plan["freeze"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--qualify", action="store_true")
    mode.add_argument("--cuda-qualification", type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.resolve() != output or output.parent != EXPERIMENTS or output.exists():
        parser.error("Choose a new run directory under experiments/m6_9_1")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.prepare_only:
        from training.checkpoint import write_json

        _, _, plan = prepare(args.freeze)
        output.mkdir(parents=True)
        write_json(output / "plan.json", plan)
        result = {"status": "PASS", "plan": ref(output / "plan.json"),
                  "planned_targets_per_arm": plan["planned_targets_per_arm"], "optimizer_updates": 0}
    elif args.qualify:
        qualified = qualify(args.freeze, output)
        result = {key: qualified[key] for key in ("status", "geometry", "resources")}
    else:
        result = train(args.freeze, args.cuda_qualification, output)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
