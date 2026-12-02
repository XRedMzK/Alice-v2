"""Single-process, single-device training of a small infrastructure probe."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import random
import signal
import subprocess
import sys
import threading
import time
import warnings

import numpy as np
import torch

from .checkpoint import capture_rng, load_checkpoint, restore_rng, save_checkpoint, write_json, atomic_write
from .config import validate_config
from .resources import ResourceMonitor, MemoryBudgetError
from .synthetic import SyntheticRegression, make_datasets, StatefulBatchStream
from . import native_task


def _uses_native(config):
    return config.get("task", {}).get("kind", "synthetic") in ("native_lm", "text_sft", "online_sft", "causal_lm")


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment_metadata(config: dict, monitor: ResourceMonitor) -> dict:
    versions = {}
    for package in ("torch", "numpy", "PyYAML", "nvidia-ml-py", "pytest"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    specification = Path(__file__).resolve().parents[1] / "alice-v2-refactored.json"
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "versions": versions,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if config["experiment"]["device"].startswith("cuda") else None,
        "gpu": monitor.gpu_info,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "architecture_sha256": hashlib.sha256(specification.read_bytes()).hexdigest() if specification.exists() else None,
        "config": config,
        "scope": "Synthetic infrastructure probe, not Alice Core/Bridge/Memory",
    }
    if _uses_native(config):
        text_sft = config["task"]["kind"] in ("text_sft", "online_sft")
        metadata["scope"] = ("Alice Native Core response-masked text SFT; text-target transfer, no automatic capability claim" if text_sft
                             else "Alice Native Core numerical next-token training fixture; no language capability claim")
        metadata["native_dependencies"] = native_task.dependency_fingerprint()
        metadata["precision"] = "fp32_parameters_bf16_autocast" if config["task"]["autocast_bf16"] and config["experiment"]["device"].startswith("cuda") else "fp32"
        metadata["native_profile"] = config["native_model"]
        if config["task"]["kind"] == "online_sft":
            metadata["scope"] = "Alice Native Core online response-masked SFT; fresh deterministic examples and dev-only stopping"
        if config["task"]["kind"] == "causal_lm":
            metadata["scope"] = "Alice Native Core random-initialized document-local causal LM; all nonpadding next tokens, no Bridge/Memory"
            metadata["clm_sources"] = config["clm_data"]["source_sha256"]
            metadata["initialization"] = {"kind":"random", "seed":config["experiment"]["seed"], "candidate":None}
    return metadata


@contextmanager
def _signals():
    state = {"requested": None}
    previous = {}
    if threading.current_thread() is threading.main_thread():
        def request_stop(number, _frame):
            state["requested"] = signal.Signals(number).name
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.signal(number, request_stop)
    try:
        yield state
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _compatible(config: dict) -> dict:
    # Old M0 checkpoints predate task/native_model fields; normalize their
    # documented defaults rather than rejecting compatible synthetic state.
    result = validate_config(config)
    result["experiment"].pop("name", None)
    result["experiment"].pop("output_dir", None)
    return result


def _fingerprint(metadata: dict) -> dict:
    gpu = metadata["gpu"] or {}
    result = {
        "python": metadata["python"], "versions": metadata["versions"],
        "cuda_runtime": metadata["cuda_runtime"], "cudnn": metadata["cudnn"],
        "gpu_name": gpu.get("name"), "gpu_uuid": gpu.get("uuid"),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if "native_dependencies" in metadata:
        result["native_dependencies"] = metadata["native_dependencies"]
        result["precision"] = metadata["precision"]
    return result


def _minimum_allocation_bytes(config: dict) -> int:
    """Conservative *lower bound*, not an estimate of CUDA workspace overhead."""
    if _uses_native(config):
        return native_task.minimum_allocation_bytes(config)
    model, data, options = config["model"], config["data"], config["training"]
    inputs, hidden, outputs = model["input_dim"], model["hidden_dim"], model["output_dim"]
    parameters = (inputs + 1) * hidden + (hidden + 1) * outputs
    # FP32 weights + gradients + two Adam moments, validation inputs/targets,
    # and at least one batch's activations; backend temporary storage is extra.
    return 4 * (4 * parameters + data["validation_samples"] * (inputs + outputs)
                + options["batch_size"] * (inputs + hidden + outputs))


def _finite_loss(value: torch.Tensor) -> float:
    result = float(value.detach().item())
    if not math.isfinite(result):
        raise FloatingPointError("Non-finite loss: the last completed checkpoint is preserved")
    return result


def _scheduler(optimizer, options):
    """Keep the original M0 state format when warmup is disabled.

    Warmup starts at base_lr/warmup_steps; the last warmup update and the
    first cosine update use base_lr. The next-step LR reaches zero after
    the fixed planned max_steps, including when a run is paused/resumed.
    """
    warmup = options["warmup_steps"]
    if warmup == 0:
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=options["max_steps"])
    duration = options["max_steps"] - warmup

    def multiplier(completed):
        if completed < warmup:
            return (completed + 1) / warmup
        progress = min(1.0, max(0.0, (completed - warmup) / duration))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def _resource_interval(start, end):
    """Difference of measured counters, never a claim about an isolated process."""
    coverage = max(0.0, end["gpu_power_coverage_s"] - start["gpu_power_coverage_s"])
    energy = None
    if coverage > 0 and end["gpu_energy_wh"] is not None and start["gpu_energy_wh"] is not None:
        energy = max(0.0, end["gpu_energy_wh"] - start["gpu_energy_wh"])
    return {"monitor_wall_time_s": max(0.0, end["wall_time_s"] - start["wall_time_s"]),
            "gpu_power_coverage_s": coverage, "gpu_energy_wh": energy,
            "gpu_average_power_w": energy * 3600 / coverage if energy is not None and coverage > 0 else None}


def _new_early_state():
    return {"version": 1, "best_quality": None, "best_step": None,
            "best_checkpoint_ref": None, "stale_evaluations": 0,
            "consecutive_successes": 0, "last_evaluated_step": None,
            "stop_reason": None, "history": []}


def _quality_improves(current, reference, options):
    """Lexicographic dev progress with predeclared indifference tolerances."""
    if reference is None:
        return True
    deltas = [options[key] for key in ("exact_min_delta", "char_min_delta", "length_min_delta")]
    for value, previous, delta in zip(current, reference, deltas):
        difference = value - previous
        if difference > delta + 1e-12 or (delta > 0 and difference >= delta - 1e-12):
            return True
        if difference < -delta - 1e-12 or (delta > 0 and difference <= -delta + 1e-12):
            return False
    return False


def _update_early_state(state, metrics, step, options):
    """Persist all decisions; resuming never resets patience or success streaks."""
    if state["last_evaluated_step"] is not None and step <= state["last_evaluated_step"]:
        raise ValueError("Dev early-stopping evaluations must have increasing completed steps")
    quality = [metrics[key] for key in ("exact_accuracy", "character_accuracy", "length_accuracy")]
    if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 for value in quality):
        raise ValueError("Dev early-stopping qualities must be finite proportions")
    improved = _quality_improves(quality, state["best_quality"], options)
    if improved:
        state["best_quality"], state["best_step"] = quality, step
        state["stale_evaluations"] = 0
    elif step >= options["min_steps"]:
        state["stale_evaluations"] += 1
    else:
        state["stale_evaluations"] = 0
    threshold = options["success_exact_threshold"]
    success = (threshold is not None and step >= options["success_min_steps"]
               and quality[0] >= threshold and quality[2] >= options["success_length_threshold"])
    state["consecutive_successes"] = state["consecutive_successes"] + 1 if success else 0
    if state["consecutive_successes"] >= options["success_consecutive"]:
        state["stop_reason"] = "dev_success"
    elif step >= options["min_steps"] and state["stale_evaluations"] >= options["patience"]:
        state["stop_reason"] = "dev_plateau"
    state["last_evaluated_step"] = step
    state["history"].append({"step": step, "quality": quality, "improved": improved,
                             "stale_evaluations": state["stale_evaluations"],
                             "consecutive_successes": state["consecutive_successes"],
                             "stop_reason": state["stop_reason"]})
    return improved


def _recover_online_journal(path, step):
    """Discard records after the durable checkpoint, never hide middle corruption."""
    if not path.exists():
        return
    lines = path.read_bytes().splitlines(keepends=True)
    kept, previous = [], 0
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if index == len(lines) - 1 and not line.endswith(b"\n"):
                continue
            raise ValueError("Online train journal contains a corrupt complete record")
        current = row.get("step")
        if type(current) is not int or current <= previous:
            raise ValueError("Online train journal steps must be strictly increasing")
        previous = current
        if current <= step:
            kept.append(line if line.endswith(b"\n") else line + b"\n")
    repaired = b"".join(kept)
    if repaired != path.read_bytes():
        atomic_write(path, lambda handle: handle.write(repaired))


def _state_equal(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return isinstance(right, dict) and left.keys() == right.keys() and all(_state_equal(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return type(left) is type(right) and len(left) == len(right) and all(_state_equal(a, b) for a, b in zip(left, right))
    return left == right


def _cpu_state(value):
    """Read-only snapshots for comparing restored Adam tensors across devices."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


def _file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def train(config: dict, *, resume: str | Path | None = None,
          stop_after_steps: int | None = None) -> dict:
    """Run a short probe; stop_after_steps limits this invocation, not its schedule.

    Resume requires the same numerical configuration and software/device environment.
    Metrics beyond the saved step are discarded on recovery after a process crash.
    """
    config = validate_config(config)
    if stop_after_steps is not None and (type(stop_after_steps) is not int or stop_after_steps < 1):
        raise ValueError("stop_after_steps must be positive")
    experiment, options = config["experiment"], config["training"]
    device = torch.device(experiment["device"])
    if device.type == "cuda" and experiment["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(experiment["deterministic"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = experiment["deterministic"]
    torch.set_num_threads(1)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    random.seed(experiment["seed"])
    np.random.seed(experiment["seed"])
    torch.manual_seed(experiment["seed"])
    run_dir = Path(experiment["output_dir"]) / experiment["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Experiment already running: {run_dir}") from exc
        if resume is None and any(p.name != ".lock" for p in run_dir.iterdir()):
            raise FileExistsError(f"Experiment directory already contains results: {run_dir}")
        with _signals() as stop:
            return _run(config, device, run_dir, resume, stop_after_steps, stop)


def _run(config, device, run_dir, resume, stop_after_steps, stop):
    options = config["training"]
    monitor = ResourceMonitor(device, **config["resources"])
    monitor.min_free_bytes = max(monitor.min_free_bytes, _minimum_allocation_bytes(config))
    checkpoint_path = run_dir / "checkpoint.pt"
    metrics_path = run_dir / "metrics.jsonl"
    journal_path = run_dir / "train_stream.jsonl"
    step = 0
    session_start_step = 0
    elapsed_before = 0.0
    energy_before = 0.0
    coverage_before = 0.0
    power_samples_before = 0
    peak_before = {}
    quality = None
    initial_validation_loss = None
    last_validation_loss = None
    status = "completed"
    resume_state = None
    completed_supervised_tokens = 0
    completed_input_tokens = 0
    completed_actual_input_tokens = completed_eos_tokens = completed_target_raw_bytes = 0
    clm_probe_cache = None
    final_cpu_snapshot = None
    session_first_step = None
    warmed_start = None
    online = config["task"]["kind"] == "online_sft"
    clm = config["task"]["kind"] == "causal_lm"
    clm_state = {"version":1,"best_validation_loss":None,"best_step":None,"best_checkpoint_ref":None,"history":[]}
    initial_model_sha256 = None
    early_options = config["early_stopping"]
    early_state = _new_early_state()
    resume_source_sha256 = None
    try:
        # Preflight is before model and optimizer allocations. The free-memory
        # requirement is an explicit lower bound, not a guarantee against OOM.
        monitor.preflight()
        if clm:
            from . import causal_task
            if device.type == "cuda" and monitor.gpu_info.get("power_limit_w") != 400.:
                raise RuntimeError("Causal LM requires the existing measured400W limit; no adjustment attempted")
            monitor.start()
        online_backend = None
        explicit_recall = False
        if online:
            from .online_task import backend_name, stream_backend
            online_backend = stream_backend(config["online_data"]["manifest_path"])
            explicit_recall = backend_name(config["online_data"]["manifest_path"]) == "m42"
            if explicit_recall and device.type == "cuda":
                power_limit = monitor.gpu_info.get("power_limit_w")
                if power_limit is None or abs(power_limit - 400.) > .1:
                    raise RuntimeError("Explicit Recall requires the existing measured 400W power limit; no adjustment is attempted")
        metadata = environment_metadata(config, monitor)
        if resume is not None:
            if online or clm:
                resume_source_sha256 = _file_sha256(resume)
            resume_state = load_checkpoint(Path(resume))
            if _compatible(resume_state["config"]) != _compatible(config):
                raise ValueError("Resume configuration differs from checkpoint")
            if resume_state["environment_fingerprint"] != _fingerprint(metadata):
                raise ValueError("Resume software/GPU environment differs from checkpoint")
            step = int(resume_state["step"])
            if not 0 <= step <= options["max_steps"]:
                raise ValueError("Checkpoint step outside configured schedule")
            session_start_step = step
            cumulative = resume_state["resources"]
            elapsed_before = cumulative["total_wall_time_s"]
            energy_before = cumulative["total_gpu_energy_wh"] or 0.0
            coverage_before = cumulative["total_gpu_power_coverage_s"]
            power_samples_before = cumulative["total_gpu_power_samples"]
            peak_before = cumulative
            quality = resume_state["quality"]
            initial_validation_loss = resume_state["initial_validation_loss"]
            last_validation_loss = resume_state["last_validation_loss"]
            completed_supervised_tokens = resume_state.get("completed_supervised_tokens", 0)
            completed_input_tokens = resume_state.get("completed_input_tokens", 0)
            if clm:
                completed_actual_input_tokens = resume_state["completed_actual_input_tokens"]
                completed_eos_tokens = resume_state["completed_eos_tokens"]
                completed_target_raw_bytes = resume_state["completed_target_raw_bytes"]
            if clm:
                clm_state = resume_state["clm_state"]
                if set(clm_state) != {"version","best_validation_loss","best_step","best_checkpoint_ref","history"} or clm_state["version"] != 1:
                    raise ValueError("CLM checkpoint dev-selection state differs")
                initial_model_sha256 = resume_state["initial_model_sha256"]
                _recover_online_journal(journal_path, step)
            if online:
                early_state = resume_state.get("early_stopping_state")
                if (not isinstance(early_state, dict) or set(early_state) != set(_new_early_state())
                        or early_state["version"] != 1
                        or (early_state["last_evaluated_step"] is not None
                            and not 0 <= early_state["last_evaluated_step"] <= step)):
                    raise ValueError("Online checkpoint early-stopping state is missing or incompatible")
                _recover_online_journal(journal_path, step)
            if config["task"]["kind"] == "native_lm" and "completed_supervised_tokens" not in resume_state:
                completed_supervised_tokens = completed_input_tokens = step * options["batch_size"] * config["task"]["sequence_length"]
            # Discard metrics newer than this durable state, including a partial
            # final JSONL line after a hard kill. Preserve the old log for review.
            if metrics_path.exists():
                raw = metrics_path.read_bytes()
                retained = []
                for line in raw.splitlines():
                    try:
                        record = json.loads(line)
                    except (ValueError, UnicodeDecodeError):
                        continue
                    if record.get("step", step + 1) <= step:
                        retained.append(line + b"\n")
                if b"".join(retained) != raw:
                    atomic_write(run_dir / f"metrics-before-resume-{time.time_ns()}.jsonl", lambda h: h.write(raw))
                    atomic_write(metrics_path, lambda h: h.write(b"".join(retained)))
        native = _uses_native(config)
        text_sft = config["task"]["kind"] in ("text_sft", "online_sft")
        if clm:
            stream = causal_task.CLMBatchStream(config)
            val_corpus = causal_task.corpus(config, "validation")
        elif online:
            from . import text_task
            stream = online_backend.OnlineBatchStream(config)
            val_x, val_y, dev_records = online_backend.make_dev(config)
        elif text_sft:
            from . import text_task
            datasets = text_task.make_datasets(config)
        else:
            datasets = native_task.make_datasets(config) if native else make_datasets(config)
        if not online and not clm:
            stream = StatefulBatchStream(datasets[0], datasets[1], options["batch_size"], config["data"]["seed"] + 1)
            val_x, val_y = datasets[2], datasets[3]
        if resume_state is None and config["initialization"]:
            from alice.artifacts.native_candidate import load_candidate
            from alice.native.config import NativeConfig
            from alice.native.tokenizer import NativeTokenizer
            data = config["online_data"]
            tokenizer = NativeTokenizer(data["tokenizer_path"], data["tokenizer_manifest_path"])
            bundle, model = load_candidate(config["initialization"]["candidate_dir"], tokenizer,
                                           device=device, config=NativeConfig.from_dict(config["native_model"]))
            metadata["initialization_weights_ref"] = bundle.weights_ref
            model.train()
        else:
            model = (native_task.build_model(config) if native else SyntheticRegression(config)).to(device)
        if clm:
            model.set_bridge_reader(None)
            fresh_hash = causal_task.tensor_hash(model)
            if initial_model_sha256 is not None and fresh_hash != initial_model_sha256:
                raise ValueError("CLM fresh random initialization differs from checkpoint origin")
            initial_model_sha256 = fresh_hash
            metadata["initial_model_sha256"] = initial_model_sha256
            metadata["bridge_disabled"] = metadata["memory_disabled"] = True
        if native:
            metadata["parameters"] = model.parameter_counts()
        optimizer_partition = None
        if native:
            groups, optimizer_partition = native_task.adamw_groups(model, options["weight_decay"])
            metadata["optimizer_parameter_groups"] = optimizer_partition
            optimizer = torch.optim.AdamW(groups, lr=options["learning_rate"], foreach=False)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=options["learning_rate"], weight_decay=options["weight_decay"], foreach=False)
        scheduler = _scheduler(optimizer, options)
        if resume_state is not None:
            if native and resume_state.get("optimizer_parameter_groups") != optimizer_partition:
                raise ValueError("Resume native optimizer parameter partition differs from checkpoint")
            model.load_state_dict(resume_state["model"])
            optimizer.load_state_dict(resume_state["optimizer"])
            scheduler.load_state_dict(resume_state["scheduler"])
            stream.load_state_dict(resume_state["data_state"])
            restore_rng(resume_state["rng"], device)
        if not clm:
            val_x, val_y = val_x.to(device), val_y.to(device)
            monitor.start()
        if (online or clm) and resume_state is not None:
            # Read-only proof of the actual loaded state, before the next update
            # or quality evaluation. CPU transfers draw no model/RNG samples.
            checks = {
                "model_state_equal": all(torch.equal(value.detach().cpu(), resume_state["model"][name])
                                         for name, value in model.state_dict().items()),
                "data_state_equal": _state_equal(stream.state_dict(), resume_state["data_state"]),
                "scheduler_state_equal": _state_equal(scheduler.state_dict(), resume_state["scheduler"]),
                "optimizer_lrs_equal": [group["lr"] for group in optimizer.param_groups]
                    == [group["lr"] for group in resume_state["optimizer"]["param_groups"]],
                "rng_state_equal": _state_equal(capture_rng(device), resume_state["rng"]),
                "source_file_unchanged": _file_sha256(resume) == resume_source_sha256,
            }
            if explicit_recall or clm:
                checks["optimizer_state_equal"] = _state_equal(
                    _cpu_state(optimizer.state_dict()), resume_state["optimizer"])
            if clm:
                checks["fixed_prefix_logits_equal"] = _state_equal(causal_task.probe(model,stream.corpus,device,config["task"]["autocast_bf16"]), resume_state["clm_probe"])
                checks["rng_unchanged_after_probe"] = _state_equal(capture_rng(device), resume_state["rng"])
            write_json(run_dir / f"resume_verification-step{step}.json", {
                "step": step, "scope": "actual restored state before next update/evaluation",
                "source_checkpoint": str(Path(resume).resolve()), "source_sha256": resume_source_sha256,
                "checks": checks, "all_verified": all(checks.values()),
                "model_tensor_count": len(model.state_dict()), "data_state": stream.state_dict(),
                "scheduler_last_epoch": scheduler.last_epoch,
                "next_lrs": [group["lr"] for group in optimizer.param_groups],
                "early_stopping_last_evaluated_step": early_state["last_evaluated_step"],
                "early_stopping_stale_evaluations": early_state["stale_evaluations"],
            })
            if not all(checks.values()):
                raise ValueError("Actual online resume state differs from its source checkpoint")
        write_json(run_dir / f"environment-{time.time_ns()}.json", metadata)
        if resume_state is None:
            write_json(run_dir / "config.json", config)

        def resources():
            current = monitor.snapshot()
            coverage = coverage_before + current["gpu_power_coverage_s"]
            energy = energy_before + (current["gpu_energy_wh"] or 0.0)
            current.update({
                "total_wall_time_s": elapsed_before + current["wall_time_s"],
                "total_gpu_energy_wh": energy if coverage > 0 else None,
                "total_gpu_power_coverage_s": coverage,
                "total_gpu_power_samples": power_samples_before + current["gpu_power_samples"],
                "total_gpu_average_power_w": energy * 3600 / coverage if coverage > 0 else None,
            })
            for key in ("gpu_peak_memory_used_bytes", "cuda_peak_allocated_bytes", "cuda_peak_reserved_bytes"):
                values = [v for v in (current[key], peak_before.get(key)) if v is not None]
                current[key] = max(values) if values else None
            return current

        def compute_loss(inputs, targets):
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=native and device.type == "cuda" and config["task"]["autocast_bf16"]):
                output = model(inputs)
                if text_sft:
                    return text_task.loss(output, targets)
                if clm:
                    return causal_task.loss(output, targets)
                return native_task.loss(output, targets) if native else torch.nn.functional.mse_loss(output, targets)

        def validate():
            if clm:
                return causal_task.evaluate(model,val_corpus,batch_size=config["task"]["validation_batch_size"],
                    device=device,autocast_bf16=config["task"]["autocast_bf16"],
                    check_budget=lambda: (_ for _ in ()).throw(MemoryBudgetError("CLM dev exceeds VRAM")) if monitor.snapshot()["memory_limit_exceeded"] else None)["total"]["ce"]
            model.eval()
            with torch.no_grad():
                if native:
                    batch_size = config["task"]["validation_batch_size"]
                    weighted_loss, denominator = 0.0, 0
                    for start in range(0, len(val_x), batch_size):
                        stop_at = start + batch_size
                        value = _finite_loss(compute_loss(val_x[start:stop_at], val_y[start:stop_at]))
                        weight = text_task.supervised_tokens(val_y[start:stop_at]) if text_sft else len(val_x[start:stop_at])
                        weighted_loss += value * weight
                        denominator += weight
                    loss = weighted_loss / denominator
                else:
                    loss = _finite_loss(compute_loss(val_x, val_y))
            model.train()
            return loss

        def write_metric(record):
            with metrics_path.open("a") as handle:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
                handle.flush()

        def maybe_quality(loss, observed):
            nonlocal quality
            threshold = options["quality_threshold"]
            if quality is None and threshold is not None and loss <= threshold:
                # An energy-to-quality value requires coverage across the whole
                # measured interval, rather than silently omitting outages.
                covered = observed["total_gpu_power_coverage_s"]
                elapsed = observed["total_wall_time_s"]
                quality = {
                    "threshold": threshold, "validation_loss": loss, "step": step,
                    "time_to_quality_s": elapsed,
                    "energy_to_quality_wh": observed["total_gpu_energy_wh"] if covered >= 0.95 * elapsed else None,
                }

        def measured_clm_probe():
            nonlocal clm_probe_cache
            if clm_probe_cache is None or clm_probe_cache[0] != step:
                clm_probe_cache = (step, causal_task.probe(model,stream.corpus,device,config["task"]["autocast_bf16"]))
            return clm_probe_cache[1]

        def checkpoint(path=checkpoint_path):
            probe_state = measured_clm_probe() if clm else None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            save_checkpoint(path, {
                "format_version": 1, "engine_version": "0.1.0", "config": config,
                "environment_fingerprint": _fingerprint(metadata),
                "step": step, "model": final_cpu_snapshot["model"] if final_cpu_snapshot else model.state_dict(),
                "optimizer": final_cpu_snapshot["optimizer"] if final_cpu_snapshot else optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": capture_rng(device), "data_state": stream.state_dict(),
                "resources": resources(), "quality": quality,
                "initial_validation_loss": initial_validation_loss,
                "last_validation_loss": last_validation_loss,
                **({"optimizer_parameter_groups": optimizer_partition} if native else {}),
                **({"completed_supervised_tokens": completed_supervised_tokens,
                    "completed_input_tokens": completed_input_tokens} if native else {}),
                **({"early_stopping_state": early_state} if online else {}),
                **({"clm_state":clm_state,"initial_model_sha256":initial_model_sha256,
                    "clm_probe":probe_state,"completed_actual_input_tokens":completed_actual_input_tokens,
                    "completed_eos_tokens":completed_eos_tokens,"completed_target_raw_bytes":completed_target_raw_bytes} if clm else {}),
            })

        def evaluate_clm():
            nonlocal last_validation_loss
            def budget():
                if monitor.snapshot()["memory_limit_exceeded"]:raise MemoryBudgetError("CLM evaluation exceeds28GiB")
            dev = causal_task.evaluate(model,val_corpus,batch_size=config["task"]["validation_batch_size"],
                device=device,autocast_bf16=config["task"]["autocast_bf16"],check_budget=budget)
            panel = causal_task.evaluate(model,stream.corpus,batch_size=config["task"]["validation_batch_size"],
                device=device,autocast_bf16=config["task"]["autocast_bf16"],
                window_limit=config["clm_data"]["train_eval_windows"],check_budget=budget)
            last_validation_loss = dev["total"]["ce"]
            if not math.isfinite(last_validation_loss):raise FloatingPointError("Nonfinite CLM validation CE")
            improved = clm_state["best_validation_loss"] is None or last_validation_loss < clm_state["best_validation_loss"]-1e-12
            record = {"step":step,"completed_supervised_tokens":completed_supervised_tokens,"dev_ce":last_validation_loss,
                "fixed_train_panel_ce":panel["total"]["ce"],"dev_minus_train_ce":last_validation_loss-panel["total"]["ce"],
                "improved":improved}
            if improved:
                clm_state.update(best_validation_loss=last_validation_loss,best_step=step,best_checkpoint_ref=str(run_dir/"best_checkpoint.pt"))
            clm_state["history"].append(record)
            if improved:checkpoint(run_dir/"best_checkpoint.pt")
            write_json(run_dir/f"dev-step-{step}.json",{"scope":"fixed validation + fixed train panel, dev-only checkpoint selection; no test read",
                **record,"validation":dev,"fixed_train_panel":panel,"clm_state":clm_state,"resources":resources()})
            write_metric({"event":"clm_validation",**record,**resources()})

        def evaluate_dev():
            """Only the fixed dev records enter a decision; test is never opened."""
            from .online_task import evaluation_backend
            evaluate_records = evaluation_backend(config["online_data"]["manifest_path"]).evaluate_records
            started = resources()
            def budget():
                if monitor.snapshot()["memory_limit_exceeded"]:
                    raise MemoryBudgetError("Dev evaluation exceeded the GPU memory budget")
                return False
            result = evaluate_records(model, stream.tokenizer, dev_records,
                                      max_new_tokens=early_options["max_new_tokens"], check_budget=budget)
            improved = _update_early_state(early_state, result["metrics"], step, early_options)
            if improved:
                early_state["best_checkpoint_ref"] = str(run_dir / "best_checkpoint.pt")
                checkpoint(run_dir / "best_checkpoint.pt")
            observed = resources()
            write_json(run_dir / f"dev-step-{step}.json", {
                "step": step, "scope": "dev only; no final-test examples or answers",
                "manifest_sha256": config["online_data"]["manifest_sha256"],
                "metrics": result["metrics"], "predictions": result["predictions"],
                "prediction_sha256": result["prediction_sha256"],
                "quality": early_state["history"][-1],
                "interval": _resource_interval(started, observed),
            })
            write_metric({"event": "dev_generation", "step": step,
                          "dev_metrics": result["metrics"], "quality": early_state["history"][-1], **observed})

        if initial_validation_loss is None:
            if clm:
                evaluate_clm()
                initial_validation_loss = last_validation_loss
            else:
                initial_validation_loss = last_validation_loss = validate()
            if native:
                metadata["execution_backends"] = model.execution_backends()
                write_json(run_dir / f"environment-backends-{time.time_ns()}.json", metadata)
            observed = resources()
            maybe_quality(last_validation_loss, observed)
            write_metric({"event": "initial", "step": step, "validation_loss": last_validation_loss, **observed})
            if online and early_options["enabled"]:
                evaluate_dev()
            checkpoint()
        # Durable ready state lets process tests deliver real SIGINT/SIGTERM
        # after initialization, rather than timing a signal during imports.
        write_json(run_dir / "ready.json", {"pid": os.getpid(), "step": step})
        write_metric({"event": "resume" if resume else "start", "step": step, **resources()})
        last_training_loss = None
        while step < options["max_steps"]:
            if clm and config["clm_data"]["token_budget"] is not None and completed_supervised_tokens >= config["clm_data"]["token_budget"]:
                status = "token_budget"
                break
            if online and early_state["stop_reason"] is not None:
                status = "early_stopped"
                break
            if stop["requested"]:
                status = "interrupted"
                break
            before = resources()
            if clm and before["total_wall_time_s"] >= config["clm_data"]["wall_time_budget_s"]:
                status = "time_budget"
                break
            if before["memory_limit_exceeded"]:
                warnings.warn("GPU memory budget exceeded; saving at a completed-step boundary", RuntimeWarning)
                status = "memory_limit"
                break
            started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            packets = []
            if clm:
                remaining = None if config["clm_data"]["token_budget"] is None else config["clm_data"]["token_budget"]-completed_supervised_tokens
                for _ in range(options["gradient_accumulation_steps"]):
                    if remaining is not None and remaining <= 0:break
                    packet = stream.next_packet(remaining);packets.append(packet)
                    if remaining is not None:remaining -= packet["meta"]["supervised_tokens"]
                token_count = sum(p["meta"]["supervised_tokens"] for p in packets)
                step_positions = sum(p["input_ids"].numel() for p in packets)
                step_actual_inputs = sum(int(p["input_ids"].ne(0).sum()) for p in packets)
                step_eos = sum(int(p["targets"].eq(2).sum()) for p in packets)
                step_bytes = sum(int(p["target_bytes"].sum()) for p in packets)
                last_training_loss = 0.
                for packet in packets:
                    x,y = packet["input_ids"],packet["targets"]
                    loss = compute_loss(x.to(device),y.to(device));weight=packet["meta"]["supervised_tokens"]/token_count
                    last_training_loss += _finite_loss(loss)*weight
                    (loss*weight).backward()
                batch_samples = sum(len(p["input_ids"]) for p in packets)
            else:
                x, y = stream.next_batch()
                loss = compute_loss(x.to(device), y.to(device))
                last_training_loss = _finite_loss(loss)
                token_count = text_task.supervised_tokens(y) if text_sft else y.numel()
                step_positions = x.numel();batch_samples = len(x)
                loss.backward()
            gradient_norm = None
            gradient_norm_after_clipping = None
            clipping = options["gradient_clip_norm"]
            if native or clipping is not None:
                gradient_norm = float(torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf") if clipping is None else clipping,
                    error_if_nonfinite=True).item())
                if not any(parameter.grad is not None for parameter in model.parameters()):
                    raise FloatingPointError("Model produced no gradients")
                gradient_norm_after_clipping = gradient_norm if clipping is None else float(torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float("inf"), error_if_nonfinite=True).item())
            learning_rate_used = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            step += 1
            if native:
                completed_supervised_tokens += token_count
                completed_input_tokens += step_positions
            if clm:
                completed_actual_input_tokens += step_actual_inputs
                completed_eos_tokens += step_eos
                completed_target_raw_bytes += step_bytes
                with journal_path.open("a",encoding="utf-8") as handle:
                    handle.write(json.dumps({"step":step,"data_state":stream.state_dict(),"supervised_tokens":token_count,
                        "processed_positions":step_positions,"actual_input_tokens":step_actual_inputs,"eos_targets":step_eos,
                        "target_raw_bytes":step_bytes,"microbatches":[{"meta":p["meta"],
                            "input_ids_sha256":hashlib.sha256(p["input_ids"].numpy().tobytes()).hexdigest(),
                            "targets_sha256":hashlib.sha256(p["targets"].numpy().tobytes()).hexdigest(),
                            "target_bytes_sha256":hashlib.sha256(p["target_bytes"].numpy().tobytes()).hexdigest()} for p in packets]},allow_nan=False)+"\n")
                    handle.flush();os.fsync(handle.fileno())
            if online:
                with journal_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"step": step, "emitted_count": stream.emitted_count,
                                             "records": stream.last_batch_records},
                                            ensure_ascii=False, allow_nan=False) + "\n")
                    handle.flush()
                    os.fsync(handle.fileno())
            step_seconds = time.perf_counter() - started
            clm_budget_reached = clm and config["clm_data"]["token_budget"] is not None and completed_supervised_tokens >= config["clm_data"]["token_budget"]
            if step % options["validate_every"] == 0 or step == options["max_steps"] or clm_budget_reached:
                if clm:evaluate_clm()
                else:last_validation_loss = validate()
                maybe_quality(last_validation_loss, resources())
            if online and early_options["enabled"] and (step % early_options["evaluate_every"] == 0 or step == options["max_steps"]):
                evaluate_dev()
            observed = resources()
            if native and session_first_step is None:
                session_first_step = {"step": step, "step_wall_time_s": step_seconds,
                                      "cache_state": "not_inferred; first step may include compilation",
                                      "interval": _resource_interval(before, observed)}
                warmed_start = observed
            if step % options["log_every"] == 0 or step == options["max_steps"]:
                write_metric({
                    "event": "step", "step": step, "training_loss": last_training_loss,
                    "validation_loss": last_validation_loss,
                    "validation_step": step if step % options["validate_every"] == 0 or step == options["max_steps"] or clm_budget_reached else None,
                    "learning_rate": scheduler.get_last_lr()[0],
                    "learning_rate_used": learning_rate_used,
                    "step_time_s": step_seconds, "steps_per_second": 1 / step_seconds,
                    "samples_per_second": batch_samples / step_seconds, **observed,
                    **({"tokens_per_second": token_count / step_seconds,
                        "supervised_tokens": token_count, "gradient_norm": gradient_norm} if native else {}),
                    **({"gradient_norm_before_clipping": gradient_norm,
                        "gradient_norm_after_clipping": gradient_norm_after_clipping,
                        "gradient_clip_norm": clipping} if native or clipping is not None else {}),
                    **({"processed_positions":step_positions,"processed_positions_per_second":step_positions/step_seconds,
                        "actual_input_tokens":step_actual_inputs,"nonpadding_input_tokens_per_second":step_actual_inputs/step_seconds,
                        "eos_targets":step_eos,"target_raw_bytes":step_bytes,"effective_microbatches":len(packets),
                        "completed_supervised_tokens":completed_supervised_tokens} if clm else {}),
                })
            if step % options["checkpoint_every"] == 0:
                checkpoint()
            if online and early_state["stop_reason"] is not None and step < options["max_steps"]:
                status = "early_stopped"
                break
            if observed["memory_limit_exceeded"]:
                warnings.warn("GPU memory budget exceeded; saving at a completed-step boundary", RuntimeWarning)
                status = "memory_limit"
                break
            if stop["requested"]:
                status = "interrupted"
                break
            if stop_after_steps is not None and step - session_start_step >= stop_after_steps:
                status = "paused" if step < options["max_steps"] else "completed"
                break
        # Freeze monitoring before the final snapshot so checkpoint, summary,
        # and the next resumed session share exactly the same cumulative base.
        if clm:
            measured_clm_probe()
            # Include all GPU->CPU checkpoint transfers in measured GPU work;
            # final serialization thereafter is CPU/disk only.
            final_cpu_snapshot = {"model":_cpu_state(model.state_dict()),"optimizer":_cpu_state(optimizer.state_dict())}
        monitor.stop()
        checkpoint()
        summary = {
            "status": status, "signal": stop["requested"], "step": step,
            "session_steps": step - session_start_step,
            "initial_validation_loss": initial_validation_loss,
            "validation_loss": last_validation_loss,
            "training_loss": last_training_loss, "quality": quality,
            "checkpoint": str(checkpoint_path), **resources(),
        }
        if native:
            summary.update(task=config["task"]["kind"], parameters=model.parameter_counts(),
                           sequence_length=config["task"]["sequence_length"],
                           execution_backends=model.execution_backends(),
                           numerical_fixture_only=not text_sft and not clm,
                           completed_supervised_tokens=completed_supervised_tokens,
                           completed_input_tokens=completed_input_tokens,
                           session_first_step=session_first_step,
                           session_after_first_step=_resource_interval(warmed_start, summary) if warmed_start is not None else None)
        if clm:
            summary.update(clm_state=clm_state,best_checkpoint=clm_state["best_checkpoint_ref"],
                initial_model_sha256=initial_model_sha256,initialization="random",initialization_seed=config["experiment"]["seed"],
                completed_actual_input_tokens=completed_actual_input_tokens,completed_eos_tokens=completed_eos_tokens,
                completed_content_tokens=completed_supervised_tokens-completed_eos_tokens,completed_target_raw_bytes=completed_target_raw_bytes,
                token_budget=config["clm_data"]["token_budget"],bridge_disabled=True,memory_disabled=True,
                corpus_manifest_sha256=config["clm_data"]["manifest_sha256"],test_opened=False)
        if online:
            best_ref = early_state["best_checkpoint_ref"]
            summary.update(early_stopping_state=early_state,
                           best_checkpoint=best_ref if best_ref and Path(best_ref).is_file() else None,
                           stream_emitted_count=stream.emitted_count,
                           training_journal=str(journal_path))
        summary["session_steps_per_second"] = summary["session_steps"] / max(summary["wall_time_s"], 1e-12)
        write_metric({"event": "end", **summary})
        write_json(run_dir / "summary.json", summary)
        return summary
    except torch.cuda.OutOfMemoryError:
        # An optimizer operation may be partially applied. Do not overwrite the
        # last coherent checkpoint with an uncertain in-progress model state.
        write_json(run_dir / "failure.json", {"status": "cuda_oom", "last_attempted_step": step + 1,
                                               "message": "Resume the last durable checkpoint", **monitor.snapshot()})
        raise
    except BaseException as exc:
        if clm:
            write_json(run_dir/"failure.json",{"status":"failed","exception":type(exc).__name__,"message":str(exc),
                "last_completed_step":step,"completed_supervised_tokens":completed_supervised_tokens,
                "checkpoint":str(checkpoint_path),"resources":monitor.stop()})
        raise
    finally:
        last_resources=monitor.stop()
        if clm:write_json(run_dir/"last_session_resources.json",last_resources)
        (run_dir / "ready.json").unlink(missing_ok=True)
