"""Measure warmed full-prefix inference latency for three KDA dispatch policies."""
from __future__ import annotations

import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LENGTHS = (32, 64, 65, 128, 256)
POLICIES = {
    "native_bf16": ("native", True),
    "chunk_bf16": ("chunk", True),
    "chunk_fp32": ("chunk", False),
}
ROUNDS, REPETITIONS, SEED = 3, 11, 6505


def benchmark(model):
    from scripts.m69_kda_numerics import fixed_ids, timed_forward

    ids = fixed_ids()[0:1]
    cases = [(length, policy) for length in LENGTHS for policy in POLICIES]
    rng = random.Random(SEED)
    samples = {case: [] for case in cases}
    for length, policy in cases:
        mode, autocast = POLICIES[policy]
        timed_forward(model, ids[:, :length], mode, autocast, 1, logits_to_keep=1)
    for _ in range(ROUNDS):
        rng.shuffle(cases)
        for length, policy in cases:
            mode, autocast = POLICIES[policy]
            samples[length, policy].append(timed_forward(
                model, ids[:, :length], mode, autocast, REPETITIONS, logits_to_keep=1,
            ))
    metrics = {}
    for length in LENGTHS:
        native = median(samples[length, "native_bf16"])
        metrics[length] = {}
        for policy in POLICIES:
            values = samples[length, policy]
            latency = median(values)
            metrics[length][policy] = {
                "round_medians_ms": values,
                "median_ms": latency,
                "relative_latency_pct": 100 * (latency / native - 1),
                "relative_forward_capacity_pct": 100 * (native / latency - 1),
            }
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--historical", action="store_true",
                        help="Use the original M6.5.2 fixed checkpoint instead of the M6.8 candidate.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Specify a new output path")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from scripts.m68_evaluate import load_candidate
    from scripts.m69_kda_numerics import FIXED, FIXED_SHA, load_fixed, sha256
    from training.resources import ResourceMonitor

    if args.historical and sha256(FIXED) != FIXED_SHA:
        raise ValueError("Historical checkpoint SHA differs")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    gpu_memory_gib_limit = 28
    monitor = ResourceMonitor("cuda:0", gpu_memory_gib_limit, min_free_vram_gib=4)
    monitor.start()
    started = monotonic()
    try:
        memory_fraction = gpu_memory_gib_limit * 1024**3 / monitor.gpu_info["total_memory_bytes"]
        torch.cuda.set_per_process_memory_fraction(memory_fraction)
        if args.historical:
            model = load_fixed()
            checkpoint = {"path": str(FIXED.relative_to(ROOT)), "sha256": FIXED_SHA}
        else:
            manifest = json.loads((ROOT / "configs/m6_8/candidate_manifest_v1.json").read_text())
            checkpoint = manifest["checkpoint"]
            model, origin = load_candidate(ROOT / checkpoint["path"], "cuda:0")
            if origin["checkpoint"] != checkpoint:
                raise ValueError("The selected M6.8 checkpoint differs from its manifest")
        metrics = benchmark(model.eval())
    finally:
        resources = monitor.stop()
    if resources["memory_limit_exceeded"]:
        raise RuntimeError("The benchmark exceeded its configured CUDA memory budget")
    result = {
        "status": "PASS", "checkpoint": checkpoint, "batch_size": 1, "logits_to_keep": 1,
        "rounds": ROUNDS, "forwards_per_round": REPETITIONS, "seed": SEED,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "fla": metadata.version("flash-linear-attention"), "triton": metadata.version("triton"),
        "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
        "gpu": monitor.gpu_info, "resources": resources, "wall_s": monotonic() - started,
        "latency_by_prefix_length": metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for length, modes in metrics.items():
        latencies = " ".join(f"{policy}={row['median_ms']:.3f}" for policy, row in modes.items())
        print(f"T{length} CUDA ms {latencies}")


if __name__ == "__main__":
    main()
