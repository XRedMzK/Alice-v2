"""Qualify the M6.8 checkpoint for controlled same-chunk BF16 research."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from scripts.m68_evaluate import load_candidate
from scripts.m69_kda_numerics import (
    LENGTHS, PROTOCOL, PROTOCOL_SHA, fixed_ids, full_matrix, metric,
    timed_forward, sha256,
)
from training.m68_inference import full_prefix
from training.native_task import dependency_fingerprint


def same_chunk_backward(model, ids, protocol):
    model.eval()
    infer = full_prefix(model, ids)
    model.train()
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            train = model(ids)
            # Gradient check through the real model and language head, with
            # no optimizer and no training data presentations.
            target = ids.roll(-1, dims=1)
            select = (slice(None), slice(-4, -1))
            loss = torch.nn.functional.cross_entropy(
                train[select].flatten(0, 1).float(), target[select].flatten())
        parity = metric(train.detach(), infer, protocol)
        loss.backward()
        count = 0
        bad = []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                count += 1
                gradient = parameter.grad
                if gradient is None or not bool(torch.isfinite(gradient).all()):
                    bad.append(name)
        first_kda = model.layers[0].mixer.layer
        probe_gradients = {name: None if weight.grad is None else float(weight.grad.float().norm()) for name, weight in
                           (("q_proj", first_kda.q_proj.weight), ("k_proj", first_kda.k_proj.weight),
                            ("v_proj", first_kda.v_proj.weight), ("gate_proj", first_kda.f_proj[0].weight),
                            ("beta_proj", first_kda.b_proj.weight), ("A_log", first_kda.A_log),
                            ("dt_bias", first_kda.dt_bias))}
        result = {
            "passed": parity["passed"] and not bad and all(value and value > 0 for value in probe_gradients.values()),
            "logit_parity": parity, "finite_parameters": count - len(bad), "invalid_gradients": bad,
            "kda_gradient_norms": probe_gradients,
        }
        return result
    finally:
        model.zero_grad(set_to_none=True)
        model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch", required=True, type=int)
    parser.add_argument("--length", required=True, type=int)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    if args.output.exists() or args.batch < 1 or not 66 <= args.length <= 512:
        parser.error("Use a new output file and valid pilot geometry")
    if sha256(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("The frozen M6.5 numerical tolerances differ")
    started = monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.cuda.set_per_process_memory_fraction(0.70)
    manifest = json.loads((ROOT / "configs/m6_8/candidate_manifest_v1.json").read_text())
    checkpoint = ROOT / manifest["checkpoint"]["path"]
    model, origin = load_candidate(checkpoint, "cuda:0")
    if origin["checkpoint"] != manifest["checkpoint"]:
        raise ValueError("Loaded checkpoint identity differs from the M6.8 selected candidate")
    model.eval()
    protocol = json.loads(PROTOCOL.read_text())
    ids = fixed_ids()
    results = {}
    logits = {}
    for backend in ("native", "chunk", "fused_recurrent"):
        results[backend], logits[backend] = full_matrix(model, ids, protocol, backend, True)
        print(f"{backend} 31/65 NRMS = {results[backend]['31/65']['logits']['NRMS']}", flush=True)
    cross_dispatch = {
        length: metric(logits["chunk"][length], logits["fused_recurrent"][length], protocol)
        for length in LENGTHS
    }
    # Exact row isolation under an input changed in the other same-shape row;
    # a separate single-row comparison above also detects shape sensitivity.
    mutation = ids[:, :65].clone()
    mutation[0] = 7 + (mutation[0] - 7 + 17) % (32768 - 7)
    changed = full_prefix(model, mutation).cpu()
    same_shape_batch = metric(changed[1], logits["chunk"][65][1], protocol, exact=True)
    assert not torch.equal(changed[0], logits["chunk"][65][0])

    timing = None
    if args.timing:
        timing = {mode: {length: timed_forward(model, ids[0:1, :length], mode, True)
                         for length in (32, 64, 65, 128, 256)}
                  for mode in ("native", "chunk", "fused_recurrent")}
    pilot_ids = torch.randint(7, 32768, (args.batch, args.length), device="cuda",
                              generator=torch.Generator(device="cuda").manual_seed(6505))
    gradient = same_chunk_backward(model, pilot_ids, protocol)
    same_batch_future = pilot_ids.clone()
    cut = args.length // 2
    same_batch_future[:, cut:] = 7 + (same_batch_future[:, cut:] - 7 + 271) % (32768 - 7)
    pilot_control = full_prefix(model, pilot_ids)
    pilot_changed = full_prefix(model, same_batch_future)
    pilot_causal = metric(pilot_changed[:, :cut], pilot_control[:, :cut], protocol, exact=True)

    required = [row.get("logits", row)["passed"] for row in results["chunk"].values()]
    required += [same_shape_batch["passed"], gradient["passed"], pilot_causal["passed"]]
    result = {
        "same_chunk_bf16_passed": all(required), "historical_m652_gate": "FAIL open",
        "scope": "Controlled BF16 chunk training and full-prefix inference for this frozen checkpoint at tested shapes",
        "origin": origin, "tolerance_sha256": PROTOCOL_SHA, "full": results,
        "dependencies": dependency_fingerprint(),
        "native_model_sha256": sha256(ROOT / "alice/native/model.py"),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "cross_dispatch_logits": cross_dispatch, "same_shape_batch_isolation": same_shape_batch,
        "pilot_geometry": {"batch": args.batch, "length": args.length},
        "pilot_same_shape_causality": pilot_causal, "training_forward_backward": gradient,
        "timing_ms": timing, "timing_batch": 1 if args.timing else None,
        "wall_seconds": monotonic() - started,
        "peak_allocated_GPU_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_GPU_bytes": torch.cuda.max_memory_reserved(),
        "optimizer_updates": 0, "training_tokens": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Same-chunk BF16 admission: {'PASS' if all(required) else 'FAIL'}", flush=True)
    return 0 if all(required) else 1


if __name__ == "__main__":
    raise SystemExit(main())
