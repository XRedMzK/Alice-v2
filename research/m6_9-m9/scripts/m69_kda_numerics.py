"""Reproduce the M6.5.2 KDA gate on the installed FLA and a frozen checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from training.m652_diagnostics_v1 import (
    aligned_trace_comparisons,
    call_kda,
    capture_forward,
    comparison,
    forced_kda_dispatch,
    prepare_reference,
    project_kda,
    sequential_reference,
    sha256,
)
from training.m652_models_v1 import M652KDA
from training.m65_ddn_models_v3 import build_model

LENGTHS = (31, 32, 63, 64, 65, 66, 128, 256)
FIXED = ROOT / "data/m6_5_2/kda-diagnosis-v1/fixed-fresh-A-seed6505.pt"
FIXED_SHA = "41fdf438acd540d0e15802a23c0eff166d4044d4dd159f82969b0dcece31127c"
PROTOCOL = ROOT / "docs/evidence/m6_5/ddn_plan_v3/numerical_preregistration_v1.json"
PROTOCOL_SHA = "7e4851911d7ad1cb3101a7d31574df9cfbdd8e8582313e0dfbf02ed6b03a4e0a"


def fixed_ids():
    generator = torch.Generator(device="cuda").manual_seed(6505)
    # Generate the original 2x66 before extending it; changing the original
    # randint shape changes the second row in the frozen M6.5.2 comparison.
    original = torch.randint(7, 32768, (2, 66), generator=generator, device="cuda")
    extension = torch.randint(7, 32768, (2, 190), generator=generator, device="cuda")
    return torch.cat((original, extension), dim=1)


def metric(actual, expected, protocol, **flags):
    result = comparison(actual, expected, protocol, **flags)
    return {key: result[key] for key in ("passed", "NRMS", "normalized_max", "max_abs", "error")
            if key in result}


def load_fixed(*, reference=False, island=False):
    weights = torch.load(FIXED, map_location="cpu", mmap=True, weights_only=True)
    config = dict(weights["model_config"])
    if reference:
        config["backend"] = "reference"
    model = build_model("A", config)
    model.load_state_dict(weights["state_dict"], strict=True)
    if island:
        for name, layer in zip(model.config.layer_types, model.layers):
            if name == "kda":
                layer.mixer = M652KDA.from_original(layer.mixer)
    return model.requires_grad_(False).cuda().eval()


def reference_operator(layer, prepared, initial_state=None):
    q, k, g, beta = prepare_reference(
        prepared["q"], prepared["k"], prepared["g"], prepared["beta"],
        layer.A_log, layer.dt_bias,
    )
    return sequential_reference(q, k, prepared["v"], g, beta, initial_state)


def projection_and_isolation(model, ids, protocol):
    """Distinguish projection shape drift from a raw operator prefix change."""
    projections = {}
    hidden = {}
    layer = model.layers[0]
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for length in (31, 65):
            embedded = model.embed_tokens(ids[:, :length])
            hidden[length] = layer.mixer_norm(model.depth_mixes[0]([embedded]))
            projections[length] = project_kda(layer.mixer.layer, hidden[length])
    prepared_prefix = {name: values[:, :31].contiguous() for name, values in projections[65].items()}
    short_raw_against_same_operands = {}
    with torch.no_grad():
        for dispatch in ("chunk", "fused_recurrent"):
            short, _ = call_kda(layer.mixer.layer, prepared_prefix, dispatch)
            long, _ = call_kda(layer.mixer.layer, projections[65], dispatch)
            short_raw_against_same_operands[dispatch] = metric(short, long[:, :31], protocol, exact=True)

    original = ids[:, :65]
    altered = original.clone()
    altered[0] = 7 + (altered[0] - 7 + 137) % (32768 - 7)
    logits = capture_forward(model, original)["logits"]
    changed = capture_forward(model, altered)["logits"]
    return {
        "unchanged_nominal_model_other_batch_row": metric(changed[1], logits[1], protocol, exact=True),
        "changed_batch_row_sensitive": not torch.equal(changed[0], logits[0]),
        "first_mixer_prefix_input": metric(hidden[31], hidden[65][:, :31], protocol, exact=True),
        "first_mixer_projections_BF16_prefix": {
            name: metric(value, projections[65][name][:, :31], protocol)
            for name, value in projections[31].items()
        },
        "same_operand_raw_prefix": short_raw_against_same_operands,
    }


def operator_matrix(model, ids, protocol):
    layer = model.layers[0].mixer.layer
    with torch.no_grad():
        hidden = model.layers[0].mixer_norm(model.depth_mixes[0]([model.embed_tokens(ids)]))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            full = project_kda(layer, hidden)
        with torch.autocast("cuda", enabled=False):
            full_fp32 = project_kda(layer, hidden)
            state = 0.01 * torch.randn(
                (2, layer.num_heads, layer.head_k_dim, layer.head_v_dim),
                device="cuda", generator=torch.Generator(device="cuda").manual_seed(6505),
            )

    def differentiate(call, prepared, loss_seed):
        names = ("q", "k", "v", "g", "beta")
        variables = {name: prepared[name].detach().requires_grad_() for name in names}
        output, state = call(layer, variables)
        make_direction = lambda t: torch.randn(t.shape, dtype=torch.float32, device=t.device,
                                               generator=loss_seed)
        loss = (output.float() * make_direction(output)).mean() + (state.float() * make_direction(state)).mean()
        return dict(zip(names, torch.autograd.grad(loss, tuple(variables.values()), allow_unused=False)))

    rows = {}
    for label, projections in (("bf16", full), ("fp32", full_fp32)):
        rows[label] = {}
        for length in LENGTHS:
            prepared = {name: x[:, :length].contiguous() for name, x in projections.items()}
            result = {}
            with torch.no_grad(), torch.autocast("cuda", enabled=False):
                oracle_output, oracle_state = reference_operator(layer, prepared, state)
                computed = {}
                for dispatch in ("chunk", "fused_recurrent"):
                    output, final_state = call_kda(layer, prepared, dispatch, initial_state=state)
                    computed[dispatch] = output, final_state
                    precision = {"fp32": label == "fp32"}
                    result[dispatch] = {
                        "output": metric(output, oracle_output, protocol, **precision),
                        "state": metric(final_state, oracle_state, protocol, **precision),
                    }
                result["cross_dispatch"] = {
                    name: metric(chunk, recurrent, protocol, fp32=label == "fp32")
                    for name, chunk, recurrent in zip(("output", "state"), computed["chunk"],
                                                      computed["fused_recurrent"])
                }

            seed = torch.Generator(device="cuda").manual_seed(193)
            oracle_grad = differentiate(reference_operator, prepared, seed)
            seed.manual_seed(193)
            actual_grad = differentiate(lambda module, values: call_kda(module, values, "chunk"), prepared, seed)
            result["chunk_gradients"] = {
                name: metric(actual_grad[name], oracle_grad[name], protocol, backward=True,
                             fp32=label == "fp32") for name in oracle_grad
            }
            result["fused_recurrent_gradients"] = "unsupported on installed FLA"
            rows[label][length] = result
    return rows


def timed_forward(model, ids, backend, autocast, iterations=10, *, logits_to_keep=0):
    with forced_kda_dispatch(model, backend), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
        for _ in range(3):
            model(ids, logits_to_keep=logits_to_keep)
        torch.cuda.synchronize()
        timings = []
        for _ in range(iterations):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            model(ids, logits_to_keep=logits_to_keep)
            stop.record()
            stop.synchronize()
            timings.append(start.elapsed_time(stop))
    return median(timings)


def full_matrix(model, ids, protocol, backend, autocast):
    traces = {length: capture_forward(model, ids[:, :length], backend=backend, autocast=autocast)
              for length in LENGTHS}
    rows = {}
    for left, right in ((31, 65), (32, 65), (63, 65), (64, 65), (65, 66), (66, 128), (128, 256)):
        aligned = aligned_trace_comparisons(traces[left], traces[right], protocol, prefix=left)
        rows[f"{left}/{right}"] = {
            "first_nonzero": aligned["first_nonzero_stage"],
            "first_failure": aligned["first_frozen_tolerance_failure"],
            "logits": aligned["stages"][-1],
            "first_mixer": next(row for row in aligned["stages"] if row["label"] == "layers.0.mixer"),
        }
    original = ids[:, :65]
    changed = original.clone()
    changed[:, 64:] = 7 + (changed[:, 64:] - 7 + 137) % (32768 - 7)
    future = capture_forward(model, changed, backend=backend, autocast=autocast)["logits"]
    single = capture_forward(model, original[0:1], backend=backend, autocast=autocast)["logits"]
    rows["causality_future_64"] = metric(future[:, :64], traces[65]["logits"][:, :64], protocol, exact=True)
    rows["batch_isolation"] = metric(single, traces[65]["logits"][0:1], protocol)
    return rows, {length: trace["logits"] for length, trace in traces.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path for each reproduction")
    if sha256(FIXED) != FIXED_SHA or sha256(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError("The historical KDA checkpoint or thresholds differ from their recorded SHA")
    start = monotonic()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    from importlib import metadata
    import fla
    import triton
    from fla.layers import kda

    ids = fixed_ids()
    protocol = json.loads(PROTOCOL.read_text())
    output = {
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "triton": triton.__version__, "fla": metadata.version("flash-linear-attention"),
        "fla_path": fla.__file__, "fla_kda_sha256": sha256(kda.__file__),
        "gpu": torch.cuda.get_device_name(), "seed": 6505, "checkpoint_sha256": FIXED_SHA,
        "tolerance_sha256": PROTOCOL_SHA, "lengths": LENGTHS,
        "input_sha256": hashlib.sha256(ids.cpu().numpy().tobytes()).hexdigest(),
        "full": {}, "cross_dispatch_logits": {}, "timing_ms": {}, "training_tokens": 0,
    }
    model = load_fixed()
    output["first_mixer_controls"] = projection_and_isolation(model, ids, protocol)
    output["operators"] = operator_matrix(model, ids, protocol)
    print("Measured raw KDA output, state and gradients", flush=True)
    logits_by_policy = {}
    for policy, backend, autocast, candidate in (
        ("native", "native", True, model),
        ("chunk", "chunk", True, model),
        ("fused_recurrent", "fused_recurrent", True, model),
        ("reference", "native", False, load_fixed(reference=True)),
        ("native_kda_fp32", "native", True, load_fixed(island=True)),
        ("chunk_kda_fp32", "chunk", True, load_fixed(island=True)),
        ("chunk_all_fp32", "chunk", False, model),
        ("fused_recurrent_all_fp32", "fused_recurrent", False, model),
    ):
        rows, logits = full_matrix(candidate, ids, protocol, backend, autocast)
        output["full"][policy] = rows
        logits_by_policy[policy] = logits
        if policy in ("native", "chunk", "chunk_kda_fp32", "chunk_all_fp32", "fused_recurrent"):
            output["timing_ms"][policy] = {
                length: timed_forward(candidate, ids[:, :length], backend, autocast)
                for length in (32, 64, 65, 128, 256)
            }
        print(f"{policy}: 31/65 NRMS {rows['31/65']['logits']['NRMS']:.8f}", flush=True)
    for length in LENGTHS:
        output["cross_dispatch_logits"][length] = {
            f"{policy}/{reference}": metric(logits_by_policy[policy][length],
                                            logits_by_policy[reference][length], protocol)
            for policy, reference in (("chunk", "fused_recurrent"), ("chunk", "reference"),
                                      ("fused_recurrent", "reference"),
                                      ("chunk_all_fp32", "fused_recurrent_all_fp32"))
        }
    output["wall_seconds"] = monotonic() - start
    output["peak_allocated_GPU_bytes"] = torch.cuda.max_memory_allocated()
    output["peak_reserved_GPU_bytes"] = torch.cuda.max_memory_reserved()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
