"""Read-only M6.5.2 numerical probes; no optimizer or production registration.

The high precision recurrence is deliberately independent of FLA's naive
reference.  ``chunk_qk_store`` describes an observed intermediate dtype, not a
proposed model correction; it is never used to modify an optimized result.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re

import torch
from torch.nn import functional as F


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".next." + str(os.getpid()))
    with temporary.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def comparison(actual, reference, tolerance, *, backward=False, fp32=False, exact=False):
    """Original M6.5 tolerances, without throwing on an observed mismatch."""
    a, b = actual.detach().float(), reference.detach().float()
    result = {"shape": list(a.shape), "reference_shape": list(b.shape),
              "passed": False, "backward": backward, "FP32_strict": fp32,
              "exact": exact}
    if a.shape != b.shape:
        return dict(result, error="unaligned tensor shapes")
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return dict(result, error="nonfinite tensor")
    delta = a - b
    absolute = float(delta.abs().max()) if delta.numel() else 0.0
    nrms = float(delta.norm() / b.norm().clamp(min=1e-8))
    normalized_max = (float(delta.abs().max() / b.abs().max().clamp(min=1e-8))
                      if delta.numel() else 0.0)
    result.update(NRMS=nrms, normalized_max=normalized_max, max_abs=absolute,
                  actual_norm=float(a.norm()), reference_norm=float(b.norm()),
                  delta_norm=float(delta.norm()), equal_elements=int((a == b).sum()),
                  elements=a.numel())
    prefix = "backward" if backward else "forward"
    if exact:
        result["passed"] = bool(torch.equal(a, b))
    elif fp32:
        t = tolerance["CPU_FP32"]
        result["passed"] = bool(torch.allclose(a, b, atol=t[prefix + "_atol"],
                                               rtol=t[prefix + "_rtol"]))
    else:
        t = tolerance["BF16"]
        result["passed"] = absolute <= t["absolute_floor"] or (
            nrms <= t[prefix + "_NRMS_max"] and
            normalized_max <= t[prefix + "_normalized_max_max"])
    return result


def tensor_summary(value):
    x = value.detach().float()
    if not bool(torch.isfinite(x).all()):
        return {"shape": list(value.shape), "dtype": str(value.dtype), "finite": False}
    return {"shape": list(value.shape), "dtype": str(value.dtype),
            "norm": float(x.norm()), "RMS": float(x.square().mean().sqrt()),
            "max_abs": float(x.abs().max()), "finite": bool(torch.isfinite(x).all())}


class TensorArchive:
    """Lossless native tensor bits, content deduplication and a hard byte cap."""
    def __init__(self, directory, limit_bytes=256 * 1024**2):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.limit_bytes = limit_bytes
        self.index_path = self.directory / "index.json"
        self.value = (json.loads(self.index_path.read_text()) if self.index_path.exists()
                      else {"kind": "alice.m652.lossless-tensor-arrays.v1", "arrays": {},
                            "bytes": 0, "limit_bytes": limit_bytes})
        if self.value["limit_bytes"] != limit_bytes:
            raise ValueError("Array byte cap changed")
        self._content = {(row["sha256"], row["numpy_dtype"], tuple(row["shape"])): row["file"]
                         for row in self.value["arrays"].values()}

    def put(self, name, tensor):
        value = tensor.detach().cpu().contiguous()
        # BF16 is stored as raw uint16 bits because NumPy has no portable BF16.
        native = value.view(torch.uint16) if value.dtype == torch.bfloat16 else value
        array = native.numpy()
        material = array.tobytes(order="C")
        digest = hashlib.sha256(material).hexdigest()
        content_key = (digest, str(array.dtype), tuple(value.shape))
        descriptor = hashlib.sha256((str(array.dtype) + repr(tuple(value.shape))).encode()).hexdigest()[:12]
        row = {"shape": list(value.shape), "torch_dtype": str(value.dtype),
               "numpy_dtype": str(array.dtype), "sha256": digest,
               "payload_bytes": len(material), "encoding": "raw-bits-npy",
               "file": self._content.get(content_key, digest + "-" + descriptor + ".npy")}
        old = self.value["arrays"].get(name)
        if old is not None:
            if old != row:
                raise ValueError("Refusing to replace saved diagnostic tensor: " + name)
            return row
        if content_key not in self._content:
            import numpy as np
            if self.value["bytes"] + len(material) > self.limit_bytes:
                raise RuntimeError("Predeclared diagnostic array cap exceeded")
            with (self.directory / row["file"]).open("xb") as stream:
                np.save(stream, array, allow_pickle=False)
            self._content[content_key] = row["file"]
            self.value["bytes"] += len(material)
        self.value["arrays"][name] = row
        atomic_json(self.index_path, self.value)
        return row

    def get(self, name):
        import numpy as np
        row = self.value["arrays"][name]
        array = np.load(self.directory / row["file"], allow_pickle=False)
        if hashlib.sha256(array.tobytes(order="C")).hexdigest() != row["sha256"]:
            raise ValueError("Diagnostic tensor checksum mismatch")
        result = torch.from_numpy(array.copy())
        return result.view(torch.bfloat16) if row["torch_dtype"] == "torch.bfloat16" else result


@contextmanager
def forced_kda_dispatch(model, backend="native"):
    """Instance-local execution probe, retaining every original parameter.

    FLA uses training/grad flags before its configured mode.  These flags are
    restored even if a kernel fails.  No source, registry or class is patched.
    The same generic setting is used for every sequence length.
    """
    if backend not in ("native", "chunk", "fused_recurrent"):
        raise ValueError("Unknown diagnostic dispatch")
    originals = []
    try:
        for kind, layer in zip(model.config.layer_types, model.layers):
            if kind != "kda":
                continue
            inner = layer.mixer.layer
            originals.append((inner, inner.mode, inner.training))
            if backend == "chunk":
                inner.mode, inner.training = "chunk", True
            elif backend == "fused_recurrent":
                inner.mode, inner.training = "fused_recurrent", False
        yield
    finally:
        for inner, mode, training in originals:
            inner.mode, inner.training = mode, training


def capture_forward(model, ids, *, backend="native", grad_enabled=False,
                    training=False, autocast=True):
    """Ordered native Block AttnRes stages; all retained tensors are detached."""
    trace, handles = {}, []
    modules = dict(model.named_modules())
    names = ["embed_tokens"]
    # Register order does not matter: dictionary insertion follows execution.
    for i in range(len(model.layers)):
        names += [f"layers.{i}.mixer_norm", f"layers.{i}.mixer",
                  f"layers.{i}.ffn_norm", f"layers.{i}.ffn"]
    names += [f"depth_mixes.{i}" for i in range(len(model.depth_mixes))]
    names += ["norm"]
    def recorder(name):
        def hook(_module, inputs, output):
            if isinstance(output, torch.Tensor):
                trace[name] = output.detach().cpu().clone()
        return hook
    for name in names:
        handles.append(modules[name].register_forward_hook(recorder(name)))
    model.train(training)
    try:
        with forced_kda_dispatch(model, backend), torch.set_grad_enabled(grad_enabled), \
                torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=autocast):
            logits = model(ids)
        trace["logits"] = logits.detach().cpu().clone()
        return trace
    finally:
        for handle in handles:
            handle.remove()


def aligned_trace_comparisons(actual, reference, tolerance, *, prefix=None):
    if list(actual) != list(reference):
        raise ValueError("Trace stages differ; cannot attribute first divergent layer")
    rows, first_nonzero, first_failure = [], None, None
    for name in reference:
        a, b = actual[name], reference[name]
        if prefix is not None:
            if a.ndim < 2 or b.ndim < 2 or min(a.shape[1], b.shape[1]) < prefix:
                raise ValueError("Invalid common-prefix alignment")
            a, b = a[:, :prefix], b[:, :prefix]
        row = dict(label=name, **comparison(a, b, tolerance))
        rows.append(row)
        if row.get("max_abs", 0) > 0 and first_nonzero is None:
            first_nonzero = name
        if not row["passed"] and first_failure is None:
            first_failure = name
    return {"stages": rows, "first_nonzero_stage": first_nonzero,
            "first_frozen_tolerance_failure": first_failure}


def prepare_reference(q, k, raw_gate, raw_beta, A_log, dt_bias, *, chunk_qk_store=False):
    """FP32 gate/beta; optional observed chunk q/k activation store."""
    normalized = []
    for x in (q, k):
        value = x.float() * torch.rsqrt(x.float().square().sum(-1, keepdim=True) + 1e-6)
        if chunk_qk_store:
            value = value.to(x.dtype).float()
        normalized.append(value)
    heads, width = q.shape[-2:]
    decay = -A_log.float().exp().reshape(1, 1, heads, 1) * F.softplus(
        raw_gate.float() + dt_bias.float().reshape(1, 1, heads, width))
    return normalized[0], normalized[1], decay, raw_beta.float().sigmoid()


def sequential_reference(q, k, v, decay, beta, initial_state=None):
    """Independent FP32 row-wise KDA recurrence, canonical state [B,H,K,V]."""
    if q.shape != k.shape or q.shape[:3] != v.shape[:3]:
        raise ValueError("Independent KDA oracle requires explicit matching heads")
    b, length, h, width = q.shape
    q, k, v, decay, beta = (x.float() for x in (q, k, v, decay, beta))
    expected_state = (b, h, width, v.shape[-1])
    if initial_state is not None and tuple(initial_state.shape) != expected_state:
        raise ValueError("Canonical oracle state must have K,V orientation")
    state = (q.new_zeros(expected_state) if initial_state is None
             else initial_state.float().clone())
    outputs = []
    for position in range(length):
        state = state * decay[:, position].exp().unsqueeze(-1)
        key = k[:, position]
        predicted = (key.unsqueeze(-1) * state).sum(-2)
        innovation = v[:, position] - predicted
        state = state + key.unsqueeze(-1) * (beta[:, position].unsqueeze(-1) * innovation).unsqueeze(-2)
        outputs.append(((q[:, position] * width**-0.5).unsqueeze(-1) * state).sum(-2))
    return torch.stack(outputs, dim=1), state


def project_kda(layer, hidden):
    """Exact production projections/short convolution, no recurrent state."""
    b, length, _ = hidden.shape
    result = {}
    for kind in ("q", "k", "v"):
        raw = getattr(layer, kind + "_proj")(hidden)
        result[kind + "_projection"] = raw
        if layer.use_short_conv:
            value, _ = getattr(layer, kind + "_conv1d")(
                x=raw, cache=None, output_final_state=False)
        else:
            value = F.silu(raw)
        result[kind] = value.reshape(b, length, layer.num_heads, layer.head_k_dim)
    result["g"] = layer.f_proj(hidden).reshape_as(result["q"])
    result["beta"] = layer.b_proj(hidden)
    result["output_gate"] = layer.g_proj(hidden).reshape_as(result["v"])
    return result


def call_kda(layer, prepared, backend, *, initial_state=None, state_v_first=False,
             preactivated=False):
    """Direct low-level comparison on identical already-projected operands."""
    from fla.ops.kda import chunk_kda, fused_recurrent_kda
    op = chunk_kda if backend == "chunk" else fused_recurrent_kda
    arguments = dict(q=prepared["q"], k=prepared["k"], v=prepared["v"],
                     g=prepared["g"], beta=prepared["beta"],
                     A_log=None if preactivated else layer.A_log,
                     dt_bias=None if preactivated else layer.dt_bias,
                     initial_state=initial_state, output_final_state=True,
                     use_qk_l2norm_in_kernel=not preactivated,
                     use_gate_in_kernel=not preactivated,
                     use_beta_sigmoid_in_kernel=not preactivated,
                     allow_neg_eigval=False, state_v_first=state_v_first,
                     lower_bound=layer.lower_bound)
    if backend == "chunk":
        arguments["safe_gate"] = layer.safe_gate
    return op(**arguments)


def synthetic_tokens(device="cpu"):
    generator = torch.Generator(device=device).manual_seed(6505)
    sequence = torch.randint(7, 32768, (2, 66), generator=generator, device=device)
    original = sequence[:, :-1].contiguous()
    changed = {}
    for cut in (31, 64):
        value = original.clone()
        # Guaranteed changed legal token, same shape and identical causal prefix.
        value[:, cut:] = 7 + (value[:, cut:] - 7 + 137) % (32768 - 7)
        changed[f"future_after_{cut}"] = value
    past = original.clone()
    past[:, 0] = 7 + (past[:, 0] - 7 + 137) % (32768 - 7)
    changed["past_token_changed"] = past
    return sequence, original, changed


def safe_label(value):
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", value)
