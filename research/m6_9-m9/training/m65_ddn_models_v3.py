"""Fresh A(KDA/GQA) and B(Dual DeltaNet/GTA2) for the revised M6.5.

The earlier PKDA factory remains an immutable, inactive experiment artifact.
This factory imports neither PKDA nor a historical weight file. Experimental
registry names are installed only when the DDN B is explicitly requested.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from alice.native.config import NativeConfig
from alice.native.mixers import mixer_definition, register_mixer
from alice.native.model import AliceNativeCore

ROOT = Path(__file__).resolve().parents[1]
VERSION = "alice.m65.ddn-gta2.two-hybrid-models.v3"
INITIALIZATION_VERSION = "alice.m65.ddn-gta2.fresh-common-tensors.v3"
DDN_NAME = "ddn_m65_v3"
GTA_NAME = "gta2_ddn_m65_v3"
VARIANTS = ("A", "B")
_REGISTERED = False


def register_experimental_mixers():
    global _REGISTERED
    if _REGISTERED:
        return
    from training.m65_ddn_v3 import M65DDN, ddn_parameter_count
    from training.m65_gta2 import M65GTA2, gta2_parameter_count
    register_mixer(DDN_NAME, M65DDN, ddn_parameter_count,
                   interface_version="alice.m65.dual-deltanet.v3")
    register_mixer(GTA_NAME, M65GTA2, gta2_parameter_count,
                   interface_version="alice.m65.gta2.table5.ddn-plan.v3")
    _REGISTERED = True


def _variant(value):
    if value not in VARIANTS:
        raise ValueError("Explicit revised M6.5 architecture A or B required")
    return value


def _config(variant, values=None):
    variant = _variant(variant)
    values = dict(values or {})
    # This is the declared experiment, not an architecture-search entry point.
    fixed = {"vocab_size": 32768, "hidden_size": 768, "intermediate_size": 2048,
             "num_hidden_layers": 16, "num_attention_heads": 12,
             "num_key_value_heads": 4, "head_dim": 64, "use_short_conv": True,
             "conv_size": 4, "rms_norm_eps": 1e-6, "rope_theta": 10000.0,
             "block_size": 8, "bridge_layers": (4, 10),
             "tie_word_embeddings": True, "initializer_range": 0.02}
    for name, expected in fixed.items():
        actual = values.get(name, expected)
        if name == "bridge_layers":
            actual = tuple(actual)
        if actual != expected or (type(expected) is bool and type(actual) is not bool):
            raise ValueError(f"Revised M6.5 common backbone fixes {name}={expected}")
        values[name] = expected
    if variant == "B":
        register_experimental_mixers()
    expected_layers = tuple(("gqa" if i % 4 == 3 else "kda") if variant == "A"
                            else (GTA_NAME if i % 4 == 3 else DDN_NAME)
                            for i in range(16))
    if "layer_types" in values and tuple(values["layer_types"]) != expected_layers:
        raise ValueError("Revised M6.5 layer pattern differs from declared variant")
    values["layer_types"] = expected_layers
    # Both candidates explicitly support the same experimental 4096 cap. No
    # production config/default or old checkpoint is changed by this choice.
    values.setdefault("max_position_embeddings", 4096)
    if values["max_position_embeddings"] not in (2048, 4096):
        raise ValueError("Revised M6.5 context capacity must be 2048 or 4096")
    return NativeConfig.from_dict(values)


class AliceDDNExperimentalCore(AliceNativeCore):
    """Dual DeltaNet/GTA2 token mixers; unchanged native depth/FFN scaffold."""
    def __init__(self, config):
        register_experimental_mixers()
        expected = tuple(GTA_NAME if i % 4 == 3 else DDN_NAME for i in range(16))
        if config.layer_types != expected:
            raise ValueError("DDN Core requires twelve Dual DeltaNet/four GTA2 layers")
        super().__init__(config)
        # Native initialization deliberately handles all common Linear modules.
        # Restore the paper's zero final-direction and gamma=.05 setup after it.
        for kind, layer in zip(config.layer_types, self.layers):
            if kind == DDN_NAME:
                layer.mixer.reset_ddn_specific_initialization()
        object.__setattr__(self, "_m65_ddn_variant", "B")


def _common_key(name):
    # The DDN wrapper keeps the unchanged KDA projection/timescale names. Its
    # extra write/read projections have no A counterpart. GTA2 may share the
    # semantically identical output projection, never unlike q/k/value maps.
    return (name.startswith(("embed_tokens.", "lm_head.", "depth_mixes.", "norm."))
            or any(part in name for part in (".ffn.", ".mixer_norm.", ".ffn_norm."))
            or ".mixer.layer." in name
            or name.endswith(".mixer.o_proj.weight"))


def _copy_common(fresh_a, model):
    source = fresh_a.state_dict()
    copied = []
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            original = source.get(name)
            if _common_key(name) and original is not None and original.shape == tensor.shape:
                tensor.copy_(original)
                copied.append(name)
    model.tie_weights()
    for kind, layer in zip(model.config.layer_types, model.layers):
        if kind == DDN_NAME:
            layer.mixer.reset_ddn_specific_initialization()
    unique = dict(model.named_parameters())
    return {"version": INITIALIZATION_VERSION,
            "origin": "fresh random A only; no checkpoint reads",
            "copied_state_dict_keys": copied,
            "shared_unique_parameter_elements": sum(unique[n].numel() for n in copied if n in unique),
            "new_tensor_policy": "Private CPU RNG; native Normal(.02), then DDN zero final-direction/gamma and gamma-bias logit(.05) restored",
            "tied_alias_restored": model.lm_head.weight is model.embed_tokens.weight}


def build_model(variant, model_config=None):
    """Build a fresh CPU/meta model; no historical model files are opened.

    B consumes the global CPU RNG of exactly one fresh A. B-private random
    initialization does not seed or advance CUDA RNG.
    """
    variant = _variant(variant)
    config = _config(variant, model_config)
    a_values = dict(model_config or {})
    a_values.pop("layer_types", None)
    a_config = _config("A", a_values)
    if variant == "A":
        model = AliceNativeCore(a_config)
        object.__setattr__(model, "_m65_ddn_variant", "A")
        policy = {"version": INITIALIZATION_VERSION,
                  "origin": "unchanged fresh Native constructor",
                  "copied_state_dict_keys": [], "shared_unique_parameter_elements": None}
    else:
        before = torch.get_rng_state()
        fresh_a = AliceNativeCore(a_config)
        material = INITIALIZATION_VERSION.encode() + b"\0B-private\0" + before.numpy().tobytes()
        private_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "little") % (2**63 - 1)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(private_seed)
            model = AliceDDNExperimentalCore(config)
        policy = _copy_common(fresh_a, model)
        policy["private_CPU_seed"] = private_seed
        del fresh_a
    object.__setattr__(model, "_m65_ddn_initialization", policy)
    model.set_bridge_reader(None)
    return model


def build_pair(seed=6505, model_config=None):
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("Valid explicit fresh model seed required")
    torch.random.default_generator.manual_seed(seed)
    before = torch.get_rng_state()
    a = build_model("A", model_config)
    after = torch.get_rng_state()
    torch.set_rng_state(before)
    try:
        b = build_model("B", model_config)
    finally:
        torch.set_rng_state(after)
    return a, b


def initialization_policy(variant):
    return {"version": INITIALIZATION_VERSION, "variant": _variant(variant),
            "origin": "fresh own random weights only",
            "common": "Fresh A semantic-whitelist exact-name/shape tensors; tied head counted once",
            "new_B": "Private CPU random construction, no pilot or historical weight inheritance",
            "CUDA_RNG_seeded_by_factory": False}


def source_manifest(variant):
    variant = _variant(variant)
    paths = ["training/m65_ddn_models_v3.py", "alice/native/config.py",
             "alice/native/model.py", "alice/native/mixers.py"]
    if variant == "B":
        paths += ["training/m65_ddn_v3.py", "training/m65_gta2.py"]
    return {"version": VERSION, "variant": variant,
            "sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}}


def parameter_breakdown(config):
    d = config.hidden_size
    result = {"embedding_and_output_unique": config.vocab_size * d,
              "SwiGLU": config.num_hidden_layers * 3 * d * config.intermediate_size,
              "branch_RMS_gains": 2 * config.num_hidden_layers * d,
              "final_RMS_gain": d,
              "AttnRes_queries_and_RMS_gains": (2 * config.num_hidden_layers + 1) * 2 * d,
              "mixers_by_kind": {kind: config.layer_types.count(kind)
                                  * mixer_definition(kind).parameter_counter(config)
                                  for kind in sorted(set(config.layer_types))}}
    result["total"] = sum(v for v in result.values() if isinstance(v, int)) + sum(result["mixers_by_kind"].values())
    return result


def model_manifest(model, variant=None):
    variant = _variant(variant or getattr(model, "_m65_ddn_variant", None))
    cls = AliceNativeCore if variant == "A" else AliceDDNExperimentalCore
    if type(model) is not cls or getattr(model, "_m65_ddn_variant", None) != variant:
        raise ValueError("Model class and revised M6.5 architecture disagree")
    breakdown = parameter_breakdown(model.config)
    if breakdown["total"] != model.parameter_counts()["total"]:
        raise ValueError("Actual unique parameter count differs from experiment formula")
    architecture = {"version": VERSION, "variant": variant,
                    "config": model.config.to_dict(), "residual": "unchanged Native Block AttnRes",
                    "FFN": "unchanged Native SwiGLU", "Bridge": False, "Memory": False,
                    "mixers": {k: mixer_definition(k).interface_version for k in sorted(set(model.config.layer_types))},
                    "memory_hooks_zero_based": list(model.config.bridge_layers),
                    "initialization_policy": initialization_policy(variant),
                    "parameter_breakdown": breakdown,
                    "automatic_production_replacement": False}
    digest = hashlib.sha256(json.dumps(architecture, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {"architecture": architecture, "architecture_sha256": digest,
            "parameters": model.parameter_counts(), "tensors": model.tensor_manifest(),
            "source_manifest": source_manifest(variant),
            "initialization": getattr(model, "_m65_ddn_initialization", {}),
            "production_activated": False,
            "compatibility": "No compatibility with earlier Bridge/bank semantic ABI is claimed"}
