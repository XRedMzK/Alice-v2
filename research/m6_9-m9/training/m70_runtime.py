"""Cold M7 inference. This module has no dependency on the training fixtures."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform

import torch

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import BridgeConfig, GatedMemoryBridge
from alice.core.qwen import QwenCoreAdapter, QwenGenerationConfig
from alice.memory.neural import AssociativeBank, MemoryAuthority, MemoryStore
from alice.memory.qwen import QwenMemoryABI, QwenMemoryReader, trusted_swap_readers
from alice.runtime.session import LocalSession
from training.checkpoint import write_json


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def seed_all(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment():
    import huggingface_hub
    import safetensors
    import tokenizers
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "huggingface_hub": huggingface_hub.__version__,
        "safetensors": safetensors.__version__,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
    }


def open_core(path):
    if torch.cuda.device_count() != 1 or "RTX 5090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("M7 requires one visible RTX 5090")
    torch.backends.cuda.matmul.allow_tf32 = False
    return QwenCoreAdapter.from_pretrained(path, device="cuda", dtype=torch.bfloat16)


def prompt_anchor(input_ids, token_id):
    """Select only user content, between its role preamble and end marker."""
    values = input_ids.tolist()
    mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for row, tokens in enumerate(values):
        boundaries = [index for index, value in enumerate(tokens) if value == token_id]
        if len(boundaries) != 2:
            raise ValueError("Expected one system and one user turn in the pinned Qwen template")
        start = boundaries[0] + 1
        end = boundaries[1]
        # The chat template supplies newline, im_start, role and newline.
        mask[row, start + 4 : end] = True
    return mask


def encode_query(core, system, question):
    encoded = core.encode(system, question)
    marker = core.tokenizer.convert_tokens_to_ids("<|im_end|>")
    return encoded, prompt_anchor(encoded["input_ids"], marker)


def make_abi(core, bridge, receipt):
    checkpoint = core.checkpoint_manifest
    return QwenMemoryABI(
        core_arch_hash=checkpoint["core_arch_hash"],
        core_weights_sha256=checkpoint["checkpoint_sha256"],
        tokenizer_hash=checkpoint["tokenizer_sha256"],
        semantic_hash=bridge.semantic.fingerprint(),
        bridge_weights_sha256=receipt["file_sha256"],
        bridge_tensor_sha256=receipt["tensor_sha256"],
        dim=bridge.config.memory_dim,
        layers=bridge.config.insertion_layers,
    )


def generation_manifest(config):
    return QwenGenerationConfig(**config["generation"]).manifest()


def load_frozen(run_dir):
    config = json.loads((run_dir / "frozen_inference.json").read_text())
    if environment() != config["environment"]:
        raise RuntimeError("Cold inference environment differs from the frozen protocol")
    core = open_core(Path(config["model_path"]))
    if "adapter_environment" in config and core.environment_manifest() != config["adapter_environment"]:
        raise RuntimeError("Cold adapter environment differs from the frozen protocol")
    if "generation_manifest" in config and generation_manifest(config) != config["generation_manifest"]:
        raise RuntimeError("Cold generation parameters differ from the frozen protocol")
    if core.checkpoint_manifest != config["checkpoint"]:
        raise RuntimeError("Cold Core differs from the frozen checkpoint manifest")
    if core.weight_sha256() != config["core_tensor_sha256"]:
        raise RuntimeError("Cold Core runtime weights changed")
    bridge_file = run_dir / "bridge.safetensors"
    receipt = config["bridge"]
    if file_hash(bridge_file) != receipt["file_sha256"]:
        raise RuntimeError("Cold Bridge artifact hash differs")
    from safetensors.torch import load_file

    bridge = GatedMemoryBridge(BridgeConfig.from_dict(receipt["config"]))
    bridge.load_state_dict(load_file(bridge_file), strict=True)
    bridge.to("cuda").eval().requires_grad_(False)
    if bridge_tensor_hash(bridge) != receipt["tensor_sha256"]:
        raise RuntimeError("Cold Bridge tensor hash differs")
    abi = make_abi(core, bridge, receipt)
    abi.verify_core(core)
    if abi.manifest() != config["memory_abi"]:
        raise RuntimeError("Cold inference Memory ABI differs")
    return config, core, bridge, abi


def generate(core, settings, question, reader=None):
    encoded, anchor = encode_query(core, settings["system_prompt"], question)
    options = QwenGenerationConfig(**settings["generation"])
    if reader is not None:
        reader.begin(encoded["attention_mask"].sum(dim=1), anchor_mask=anchor)
    output = core.generate(**encoded, bridge_hook=reader, generation=options)
    prompt_ids = encoded["input_ids"][0].tolist()
    new_ids = output[0].tolist()
    return {
        "system_prompt": settings["system_prompt"],
        "user_prompt": question,
        "input_ids": prompt_ids,
        "attention_mask": encoded["attention_mask"][0].tolist(),
        "model_revision": core.checkpoint_manifest["revision"],
        "core_checkpoint_sha256": core.checkpoint_manifest["checkpoint_sha256"],
        "generation": options.manifest(),
        "generated_ids": new_ids,
        "raw_text": core.tokenizer.decode(new_ids, skip_special_tokens=False),
        "text": core.tokenizer.decode(new_ids, skip_special_tokens=True),
    }


def cold_recall(run_dir, requests, output_path):
    config, core, bridge, abi = load_frozen(run_dir)
    authority = MemoryAuthority(LocalSession.create())
    store = MemoryStore(run_dir / "memory", authority)
    sessions = {
        identity: authority.issue_verified_session(identity)
        for identity in requests["principals"]
    }
    rows = []
    for item in requests["requests"]:
        session = sessions[item["principal"]]
        control = item["mode"]
        ref = None
        if control == "raw_core":
            reader = None
        elif control == "empty":
            bank = AssociativeBank(config["bank"]["capacity"], abi.dim,
                                   seed=config["bank"]["seed"], temperature=config["bank"]["temperature"],
                                   scope=session.user_scope).to("cuda").requires_grad_(False)
            with torch.no_grad():
                bank.keys.zero_()
            reader = QwenMemoryReader(bridge, authority, session, bank, abi=abi)
        elif control == "swap":
            donor = sessions[item["donor"]]
            reader = trusted_swap_readers(
                bridge, store, abi, (session, item["version"]), (donor, item["donor_version"]),
                device="cuda",
            )[0]
            ref = reader.reference
        elif control in ("memory", "disabled_bridge"):
            loaded = QwenMemoryReader.load(bridge, store, session, abi, item["version"], device="cuda")
            ref = loaded.reference
            reader = None if control == "disabled_bridge" else loaded
        else:
            raise ValueError(f"Unknown cold-recall mode: {control}")
        row = generate(core, config, item["prompt"], reader)
        rows.append({
            "id": item["id"],
            "mode": control,
            "principal": item["principal"],
            "requested_version": item.get("version"),
            "memory_version": ref["version"] if ref else None,
            "memory_scope": ref["scope"] if ref else None,
            "memory_sha256": ref["weights_sha256"] if ref else None,
            "bridge_checkpoint_sha256": config["bridge"]["file_sha256"],
            "bridge_enabled": reader is not None,
            "pid": os.getpid(),
            **row,
        })
    write_json(output_path, {
        "pid": os.getpid(),
        "core_tensor_sha256": core.weight_sha256(),
        "bridge_tensor_sha256": bridge_tensor_hash(bridge),
        "rows": rows,
    })
