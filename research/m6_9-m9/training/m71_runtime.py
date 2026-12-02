"""Load M7.1 scoped tensor artifacts and generate without training fixtures."""
from __future__ import annotations

import json
import os

from safetensors.torch import load_file
import torch

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import BridgeConfig
from alice.core.qwen import QwenGenerationConfig
from alice.memory.neural import MemoryAuthority, MemoryStore
from alice.memory.temporal import (INTENTS, TemporalBridge, TemporalHook, TemporalMemoryABI,
                                   open_temporal_bank, verify_temporal_bridge)
from alice.runtime.session import LocalSession
from training.checkpoint import write_json
from training.m70_runtime import encode_query, environment, file_hash, make_abi, open_core


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_artifacts(core, root):
    frozen = json_read(root / "frozen.json")
    if environment() != frozen["environment"] or core.checkpoint_manifest != frozen["checkpoint"]:
        raise RuntimeError("M7.1 cold environment or checkpoint differs")
    if core.weight_sha256() != frozen["core_tensor_sha256"]:
        raise RuntimeError("M7.1 cold Core tensor hash differs")
    bridge_path = root / "bridge.safetensors"
    if file_hash(bridge_path) != frozen["bridge"]["file_sha256"]:
        raise RuntimeError("M7.1 frozen Bridge file hash differs")
    bridge = TemporalBridge(BridgeConfig.from_dict(frozen["bridge"]["config"]))
    bridge.load_state_dict(load_file(bridge_path), strict=True)
    bridge.to(core.device).eval().requires_grad_(False)
    base = make_abi(core, bridge, frozen["bridge"])
    base.verify_core(core)
    abis = {mode: TemporalMemoryABI(base, mode) for mode in frozen["abis"]}
    if any(abi.manifest() != frozen["abis"][mode] for mode, abi in abis.items()):
        raise RuntimeError("Temporal memory ABI differs")
    verify_temporal_bridge(bridge, next(iter(abis.values())))
    generation = QwenGenerationConfig(**frozen["generation"])
    if generation.manifest() != frozen["generation_manifest"]:
        raise RuntimeError("M7.1 cold generation config differs")
    return frozen, bridge, abis, generation


def perform(core, bridge, generation, system, prompt, bank=None, mode="T1"):
    encoded, anchor = encode_query(core, system, prompt)
    hook = None
    if bank is not None:
        hook = TemporalHook(bridge, mode, bank.values[None], bank.active[None],
                            encoded["attention_mask"].sum(dim=1), anchor)
    new_ids = core.generate(**encoded, bridge_hook=hook, generation=generation)[0].tolist()
    return {
        "system_prompt": system,
        "prompt": prompt,
        "input_ids": encoded["input_ids"][0].tolist(),
        "attention_mask": encoded["attention_mask"][0].tolist(),
        "generated_ids": new_ids,
        "text": core.tokenizer.decode(new_ids, skip_special_tokens=True),
        "raw_text": core.tokenizer.decode(new_ids, skip_special_tokens=False),
        "predicted_intent": INTENTS[int(hook.intents[0])] if hook is not None else None,
        "selected_slots": hook.selected[0].tolist() if hook is not None else None,
    }


def cold(root, model_path, requests_path, output_path):
    core = open_core(model_path)
    frozen, bridge, abis, generation = load_artifacts(core, root)
    authority = MemoryAuthority(LocalSession.create())
    store = MemoryStore(root / "memory", authority)
    sessions = {owner: authority.issue_verified_session(owner)
                for owner in json_read(requests_path)["owners"]}
    rows = []
    for item in json_read(requests_path)["requests"]:
        mode = item["mode"]
        owner = item["owner"]
        donor = item.get("donor")
        control = item.get("control", "normal")
        if control not in ("normal", "disabled", "swap") or (control == "swap") != (donor is not None):
            raise ValueError("Unknown temporal cold control")
        # The experimental swap chooses a separately authorized reader. The
        # donor grant, manifest and owner are those of the original artifact.
        read_owner = donor or owner
        bank, ref = open_temporal_bank(store, bridge, sessions[read_owner], abis[mode],
                                       item["version"], device=core.device)
        result = perform(core, bridge, generation, frozen["system_prompt"], item["prompt"],
                         bank if control != "disabled" else None, mode)
        rows.append({
            "id": item["id"], "mode": mode, "owner": owner, "control": control, "donor": donor,
            "artifact": ref["version"], "scope": ref["scope"], "weights_sha256": ref["weights_sha256"],
            "core_checkpoint_sha256": frozen["checkpoint"]["checkpoint_sha256"],
            "bridge_checkpoint_sha256": frozen["bridge"]["file_sha256"],
            "generation": generation.manifest(),
            **result,
        })
    write_json(output_path, {
        "pid": os.getpid(), "core_tensor_sha256": core.weight_sha256(),
        "bridge_tensor_sha256": bridge_tensor_hash(bridge), "rows": rows,
    })
