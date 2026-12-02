"""Fixed-protocol calibration and owner-only consolidation for M7.1."""
from __future__ import annotations

import json
import os
import random
from hashlib import sha256

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import BridgeConfig
from alice.core.qwen import QwenGenerationConfig
from alice.memory.neural import AssociativeBank, MemoryAccessError, MemoryAuthority, MemoryStore
from alice.memory.temporal import (CAPACITY, INTENT_ID, TemporalBridge, TemporalHook, TemporalMemoryABI,
                                   open_temporal_bank)
from alice.runtime.session import LocalSession
from training.checkpoint import write_json
from training.m70_experiment import Encoder
from training.m70_runtime import environment, file_hash, make_abi, open_core, seed_all
from training.m71_runtime import perform


MODES = ("T0", "T1")


def intent_ids(cases):
    return torch.tensor([INTENT_ID[case.query.kind] for case in cases], device="cuda")


def attach(bridge, mode, values, active, batch, *, intents=None):
    _, lengths, anchor, _, _ = batch
    return TemporalHook(bridge, mode, values, active, lengths, anchor, development_intents=intents)


def train_loss(core, batch, hook):
    inputs, _, _, labels, keep = batch
    output = core.forward(**inputs, bridge_hook=hook, logits_to_keep=keep)
    valid = labels != -100
    return F.cross_entropy(output.logits[valid].float(), labels[valid])


@torch.no_grad()
def router_features(core, encoder, bridge, cases):
    chunks = []
    for start in range(0, len(cases), 24):
        current = cases[start:start + 24]
        inputs, _, anchor, _, _ = encoder.batch(current, include_targets=False)
        hidden = core.forward(**inputs, output_hidden_states=True, logits_to_keep=1)
        chunks.append(bridge.features(hidden.hidden_states[bridge.config.insertion_layers[0] + 1], anchor))
    return torch.cat(chunks)


def unique_queries(cases):
    grouped = {}
    for case in cases:
        previous = grouped.setdefault(case.query.text, case)
        if previous.query.kind != case.query.kind:
            raise ValueError("A synthetic query is assigned conflicting router intents")
    return list(grouped.values())


def train_router(core, encoder, bridge, cases, development, settings):
    cases = unique_queries(cases)
    development = unique_queries(development)
    x, y = router_features(core, encoder, bridge, cases), intent_ids(cases)
    dev_x, dev_y = router_features(core, encoder, bridge, development), intent_ids(development)
    balance = torch.bincount(y, minlength=len(INTENT_ID)).clamp_min(1).float().rsqrt()
    optimizer = torch.optim.AdamW(bridge.route_projection.parameters(), lr=0.004, weight_decay=0.03, fused=True)
    for _ in range(settings["router_steps"]):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(bridge.predict(x), y, weight=balance)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        train_choice = bridge.predict(x).argmax(dim=-1)
        dev_choice = bridge.predict(dev_x).argmax(dim=-1)
        q, dev_q = encoder.query_embeddings(cases), encoder.query_embeddings(development)
        r0_centroids = F.normalize(torch.stack([q[y == role].mean(dim=0) for role in range(len(INTENT_ID))]), dim=-1)
        r0_choice = (dev_q @ r0_centroids.T).argmax(dim=-1)
    bridge.route_projection.requires_grad_(False)
    bridge.route_projection.zero_grad(set_to_none=True)
    return {
        "loss": float(loss.detach()),
        "train": {"correct": int((train_choice == y).sum()), "total": len(y)},
        "development": {"correct": int((dev_choice == dev_y).sum()), "total": len(dev_y)},
        "r0_cosine_development": {"correct": int((r0_choice == dev_y).sum()), "total": len(dev_y)},
        "development_predictions": [{"query": case.query.text, "expected": case.query.kind,
                                     "predicted": next(name for name, idx in INTENT_ID.items() if idx == choice)}
                                    for case, choice in zip(development, dev_choice.tolist(), strict=True)],
    }


def initialized_bank(encoder, records, seed):
    bank = AssociativeBank(CAPACITY, encoder.bridge.config.memory_dim, seed=seed).to("cuda")
    populate(bank, encoder, records, set())
    return bank.requires_grad_(False)


@torch.no_grad()
def populate(bank, encoder, records, already):
    for record in records:
        if record.slot not in already or record.slot in (7, 8):
            bank.values[record.slot].copy_(encoder.embed_value(record.value))
        bank.active[record.slot] = True


def calibrate(core, encoder, bridge, settings, generation, seed):
    from training.m71_data import calibration_banks, score

    sampler = random.Random(seed)
    train = {}
    route_cases, dev_cases = [], []
    panels = {}
    for mode in MODES:
        train_banks = list(calibration_banks("train", mode=mode))
        route_cases.extend(case for bank in train_banks for case in bank.cases)
        train[mode] = [(case, prepared) for bank in train_banks
                       for prepared in [initialized_bank(encoder, bank.records, seed)]
                       for case in bank.cases if case.slots]
        panels[mode] = {split: list(calibration_banks(split, mode=mode))
                        for split in ("development", "recombined", "heldout")}
        dev_cases.extend(case for bank in panels[mode]["development"] for case in bank.cases)

    router_receipt = train_router(core, encoder, bridge, route_cases, dev_cases, settings)
    print(json.dumps({"phase": "router", "seed": seed,
                      "train": router_receipt["train"], "development": router_receipt["development"]}), flush=True)
    optimizer = torch.optim.AdamW(bridge.trainable_parameters(), lr=0.002, fused=True)
    orders = {mode: [] for mode in MODES}
    calibration_log = []
    for step in range(settings["bridge_steps"]):
        mode = MODES[step % len(MODES)]
        count = settings["bridge_batch"]
        if len(orders[mode]) < count:
            replenished = list(range(len(train[mode])))
            sampler.shuffle(replenished)
            orders[mode].extend(replenished)
        examples = [train[mode][orders[mode].pop()] for _ in range(count)]
        cases, banks = zip(*examples, strict=True)
        values = torch.stack([bank.values for bank in banks])
        active = torch.stack([bank.active for bank in banks])
        values = values + settings["calibration_value_noise"] * torch.randn_like(values) * active[..., None]
        batch = encoder.batch(cases)
        hook = attach(bridge, mode, values, active, batch, intents=intent_ids(cases))
        optimizer.zero_grad(set_to_none=True)
        loss = train_loss(core, batch, hook)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(list(bridge.trainable_parameters()), 1.0)
        if not torch.isfinite(grad):
            raise RuntimeError("M7.1 Bridge gradients became nonfinite")
        optimizer.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == settings["bridge_steps"]:
            item = {"step": step + 1, "mode": mode, "loss": float(loss.detach()), "grad": float(grad)}
            calibration_log.append(item)
            print(json.dumps({"phase": "bridge", "seed": seed, **item}), flush=True)

    bridge.eval().requires_grad_(False)
    bridge.zero_grad(set_to_none=True)
    audit = {}
    for mode in MODES:
        audit[mode] = {}
        for split in ("development", "recombined", "heldout"):
            rows = []
            for definition in panels[mode][split]:
                bank = initialized_bank(encoder, definition.records, seed)
                for case in definition.cases:
                    output = perform(core, bridge, generation, encoder.system, case.query.text, bank, mode)
                    rows.append({"bank": definition.name, "mode": mode, "metric": case.metric,
                                 "expected": case.expected, "expected_slots": case.slots,
                                 "expected_intent": case.query.kind, "score": score(output["text"], case), **output})
            audit[mode][split] = rows
    return {"router": router_receipt, "trace": calibration_log, "raw_alignment": audit}


def consolidate(core, encoder, bridge, bank, mode, records, cases, settings, seed):
    if any(param.requires_grad for param in (*core.parameters(), *bridge.parameters())):
        raise RuntimeError("M7.1 owner acquisition requires both frozen common components")
    cases = tuple(case for case in cases if case.slots)
    if not cases:
        raise RuntimeError("Owner has no authorized learning examples")
    if mode == "T1" and ({record.slot for record in records} & {7, 8}
                         or any(len(case.slots) != 1 for case in cases)):
        raise RuntimeError("T1 owner training may supervise only independent records")
    already = set(bank.active.nonzero().flatten().tolist())
    populate(bank, encoder, records, already)
    before = bank.values.detach().clone()
    protected = torch.tensor(sorted(already & set(range(7))), device="cuda", dtype=torch.long)
    bank.values.requires_grad_(True)
    bank.keys.requires_grad_(False)
    optimizer = torch.optim.AdamW([bank.values], lr=0.070, weight_decay=0.0, fused=True)
    batches = []
    sampler = random.Random(seed)
    ordered = list(cases)
    for _ in range(5):
        sampler.shuffle(ordered)
        count = settings["owner_batch"]
        for i in range(0, len(ordered), count):
            items = ordered[i:i + count]
            batch = encoder.batch(items)
            batches.append((len(items), batch, intent_ids(items)))
    trace = []
    for step in range(settings["owner_steps"]):
        count, batch, targets = batches[step % len(batches)]
        # Core remains differentiable. The offline route labels bind verified
        # training tasks to their slots and never enter a cold request.
        hook = attach(bridge, mode, bank.values[None].expand(count, -1, -1),
                      bank.active[None].expand(count, -1), batch, intents=targets)
        optimizer.zero_grad(set_to_none=True)
        recall = train_loss(core, batch, hook)
        penalty = F.mse_loss(bank.values[protected], before[protected]) if len(protected) else recall * 0
        loss = recall + settings["stability_weight"] * penalty
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_([bank.values], 1.0))
        if not 0 < grad < float("inf"):
            raise RuntimeError("No finite nonzero owner memory gradient through frozen Bridge and Core")
        if any(param.grad is not None for param in (*core.parameters(), *bridge.parameters())):
            raise RuntimeError("Frozen Core or Bridge picked up an owner gradient")
        optimizer.step()
        if step in (0, settings["owner_steps"] - 1) or (step + 1) % 25 == 0:
            trace.append({"step": step + 1, "recall_loss": float(recall.detach()), "memory_grad": grad})
    if torch.equal(before, bank.values):
        raise RuntimeError("Owner optimizer did not update W_mem")
    bank.eval().requires_grad_(False)
    return {"trace": trace, "owner_training_examples": len(cases),
            "trained_intents": sorted({case.query.kind for case in cases}), "slots": bank.active.nonzero().flatten().tolist()}


def fit(root, model_path, protocol, receipt, seed, sequences, settings, after_stage):
    from training.m71_data import records, training_cases

    root.mkdir(parents=True, exist_ok=False)
    write_json(root / "frozen_protocol.json", receipt)
    seed_all(seed)
    core = open_core(model_path)
    core_hash = core.weight_sha256()
    config = BridgeConfig(core_dim=core.hidden_size, memory_dim=512, num_heads=4,
                          head_dim=64, insertion_layers=core.insertion_layers,
                          initialization_seed=seed, gate_init=0.02)
    bridge = TemporalBridge(config).to("cuda")
    encoder = Encoder(core, protocol["system_prompt"], bridge)
    generation = QwenGenerationConfig(seed=seed, max_new_tokens=protocol["generation"]["max_new_tokens"])
    initial_bridge_hash = bridge_tensor_hash(bridge)
    calibration = calibrate(core, encoder, bridge, settings, generation, seed)
    write_json(root / "calibration.json", calibration)
    path = root / "bridge.safetensors"
    save_file({name: value.detach().cpu().contiguous() for name, value in bridge.state_dict().items()}, path)
    bridge_receipt = {"file_sha256": file_hash(path), "tensor_sha256": bridge_tensor_hash(bridge),
                      "config": config.to_dict()}
    abis = {mode: TemporalMemoryABI(make_abi(core, bridge, bridge_receipt), mode) for mode in MODES}
    if core.weight_sha256() != core_hash or bridge_receipt["tensor_sha256"] == initial_bridge_hash:
        raise RuntimeError("Bridge calibration freeze/update integrity failed")
    write_json(root / "frozen.json", {
        "seed": seed, "system_prompt": protocol["system_prompt"], "environment": environment(),
        "checkpoint": core.checkpoint_manifest, "core_tensor_sha256": core_hash, "bridge": bridge_receipt,
        "generation": {"seed": seed, "max_new_tokens": generation.max_new_tokens},
        "generation_manifest": generation.manifest(), "abis": {mode: abi.manifest() for mode, abi in abis.items()},
    })
    authority = MemoryAuthority(LocalSession.create())
    store = MemoryStore(root / "memory", authority)
    outcomes, sessions, archives = {}, {}, {}
    for sequence in sequences:
        for mode in MODES:
            owner = f"m71:{mode}:{sequence.name}"
            abi = abis[mode]
            session = authority.issue_verified_session(owner)
            sessions[owner] = session
            grant = authority.grant(session, session.user_scope, "write")
            bank = AssociativeBank(CAPACITY, config.memory_dim, seed=seed, scope=session.user_scope)
            seed_ref = store.save(grant, bank, abi, "seed")
            outcomes[owner] = {"seed": seed_ref, "versions": {}}
            archives[owner] = {}
    for version in (1, 2, 3):
        old_version = "seed" if version == 1 else f"v{version - 1}"
        for sequence in sequences:
            for mode in MODES:
                owner = f"m71:{mode}:{sequence.name}"
                abi = abis[mode]
                session = sessions[owner]
                grant = authority.grant(session, session.user_scope, "write")
                archive = archives[owner]
                bank, previous_ref = open_temporal_bank(store, bridge, session, abi, old_version, device=core.device)
                stage_records = records(sequence, version, mode)
                old_slots = set(archive)
                for record in stage_records:
                    if record.slot >= 7 or record.slot in old_slots:
                        continue
                    source = sha256(record.event_text.encode()).hexdigest()
                    event = authority.confirm_event(grant, event_id=f"{owner}:slot-{record.slot}",
                                                    key_id=record.kind, source_id="sha256:" + source)
                    archive[record.slot] = (event, record.event_text)
                for (event, _) in archive.values():
                    authority.verify_event(event, session.user_scope)
                result = consolidate(core, encoder, bridge, bank, mode, stage_records,
                                     training_cases(sequence, version, mode), settings, seed + version)
                new_version = f"v{version}"
                result["memory"] = store.save(grant, bank, abi, new_version)
                _, ref = open_temporal_bank(store, bridge, session, abi, old_version, device="cpu")
                if ref != previous_ref:
                    raise RuntimeError("A previous owner artifact changed during consolidation")
                outcomes[owner]["versions"][new_version] = result
                print(json.dumps({"phase": "owner", "seed": seed, "owner": owner, "version": version,
                                  "trace": result["trace"]}), flush=True)
        after_stage(f"v{version}")
    for owner, archive in archives.items():
        outcomes[owner]["archive_offline_only"] = [
            {"slot": slot, "event_id": event.event_id, "source_id": event.source_id, "text": text}
            for slot, (event, text) in archive.items()
        ]
    denials = []
    for mode in MODES:
        group = [session for owner, session in sessions.items() if owner.startswith(f"m71:{mode}:")]
        for i in range(len(group)):
            owner, foreign = group[i], group[(i + 1) % len(group)]
            if owner == foreign:
                continue
            try:
                authority.grant(owner, foreign.user_scope, "read")
            except MemoryAccessError:
                denials.append({"owner": owner.principal_id, "foreign": foreign.principal_id})
            else:
                raise RuntimeError("Production grant accepted another owner")
    final_core_hash, final_bridge_hash = core.weight_sha256(), bridge_tensor_hash(bridge)
    if final_core_hash != core_hash or final_bridge_hash != bridge_receipt["tensor_sha256"]:
        raise RuntimeError("Owner acquisition changed a frozen component")
    write_json(root / "training_audit.json", {"pid": os.getpid(), "seed": seed, "owners": outcomes,
                                              "denials": denials, "core_hash": final_core_hash,
                                              "bridge_hash": final_bridge_hash})
