"""Train and persist M7 candidate parameters from verified synthetic events."""
from __future__ import annotations

import json
import os
import random

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from alice.artifacts.neural_bridge import bridge_tensor_hash
from alice.bridge.neural import BridgeConfig, GatedMemoryBridge
from alice.memory.neural import AssociativeBank, MemoryAccessError, MemoryAuthority, MemoryStore
from alice.memory.qwen import QwenMemoryReader, project_query
from alice.runtime.session import LocalSession
from training.checkpoint import write_json
from training.m70_runtime import encode_query, environment, file_hash, generate, generation_manifest, make_abi, open_core, seed_all


def snapshot(module):
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def state_matches(module, before):
    return all(torch.equal(value, before[name]) for name, value in module.state_dict().items())


def case_kind(case):
    return "current" if case.query.kind == "preference" else case.query.kind


class Encoder:
    def __init__(self, core, system, bridge):
        self.core = core
        self.system = system
        self.bridge = bridge
        self.prompts = {}
        self.queries = {}
        self.targets = {}
        self.end = core.tokenizer.convert_tokens_to_ids("<|im_end|>")

    def prompt(self, text):
        if text not in self.prompts:
            encoded, anchor = encode_query(self.core, self.system, text)
            self.prompts[text] = (encoded["input_ids"][0].cpu().tolist(), anchor[0].cpu().tolist())
        return self.prompts[text]

    def target(self, text):
        if text not in self.targets:
            self.targets[text] = self.core.tokenizer.encode(text, add_special_tokens=False)
        return self.targets[text]

    @torch.no_grad()
    def embed_value(self, answer):
        ids = torch.tensor(self.target(answer), device="cuda")
        hidden = self.core.model.get_input_embeddings()(ids).float().mean(dim=0)
        return F.normalize(self.bridge.semantic.encode_value(hidden[None])[0], dim=0) * self.bridge.config.memory_dim**0.5

    def batch(self, cases, *, include_targets=True):
        examples = []
        for case in cases:
            ids, anchor = self.prompt(case.query.text)
            target = self.target(case.answer) + [self.end] if include_targets else []
            # The last target token is predicted, so it need not be in the input.
            sequence = ids + target[:-1]
            examples.append((sequence, len(ids), anchor, target))
        width = max(len(item[0]) for item in examples)
        start = min(item[1] for item in examples) - 1
        ids, masks, lengths, anchors, labels = [], [], [], [], []
        for sequence, prefix, anchor, target in examples:
            ids.append(sequence + [self.core.tokenizer.pad_token_id] * (width - len(sequence)))
            masks.append([1] * len(sequence) + [0] * (width - len(sequence)))
            lengths.append(prefix)
            anchors.append(anchor + [False] * (width - prefix))
            labels.append([-100] * (prefix - 1 - start) + target + [-100] * (width - len(sequence)))
        device = torch.device("cuda")
        return (
            dict(input_ids=torch.tensor(ids, device=device), attention_mask=torch.tensor(masks, device=device)),
            torch.tensor(lengths, device=device),
            torch.tensor(anchors, device=device, dtype=torch.bool),
            torch.tensor(labels, device=device) if include_targets else None,
            width - start,
        )

    @torch.no_grad()
    def query_embeddings(self, cases):
        missing = {case.query.text: case for case in cases if case.query.text not in self.queries}
        examples = list(missing.values())
        for start in range(0, len(examples), 16):
            current = examples[start : start + 16]
            inputs, lengths, anchor, _, _ = self.batch(current, include_targets=False)
            output = self.core.forward(**inputs, output_hidden_states=True, logits_to_keep=1)
            hidden = output.hidden_states[self.bridge.config.insertion_layers[0] + 1]
            vectors = project_query(self.bridge, hidden, lengths, anchor)
            self.queries.update((case.query.text, vector[0].clone()) for case, vector in zip(current, vectors, strict=True))
        return torch.stack([self.queries[case.query.text] for case in cases])


def open_bank(bridge, settings, session):
    return AssociativeBank(settings["capacity"], bridge.config.memory_dim,
                           seed=settings["seed"], temperature=settings["temperature"],
                           scope=session.user_scope).to("cuda")


@torch.no_grad()
def populate_bank(bank, encoder, cases, *, key_cases=None, preserve_current=False):
    associations = {}
    for case in cases:
        associations.setdefault(case_kind(case), case)
    key_cases = cases if key_cases is None else key_cases
    for index, (kind, case) in enumerate(associations.items()):
        anchors = [example for example in key_cases if case_kind(example) == kind]
        vectors = encoder.query_embeddings(anchors)
        if index or not preserve_current:
            bank.keys[index].copy_(F.normalize(vectors.mean(dim=0), dim=0))
            bank.values[index].copy_(encoder.embed_value(case.answer))
    bank.activate(len(associations))
    return {kind: index for index, kind in enumerate(associations)}


def run_batch(core, reader, batch):
    inputs, lengths, anchor, labels, keep = batch
    reader.begin(lengths, anchor_mask=anchor)
    output = core.forward(**inputs, bridge_hook=reader, logits_to_keep=keep)
    logits = output.logits
    valid = labels != -100
    return F.cross_entropy(logits[valid].float(), labels[valid])


def calibration(core, encoder, authority, settings, steps, seed, out, report_score):
    from training.m70_data import calibration_banks

    groups = {split: calibration_banks(split) for split in ("train", "permuted", "heldout")}
    key_pool = {}
    for definition in groups["train"]:
        for case in definition.cases:
            key_pool.setdefault(case_kind(case), {})[case.query.text] = case
    key_examples = tuple(case for grouped in key_pool.values() for case in grouped.values())

    def build(definition, key_cases):
        session = authority.issue_verified_session("m70-calibration-" + definition.name)
        bank = open_bank(encoder.bridge, settings, session)
        populate_bank(bank, encoder, definition.cases, key_cases=key_cases)
        bank.requires_grad_(False)
        return session, bank, QwenMemoryReader(encoder.bridge, authority, session, bank)

    prepared = {split: [build(item, item.cases if split == "train" else key_examples)
                        for item in groups[split]] for split in groups}
    train_batches = [encoder.batch(item.cases) for item in groups["train"]]
    bank_states = [snapshot(entry[1]) for entry in prepared["train"]]
    bridge = encoder.bridge
    initial_bridge = bridge_tensor_hash(bridge)
    initial_semantic = bridge.semantic.fingerprint()
    optimizer = torch.optim.AdamW(bridge.trainable_parameters(), lr=0.002, fused=True)
    sampler = random.Random(seed)
    order = []
    trace = []
    bridge.train()
    for step in range(steps):
        if not order:
            order = list(range(len(train_batches)))
            sampler.shuffle(order)
        index = order.pop()
        _, _, reader = prepared["train"][index]
        optimizer.zero_grad(set_to_none=True)
        loss = run_batch(core, reader, train_batches[index])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(list(bridge.trainable_parameters()), 1.0)
        if not bool(torch.isfinite(grad)) or any(p.grad is not None for p in core.parameters()):
            raise RuntimeError("Bridge calibration violated gradient/freeze integrity")
        optimizer.step()
        if step == 0 or (step + 1) % 50 == 0 or step + 1 == steps:
            point = {"step": step + 1, "loss": float(loss.detach()), "gradient_norm": float(grad)}
            trace.append(point)
            print(json.dumps({"phase": "bridge", **point}), flush=True)

    bridge.eval().requires_grad_(False)
    bridge.zero_grad(set_to_none=True)
    audit = {
        "initial_bridge_tensor_sha256": initial_bridge,
        "final_bridge_tensor_sha256": bridge_tensor_hash(bridge),
        "semantic_unchanged": bridge.semantic.fingerprint() == initial_semantic,
        "calibration_banks_unchanged": all(state_matches(item[1], state)
                                           for item, state in zip(prepared["train"], bank_states, strict=True)),
        "trace": trace,
        "samples": {},
    }
    empty_generations = {}
    for split in ("train", "permuted", "heldout"):
        rows = []
        panel = list(zip(groups[split], prepared[split], strict=True))
        if split == "train":
            panel = panel[:4]
        for panel_index, (definition, (session, bank, reader)) in enumerate(panel):
            donor, (_, donor_bank, _) = panel[panel_index - 1]
            permuted = open_bank(bridge, settings, session)
            permuted.load_state_dict(bank.state_dict(), strict=True)
            with torch.no_grad():
                permuted.values.copy_(donor_bank.values)
            permuted.requires_grad_(False)
            wrong_reader = QwenMemoryReader(bridge, authority, session, permuted)
            empty_bank = open_bank(bridge, settings, session).requires_grad_(False)
            with torch.no_grad():
                empty_bank.keys.zero_()
            empty_reader = QwenMemoryReader(bridge, authority, session, empty_bank)
            for case, donor_case in zip(definition.cases, donor.cases, strict=True):
                query = case.query.text
                normal = generate(core, out, query, reader)
                if query not in empty_generations:
                    empty_generations[query] = generate(core, out, query, empty_reader)
                empty = empty_generations[query]
                wrong = generate(core, out, query, wrong_reader)
                rows.append({"bank": definition.name, "query": case.query.text, "kind": case.query.kind,
                             "expected": case.expected, "permuted_expected": donor_case.expected,
                             "donor_bank": donor.name,
                             "correct": report_score(normal["text"], case),
                             "empty_correct": report_score(empty["text"], case),
                             "permuted_original_correct": report_score(wrong["text"], case),
                             "permuted_donor_correct": report_score(wrong["text"], donor_case),
                             "normal": normal, "empty": empty, "permuted": wrong})
        audit["samples"][split] = rows
    return audit


def consolidate(core, encoder, authority, session, bank, verified, cases, steps,
                abi, *, preserve_current=False):
    for event in verified:
        authority.verify_event(event, session.user_scope)
    if not verified or any(p.requires_grad for p in (*core.parameters(), *encoder.bridge.parameters())):
        raise RuntimeError("Consolidation requires verified events and frozen Core and Bridge")
    indices = populate_bank(bank, encoder, cases, preserve_current=preserve_current)
    reader = QwenMemoryReader(encoder.bridge, authority, session, bank, abi=abi)
    batch = encoder.batch(cases)
    queries = encoder.query_embeddings(cases)
    targets = torch.tensor([indices[case_kind(case)] for case in cases], device="cuda")
    original = snapshot(bank)
    optimizer = torch.optim.AdamW([
        {"params": [bank.values], "lr": 0.07},
        {"params": [bank.keys], "lr": 0.003},
    ], weight_decay=0.0, fused=True)
    trace = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        recall_loss = run_batch(core, reader, batch)
        route_logits = bank.temperature * (queries @ F.normalize(bank.keys.float(), dim=-1).T)
        route_loss = F.cross_entropy(route_logits.masked_fill(~bank.active, float("-inf")), targets)
        loss = recall_loss + 0.1 * route_loss
        loss.backward()
        key_grad, value_grad = (float(param.grad.norm()) for param in (bank.keys, bank.values))
        if not bool(torch.isfinite(loss)) or not (key_grad < float("inf") and 0 < value_grad < float("inf")):
            raise RuntimeError("Consolidation failed to backpropagate a finite nonzero memory gradient")
        if any(p.grad is not None for p in (*core.parameters(), *encoder.bridge.parameters())):
            raise RuntimeError("Consolidation propagated parameter gradients into a frozen component")
        torch.nn.utils.clip_grad_norm_(bank.parameters(), 1.0)
        optimizer.step()
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == steps:
            point = {"step": step + 1, "recall_loss": float(recall_loss.detach()),
                     "routing_loss": float(route_loss.detach()), "key_grad_norm": key_grad,
                     "value_grad_norm": value_grad}
            trace.append(point)
            print(json.dumps({"phase": "memory", "principal": session.principal_id, **point}), flush=True)
    if state_matches(bank, original):
        raise RuntimeError("Verified consolidation left W_mem unchanged")
    return {"event_ids": [event.event_id for event in verified], "training_questions": [case.query.text for case in cases],
            "changed_after_optimizer": True, "trace": trace}


def fit(protocol, scenario, run_dir, model_path, bridge_steps, acquisition_steps, temporal_steps, receipt):
    from training.m70_data import replay_cases, score

    run_dir.mkdir(parents=True, exist_ok=False)
    write_json(run_dir / "experiment_protocol.json", receipt)
    seed = scenario.seed
    seed_all(seed)
    core = open_core(model_path)
    initial_core = core.weight_sha256()
    core_params = sum(p.numel() for p in core.parameters())
    bridge = GatedMemoryBridge(BridgeConfig(core_dim=core.hidden_size, memory_dim=512, num_heads=4,
                                             head_dim=64, insertion_layers=core.insertion_layers,
                                             initialization_seed=seed, gate_init=0.02)).to("cuda")
    authority = MemoryAuthority(LocalSession.create())
    store = MemoryStore(run_dir / "memory", authority)
    bank_settings = {"seed": seed, "temperature": 96.0, "capacity": 5}
    generation = protocol["generation"]
    if generation["do_sample"] or generation["use_cache"]:
        raise ValueError("M7 protocol requires cache-free greedy decoding")
    inference = {"system_prompt": protocol["system_prompt"],
                 "generation": {"seed": seed, "max_new_tokens": generation["max_new_tokens"]}}
    encoder = Encoder(core, inference["system_prompt"], bridge)
    print(json.dumps({"phase": "start", "pid": os.getpid(), "seed": seed, "core": core.checkpoint_manifest}), flush=True)
    audit = calibration(core, encoder, authority, bank_settings, bridge_steps, seed, inference, score)
    core_after_bridge = core.weight_sha256()
    if core_after_bridge != initial_core or not audit["semantic_unchanged"] or not audit["calibration_banks_unchanged"]:
        raise RuntimeError("Calibration modified frozen tensors")
    write_json(run_dir / "bridge_alignment.json", audit)

    bridge_path = run_dir / "bridge.safetensors"
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in bridge.state_dict().items()}, bridge_path)
    receipt = {"file_sha256": file_hash(bridge_path), "tensor_sha256": bridge_tensor_hash(bridge),
               "config": bridge.config.to_dict()}
    abi = make_abi(core, bridge, receipt)
    abi.verify_core(core)
    frozen = {
        **inference, "model_path": str(model_path.resolve()), "checkpoint": core.checkpoint_manifest,
        "environment": environment(), "core_tensor_sha256": initial_core, "bridge": receipt,
        "adapter_environment": core.environment_manifest(), "memory_abi": abi.manifest(),
        "generation_manifest": generation_manifest(inference), "bank": bank_settings,
    }
    write_json(run_dir / "frozen_inference.json", frozen)
    session_a, session_b = (authority.issue_verified_session(identity) for identity in ("alice-A", "alice-B"))
    bank_a, bank_b = (open_bank(bridge, bank_settings, session) for session in (session_a, session_b))
    if not state_matches(bank_b, snapshot(bank_a)):
        raise RuntimeError("A and B did not start with identical W_mem tensor bytes")

    def grant(session, operation):
        return authority.grant(session, session.user_scope, operation)

    seed_refs = [store.save(grant(session, "write"), bank, abi, "W_mem_seed")
                 for session, bank in ((session_a, bank_a), (session_b, bank_b))]
    if seed_refs[0]["weights_sha256"] != seed_refs[1]["weights_sha256"]:
        raise RuntimeError("A and B initial serialized W_mem bytes differ")

    def event_receipt(event):
        return {"event_id": event.event_id, "text": event.text, "sha256": event.text_sha256}

    def verified(session, event):
        return authority.confirm_event(grant(session, "write"), event_id=event.event_id,
                                       key_id=event.records[0].kind,
                                       source_id="sha256:" + event_receipt(event)["sha256"])

    proofs = {}
    for label, event, session, bank in (
        ("A_v1", scenario.acquisition_a, session_a, bank_a),
        ("B_v1", scenario.acquisition_b, session_b, bank_b),
    ):
        proofs[label] = consolidate(core, encoder, authority, session, bank, [verified(session, event)],
                                    event.cases, acquisition_steps, abi)
        proofs[label]["manifest"] = store.save(grant(session, "write"), bank, abi, "W_mem_" + label)
    a_state = snapshot(bank_a)
    old_b, b_v1 = store.load(grant(session_b, "read"), "W_mem", abi, "W_mem_B_v1")
    bank_b = old_b.to("cuda")
    _, temporal_cases = replay_cases(protocol, scenario)
    proofs["B_v2"] = consolidate(
        core, encoder, authority, session_b, bank_b,
        [verified(session_b, scenario.update_b), verified(session_b, scenario.acquisition_b)],
        temporal_cases, temporal_steps, abi, preserve_current=True,
    )
    proofs["B_v2"]["manifest"] = store.save(grant(session_b, "write"), bank_b, abi, "W_mem_B_v2")
    _, persisted_a = store.load(grant(session_a, "read"), "W_mem", abi, "W_mem_A_v1")
    _, persisted_b = store.load(grant(session_b, "read"), "W_mem", abi, "W_mem_B_v1")

    denials = []
    for requester, target, foreign_version in ((session_a, session_b, "W_mem_B_v1"),
                                                (session_b, session_a, "W_mem_A_v1")):
        for check in ("foreign_scope_grant", "foreign_version_on_own_scope"):
            try:
                if check == "foreign_scope_grant":
                    authority.grant(requester, target.user_scope, "read")
                else:
                    store.load(grant(requester, "read"), "W_mem", abi, foreign_version)
            except (MemoryAccessError, FileNotFoundError) as error:
                denials.append({"check": check, "requester": requester.principal_id,
                                "exception": type(error).__name__, "detail": str(error)})
            else:
                raise RuntimeError("Production memory scope accepted a foreign read")

    final_core = core.weight_sha256()
    final_bridge = bridge_tensor_hash(bridge)
    write_json(run_dir / "training_audit.json", {
        "pid": os.getpid(), "seed": seed, "steps": {"bridge": bridge_steps, "acquisition": acquisition_steps,
                                                   "temporal": temporal_steps},
        "core_parameters": core_params, "core_frozen": not any(p.requires_grad for p in core.parameters()),
        "bridge_frozen": not any(p.requires_grad for p in bridge.parameters()),
        "core_sha256_at_phases": [initial_core, core_after_bridge, final_core],
        "bridge_sha256_before_after_consolidation": [receipt["tensor_sha256"], final_bridge],
        "seed_artifacts": seed_refs, "memories": proofs, "acl_denials": denials,
        "confirmed_events": [event_receipt(event) for event in
                             (scenario.acquisition_a, scenario.acquisition_b, scenario.update_b)],
        "a_unchanged_after_b_update": state_matches(bank_a, a_state)
                                     and persisted_a == proofs["A_v1"]["manifest"],
        "b_v1_unchanged_after_b_update": persisted_b == b_v1,
        "archive_replay_training_only": True,
    })
