"""M8 acquisition and blind mixed-bank reads using the pinned M7.4 Core, Bridge and Reader."""
from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import GenerationConfig

from alice.memory.m72_codec import DOMAINS, EventCodec
from alice.memory import m8_neural
from scripts.m74_memory import ROOT, RUN, WORKSPACE, check_components, sha
from training.m70_runtime import open_core

# This package holds the qualified writer and large Reader. Some similarly
# named modules at repository root pre-date qualification.
from experiments.m7_4.workspace.alice.memory.m74_reader import LargeQuestionReader
from experiments.m7_4.workspace.training.m72_runtime import Runtime as QualifiedRuntime
from experiments.m7_4.workspace.training.m72_write import decode_observation, fit_event


VALIDATION_QUESTIONS = {
    "preference": "Что ты любишь сейчас?",
    "name": "Как зовут твою кошку?",
    "color": "Какого цвета твой значок?",
    "place": "В каком городе ты живёшь?",
    "fact": "Что написано на твоём жетоне?",
}


class LifecycleRuntime:
    def __init__(self, core, codec, reader, config):
        self._qualified = QualifiedRuntime(core, codec, reader, config)
        self.core = self._qualified.core
        self.bridge = self._qualified.bridge
        self.config = self._qualified.config
        self.system_prompt = self._qualified.system_prompt

    def empty_fast(self):
        return m8_neural.empty_fast(self.bridge.codec, self.core.hidden_size)

    def empty_mem(self):
        return self.bridge.codec.empty()

    def encode_fast(self, text):
        domain, value = decode_observation(text)
        with self.core._execution_lock:
            return m8_neural.encode_fast(self.core, self.bridge.codec, self.config, domain, value)

    def consolidate(self, mem, texts):
        """Offline fit of new compressed matrices through the actual frozen Core."""
        rows = {k: [v.detach().cpu()] for k, v in mem.items()}
        for text in texts:
            domain, value = decode_observation(text)
            with self.core._execution_lock:
                w, b = fit_event(self.core, self.bridge.codec, self.config, value)
            rows["weights"].append(w[None].cpu())
            rows["boundary"].append(b[None].cpu())
            rows["domains"].append(torch.tensor([DOMAINS.index(domain)]))
        return {k: torch.cat(values) for k, values in rows.items()}

    @torch.no_grad()
    def generate(self, mem, fast, question):
        """The only inputs to recall are the authorized banks and a clean question."""
        if fast is None or not fast["domains"].numel():
            return self._qualified.generate(mem, question)
        mem = self.empty_mem() if mem is None else mem
        domains = torch.cat([mem["domains"], fast["domains"]])
        encoded = self.core.encode(self.system_prompt, question)
        with self.core._execution_lock, ExitStack() as hooks:
            domain, op = self.bridge.reader.classify(self.core, question)
            slots = self.bridge.codec.select({"domains": domains}, domain, op)
            if slots:
                stream = m8_neural.MixedEventStream(self.bridge.codec, mem, fast, slots)
                def observe(_module, _args, embedded):
                    if embedded.shape[1] == 1:
                        stream.observe(embedded[0, -1])

                def read(_module, _args, hidden):
                    changed = hidden.clone()
                    changed[:, -1] += stream.delta().to(hidden.dtype)
                    return changed

                base = self.core.model.model
                hooks.callback(base.embed_tokens.register_forward_hook(observe).remove)
                hooks.callback(base.layers[self.config["layer"]].register_forward_hook(read).remove)
            out = self.core.model.generate(**encoded, generation_config=GenerationConfig(**self.config["generation"]))
        ids = out[0, encoded["input_ids"].shape[1]:].tolist()
        return {"input_ids": encoded["input_ids"][0].tolist(), "generated_ids": ids,
                "text": self.core.tokenizer.decode(ids, skip_special_tokens=True),
                "raw_text": self.core.tokenizer.decode(ids, skip_special_tokens=False),
                "domain": domain, "operation": op, "selected_slots": slots}

    def validate(self, mem, chronological_observations):
        """Read every new candidate event at its acquisition horizon before publication."""
        if len(mem["domains"]) != len(chronological_observations) or not chronological_observations:
            return {"passed": False, "reason": "candidate event count", "reads": []}
        reads = []
        for n, text in enumerate(chronological_observations, start=1):
            domain, value = decode_observation(text)
            question = VALIDATION_QUESTIONS[domain]
            prefix = {k: v[:n] for k, v in mem.items()}
            row = self.generate(prefix, None, question)
            ids = self.core.tokenizer.encode(value, add_special_tokens=False) + [self.core.tokenizer.eos_token_id]
            reads.append({"event": n, "question": question, "expected_ids": ids, **row,
                          "passed": row["generated_ids"] == ids and row["domain"] == domain
                          and row["operation"] == "current" and row["selected_slots"] == [n - 1]})
        return {"passed": all(r["passed"] for r in reads), "reads": reads}

    def signatures(self):
        from experiments.m7_4.workspace.scripts.m72_eval import runtime_signatures
        return runtime_signatures(self)


def load_runtime(seed: int):
    if seed not in (7201, 7202, 7203):
        raise ValueError("M8 requires a promoted M7.4 Bridge")
    bridges = RUN / "candidates"
    folder = bridges / f"seed-{seed}"
    check_components(bridges, seed)
    receipt = RUN / "final/candidate.json"
    if sha(receipt) != "dd0be9bbd88588a0e6857967788d30d2ad5d7d406503a25eda461cb55f8a5cf7":
        raise ValueError("Unrecognized M7.4 promotion receipt")
    files = json.loads((RUN / "final/candidate-files.json").read_bytes())["sources"]
    registered = json.loads(receipt.read_bytes())
    canonical = json.dumps(files, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != registered["source_sha256"]:
        raise ValueError("Corrupt M7.4 source registration")
    sources = {
        "alice/memory/m72_codec.py": ROOT,
        "alice/core/qwen.py": ROOT,
        "training/m70_runtime.py": ROOT,
        "alice/memory/m74_reader.py": WORKSPACE,
        "training/m72_runtime.py": WORKSPACE,
        "training/m72_write.py": WORKSPACE,
    }
    if any(sha(base / name) != files[name] for name, base in sources.items()):
        raise ValueError("Core, Reader, Bridge or writer differs from promoted M7.4 code")
    config = json.loads((folder / "config.json").read_bytes())
    core = open_core(ROOT / "models/m7-qwen3-0.6b")
    codec = EventCodec(core.hidden_size, config["width"], config["rank"], seed)
    codec.load_state_dict(load_file(folder / "bridge.safetensors"), strict=True)
    reader = LargeQuestionReader.load(folder / "reader.safetensors", device=core.device)
    rt = LifecycleRuntime(core, codec.to(core.device), reader, config)
    manifest = {"core": core.checkpoint_manifest, "candidate": sha(receipt),
                "schema": m8_neural.FAST_SCHEMA, "seed": seed,
                "implementation": [sha(Path(__file__)), sha(Path(m8_neural.__file__)),
                                   sha(ROOT / "alice/memory/m72_reader.py")]}
    rt.abi = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return rt
