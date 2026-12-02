"""Cold M7.2 generation. Only the authorized weight tensors enter the reader."""

from __future__ import annotations

import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers import GenerationConfig

from alice.memory.m72_codec import DOMAINS, EventCodec, EventStream
from training.m70_runtime import open_core


SYSTEM = "Ты Алиса. Отвечай на русском. На вопросы о своих воспоминаниях отвечай кратко. Перечисляй события в порядке времени."
DECODE = dict(do_sample=False, num_beams=1, use_cache=True, max_new_tokens=64,
              eos_token_id=[151645, 151643], pad_token_id=151643, bos_token_id=151643,
              disable_compile=True)


class PersonalBridge(nn.Module):
    def __init__(self, codec, reader):
        super().__init__()
        self.codec = codec
        self.reader = reader


class Runtime:
    def __init__(self, core, codec, reader, config):
        self.core = core
        self.bridge = PersonalBridge(codec, reader).eval().requires_grad_(False)
        self.config = config
        self.system_prompt = config["system_prompt"]

    def empty(self):
        return self.bridge.codec.empty()

    def acquire(self, state, events):
        # The offline write API consumes a typed, confirmed atomic observation.
        # Neither the prompt reader nor cold generation imports the writer.
        from training.m72_write import decode_observation, fit_event
        data = {key: [old.detach().cpu()] for key, old in state.items()}
        for event in events:
            domain, value = decode_observation(event.text)
            with self.core._execution_lock:
                weights, boundary = fit_event(self.core, self.bridge.codec, self.config, value)
            data["weights"].append(weights.cpu().unsqueeze(0))
            data["boundary"].append(boundary.cpu().unsqueeze(0))
            data["domains"].append(torch.tensor([DOMAINS.index(domain)]))
        return {key: torch.cat(values) for key, values in data.items()}

    @torch.no_grad()
    def generate(self, state, prompt):
        encoded = self.core.encode(self.system_prompt, prompt)
        domain, op = None, "ordinary"
        slots = []
        with self.core._execution_lock, ExitStack() as hooks:
            if state is not None and state["domains"].numel():
                domain, op = self.bridge.reader.classify(self.core, prompt)
                slots = self.bridge.codec.select(state, domain, op)
            if slots:
                stream = EventStream(self.bridge.codec, state, slots)
                def observe(_module, _args, embedded):
                    # Cached HF greedy decoding supplies the actual most recent token.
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
        new_ids = out[0, encoded["input_ids"].shape[1]:].tolist()
        return {"input_ids": encoded["input_ids"][0].tolist(), "generated_ids": new_ids,
                "text": self.core.tokenizer.decode(new_ids, skip_special_tokens=True),
                "raw_text": self.core.tokenizer.decode(new_ids, skip_special_tokens=False),
                "domain": domain, "operation": op, "selected_slots": slots}


def load_runtime(bridge_dir: Path, model: Path):
    from alice.memory.m72_reader import QueryReader
    config = json.loads((bridge_dir / "config.json").read_text())
    core = open_core(model)
    codec = EventCodec(core.hidden_size, config["width"], config["rank"], config["seed"])
    codec.load_state_dict(load_file(bridge_dir / "bridge.safetensors"), strict=True)
    reader = QueryReader.load(bridge_dir / "reader.safetensors", device=core.device)
    return Runtime(core, codec.to(core.device), reader, config)
