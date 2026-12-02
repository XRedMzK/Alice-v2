"""Bounded inference on the frozen Qwen3-4B-Instruct-2507 already resident in the Reader."""
from __future__ import annotations

from contextlib import nullcontext

import torch
from transformers import GenerationConfig

from alice.runtime.m9_neural import _device_slot


READER_RECEIPT = "05d42ce6bc2a24cb544ed8891dd6809bcc4629be60711eddc9f1de2ec8635755"
MAX_INPUT_TOKENS = 2048
MAX_OUTPUT_TOKENS = 128


class ObservationDevice:
    def __init__(self, encoder):
        if encoder.receipt_sha256 != READER_RECEIPT:
            raise ValueError("Unrecognized frozen observation encoder")
        self.model = encoder.model
        self.tokenizer = encoder.tokenizer
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise ValueError("Observation inference requires frozen evaluation weights")
        self.device = next(self.model.parameters()).device
        choices = [self.tokenizer.encode(word, add_special_tokens=False) for word in ("да", "нет")]
        if choices != [[39490], [125778]]:
            raise ValueError("Unexpected tokenizer encoding for the binary observation decision")
        self.choices = [ids[0] for ids in choices]

    @classmethod
    def from_runtime(cls, runtime):
        return cls(runtime.bridge.reader.encoder)

    @classmethod
    def from_cpu(cls):
        from experiments.m7_4.workspace.alice.memory.m74_reader import QuestionEncoder

        with torch.device("cpu"):
            encoder = QuestionEncoder(expected=READER_RECEIPT)
        return cls(encoder)

    def _lease(self):
        return _device_slot() if self.device.type == "cuda" else nullcontext()

    def _inputs(self, system, user):
        turns = []
        for role, text in (("system", system), ("user", user)):
            if not isinstance(text, str) or not text.strip() or len(text.encode()) > 16384:
                raise ValueError("Semantic inference requires bounded nonempty role messages")
            if any(marker in text for marker in self.tokenizer.all_special_tokens):
                raise ValueError("Semantic role content contains a control token")
            turns.append({"role": role, "content": text})
        frame = self.tokenizer.apply_chat_template(turns, add_generation_prompt=True, tokenize=False,
                                                    enable_thinking=False)
        inputs = self.tokenizer(frame, add_special_tokens=False, return_tensors="pt",
                                return_attention_mask=True)
        if inputs["input_ids"].shape[1] > MAX_INPUT_TOKENS:
            raise ValueError("Observation prompt exceeds the tokenizer budget")
        return inputs.to(self.device)

    @torch.inference_mode()
    def generate(self, system, user, *, max_new_tokens=64):
        """Return an unedited completed generation. A truncated/control-token result abstains."""
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= MAX_OUTPUT_TOKENS:
            raise ValueError("Invalid observation generation budget")
        with self._lease():
            inputs = self._inputs(system, user)
            cfg = self.model.generation_config
            config = GenerationConfig(do_sample=False, num_beams=1, use_cache=True,
                                      max_new_tokens=max_new_tokens, eos_token_id=cfg.eos_token_id,
                                      pad_token_id=cfg.pad_token_id, bos_token_id=cfg.bos_token_id,
                                      disable_compile=True)
            ids = self.model.generate(**inputs, generation_config=config)[0, inputs["input_ids"].shape[1]:].tolist()
        stops = config.eos_token_id if isinstance(config.eos_token_id, list) else [config.eos_token_id]
        if not ids or ids[-1] not in stops or any(i in self.tokenizer.all_special_ids for i in ids[:-1]):
            return ""
        return self.tokenizer.decode(ids[:-1], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    @torch.inference_mode()
    def yes_no(self, system, user):
        """Next-token raw logits in fixed order: lowercase 'да', lowercase 'нет'."""
        with self._lease():
            inputs = self._inputs(system, user)
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits
            yes, no = logits[0, -1, self.choices].float().tolist()
        return yes, no

    @torch.inference_mode()
    def option_scores(self, pairs, options):
        """Raw next-token logits. Each row has its own role frame and attention mask."""
        if not isinstance(pairs, (tuple, list)) or not 1 <= len(pairs) <= 2:
            raise ValueError("Expected one or two independent observation prompts")
        if not isinstance(options, (tuple, list)) or not 2 <= len(options) <= 8:
            raise ValueError("Expected two to eight distinct single-token options")
        ids = []
        for option in options:
            if not isinstance(option, str) or not 1 <= len(option.encode()) <= 64:
                raise ValueError("An option must be a bounded string")
            encoded = self.tokenizer.encode(option, add_special_tokens=False)
            if (len(encoded) != 1 or encoded[0] in self.tokenizer.all_special_ids
                    or encoded[0] in ids):
                raise ValueError("Choices must be distinct ordinary single tokens")
            ids.append(encoded[0])

        with self._lease():
            sequences = []
            for pair in pairs:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError("Expected separate system and user messages")
                sequences.append(self._inputs(*pair)["input_ids"][0])
            pad = torch.nn.utils.rnn.pad_sequence
            input_ids = pad(sequences, batch_first=True, padding_side="left",
                            padding_value=self.tokenizer.pad_token_id)
            masks = pad([torch.ones_like(s) for s in sequences], batch_first=True, padding_side="left")
            positions = (masks.cumsum(1) - 1).clamp_min(0)
            logits = self.model(input_ids=input_ids, attention_mask=masks, position_ids=positions,
                                use_cache=False, logits_to_keep=1).logits
            return logits[:, -1, ids].float().tolist()
