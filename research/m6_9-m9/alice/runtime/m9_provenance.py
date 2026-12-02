"""Independent speech-act veto for the five M9 intake fields, evaluated on CPU."""
from functools import lru_cache
import hashlib
import json
import re
from pathlib import Path

from safetensors.torch import load_file
import torch


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/m9/provenance-v1"
BINDING_CONFIG = ROOT / "configs/m9/provenance-binding-v1"
BINDING_RELEASE_SHA256 = "fbe4574e6e980cb1bf52272ba0ce676061b9440800cb15432b99aa06d1148035"
BASE = ROOT / "models/m9-provenance/base"
RELEASE_SHA256 = "490381107c8f11ff268b41140093e9bf7d765090d8c6e152e78f62bb24449ee0"
FRAMES = {
    "preference": "Твой любимый десерт — «{}».",
    "name": "Имя твоего кота — «{}».",
    "color": "Цвет твоего значка — «{}».",
    "place": "Твой город проживания — «{}».",
    "fact": "На твоём жетоне написано «{}».",
}


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def release():
    payload = (CONFIG / "release.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != RELEASE_SHA256:
        raise ValueError("Incompatible M9 speech-act release")
    return json.loads(payload)


class Encoder:
    def __init__(self, folder):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            folder, local_files_only=True, dtype=torch.float32
        ).cpu().eval().requires_grad_(False)

    @torch.inference_mode()
    def features(self, rows, *, binding=False):
        texts = [row["text"] for row in rows]
        claims = [FRAMES[row["domain"]].format(row["value"]) for row in rows]
        inputs = self.tokenizer(texts, claims, add_special_tokens=True, padding=True,
                                truncation=False, return_offsets_mapping=binding, return_tensors="pt")
        offsets = inputs.pop("offset_mapping", None)
        if inputs["input_ids"].shape[1] > 512:
            raise ValueError("Utterance exceeds the speech-act encoder budget")
        result = self.model(**inputs, output_hidden_states=True)
        # DeBERTa lacks token-type embeddings. Only the actual premise tokens
        # contribute to the mean, excluding separators, padding and the claim.
        premise = torch.tensor([[seq == 0 for seq in inputs.sequence_ids(i)] for i in range(len(rows))])
        mask = premise.unsqueeze(-1).float()
        counts = mask.sum(1).clamp_min(1)
        value_mask = None
        if binding:
            masks = []
            for index, row in enumerate(rows):
                span = row.get("span", row["value"])
                bounds = [match.span() for match in re.finditer(re.escape(span), row["text"], re.I)]
                seqs = inputs.sequence_ids(index)
                tokens = offsets[index].tolist()
                masks.append([seq == 0 and any(lo < end and start < hi for lo, hi in bounds)
                              for seq, (start, end) in zip(seqs, tokens, strict=True)])
            value_mask = torch.tensor(masks).unsqueeze(-1).float()
            if (value_mask.sum(1) == 0).any():
                raise ValueError("Candidate has no source tokens")
        features = []
        for layer in (-1, -4, -8):
            hidden = result.hidden_states[layer]
            features.extend((hidden[:, 0], (hidden * mask).sum(1) / counts))
            if value_mask is not None:
                features.append((hidden * value_mask).sum(1) / value_mask.sum(1))
        normalized = [torch.nn.functional.normalize(item, dim=-1) for item in features]
        return torch.cat([*normalized, result.logits * .02], dim=1)


class Verifier:
    def __init__(self, encoder, state, threshold, *, secondary=None):
        self.encoder = encoder
        self.weight = state["weight"]
        self.bias = state["bias"]
        self.threshold = threshold
        self.secondary = secondary

    def accepts(self, text, domain, source_span, normalized_value):
        if (domain not in FRAMES or not source_span or not normalized_value
                or source_span.casefold() not in text.casefold()):
            return False
        try:
            features = self.encoder.features([{"text": text, "domain": domain, "value": normalized_value}])
        except ValueError:
            return False
        return (features @ self.weight + self.bias).item() >= self.threshold


    def accepts_secondary(self, text, domain, source_span, normalized_value):
        if (self.secondary is None or domain not in FRAMES or not source_span or not normalized_value
                or source_span.casefold() not in text.casefold()):
            return False
        try:
            rows = [{"text": text, "domain": domain, "span": source_span, "value": normalized_value}]
            features = self.encoder.features(rows, binding=True)
        except ValueError:
            return False
        state, threshold = self.secondary
        return (features @ state["weight"] + state["bias"]).item() >= threshold


@lru_cache(maxsize=1)
def get_verifier():
    manifest = release()
    if digest(CONFIG / "head.safetensors") != manifest["head_sha256"]:
        raise ValueError("Incompatible M9 speech-act head")
    for name, expected in manifest["base"]["files"].items():
        if digest(BASE / name) != expected:
            raise ValueError(f"Incompatible M9 speech-act encoder file: {name}")
    secondary_payload = (BINDING_CONFIG / "release.json").read_bytes()
    if hashlib.sha256(secondary_payload).hexdigest() != BINDING_RELEASE_SHA256:
        raise ValueError("Incompatible M9 source-binding release")
    secondary = json.loads(secondary_payload)
    checkpoint = BINDING_CONFIG / "head.safetensors"
    if secondary["primary_manifest_sha256"] != RELEASE_SHA256 or digest(checkpoint) != secondary["head_sha256"]:
        raise ValueError("Incompatible M9 source-binding weights")
    return Verifier(Encoder(BASE), load_file(str(CONFIG / "head.safetensors")), manifest["threshold"],
                    secondary=(load_file(str(checkpoint)), secondary["threshold"]))
