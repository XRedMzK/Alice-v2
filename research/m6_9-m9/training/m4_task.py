"""Small synthetic association episodes, with independent write/read records.

No oracle is used by the runtime reader. Values are present only in confirmed
writes, offline training targets, and the evaluator after generation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from training.text_task import encode_prompt

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "models/alice-m32-reverse-v1"
TOKENIZER = ROOT / "models/m3_tokenizer/tokenizer.json"
VALUE_SPLITS = {
    "train": [f"{i:04b}" for i in range(16) if i not in (3, 5, 10, 12)],
    "validation": ["0011", "0101"],
    "test": ["1010", "1100"],
}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prompt(bits, *, variant=False):
    separator = "  " if variant else " "
    return "TASK: RECALL\nINPUT: " + separator.join(bits) + "\nANSWER:"


def prepare_records(seed=4101):
    rng = random.Random(seed)
    keys, result = set(), []
    for split, owners in (("train", 32), ("validation", 4), ("test", 4)):
        values = VALUE_SPLITS[split]
        for owner in range(owners):
            for index in range(8):
                while True:
                    bits = f"{rng.randrange(2**16):016b}"
                    if bits not in keys:
                        keys.add(bits)
                        break
                value = values[(index + owner) % len(values)]
                result.append({"id": f"m4-{split}-{owner:02d}-{index:02d}", "split": split,
                               "owner": f"synthetic-{split}-{owner:02d}", "key": bits,
                               "value": value, "answer": " ".join(value),
                               "prompt": prompt(bits), "variant_prompt": prompt(bits, variant=True),
                               "source": "deterministic synthetic verified event"})
    assert len({r["key"] for r in result}) == len(result)
    assert not set(VALUE_SPLITS["train"]) & (set(VALUE_SPLITS["validation"]) | set(VALUE_SPLITS["test"]))
    return result


@torch.no_grad()
def anchors(core, tokenizer, prompts, *, batch_size=8):
    """Extract h4 before any insertion, stopping at that existing hook.

    Same serialized prompt and BF16 forward as runtime. No answer continuation
    is attached, and only prefix lengths select anchors, never target lengths.
    """
    class Captured(Exception):
        pass

    previous = core.bridge_reader
    device = next(core.parameters()).device
    output = []
    try:
        for start in range(0, len(prompts), batch_size):
            encoded = [encode_prompt(tokenizer, text) for text in prompts[start:start + batch_size]]
            lengths = torch.tensor([len(ids) for ids in encoded], device=device)
            ids = torch.full((len(encoded), int(lengths.max())), tokenizer.pad_token_id,
                             device=device, dtype=torch.long)
            for index, values in enumerate(encoded):
                ids[index, :len(values)] = torch.tensor(values, device=device)
            captured = []

            def capture(layer, hidden):
                if layer != 4:
                    raise ValueError("Canonical semantic anchor must be the first accepted hook")
                captured.append(hidden[torch.arange(hidden.shape[0], device=device), lengths - 1].detach().float().clone())
                raise Captured

            core.set_bridge_reader(capture)
            try:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    core(ids, logits_to_keep=1)
            except Captured:
                pass
            if len(captured) != 1:
                raise ValueError("Canonical anchor was not captured")
            output.append(captured[0].cpu())
    finally:
        core.set_bridge_reader(previous)
    return torch.cat(output)


def semantic_vectors(semantic, hidden, *, kind):
    method = semantic.encode_key if kind == "key" else semantic.encode_value
    # Read and write use the same explicit FP32 projection regardless of outer
    # autocast. The encoder coefficients remain a frozen, hashed ABI.
    with torch.autocast(hidden.device.type, enabled=False):
        return F.normalize(method(hidden.float()).float(), dim=-1)


def state_hash(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
