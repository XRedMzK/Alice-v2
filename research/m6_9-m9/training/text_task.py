"""Manifest-bound, response-masked text SFT through the existing Native Core.

Only train and validation files are opened. Test entries may be recorded in the
manifest for the independent evaluator, but their examples never enter this task.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from alice.contracts import Message, Role
from alice.native.tokenizer import NativeTokenizer
from alice.runtime.session import LocalSession
from alice.workspace.context import ContextManager


TEXT_DATA_DEFAULTS = {
    "manifest_path": None,
    "tokenizer_path": None,
    "tokenizer_manifest_path": None,
    "response_mode": "answer_only",
    "manifest_sha256": None,
    "tokenizer_sha256": None,
    "tokenizer_manifest_sha256": None,
    "serialization_source_sha256": None,
    "split_counts": None,
}


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _path(value, name):
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"text_data.{name} must be a nonempty local file path")
    path = Path(value).resolve()
    if not path.is_file():
        raise ValueError(f"text_data.{name} does not name a file: {path}")
    return path


def _read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1
            or manifest.get("kind") != "alice_text_sft"):
        raise ValueError("Unsupported text SFT manifest schema/kind")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or not {"train", "validation"} <= splits.keys():
        raise ValueError("Text SFT manifest needs train and validation splits")
    return manifest


def _split_path(manifest_path, entry):
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str) or not isinstance(entry.get("sha256"), str):
        raise ValueError("Text SFT split must have path and sha256")
    path = Path(entry["path"])
    path = path.resolve() if path.is_absolute() else (manifest_path.parent / path).resolve()
    if not path.is_file() or _digest(path) != entry["sha256"]:
        raise ValueError("Text SFT split file digest mismatch")
    return path


def load_records(manifest_path):
    """Read exactly train/validation with integrity and split/ID checks."""
    manifest_path = Path(manifest_path)
    manifest = _read_manifest(manifest_path)
    output, seen_ids, prompts = {}, set(), {}
    for split in ("train", "validation"):
        path = _split_path(manifest_path, manifest["splits"][split])
        records = []
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Text SFT {split}:{number} is not an object")
                if record.get("split") != split:
                    raise ValueError(f"Text SFT record split mismatch at {split}:{number}")
                for key in ("id", "prompt", "answer"):
                    if not isinstance(record.get(key), str) or not record[key].strip():
                        raise ValueError(f"Text SFT record needs nonempty {key}")
                if record["id"] in seen_ids:
                    raise ValueError("Duplicate SFT example ID across train/validation")
                if "explanation" in record and not isinstance(record["explanation"], str):
                    raise ValueError("Text SFT explanation must be text")
                previous_split = prompts.get(record["prompt"])
                if previous_split is not None and previous_split != split:
                    raise ValueError("Identical prompt appears in both train and validation")
                prompts[record["prompt"]] = split
                seen_ids.add(record["id"])
                records.append(record)
        if not records:
            raise ValueError(f"Text SFT {split} split is empty")
        if manifest["splits"][split].get("examples", len(records)) != len(records):
            raise ValueError("Text SFT declared example count differs from file")
        output[split] = records
    return output


def bind_config(value, native_vocabulary):
    """Freeze actual data/tokenizer/serialization identity before training starts."""
    if not isinstance(value, dict) or set(value) - set(TEXT_DATA_DEFAULTS):
        raise ValueError("Unknown text_data configuration fields")
    bound = {**TEXT_DATA_DEFAULTS, **value}
    if bound["response_mode"] not in ("answer_only", "explanation_answer"):
        raise ValueError("text_data.response_mode must be answer_only or explanation_answer")
    paths = {}
    for name in ("manifest_path", "tokenizer_path"):
        paths[name] = _path(bound[name], name)
    if bound["tokenizer_manifest_path"] is None:
        bound["tokenizer_manifest_path"] = str(paths["tokenizer_path"].with_suffix(".manifest.json"))
    paths["tokenizer_manifest_path"] = _path(bound["tokenizer_manifest_path"], "tokenizer_manifest_path")
    serialization = Path(__file__).resolve().parents[1] / "alice/workspace/context.py"
    for name, source in (("manifest_sha256", paths["manifest_path"]),
                         ("tokenizer_sha256", paths["tokenizer_path"]),
                         ("tokenizer_manifest_sha256", paths["tokenizer_manifest_path"]),
                         ("serialization_source_sha256", serialization)):
        actual = _digest(source)
        if bound[name] is not None and bound[name] != actual:
            raise ValueError(f"Text SFT bound {name} mismatch")
        bound[name] = actual
    manifest = _read_manifest(paths["manifest_path"])
    if manifest.get("tokenizer_sha256") != bound["tokenizer_sha256"]:
        raise ValueError("Text SFT manifest tokenizer digest differs from selected tokenizer")
    tokenizer_manifest = json.loads(paths["tokenizer_manifest_path"].read_text(encoding="utf-8"))
    if tokenizer_manifest.get("tokenizer_sha256") != bound["tokenizer_sha256"]:
        raise ValueError("Text SFT tokenizer manifest digest mismatch")
    vocabulary = tokenizer_manifest.get("actual_vocab_size")
    if type(vocabulary) is not int or not 7 < vocabulary <= native_vocabulary:
        raise ValueError("Text SFT tokenizer vocabulary exceeds Native Core vocabulary")
    records = load_records(paths["manifest_path"])
    counts = {split: len(rows) for split, rows in records.items()}
    if bound["split_counts"] is not None and bound["split_counts"] != counts:
        raise ValueError("Text SFT bound split counts changed")
    bound["split_counts"] = counts
    for name, path in paths.items():
        bound[name] = str(path)
    return bound


def serialize_prompt(prompt):
    """Use the exact single-user prefix emitted by the current CLI ContextManager."""
    session = LocalSession.create()
    message = Message("text-sft", Role.USER, session.principal_id, prompt, session.session_id, step_id=1)
    context = ContextManager(None, session, token_limit=2048, generation_reserve=1)
    return context.serialize(messages=[message], inner=[])


def encode_prompt(tokenizer, prompt):
    return tokenizer.encode_user_text(serialize_prompt(prompt))


def format_response(record, response_mode):
    if response_mode == "answer_only":
        return record["answer"]
    explanation = record.get("explanation")
    if not isinstance(explanation, str) or not explanation.strip():
        raise ValueError("explanation_answer requires an explanation for every selected example")
    return f"{explanation}\nANSWER: {record['answer']}"


def encode_example(tokenizer, record, sequence_length, response_mode="answer_only"):
    prefix = encode_prompt(tokenizer, record["prompt"])
    response = tokenizer.encode_user_text(format_response(record, response_mode))
    if not prefix or not response:
        raise ValueError("Text SFT example has an empty prefix/response token sequence")
    combined = prefix + response + [tokenizer.eos_token_id]
    if len(combined) - 1 > sequence_length:
        raise ValueError(f"Text SFT example {record['id']} needs {len(combined) - 1} input tokens, limit={sequence_length}; no truncation applied")
    x = combined[:-1]
    labels = combined[1:]
    for position in range(len(prefix) - 1):
        labels[position] = -100
    padding = sequence_length - len(x)
    x += [tokenizer.pad_token_id] * padding
    labels += [-100] * padding
    if sum(value != -100 for value in labels) != len(response) + 1:
        raise ValueError("Text SFT response/EOS mask is inconsistent")
    return torch.tensor(x, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def make_datasets(config):
    data, task = config["text_data"], config["task"]
    # Recheck frozen identities immediately before constructing training tensors.
    if bind_config(data, config["native_model"]["vocab_size"]) != data:
        raise ValueError("Text SFT data identity changed after configuration binding")
    tokenizer = NativeTokenizer(data["tokenizer_path"], data["tokenizer_manifest_path"])
    records = load_records(data["manifest_path"])
    tensors = []
    for split in ("train", "validation"):
        encoded = [encode_example(tokenizer, record, task["sequence_length"], data["response_mode"])
                   for record in records[split]]
        tensors.extend((torch.stack([example[0] for example in encoded]),
                        torch.stack([example[1] for example in encoded])))
    return tuple(tensors)


def supervised_tokens(targets):
    return int(targets.ne(-100).sum().item())


def loss(logits, targets):
    if logits.ndim != 3 or targets.ndim != 2 or logits.shape[:2] != targets.shape:
        raise ValueError("Text SFT expects logits[B,T,V] and shifted labels[B,T]")
    if supervised_tokens(targets) == 0:
        raise ValueError("Text SFT batch contains no supervised response tokens")
    return F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)
