"""M3.2 objective scoring with unmodified Native B1 generation.

Only whitespace is normalized for exact answers. The oracle is evaluated after
the model has emitted output; it never determines emitted IDs, EOS, or length.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import torch

from alice.native.generation import generate
from training.text_task import encode_prompt


def oracle_bits(record):
    bits = record.get("input_bits")
    if not isinstance(bits, str) or not bits or set(bits) - {"0", "1"}:
        raise ValueError("M3.2 input_bits must be a nonempty binary string")
    task = record.get("task")
    if not isinstance(task, str):
        raise ValueError("M3.2 task must name COPY, NOT or REVERSE")
    task = task.upper()
    if task == "COPY":
        return bits
    if task == "NOT":
        return bits.translate(str.maketrans("01", "10"))
    if task == "REVERSE":
        return bits[::-1]
    raise ValueError("M3.2 task must name COPY, NOT or REVERSE")


def score_output(record, prediction):
    """Score actual text without extracting labels or repairing bit sequences."""
    gold_bits = oracle_bits(record)
    gold_text = " ".join(gold_bits)
    # Validate any saved answer only after generation in evaluate_records().
    if "answer" in record and record["answer"] != gold_text:
        raise ValueError("Saved M3.2 answer differs from independent oracle")
    text = prediction.get("text")
    if not isinstance(text, str):
        raise ValueError("M3.2 prediction text must be a string")
    tokens = text.split()
    normalized = " ".join(tokens)
    symbols = "".join(tokens)  # Whitespace only; prose and punctuation count as errors.
    binary_only = bool(symbols) and not set(symbols) - {"0", "1"}
    spaced_bits = bool(tokens) and all(token in ("0", "1") for token in tokens)
    character_correct = sum(actual == expected for actual, expected in zip(symbols, gold_bits))
    character_total = max(len(symbols), len(gold_bits))
    row = {"id": record["id"], "split": record.get("split", "evaluation"),
           "task": record["task"].upper(), "input_bits": record["input_bits"],
           "length": len(record["input_bits"]), "gold": gold_text,
           **prediction, "normalized_answer": normalized,
           "exact_answer": normalized == gold_text,
           "correct_length": binary_only and len(symbols) == len(gold_bits),
           "valid_spaced_format": spaced_bits, "predicted_length": len(symbols),
           "character_correct": character_correct, "character_total": character_total,
           "character_accuracy": character_correct / character_total,
           "empty_answer": not symbols, "generated_tokens": len(prediction.get("token_ids", []))}
    for key in ("length_regime", "distribution", "orbit_id", "language", "wording", "prompt",
                "independent_test", "purpose", "stage", "source_index"):
        if key in record:
            row[key] = record[key]
    return row


def summarize(rows):
    if not rows:
        raise ValueError("Cannot summarize an empty M3.2 evaluation")
    count = len(rows)
    return {"count": count,
            "exact_correct": sum(bool(row["exact_answer"]) for row in rows),
            "exact_accuracy": sum(bool(row["exact_answer"]) for row in rows) / count,
            "length_correct": sum(bool(row["correct_length"]) for row in rows),
            "length_accuracy": sum(bool(row["correct_length"]) for row in rows) / count,
            "character_accuracy": sum(row["character_correct"] for row in rows) / sum(row["character_total"] for row in rows),
            "mean_character_accuracy": sum(row["character_accuracy"] for row in rows) / count,
            "format_accuracy": sum(bool(row["valid_spaced_format"]) for row in rows) / count,
            "empty_fraction": sum(bool(row["empty_answer"]) for row in rows) / count,
            "token_limit_fraction": sum(row.get("stop_reason") == "max_new_tokens" for row in rows) / count,
            "mean_generated_tokens": sum(row["generated_tokens"] for row in rows) / count}


def grouped_metrics(rows):
    result = summarize(rows)
    for key in ("split", "task", "length", "length_regime", "distribution", "language", "wording"):
        values = sorted({str(row[key]) for row in rows if key in row})
        if values:
            result["by_" + key] = {value: summarize([row for row in rows if str(row.get(key)) == value])
                                    for value in values}
    return result


def prediction_hash(rows):
    values = [(row["id"], row["token_ids"], row["stop_reason"]) for row in rows]
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_evaluation_records(manifest_path, splits=("validation",)):
    """Open only requested evaluation splits; never scan unrelated train/test files."""
    path = Path(manifest_path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or manifest.get("schema_version") != 1
            or manifest.get("kind") != "alice_online_sft" or not isinstance(manifest.get("splits"), dict)):
        raise ValueError("M3.2 evaluation requires a split manifest")
    if not splits or len(splits) != len(set(splits)) or "train" in splits:
        raise ValueError("Select unique dev/test splits, never online training")
    records, identifiers = [], set()
    for split in splits:
        entry = manifest["splits"][split]
        source = (path.parent / entry["path"]).resolve()
        if not source.is_relative_to(path.parent) or file_hash(source) != entry["sha256"]:
            raise ValueError("M3.2 frozen evaluation split digest/path mismatch")
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
        if entry.get("count", entry.get("examples", len(rows))) != len(rows):
            raise ValueError("M3.2 frozen split count differs")
        for row in rows:
            if row.get("split") != split or row.get("id") in identifiers:
                raise ValueError("M3.2 split labels or IDs are inconsistent")
            identifiers.add(row["id"])
            records.append(row)
    if not records:
        raise ValueError("M3.2 selected evaluation is empty")
    return manifest, records


def evaluate_records(model, tokenizer, records, *, max_new_tokens=48, check_budget=None,
                     on_prediction=None, time_limit_s=60):
    """Evaluate exact B1 CLI generation; gold targets never enter generate()."""
    if not records or len({row["id"] for row in records}) != len(records):
        raise ValueError("M3.2 evaluation needs nonempty unique records")
    if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 256:
        raise ValueError("M3.2 generation token bound must be 1..256")
    device = next(model.parameters()).device
    rows = []
    for record in records:
        prefix = encode_prompt(tokenizer, record["prompt"])
        started = time.perf_counter()
        result = generate(model, torch.tensor([prefix], dtype=torch.long, device=device), max_new_tokens,
                          valid_token_ids=[tokenizer.eos_token_id, tokenizer.stop_token_id,
                                           *range(7, tokenizer.vocab_size)],
                          eos_token_ids=(tokenizer.eos_token_id,), stop_token_ids=(tokenizer.stop_token_id,),
                          cancelled=check_budget, time_limit_s=time_limit_s)
        prediction = {"text": tokenizer.decode([token for token in result.token_ids if token >= 7]),
                      "token_ids": result.token_ids, "stop_reason": result.stop_reason,
                      "generation_wall_s": time.perf_counter() - started}
        # The independent oracle and saved answer are first consulted here.
        row = score_output(record, prediction)
        rows.append(row)
        if on_prediction is not None:
            on_prediction(row)
    return {"metrics": grouped_metrics(rows), "predictions": rows, "prediction_sha256": prediction_hash(rows)}
