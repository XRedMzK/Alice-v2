"""Reproduce the public fast-memory writer development panel."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import torch
from torch.nn import functional as F

from alice.memory.m8_neural import bind_fast, event_ids
from training.checkpoint import write_json
from training.m8_runtime import VALIDATION_QUESTIONS, load_runtime


VALUES = (
    "пироги", "бирюзовый перекрёсток", "римская фреска", "вологодские кружева", "Шишкин лес",
    "Петровский", "горы и море", "A2-B3", "гороховый кисель", "шоколадный мусс", "гжельский фарфор",
    "ЗЗ-393", "мороженое", "вишнёвый крамбл", "колокольный звон", "Чебоксары", "Пелагея",
    "брусничный кисель", "ярко-малиновый", "вышивка крестиком", "Гречишный мёд",
)


@torch.no_grad()
def one_step(runtime, value, gain):
    core, codec = runtime.core, runtime.bridge.codec
    idx = event_ids(core, value, runtime.config["max_event_tokens"])
    cues = codec.teacher_addresses(core.model.model.embed_tokens(idx))
    directions = F.normalize(core.model.lm_head.weight[idx].float(), dim=-1)
    return bind_fast(cues, directions * gain, "fact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7201)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh panel output directory")
    args.out.mkdir(parents=True)
    rt = load_runtime(args.seed)
    question = VALIDATION_QUESTIONS["fact"]
    for gain in (80, 128, 256, 512, 1024, 2048, None):
        rows = []
        for value in VALUES:
            start = perf_counter()
            fast = (rt.encode_fast("На твоём жетоне написано слово " + value)
                    if gain is None else one_step(rt, value, gain))
            elapsed_ms = 1000 * (perf_counter() - start)
            row = rt.generate(None, fast, question)
            expected = rt.core.tokenizer.encode(value, add_special_tokens=False) + [rt.core.tokenizer.eos_token_id]
            rows.append({"prompt": question, "target": value, "expected_ids": expected, "write_ms": elapsed_ms, **row})
        label = "bounded10" if gain is None else str(gain)
        write_json(args.out / f"fast-{label}.json", rows)


if __name__ == "__main__":
    main()
