#!/usr/bin/env python3
"""Fixed-reader development stress test of neural event reconstruction and composition."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from safetensors.torch import save_file

from alice.memory.m72_codec import DOMAINS
from alice.memory.m72_storage import file_sha
from training.checkpoint import write_json
from training.m72_runtime import load_runtime
from training.m72_write import fit_event


# Public diagnostic inputs selected independently of the sealed inventory.
# Every group fits in the pinned 64-token output budget including separators and EOS.
GROUPS = (
    ("preference", "ordinary", ("какао", "пломбир", "пастила", "яблочная лепёшка", "шоколадный рулет")),
    ("preference", "multiword", ("сок из айвы", "груша с мёдом", "лимонный чай с мятой", "кофе с корицей", "ягодный мусс")),
    ("color", "multiword", ("мокрый асфальт", "цвет тёплой охры", "лесная зелень", "стальной синий", "светлый индиго")),
    ("place", "multiword", ("Новый Оскол", "Нижний Тагил", "Вышний Волочёк", "Старая Русса", "Горячий Ключ")),
    ("fact", "repeated", ("свет и тень и свет", "шаг за шагом", "тик так тик так", "дом за домом", "эхо эхо эхо")),
    ("fact", "alternation", ("да нет да нет", "тук тук тук", "пять и пять", "чай или чай", "тихо тихо тихо")),
    ("name", "similar", ("Александра", "Александрина", "Александра-Мария", "Алеся", "Александр")),
    ("preference", "revisit", ("сливочный крем", "чай из мяты", "сливочный крем", "чай из мяты", "сливочный крем")),
)

PROMPTS = {"current": "Какое значение записано сейчас?", "previous": "Какой была предыдущая запись?",
           "first": "Что записали в самом начале?", "timeline": "Восстанови всю последовательность по порядку."}


class FixedReader(torch.nn.Module):
    def classify(self, core, question):
        return self.domain, self.operation


def run(args):
    folder = args.root / f"seed-{args.seed}"
    folder.mkdir(parents=True, exist_ok=False)
    bridges = args.bridges / f"seed-{args.seed}"
    rt = load_runtime(bridges, args.model)
    reader = FixedReader()
    rt.bridge.reader = reader
    tok = rt.core.tokenizer
    manifest = {
        "designation": "development only; diagnostic fixed domain and operation",
        "seed": args.seed, "groups": GROUPS, "prompts": PROMPTS, "configuration": rt.config,
        "core_checkpoint": rt.core.checkpoint_manifest,
        "artifacts": {p: file_sha(bridges / p) for p in ("config.json", "bridge.safetensors")},
        "source_sha256": {str(p.relative_to(ROOT)): file_sha(p) for p in (
            Path(__file__).resolve(), ROOT / "alice/memory/m72_codec.py",
            ROOT / "training/m72_write.py", ROOT / "training/m72_runtime.py")},
    }
    write_json(folder / "protocol.json", manifest)
    all_rows = []
    counts = defaultdict(lambda: [0, 0])
    failures = []
    for group_index, (domain, condition, values) in enumerate(GROUPS):
        reader.domain = domain
        bank = rt.empty()
        group_rows = []
        records = []
        for stage, value in enumerate(values, 1):
            trace = []
            value_ids = tok.encode(value, add_special_tokens=False)
            weights, end = fit_event(rt.core, rt.bridge.codec, rt.config, value, trace=trace)
            for key, tensor in (("weights", weights[None]), ("boundary", end[None]),
                                ("domains", torch.tensor([DOMAINS.index(domain)]))):
                bank[key] = torch.cat((bank[key], tensor.detach().cpu()))
            records.append({"stage": stage, "value": value, "ids": value_ids,
                            "repeated_subtoken": len(set(value_ids)) < len(value_ids), "loss_trace": trace})
            ops = ("current", "timeline") if stage == 1 else ("current", "previous", "first", "timeline")
            for operation in ops:
                reader.operation = operation
                expected = {"current": [value], "first": [values[0]], "timeline": values[:stage],
                            "previous": values[max(0, stage - 2):stage - 1]}[operation]
                exp_tokens = sum(len(tok.encode(v, add_special_tokens=False)) for v in expected) + len(expected)
                if exp_tokens > rt.config["generation"]["max_new_tokens"]:
                    raise ValueError(f"Expected completion exceeds output limit: {expected}")
                output = rt.generate(bank, PROMPTS[operation])
                correct = output["text"] == "\n".join(expected)
                row = {"group": group_index, "condition": condition, "stage": stage, "op": operation,
                       "expected": list(expected), "expected_token_count_with_eos": exp_tokens, "correct": correct,
                       "prompt": PROMPTS[operation], **output}
                group_rows.append(row)
                counts[operation][0] += int(correct)
                counts[operation][1] += 1
                if not correct:
                    failures.append({"group": group_index, "condition": condition, "stage": stage,
                                     "op": operation, "expected": expected, "text": output["text"]})
        archive = folder / f"group-{group_index}.safetensors"
        save_file(bank, str(archive))
        write_json(folder / f"group-{group_index}.json",
                   {"events": records, "generations": group_rows, "weights_sha256": file_sha(archive)})
        print(args.seed, group_index, condition, sum(r["correct"] for r in group_rows), len(group_rows), flush=True)
        all_rows.extend(group_rows)
    write_json(folder / "results.json", {
        "seed": args.seed, "read": "oracle diagnostic", "exact_newline_delimited": dict(counts),
        "five_event_timelines": [sum(r["correct"] for r in all_rows if r["stage"] == 5 and r["op"] == "timeline"),
                                 len(GROUPS)], "failures": failures,
        "evidence_sha256": {p.name: file_sha(p) for p in sorted(folder.glob("group-*"))},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(7202, 7203), required=True)
    parser.add_argument("--bridges", type=Path, default=ROOT / "experiments/m7_2")
    parser.add_argument("--root", type=Path, default=ROOT / "experiments/m7_2/codec_stress")
    parser.add_argument("--model", type=Path, default=ROOT / "models/m7-qwen3-0.6b")
    run(parser.parse_args())
