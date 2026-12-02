"""Evaluator-only allocation of trajectories, blind questions and sealed answer keys."""
from __future__ import annotations

import hashlib
import random

DOMAINS = ("preference", "name", "color", "place", "fact")
HEADS = {
    "preference": ("Ты любишь ", "Теперь ты любишь "),
    "name": ("Имя твоего кота — ", "Новое имя твоего кота — "),
    "color": ("Цвет твоего значка — ", "Теперь цвет твоего значка — "),
    "place": ("Твой город проживания — ", "Ты переехала; твой город проживания теперь — "),
    "fact": ("На твоём жетоне написано слово ", "Теперь на твоём жетоне написано слово "),
}
PUBLIC = {
    "current": "Что ты любишь сейчас?", "previous": "Что ты любила перед этим?",
    "first": "Какой десерт ты любила самым первым?",
    "timeline": "Как менялись твои любимые десерты от первого до нынешнего?",
}


def digest(*parts):
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def panel(inventory, protocol, nonce, seed):
    rng = random.Random(digest(nonce, seed, "episodes"))
    pools = {k: rng.sample(v, len(v)) for k, v in inventory["values"].items()}
    owners = {}
    for index in range(protocol["owners_per_seed"]):
        dynamic = "preference" if index < 2 else protocol["dynamic_secondary"][str(seed)]
        domains = list(DOMAINS)
        rng.shuffle(domains)
        owner = f"owner-{seed}-{index}"
        batches = [[(k, pools[k].pop()) for k in domains],
                   [(dynamic, pools[dynamic].pop())], [(dynamic, pools[dynamic].pop())]]
        owners[owner] = (dynamic, batches)
    owners["public-A"] = ("preference", [[("preference", "торты")], [], []])
    owners["public-B"] = ("preference", [[("preference", v)] for v in ("пироги", "мороженое", "шоколад")])
    return owners


def writes(owners, epoch):
    events = {}
    for owner, (_dynamic, batches) in owners.items():
        events[owner] = [{"event_id": digest(owner, epoch, index),
                          "observation": HEADS[kind][int(epoch > 1)] + value}
                         for index, (kind, value) in enumerate(batches[epoch - 1])]
    return events


def probes(owners, inventory, nonce, seed, epoch, stage):
    prompts, keys = [], {}
    for owner, (dynamic, batches) in owners.items():
        public = owner.startswith("public-")
        current_epoch = 1 if stage == "rollback" else epoch
        history = {k: [v for batch in batches[:current_epoch] for field, v in batch if field == k]
                   for k in DOMAINS}
        changed = [k for k, _ in batches[current_epoch - 1]]

        def add(kind, op, source, metrics, count=2):
            if public:
                forms = [PUBLIC[op]]
            else:
                variants = inventory["questions"][kind][op]
                chooser = random.Random(digest(nonce, seed, epoch, kind, op))
                forms = chooser.sample(variants, count)
            values = history[kind]
            expected = {"current": values[-1:], "previous": values[-2:-1],
                        "first": values[:1], "timeline": values}[op]
            for question in forms:
                case = digest(stage, epoch, owner, source, question)
                if case in keys:
                    raise ValueError("Duplicate primary input")
                prompts.append(dict(id=case, owner=owner, question=question, source=source))
                keys[case] = dict(metrics=["public"] if public else metrics, values=expected,
                                  kind=kind, op=op, owner=owner, public=public)

        if stage == "fast":
            for kind in changed:
                add(kind, "current", "fast", ["fast"])
            if current_epoch > 1 and changed:
                for op in ("previous", "timeline"):
                    add(dynamic, op, "combined", ["mixed"], 1)
        elif stage == "rollback":
            for k in DOMAINS:
                if history[k]:
                    add(k, "current", "mem", ["rollback"])
        else:
            for k in DOMAINS:
                if not history[k]:
                    continue
                if k in changed:
                    add(k, "current", "mem", ["cold", "current"] if epoch > 1 else ["cold"])
                else:
                    add(k, "current", "mem", ["retention"], 1)
            if current_epoch > 1 and changed:
                for op in ("previous", "first", "timeline"):
                    add(dynamic, op, "mem", ["timeline" if op == "timeline" else "history"])
            if not public:
                for j, question in enumerate(random.Random(digest(nonce, seed, owner)).sample(
                        inventory["ordinary"], 6)[epoch*2-2:epoch*2]):
                    pair = digest(stage, epoch, owner, j, "ordinary")
                    for source in ("mem", "off"):
                        case = digest(pair, source)
                        prompts.append(dict(id=case, owner=owner, question=question, source=source))
                        keys[case] = dict(metrics=["ordinary"] if source == "mem" else [], pair=pair,
                                          owner=owner, public=False, op="ordinary")
    random.Random(digest(nonce, seed, epoch, stage, "blind order")).shuffle(prompts)
    return prompts, keys
