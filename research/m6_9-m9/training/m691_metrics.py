"""Preregisterable binding metrics and paired group-cluster intervals."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from training.m69_grounding import _words


VERSION = "alice.m691.binding-metrics.v1"
BOOTSTRAP_REPLICATES = 4000
BOOTSTRAP_SEED = 691041
BOOTSTRAP_METHOD = "95% percentile bootstrap of whole groups, stratified by language and key kind"
PRIMARY = {
    "key_swap_both_full_min": "key_swap/both_full",
    "key_swap_correct_change_min": "key_swap/correct_change",
    "key_swap_wrong_neighbor_max": "key_swap/wrong_neighbor",
}
PRESERVATION_CATEGORIES = ("retrieval", "reordered", "value_swap", "distractor", "expanded", "absent",
                           "neighbor_mutation")
DEFINITIONS = {
    "full_answer": "Whole answer equality after NFKC, case and punctuation normalization per M6.9.",
    "value": "Whole output equals the normalized requested value or normalized full target answer.",
    "key_swap/both_full": "Both normalized full answers are right when only the question key changes.",
    "key_swap/correct_change": "Both outputs start with their distinct full requested values, without "
                               "mentioning a competing value. A nonconflicting suffix is allowed.",
    "key_swap/wrong_neighbor": "The first recognized value belongs to the other key, across both answers "
                               "to every base pair. Individual key roles are also reported.",
    "neighbor_mutation/correct_invariance": "After changing only the neighboring key's value, both outputs "
                                             "start with the same full queried value and contain no competing value.",
    "reordered/both_full": "For a fixed question key, both the base and reversed input yield a full answer.",
    "retention": "Each listed non-key-swap category's full accuracy vs the starting M6.9 source.",
    "gate_basis": "Point estimates at frozen thresholds, with group-cluster intervals reported separately.",
}


def _leading_binding(row):
    facts = dict(row["facts"])
    target = facts.get(row["query_key"])
    if target is None:
        return False
    expected, actual = _words(target), _words(row["text"])
    if not expected or actual[:len(expected)] != expected:
        return False
    distractors = [value for key, value in facts.items() if key != row["query_key"]]
    if row["distractor_value"] is not None:
        distractors.append(row["distractor_value"])
    for value in distractors:
        words = _words(value)
        if any(actual[index:index + len(words)] == words and index + len(words) > len(expected)
               for index in range(len(actual) - len(words) + 1)):
            return False
    return True


def _rate_row(row):
    score = row["score"]
    return {
        "EOS": row["stop_reason"] == "eos",
        "exact": score["exact_correct"],
        "full_answer": score["full_answer_correct"],
        "value": score["value_correct"],
        "first_word": score["fact_first_word_correct"],
        "absence": score["absence_correct"],
        "wrong_neighbor": score["wrong_key_value"],
        "distractor_value": score["distractor_value"],
        "leading_binding": _leading_binding(row) if row["position"] is not None else None,
    }


def _verify_row(row):
    facts = list(row["facts"])
    if len(dict(facts)) != len(facts):
        raise ValueError("Duplicate verified keys in a grounding context")
    position = next((index for index, (key, _) in enumerate(facts) if key == row["query_key"]), None)
    if row["key_slot"] not in (0, 1) or row["position"] != position:
        raise ValueError("Invalid logical key slot or requested key position")
    if row["stop_reason"] not in ("eos", "stop", "max_new_tokens"):
        raise ValueError("Incomplete free generation")


def _paired_base(views):
    base = views["base"]
    if set(base) != {0, 1} or {row["category"] for row in base.values()} != {"retrieval", "key_swap"}:
        raise ValueError("Each group needs both questions for the same base context")
    a, b = base[0], base[1]
    values = dict(a["facts"])
    if (a["context"] != b["context"] or a["facts"] != b["facts"] or len(values) != 2
            or {a["query_key"], b["query_key"]} != set(values)
            or a["position"] == b["position"] or len({_words(value) for value in values.values()}) != 2):
        raise ValueError("Base pair must change only the requested key across distinct values")
    return a, b


def _add_metrics(add, group_id, prefix, row_metrics):
    for metric, flag in row_metrics.items():
        if flag is not None:
            add(f"{prefix}/{metric}", group_id, flag)


def _group_metrics(group_id, rows, add):
    views = defaultdict(dict)
    for row in rows:
        _verify_row(row)
        view, slot = row["view"], row["key_slot"]
        if slot in views[view]:
            raise ValueError("Repeated logical key in a single group view")
        views[view][slot] = row
        position = row["position"]
        position_label = "absent" if position is None else str(position + 1)
        key_label = str(slot + 1)
        rates = _rate_row(row)
        prefixes = (
            "all", f"category/{row['category']}", f"language/{row['language']}",
            f"key_kind/{row['key_kind']}", f"key_slot/{key_label}", f"record_position/{position_label}",
            f"key_and_position/{key_label}/{position_label}", f"query_key/{row['query_key']}",
        )
        for prefix in prefixes:
            _add_metrics(add, group_id, prefix, rates)

    base = _paired_base(views)
    a, b = base
    add("key_swap/both_full", group_id, a["score"]["full_answer_correct"] and b["score"]["full_answer_correct"])
    add("key_swap/correct_change", group_id, _leading_binding(a) and _leading_binding(b))
    add("key_swap/any_change", group_id, _words(a["text"]) != _words(b["text"]))
    for row in base:
        rate = _rate_row(row)
        _add_metrics(add, group_id, "key_swap", rate)
        _add_metrics(add, group_id, f"key_swap/key_slot/{row['key_slot'] + 1}", rate)
        _add_metrics(add, group_id, f"key_swap/record_position/{row['position'] + 1}", rate)
        _add_metrics(add, group_id, f"key_swap/query_role/{row['category']}", rate)

    for view in ("reordered", "value_swap", "distractor", "expanded"):
        if set(views[view]) != {0, 1}:
            raise ValueError(f"Both requested keys must appear in an evaluation {view} view")
        for slot, changed in views[view].items():
            original = base[slot]
            if original["query_key"] != changed["query_key"]:
                raise ValueError(f"The queried key must stay fixed in the {view} view")
            if view == "reordered" and changed["facts"] != original["facts"][::-1]:
                raise ValueError("The reordering view must reverse identical verified records")
            add(f"{view}/both_full", group_id,
                original["score"]["full_answer_correct"] and changed["score"]["full_answer_correct"])
            add(f"{view}/both_leading_binding", group_id, _leading_binding(original) and _leading_binding(changed))

    if len(views["neighbor_mutation"]) != 1 or len(views["absent"]) != 1:
        raise ValueError("Each group requires one absent request and one neighboring-value mutation")
    (slot, changed), = views["neighbor_mutation"].items()
    original = base[slot]
    before, after = dict(original["facts"]), dict(changed["facts"])
    query = original["query_key"]
    if (changed["query_key"] != query or before.keys() != after.keys() or before[query] != after[query]
            or sum(before[key] != after[key] for key in before) != 1):
        raise ValueError("Mutation must change the value for the unqueried key only")
    add("neighbor_mutation/both_full", group_id,
        original["score"]["full_answer_correct"] and changed["score"]["full_answer_correct"])
    add("neighbor_mutation/correct_invariance", group_id, _leading_binding(original) and _leading_binding(changed))
    add("neighbor_mutation/unchanged_output", group_id, _words(original["text"]) == _words(changed["text"]))


class _Bootstrap:
    def __init__(self, strata, replicates, seed):
        if type(replicates) is not int or replicates < 1:
            raise ValueError("Positive bootstrap replicate count required")
        self.strata = strata
        self.replicates = replicates
        self.seed = seed
        self.draws = {}

    def sample(self, counts):
        groups = tuple(sorted(counts))
        if len(groups) < 2:
            return None
        if groups not in self.draws:
            grouped = defaultdict(list)
            for index, group in enumerate(groups):
                grouped[self.strata[group]].append(index)
            if all(len(stratum) == 1 for stratum in grouped.values()):
                return None
            rng = np.random.default_rng(self.seed)
            self.draws[groups] = np.concatenate([
                rng.choice(indices, size=(self.replicates, len(indices)), replace=True)
                for _, indices in sorted(grouped.items())
            ], axis=1)
        values = np.array([counts[group] for group in groups], dtype=np.int64)
        totals = values[self.draws[groups]].sum(axis=1)
        return totals[:, 0] / totals[:, 1]


def _interval(distribution):
    return np.quantile(distribution, (0.025, 0.975)).tolist() if distribution is not None else None


def _summarize(counts, bootstrap):
    numerator, denominator = map(sum, zip(*counts.values(), strict=True))
    return {
        "count": numerator, "total": denominator, "accuracy": numerator / denominator,
        "groups": len(counts), "ci95": _interval(bootstrap.sample(counts)),
    }


def score_panel(records, *, replicates=BOOTSTRAP_REPLICATES, seed=BOOTSTRAP_SEED):
    """Convert raw M6.9 evaluator rows into rates and sufficient paired statistics."""
    grouped = defaultdict(list)
    seen = set()
    for row in records:
        if row["case_id"] in seen:
            raise ValueError("Repeated evaluation case")
        seen.add(row["case_id"])
        grouped[row["group_id"]].append(row)
    if not grouped:
        raise ValueError("At least one evaluation group is required")
    clusters = defaultdict(dict)
    strata = {}

    def add(metric, group, flag):
        counts = clusters[metric].setdefault(group, [0, 0])
        counts[0] += int(flag)
        counts[1] += 1

    for group_id, rows in sorted(grouped.items()):
        tags = {(row["language"], row["key_kind"]) for row in rows}
        if len(tags) != 1:
            raise ValueError("A group cannot mix language or key kinds")
        strata[group_id] = "|".join(next(iter(tags)))
        _group_metrics(group_id, rows, add)

    boot = _Bootstrap(strata, replicates, seed)
    return {
        "version": VERSION, "groups": len(grouped), "cases": len(seen), "strata": strata,
        "bootstrap": {"replicates": replicates, "seed": seed, "method": BOOTSTRAP_METHOD},
        "rates": {key: _summarize(counts, boot) for key, counts in sorted(clusters.items())},
        "cluster_counts": dict(sorted(clusters.items())),
    }


def paired_deltas(before, after):
    """Estimate after-minus-before rates using the same bootstrap group draws."""
    fields = ("version", "bootstrap", "strata", "groups", "cases")
    if any(before[field] != after[field] for field in fields):
        raise ValueError("Comparison design or group identities changed")
    base, trial = before["cluster_counts"], after["cluster_counts"]
    if base.keys() != trial.keys():
        raise ValueError("Compared metric coverage changed")
    boot = _Bootstrap(before["strata"], before["bootstrap"]["replicates"], before["bootstrap"]["seed"])
    deltas = {}
    for key in base:
        a, b = base[key], trial[key]
        if a.keys() != b.keys() or any(counts[1] != b[group][1] for group, counts in a.items()):
            raise ValueError(f"Matched observations changed for {key}")
        counts = {group: [b[group][0] - value[0], value[1]] for group, value in a.items()}
        numerator, denominator = map(sum, zip(*counts.values(), strict=True))
        deltas[key] = {
            "count_delta": numerator, "total": denominator, "accuracy_delta": numerator / denominator,
            "groups": len(counts), "ci95": _interval(boot.sample(counts)),
        }
    return deltas
