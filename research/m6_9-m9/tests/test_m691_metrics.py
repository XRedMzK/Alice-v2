from dataclasses import asdict

import pytest

from scripts.m691_compare import evaluate_gates
from training.m69_grounding import GroundingCase, score_answer
from training.m691_metrics import PRESERVATION_CATEGORIES, paired_deltas, score_panel


def _group(group, *, responses=None):
    responses = responses or {}
    base = [("a", "amber"), ("b", "yellow kite")]
    views = {
        "base": base,
        "reordered": base[::-1],
        "value_swap": [("a", "yellow kite"), ("b", "amber")],
        "distractor": base,
        "expanded": base,
        "neighbor_mutation": [("a", "amber"), ("b", "wood")],
        "absent": [base[1]],
    }
    rows = []
    for view, facts in views.items():
        for slot in (0,) if view in ("absent", "neighbor_mutation") else (0, 1):
            key = "ab"[slot]
            expected = dict(facts).get(key, "Unknown.")
            if view == "expanded":
                expected += " is listed."
            category = ("retrieval", "key_swap")[slot] if view == "base" else view
            case = GroundingCase(f"{group}-{view}-{slot}", group, "holdout", "en", category,
                                 "shared_name", key, tuple(facts),
                                 "ink cloud" if view == "distractor" else None, "prompt", expected)
            generated = responses.get((view, slot), expected)
            position = next((index for index, (name, _) in enumerate(facts) if name == key), None)
            rows.append({**asdict(case), "view": view, "key_slot": slot, "position": position,
                         "context": str(facts), "stop_reason": "eos", "text": generated,
                         "score": score_answer(case, generated)})
    return rows


def test_binding_change_requires_two_correct_distinct_values_without_competitors():
    valid = _group("good", responses={("base", 1): "Yellow kite, this is the entry."})
    conflicting = _group("conflict", responses={("base", 1): "Yellow kite or amber."})
    same = _group("same", responses={("base", 1): "amber"})
    report = score_panel(valid + conflicting + same, replicates=80)
    assert report["rates"]["key_swap/both_full"]["count"] == 0
    assert report["rates"]["key_swap/correct_change"]["count"] == 1
    assert report["rates"]["key_swap/any_change"]["count"] == 2
    assert report["rates"]["key_swap/wrong_neighbor"]["count"] == 1
    assert report["rates"]["key_swap/wrong_neighbor"]["total"] == 6
    assert report["rates"]["key_swap/key_slot/2/wrong_neighbor"]["count"] == 1
    assert report["rates"]["key_swap/record_position/2/wrong_neighbor"]["count"] == 1
    assert report["rates"]["key_swap/query_role/key_swap/wrong_neighbor"]["total"] == 3


def test_neighbor_mutation_and_reordering_hold_fixed_query():
    first = _group("a", responses={("neighbor_mutation", 0): "wood"})
    later = _group("b", responses={("reordered", 1): "amber"})
    report = score_panel(first + later, replicates=80)
    assert report["rates"]["neighbor_mutation/correct_invariance"]["count"] == 1
    assert report["rates"]["neighbor_mutation/correct_invariance"]["total"] == 2
    assert report["rates"]["reordered/both_full"]["count"] == 3
    assert report["rates"]["record_position/absent/absence"]["count"] == 2


def test_cluster_deltas_preserve_pairing_and_whole_groups():
    before = score_panel(_group("a") + _group("b", responses={("base", 1): "amber"}), replicates=120)
    after = score_panel(_group("a", responses={("base", 1): "amber"}) + _group("b"), replicates=120)
    delta = paired_deltas(before, after)
    assert delta["key_swap/both_full"]["accuracy_delta"] == 0
    assert delta["key_swap/both_full"]["ci95"] == [-1.0, 1.0]
    assert delta["key_swap/wrong_neighbor"]["ci95"] == [-0.5, 0.5]
    assert paired_deltas(before, before)["key_swap/wrong_neighbor"]["ci95"] == [0.0, 0.0]
    assert score_panel(_group("a"))["rates"]["key_swap/both_full"]["ci95"] is None


def test_metrics_reject_incomplete_or_misaligned_pairs():
    incomplete = _group("a")[1:]
    with pytest.raises(ValueError, match="both questions"):
        score_panel(incomplete)
    bad = _group("a")
    bad[1]["context"] = "another context"
    with pytest.raises(ValueError, match="change only"):
        score_panel(bad)
    source = score_panel(_group("a"))
    other = score_panel(_group("b"))
    with pytest.raises(ValueError, match="group identities"):
        paired_deltas(source, other)


def test_gates_apply_inclusive_limits_and_preserve_each_category():
    config = {"selection": {
        "key_swap_both_full_min": 0.50, "key_swap_correct_change_min": 0.75,
        "key_swap_wrong_neighbor_max": 0.15, "other_grounding_full_drop_max": 0.05,
        "language_macro_ce_delta_max": 0.05,
    }}
    panel = {"rates": {f"key_swap/{name}": {"accuracy": limit} for name, limit in (
        ("both_full", 0.50), ("correct_change", 0.75), ("wrong_neighbor", 0.15),
    )}}
    deltas = {f"category/{category}/full_answer": {"accuracy_delta": -0.05}
              for category in PRESERVATION_CATEGORIES}
    deltas["category/absent/full_answer"]["accuracy_delta"] = -0.0625
    checks = evaluate_gates(config, panel, deltas, {"macro_ce": {"delta": 0.05}})
    assert [key for key, value in checks.items() if value["status"] == "FAIL"] == ["retention/absent"]
