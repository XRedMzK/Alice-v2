from types import SimpleNamespace

import pytest
import torch

from scripts.m71_diagnose import attribute, interventions, token_probabilities


def test_ablation_masks_keep_the_selected_gold_slot_available_in_exclusions():
    variants = {item.name: item for item in interventions((0, 1, 2), 1)}
    assert variants["A_normal"].active == (0, 1, 2)
    assert variants["B_oracle"].active == (0, 1, 2)
    assert variants["B_oracle"].forced == 1
    assert variants["C_only_1"].active == (1,)
    assert variants["D_exclude_0"].active == (1, 2)
    assert variants["D_exclude_2"].active == (0, 1)
    assert variants["E_bridge_off"].disabled
    assert variants["F_permute_values"].permuted
    with pytest.raises(ValueError):
        interventions((0,), 1)


def test_teacher_forced_probabilities_align_next_tokens_and_keep_candidates_separate():
    class Core:
        tokenizer = SimpleNamespace(pad_token_id=0)

        def __call__(self, ids, attention_mask, *, bridge_hook, logits_to_keep):
            assert bridge_hook is None
            assert ids.tolist() == [[7, 8, 3, 4], [7, 8, 0, 0]]
            assert attention_mask.tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]
            assert logits_to_keep == 3
            logits = torch.zeros((2, 3, 9))
            logits[0, 0, 3] = 2.0
            logits[0, 1, 6] = 2.0
            logits[0, 2, 2] = 2.0
            logits[1, 0, 5] = 2.0
            return SimpleNamespace(logits=logits)

    prompt = {"input_ids": torch.tensor([[7, 8]])}
    candidates = {"gold": [3, 4, 2], "wrong": [5]}
    scores = token_probabilities(Core(), None, prompt, torch.tensor([[False, True]]), candidates)
    assert scores["gold"]["top_token_ids_under_candidate_prefix"] == [3, 6, 2]
    assert scores["gold"]["per_token_rank"] == [1, 2, 1]
    assert scores["gold"]["first_non_argmax_position"] == 1
    assert scores["wrong"]["first_non_argmax_position"] is None
    assert scores["gold"]["per_token_probability"][0] > scores["gold"]["per_token_probability"][1]


@pytest.mark.parametrize("oracle_pass", [False, True])
def test_attribution_separates_oracle_rescue_from_failure_after_correct_read(oracle_pass):
    result = attribute({
        "kind": "timeline",
        "expected_slot": 2,
        "methods": {
            "A_normal": {
                "assessment": {"pass": False},
                "slot_metrics": [{"slot": 1, "read_weight": 0.75}, {"slot": 2, "read_weight": 0.25}],
            },
            "B_oracle": {
                "assessment": {"pass": oracle_pass},
                "candidate_token_probabilities": {
                    "canonical_expected": {"first_non_argmax_position": 4, "mean_log_probability": -2.0},
                },
            },
            "D_exclude_1": {"assessment": {"pass": True}},
        },
    })
    assert result["top_slot_mismatch"]
    assert result["causal_routing_failure_oracle_rescue"] == oracle_pass
    assert result["correct_slot_value_to_answer_failure"] != oracle_pass
    assert result["precombined_timeline_decode_failure"] != oracle_pass
    assert result["restored_by_competitor_exclusion"] == ["D_exclude_1"]
