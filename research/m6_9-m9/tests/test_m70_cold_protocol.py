import json

import pytest
import torch

from scripts.m70_run import request_plan
from training.m70_data import load_protocol, scenario
from training.m70_runtime import prompt_anchor


def test_only_held_out_questions_and_artifact_selectors_enter_cold_process():
    protocol = load_protocol()
    for name in protocol["scenarios"]:
        design = scenario(protocol, name)
        requests, checks = request_plan(design)
        payload = json.dumps(requests, ensure_ascii=False).casefold()
        assert set(requests) == {"principals", "requests"}
        assert requests["principals"] == ["alice-A", "alice-B"]
        for event in (design.acquisition_a, design.acquisition_b, design.update_b):
            assert event.text.casefold() not in payload
            assert event.value.casefold() not in payload

        allowed_questions = {case.query.text for case in (*design.recall_a, *design.temporal_b)}
        rows = {row["id"]: row for row in requests["requests"]}
        assert len(rows) == len(requests["requests"])
        for row in rows.values():
            assert set(row) <= {"id", "prompt", "principal", "version", "mode", "donor", "donor_version"}
            assert row["prompt"] in allowed_questions
        assert all(rows[label]["prompt"] == case.query.text for label, case in checks.items())
        for index in range(len(design.recall_a)):
            assert rows[f"a_cold_{index}"]["prompt"] == rows[f"b_cold_{index}"]["prompt"]
        for label in ("empty_a", "empty_b", "seed_a", "seed_b", "baseline_qwen", "disabled_a",
                      "disabled_b", "swap_a_with_b", "swap_b_with_a"):
            assert rows[label]["prompt"] == rows["a_cold_0"]["prompt"]


def test_anchor_selects_user_content_in_the_pinned_qwen_template():
    start, end, newline = 151644, 151645, 198
    system, user, assistant = 8948, 872, 77091
    think_open, think_close, blank_line = 151667, 151668, 271
    ids = torch.tensor([[
        start, system, newline, 41, end, newline,
        start, user, newline, 72819, 30, end, newline,
        start, assistant, newline, think_open, blank_line, think_close, blank_line,
    ]])
    selected = prompt_anchor(ids, end)
    assert selected.dtype == torch.bool
    assert selected.nonzero().tolist() == [[0, 9], [0, 10]]
    assert ids[selected].tolist() == [72819, 30]
    with pytest.raises(ValueError, match="one system and one user turn"):
        prompt_anchor(torch.cat((ids, torch.tensor([[end]])), dim=1), end)
