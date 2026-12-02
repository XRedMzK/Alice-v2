from scripts.m70_run import request_plan
from scripts.m71_crossover import MATCHED_IDS, add_matched_prompt_probe
from training.m70_data import load_protocol, scenario


def test_crossover_matched_prompts_keep_owner_versions_and_exclude_labels():
    protocol = load_protocol()
    reference, _ = request_plan(scenario(protocol, "primary"))
    peer, _ = request_plan(scenario(protocol, "replication_3"))
    prompts = {row["id"]: row["prompt"] for row in reference["requests"] if row["id"] in MATCHED_IDS}
    original = {row["id"]: row.copy() for row in peer["requests"]}

    add_matched_prompt_probe(peer, prompts)

    assert {row["id"]: row for row in peer["requests"] if row["id"] in original} == original
    additions = {row["id"]: row for row in peer["requests"] if row["id"] not in original}
    assert set(additions) == {"matched_" + label for label in MATCHED_IDS}
    for label in MATCHED_IDS:
        matched_id = "matched_" + label
        assert additions[matched_id] == {**original[label], "id": matched_id, "prompt": prompts[label]}
        assert set(additions[matched_id]) == {"id", "prompt", "principal", "mode", "version"}
