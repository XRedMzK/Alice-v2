from collections import defaultdict
from pathlib import Path

import pytest

from training.m691_data import audit_splits, build_evaluation_cases, build_training_cases
from training.m69_grounding import suite_sha256


@pytest.fixture(scope='module')
def tokenizer():
    from alice.native.tokenizer import NativeTokenizer

    path = Path(__file__).resolve().parents[1] / 'models/m3_tokenizer/tokenizer.json'
    if not path.exists():
        pytest.skip('Local frozen BPE32768 tokenizer omitted in source-only environments')
    result = NativeTokenizer(path)
    assert result.artifact_hash == 'e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc'
    return result


def test_preregistered_data_digests_and_matched_token_budget(tokenizer):
    result = audit_splits(tokenizer)
    splits = result['splits']
    assert result['historical_m69_train_query_slots_including_absence'] == {'primary': 3072, 'secondary': 512}
    assert result['matched_prompt_and_supervised_token_counts_per_row']
    assert result['changed_question_rows'] == 512
    assert result['cross_dataset_prompt_overlap'] == result['cross_dataset_binding_overlap_including_archives'] == 0
    assert result['cross_dataset_opaque_identifier_overlap'] == 0
    assert splits['A']['supervised_targets'] == splits['B']['supervised_targets'] == 11204
    for arm, ratio in [('A', [320, 64]), ('B', [192, 192])]:
        assert splits[arm]['cases'] == 1792
        assert all(count == {'query_slots': ratio, 'positions': [192, 192]}
                   for count in splits[arm]['present_role_and_position_counts'].values())
    assert splits['A']['sha256'] == '76499dba3d51888bb93e9033c2aff2887ea354616754d6430eba046f6f808441'
    assert splits['B']['sha256'] == '0a5766e3542b8f69378639e80fe2119abfb9c9bd5e1a29bf2aca93b13c7f54fb'
    assert (splits['dev']['groups'], splits['holdout']['groups']) == (16, 64)
    assert splits['dev']['sha256'] == '318a0d8de2b811712b94d31b2cad55f1c50390b4b35616ff3d4232a554913a98'
    assert splits['holdout']['sha256'] == '055d05704218028697ea19b95f921da08267eada544c05a9371a086b65c49128'


def test_selected_question_changes_only_for_matched_grounded_views(tokenizer):
    a, b = (build_training_cases(arm, tokenizer, 4) for arm in ('A', 'B'))
    for left, right in zip(a, b, strict=True):
        assert (left.group_id, left.category, left.context) == (right.group_id, right.category, right.context)
        assert left.prompt.splitlines()[-2:] == right.prompt.splitlines()[-2:]
        if left.query_key != right.query_key:
            assert left.category in ('value_swap', 'reordered', 'expanded')
            assert left.value == dict(left.facts)[left.query_key]
            assert right.value == dict(left.facts)[right.query_key]
            assert left.value != right.value


def test_holdout_groups_have_two_queries_and_independent_mutations(tokenizer):
    holdout = build_evaluation_cases('holdout', tokenizer)
    assert suite_sha256(holdout) == '055d05704218028697ea19b95f921da08267eada544c05a9371a086b65c49128'
    groups = defaultdict(list)
    for case in holdout:
        groups[case.group_id].append(case)
    keys, values = set(), set()
    for cases in groups.values():
        views = defaultdict(list)
        for case in cases:
            views[case.view].append(case)
        for view in ('base', 'value_swap', 'reordered', 'distractor', 'expanded'):
            first, second = views[view]
            assert first.context == second.context
            assert first.key_slot == 0 and second.key_slot == 1
            assert {first.position, second.position} == {0, 1}
            assert first.value != second.value
        baseline = views['base']
        mutation, = views['neighbor_mutation']
        tracked = baseline[mutation.key_slot]
        neighbor = baseline[1 - mutation.key_slot]
        assert mutation.query_key == tracked.query_key
        assert mutation.answer == tracked.answer and mutation.value == tracked.value
        assert dict(mutation.facts)[neighbor.query_key] != neighbor.value
        absent, = views['absent']
        assert absent.query_key == tracked.query_key and absent.value is None and absent.position is None
        for case in baseline:
            assert case.query_key not in keys
            keys.add(case.query_key)
        group_values = {(mutation.language, value) for _, value in (*tracked.facts, *mutation.facts)}
        assert len(group_values) == 3 and not values & group_values
        values.update(group_values)
