"""Paired contexts, audited boundaries and frozen M6.9.2 split identities."""

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import pytest

from training.m68_data import encode_document
from training.m691_metrics import score_panel
from training.m692_data import audit_splits, build_evaluation_cases, build_seen_cases, build_training_cases
from training.m69_grounding import score_answer, suite_sha256


@pytest.fixture(scope='module')
def tokenizer():
    from alice.native.tokenizer import NativeTokenizer

    path = Path(__file__).resolve().parents[1] / 'models/m3_tokenizer/tokenizer.json'
    if not path.is_file():
        pytest.skip('Pinned local BPE32768 omitted in source-only environments')
    model = NativeTokenizer(path)
    assert model.artifact_hash == 'e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc'
    return model


def test_frozen_partitions_are_disjoint_from_both_historical_experiments(tokenizer):
    audit = audit_splits(tokenizer)
    for key in ('cross_split_prompt_overlap', 'cross_split_binding_overlap_including_archives',
                'cross_split_opaque_identifier_overlap'):
        assert audit[key] == 0
    assert set(audit['historical_cases']) == {'m69/train', 'm69/dev', 'm69/holdout',
                                             'm691/A', 'm691/B', 'm691/dev', 'm691/holdout'}
    train, dev, holdout = (audit['splits'][key] for key in ('train', 'dev', 'holdout'))
    assert (train['groups'], train['cases'], train['paired_views'], train['supervised_targets']) == (256, 1792, 768, 12568)
    assert (dev['groups'], dev['cases'], dev['paired_views']) == (16, 192, 80)
    assert (holdout['groups'], holdout['cases'], holdout['paired_views']) == (64, 768, 320)
    assert train['sha256'] == '9b7dd19304c9a0fb4a1788eaf6208d59756b8fed9e2bdebfaf1825817a6bc8d9'
    assert dev['sha256'] == 'ac362f411928e2d909040e02fa40002e90b1593aad92e876bc1e9b99c40a7dfc'
    assert holdout['sha256'] == '9d5dee4ffc6156668cac67299dd04b414e54733bccc0cf5d399fd5de2ab8a335'
    assert audit['seen_sha256'] == 'c9a20fe194186da5b501aa0fea91dab44a4de3dd9b22add89f5828b11f762a0d'
    assert audit['train_base_pool_sha256'] == '51fcf94c9f97fdf056fe1e36fb489b41b9d2354d52cabe45eb7de01ce0498f71'


def test_training_packets_keep_two_queries_as_independent_sft_documents(tokenizer):
    rows = build_training_cases(tokenizer, 8)
    for step in range(8):
        packet = rows[step * 14:(step + 1) * 14]
        assert [case.language for case in packet] == ['ru'] * 7 + ['en'] * 7
        for offset in (0, 7):
            group = packet[offset:offset + 7]
            assert len({case.group_id for case in group}) == 1
            assert group[-1].value is None
            for left, right in zip(group[:6:2], group[1:6:2], strict=True):
                assert left.key_slot == 0 and right.key_slot == 1
                assert left.context == right.context and left.facts == right.facts
                assert {left.position, right.position} == {0, 1}
                assert left.query_key != right.query_key and left.value != right.value
                first, second = (encode_document(tokenizer, item.messages) for item in (left, right))
                assert first['input_ids'][:first['prompt_tokens']].tolist() != second['input_ids'][:second['prompt_tokens']].tolist()
                for item, doc, other in ((left, first, right), (right, second, left)):
                    tokens = tokenizer.encode_user_text(item.value)
                    wrong = tokenizer.encode_user_text(other.value)
                    assert all(doc['labels'][:doc['prompt_tokens'] - 1] == -100)
                    assert doc['labels'][doc['prompt_tokens'] - 1:].tolist()[:len(tokens)] == tokens
                    suffix = item.answer.removeprefix(item.value)
                    assert tokenizer.encode_user_text(other.value + suffix)[:len(wrong)] == wrong
                    assert doc['labels'][-1] == tokenizer.eos_token_id


def test_seen_cases_follow_consumed_group_ids(tokenizer):
    eligible = ('692-train-ru-0003', '692-train-en-0004', '692-train-en-0005')
    seen = build_seen_cases(tokenizer, 8, group_ids=eligible, sample_seed=29)
    assert {case.group_id for case in seen} == set(eligible)
    assert len(seen) == 6 and all(case.view == 'base' for case in seen)
    assert suite_sha256(seen) == suite_sha256(build_seen_cases(tokenizer, 8, group_ids=eligible, sample_seed=29))
    with pytest.raises(ValueError, match='real training blocks'):
        build_seen_cases(tokenizer, 8, group_ids=('692-train-ru-0100',))


def test_holdout_cases_reuse_paired_metrics_and_have_group_local_keys_and_values(tokenizer):
    groups = defaultdict(list)
    held = build_evaluation_cases('holdout', tokenizer)
    for case in held:
        groups[case.group_id].append(case)
    all_keys, all_values = set(), set()
    for rows in groups.values():
        keys = {(case.language, key) for case in rows for key, _ in case.facts}
        values = {(case.language, value) for case in rows for _, value in case.facts}
        values |= {(case.language, case.distractor_value) for case in rows if case.distractor_value}
        assert len(rows) == 12 and len(keys) == 2 and len(values) == 4
        assert keys.isdisjoint(all_keys) and values.isdisjoint(all_values)
        all_keys.update(keys)
        all_values.update(values)
    positives = [{**asdict(case), 'text': case.answer, 'score': score_answer(case, case.answer),
                  'stop_reason': 'eos'} for case in held]
    report = score_panel(positives, replicates=32, seed=29)
    assert report['groups'] == 64
    assert report['rates']['key_swap/both_full']['count'] == 64
    assert report['rates']['key_swap/wrong_neighbor']['count'] == 0
    assert report['rates']['neighbor_mutation/correct_invariance']['count'] == 64
