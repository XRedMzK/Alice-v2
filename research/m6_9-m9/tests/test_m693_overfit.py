"""Bounded curriculum and paired data isolation regressions."""

import numpy as np

from alice.native.tokenizer import NativeTokenizer
from scripts.m693_overfit import ROOT, _extension_reason, _gate, _make_packets
from training.m693_data import build_cases


def test_overfit_gate_needs_two_consecutive_correct_and_distinct_pairs():
    good = dict(both_full=15, correct_change=15, same_answer=1)
    assert not _gate([good])
    assert _gate([good, good])
    assert not _gate([good, {**good, 'both_full': 14}])
    assert not _gate([good, {**good, 'same_answer': 2}])


def test_extension_rejects_loss_only_progress_and_requires_pair_evidence():
    baseline = dict(both_full=0, both_teacher_positive=2, train_CE=2.0)
    middle = {**baseline, 'train_CE': 1.0}
    assert _extension_reason([baseline, middle, {**baseline, 'train_CE': 0.01}]) is None
    assert _extension_reason([baseline, middle, {**baseline, 'both_full': 2}])
    assert _extension_reason([baseline, middle, {**baseline, 'both_teacher_positive': 7}]) is None
    assert _extension_reason([baseline, middle, {**baseline, 'both_teacher_positive': 8}])


def test_schedule_preserves_isolated_pairs_and_covers_all_groups():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    cases = build_cases('train', 2, tokenizer)
    packets = _make_packets(cases, tokenizer, steps=4, seed=69313)
    repeat = _make_packets(cases, tokenizer, steps=4, seed=69313)
    for (ids, labels, groups), (other_ids, other_labels, other_groups) in zip(packets, repeat, strict=True):
        assert ids.shape == labels.shape == (16, 256)
        assert groups == other_groups and len(set(groups)) == 8
        assert np.array_equal(ids, other_ids) and np.array_equal(labels, other_labels)
        assert np.all((labels == tokenizer.eos_token_id).sum(-1) == 1)
        for index in range(0, len(ids), 2):
            assert not np.array_equal(ids[index], ids[index + 1])
    assert len(set(packets[0][2]) | set(packets[1][2])) == 16
