"""Value scoring uses the intended shifted targets and independent rows."""

from pathlib import Path

import numpy as np
import pytest

from alice.native.tokenizer import NativeTokenizer
from scripts.m692_decisions import finalize
from scripts.m692_evaluate import teacher_document
from training.m692_data import build_evaluation_cases


ROOT = Path(__file__).resolve().parents[1]


def test_independent_teacher_answers_share_prefix_and_exclude_eos_from_value():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    case = next(case for case in build_evaluation_cases('dev', tokenizer) if case.category == 'expanded')
    wrong, = (value for key, value in case.facts if key != case.query_key)
    pos, offset_pos, n_pos = teacher_document(tokenizer, case, case.value)
    neg, offset_neg, n_neg = teacher_document(tokenizer, case, wrong)
    assert offset_pos == offset_neg
    assert np.array_equal(pos['input_ids'][:offset_pos + 1], neg['input_ids'][:offset_neg + 1])
    for packet, offset, n, value in ((pos, offset_pos, n_pos, case.value), (neg, offset_neg, n_neg, wrong)):
        assert np.all(packet['labels'][:offset] == -100)
        assert packet['labels'][offset:offset + n].tolist() == tokenizer.encode_user_text(value)
        assert offset + n < len(packet['labels']) - 1
        assert int(packet['labels'][-1]) == tokenizer.eos_token_id


def test_holdout_lock_requires_positive_pilot_replication():
    pilot = {'need_replication': True, 'checkpoints': {'source': 0, 'A': 1, 'B': 2}}
    with pytest.raises(ValueError, match='Replicate'):
        finalize(pilot)
    pilot['checkpoints'].update(A2=3, B2=4)
    assert finalize(pilot)['kind'] == 'alice.m692.final-endpoints.v1'
