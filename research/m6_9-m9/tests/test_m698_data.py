import pytest

from alice.native.tokenizer import NativeTokenizer
from training.m68_data import encode_document
from training.m68_evaluation import ROOT
from training.m698_data import LexicallyDiverseHardStream, paired_packets, skeleton_sha256
from training.m698_lexicon import LANGUAGES, WIDTHS, lexical_geometry, lexical_identity, lexical_inventory


@pytest.fixture(scope='module')
def tokenizer():
    return NativeTokenizer(ROOT/'models/m3_tokenizer/tokenizer.json')


def test_lexical_reservations_are_measured_and_disjoint(tokenizer):
    catalog = lexical_inventory(tokenizer)
    for language in LANGUAGES:
        used = set()
        for split, sections in catalog['pools'].items():
            for width in WIDTHS:
                pool = sections[language][width]
                assert len(pool) >= (32 if split != 'train' else 20)
                identities = set(map(lexical_identity, pool))
                assert len(identities) == len(pool) and not used.intersection(identities)
                used.update(identities)
                for value in pool:
                    entry = catalog['types'][language][lexical_identity(value)]
                    assert entry['bpe'] == width == lexical_geometry(tokenizer, language, value)[0]
                    assert entry['tokenizer_source_count'] >= 2 and entry['partition'] == split


@pytest.mark.parametrize('seed', (69411, 69423, 69637))
def test_d1_preserves_frozen_d0_mechanics_and_each_encoded_row(tokenizer, seed):
    parents = set()
    changed_values = 0
    views = set()
    forbidden = {
        lang: {lexical_identity(value) for split in ('dev', 'holdout')
               for values in lexical_inventory(tokenizer)['pools'][split][lang].values() for value in values}
        for lang in LANGUAGES
    }
    for baseline, trial, stream in paired_packets(tokenizer, seed, 24):
        ids = {case.group_id for case in baseline}
        assert not parents.intersection(ids) and len(ids) == 3 and len(trial) == 14
        parents.update(ids)
        assert skeleton_sha256(baseline) == skeleton_sha256(trial)
        for old, new in zip(baseline, trial, strict=True):
            views.add(old.view)
            assert old.case_id == new.case_id and old.query_key == new.query_key and old.position == new.position
            left, right = (encode_document(tokenizer, case.messages) for case in (old, new))
            assert (left['prompt_tokens'], left['response_tokens'], left['supervised_targets']) == (
                right['prompt_tokens'], right['response_tokens'], right['supervised_targets'])
            assert not forbidden[new.language].intersection(lexical_identity(value) for _, value in new.facts)
            if old.value != new.value:
                assert ' ' not in old.value and ' ' not in new.value
                changed_values += 1
    assert {'value_swap', 'reordered', 'neighbor_mutation', 'absent', 'base'} <= views
    assert changed_values > 40 and stream.coverage()['reserved_one_shot_verified']


def test_remapping_is_deterministic_and_keeps_sequence_state(tokenizer):
    left, right, stream = next(paired_packets(tokenizer, 69423, 1))
    retrial = LexicallyDiverseHardStream(tokenizer, 69423)
    assert retrial.remap(0, left) == right
    assert retrial.coverage() == stream.coverage()
    with pytest.raises(ValueError, match='successive'):
        retrial.remap(0, left)
