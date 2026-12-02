from dataclasses import replace
import json

from alice.native.tokenizer import NativeTokenizer
from scripts.m696_diagnose import (
    OLD5, ROOT, attribute, case_from_row, expected_value, interventions, record_bounds, score_check, select_sources,
)
from training.m52_generation import ByteLevelCodec
from training.m68_data import encode_document
from training.m69_grounding import _words


def green_mask_row():
    stream = OLD5 / 'holdout-v1/repeat/grounding.jsonl'
    with stream.open() as handle:
        return next(row for row in map(json.loads, handle) if row['case_id'] == '695-holdout-en-0005-distractor-0')


def test_composition_inventory_and_memorization_remain_separate():
    case = case_from_row(green_mask_row())
    inventory = {_words('green mask')}
    attribution = attribute(case, 'green mask', inventory, owned=inventory)
    assert attribution['cross_record_feature_composition']
    assert attribution['out_of_context_value']
    assert attribution['train_inventory_match'] and attribution['owned_train_inventory_match']
    assert attribution['composition_sources'] == [{'left': 'green', 'left_record': ['verified', 'Faith'],
                                                   'right': 'mask', 'right_record': ['verified', 'Rose']}]
    assert attribution['training_only_memorization_evidence'] is None
    assert not attribution['wrong_neighbor']
    assert attribute(case, 'green floor', ())['wrong_neighbor']
    assert attribute(case, 'Unknown.', ())['false_refusal']
    assert attribute(case, 'orange gazebo', ())['unknown_hallucination']


def test_counterfactual_rebuild_preserves_each_single_intervention():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    case = case_from_row(green_mask_row())
    variants = dict(interventions(case, tokenizer))
    assert variants['original'] == case
    other = case.facts[0][0]
    target = case.facts[1][0]
    assert (other, target) == ('Faith', 'Rose')
    swapped = variants['key_swap_record_0']
    assert swapped.query_key == other and swapped.context == case.context and swapped.answer == 'green floor'
    swapped = variants['value_swap_record_0']
    assert swapped.query_key == target and swapped.answer == 'green floor'
    assert variants['drop_archive'].facts == case.facts and variants['drop_archive'].archive_key is None
    assert variants['drop_record_0'].facts == (case.facts[1],)
    edited = variants['replace_one_word_record_0']
    assert edited.facts[1] == case.facts[1] and edited.facts[0][1].split()[-1] == 'floor'
    assert edited.facts[0][1].split()[0] != 'green'
    assert expected_value(variants['reorder_reverse']) == case.answer


def test_historical_panel_score_and_byte_boundaries_round_trip():
    row = green_mask_row()
    case = case_from_row(row)
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    codec = ByteLevelCodec(tokenizer.path)
    doc = encode_document(tokenizer, case.messages)
    assert score_check(case, row, doc, codec)['all_pass']
    assert not score_check(replace(case, answer='secret'), row, doc, codec)['all_pass']
    boundaries = record_bounds(case, doc, row['prompt_ids'], tokenizer, codec)
    assert [b['value'] for b in boundaries] == ['blue letter', 'green floor', 'red mask']
    raw = codec.literal_bytes(row['prompt_ids'])
    for bound in boundaries:
        start, end = bound['byte_span']
        assert raw[start:end].decode() == bound['value']


def test_historical_four_record_population_is_complete():
    packs, _ = select_sources()
    counts = {(model, panel): len(errors) for (model, _), inputs in packs.items()
              for panel, _, _, _, _, _, errors in inputs if errors}
    assert counts == {('B', 'M6.9.5 holdout'): 6, ('C', 'M6.9.5 holdout'): 8,
                      ('historical_B', 'M6.9.5 holdout'): 2, ('repeat', 'M6.9.5 holdout'): 5,
                      ('B', 'M6.9.4 original holdout'): 8, ('B_repeat', 'M6.9.4 original holdout'): 9}
