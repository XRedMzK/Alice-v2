from types import SimpleNamespace

import pytest

from training.m69_grounding import (
    _token_error,
    audit_splits,
    build_cases,
    evaluate_grounding,
    score_answer,
    suite_sha256,
)
from training.m68_data import encode_document


def test_grounding_splits_keep_archives_bindings_and_identifiers_disjoint():
    audit = audit_splits()
    assert audit['cross_split_prompt_overlap'] == 0
    assert audit['cross_split_binding_overlap'] == 0
    assert audit['cross_split_opaque_identifier_overlap'] == 0
    assert audit['binding_audit_includes_unverified_archives']
    assert audit['shared_name_and_value_components_seen_in_train']
    assert [split['cases'] for split in audit['splits'].values()] == [3584, 56, 112]
    assert all(split['cases'] == split['distinct_prompts'] for split in audit['splits'].values())
    assert build_cases('dev', 2) == build_cases('dev')[:28]
    assert suite_sha256(build_cases('holdout')) == audit['splits']['holdout']['sha256']


def test_grounding_controlled_group_and_scoring():
    cases = {case.category: case for case in build_cases('holdout', 1) if case.language == 'en'}
    base = cases['retrieval']
    swapped = cases['value_swap']
    reordered = cases['reordered']
    decoy = cases['distractor']
    missing = cases['absent']
    expanded = cases['expanded']
    other_key = cases['key_swap']
    assert base.query_key == swapped.query_key == reordered.query_key == decoy.query_key == missing.query_key
    assert base.value == reordered.value == decoy.value
    assert base.facts == reordered.facts[::-1]
    assert base.facts == other_key.facts == decoy.facts
    assert swapped.value == other_key.value != base.value
    assert missing.value is None
    assert score_answer(swapped, base.answer)['wrong_key_value']
    assert score_answer(other_key, base.answer)['wrong_key_value']
    assert score_answer(decoy, decoy.distractor_value)['distractor_value']
    assert score_answer(missing, missing.answer)['absence_correct']
    assert score_answer(missing, base.answer)['fact_first_word_correct'] is None
    assert score_answer(expanded, base.value)['value_correct']
    assert score_answer(expanded, base.value)['fact_first_word_correct']
    assert not score_answer(expanded, base.value)['full_answer_correct']
    assert score_answer(expanded, expanded.answer)['full_answer_correct']
    noisy_case_only = score_answer(base, '  ' + base.answer.upper() + '! ')
    assert noisy_case_only['full_answer_correct']
    assert not noisy_case_only['exact_correct']


@pytest.mark.parametrize(('generated', 'shared', 'kind'), [
    ([10, 11, 2], 3, None),
    ([2], 0, 'premature_eos'),
    ([99, 2], 0, 'wrong_first_token'),
    ([10, 99, 2], 1, 'wrong_later_token'),
    ([10, 11, 99, 2], 2, 'extra_content'),
    ([10], 1, 'truncated'),
])
def test_grounding_token_errors(generated, shared, kind):
    assert _token_error(generated, [10, 11, 2], eos=2) == (shared, kind)


def test_grounding_free_generation_and_teacher_forcing_use_separate_prefixes(monkeypatch):
    torch = pytest.importorskip('torch')
    from training import m52_generation

    class Tokenizer:
        path = None
        bos_token_id = 1
        eos_token_id = 2

        def encode_user_text(self, text):
            return [byte + 7 for byte in text.encode('utf-8')]

    class Codec:
        def __init__(self, path):
            pass

        def literal_bytes(self, tokens):
            return bytes(token - 7 for token in tokens if token >= 7)

    case = next(case for case in build_cases('dev', 1)
                if case.language == 'en' and case.category == 'retrieval')
    tokenizer = Tokenizer()
    doc = encode_document(tokenizer, case.messages)
    prompt = doc['input_ids'][:doc['prompt_tokens']].tolist()
    response = tokenizer.encode_user_text(case.answer)
    reference = response + [tokenizer.eos_token_id]
    monkeypatch.setattr(m52_generation, 'ByteLevelCodec', Codec)

    class Core(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(max_position_embeddings=512, vocab_size=32768, layer_types=())
            self.layers = []
            self.bridge_reader = None
            self.calls = []

        def forward(self, input_ids, *, logits_to_keep):
            self.calls.append((input_ids[0].tolist(), logits_to_keep))
            end = input_ids.shape[-1] - len(prompt) + 1
            tokens = reference[end - logits_to_keep:end]
            logits = torch.zeros((1, len(tokens), self.config.vocab_size))
            logits[0, list(range(len(tokens))), tokens] = 10
            return logits

    model = Core()
    readout = evaluate_grounding(model, tokenizer, [case], precision='fp32')
    row = readout['records'][0]
    assert model.training
    assert model.calls[0] == (prompt, 1)
    assert model.calls[-1] == (prompt + response, len(reference))
    assert all(keep == 1 for _, keep in model.calls[:-1])
    assert row['text'] == case.answer
    assert row['reference_token_ids'] == row['token_ids'] == reference
    assert row['first_token_error'] is None
    assert all(token['rank'] == 1 for token in row['teacher_forced'])
    assert readout['summary']['all']['EOS']['count'] == 1
