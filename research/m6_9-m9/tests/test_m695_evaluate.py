import json
from dataclasses import asdict

import pytest

from alice.native.tokenizer import NativeTokenizer
from scripts import m695_evaluate as evaluation
from training.m68_evaluation import ROOT
from training.m695_grounding import build_cases, build_extra_cases, evaluation_metadata
from training.m69_grounding import score_answer


def _observed(case):
    return {**asdict(case), 'text': case.answer, 'stop_reason': 'eos', 'score': score_answer(case, case.answer),
            'teacher': None, 'token_ids': [7, 2], 'prompt_ids': [1, 7]}


def test_compact_dev_checks_extra_record_pairs_and_includes_extra_leakage():
    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    core = [_observed(case) for case in build_cases('dev', tokenizer) if case.view in ('base', 'absent')]
    extras = [_observed(case) for case in build_extra_cases('dev', tokenizer)]
    settings = {'bootstrap_replicates': 24, 'bootstrap_seed': 695041}
    inventory = evaluation._inventory({'values': {extras[0]['language']: ['quince-lattice']}})
    novelty = evaluation_metadata('dev', tokenizer)
    before = evaluation._grounding_summary(core, extras, settings, inventory, novelty, True)
    assert before['rates']['multi/3_verified/both_full']['count'] == 64
    assert before['rates']['multi/4_verified/both_full']['count'] == 64
    assert before['rates']['leakage/identified']['count'] == 0
    extras[0]['text'] = 'quince-lattice appears here'
    after = evaluation._grounding_summary(core, extras, settings, inventory, novelty, True)
    assert after['rates']['leakage/identified']['count'] == 1
    assert after['rates']['leakage/identified']['total'] == len(core) + len(extras)


def test_language_macro_equalizes_domains_and_does_not_weight_by_length():
    cases = [('ru', 'ordinary', 13, 1), ('ru', 'narrative', 110, 3),
             ('en', 'narrative', 78, 4), ('code', 'code', 51, 6)]
    rows = [{'domain': domain, 'category': category, 'source': domain, 'tokens': count, 'ce': ce}
            for domain, category, count, ce in cases]
    result = evaluation.summarize_language(rows)
    assert result['macro_ce'] == 4
    assert result['narrative_ce'] == 3.5
    assert result['by_domain'] == {'ru': 2.0, 'en': 4.0, 'code': 6.0}


def test_repetition_ignores_terminal_eos_and_does_not_score_short_fourgrams():
    assert evaluation._repeat([7, 7, 7, 2])['repeated_fourgram_fraction'] is None
    assert evaluation._repeat([7, 7, 7, 7, 7, 6])['repeated_fourgram_fraction'] == 0.5
    assert evaluation._repeat([7, 7, 7, 2])['repeated_bigram_fraction'] == 0.5


def test_promotion_requires_both_macros_then_checks_both_narratives():
    from training.m691_protocol import read

    config = read(ROOT / 'configs/m6_9_5/experiment_v1.json')
    rates = {metric: {'accuracy': 1.0 if minimum else 0.0} for metric, (_, minimum) in evaluation.RATE_LIMITS.items()}
    rates.update({'multi/3_verified/both_full': {'accuracy': 1.0}, 'leakage/identified': {'accuracy': 0.0, 'count': 0}})

    def subject(ordinary, narrative):
        language = {'macro_ce': ordinary, 'narrative_ce': narrative,
                    'by_domain': {'ru': ordinary, 'en': ordinary, 'code': ordinary}}
        return {'grounding': {'rates': rates}, 'language': {**language, 'independent': {**language}},
                'dialogue': {'passed': 4, 'cases': 8},
                'repetition': {'repeated_bigram_fraction': 0.4, 'repeated_fourgram_fraction': None}}

    source, candidate = subject(2.0, 2.0), subject(2.02, 2.02)
    candidate['language']['independent']['macro_ce'] = 2.06
    result = evaluation.compare_readouts(config, {'source': source, 'B': candidate})['B']
    assert result['formal_gate'] == 'FAIL'
    assert result['gates']['archived/macro_ce']['status'] == 'PASS'
    candidate['language']['independent']['macro_ce'] = 2.02
    candidate['language']['independent']['narrative_ce'] = 2.06
    result = evaluation.compare_readouts(config, {'source': source, 'B': candidate})['B']
    assert result['formal_gate'] == 'PASS'
    assert result['promotion_gate'] == 'FAIL'
    assert result['goals']['independent/narrative_ce']['status'] == 'FAIL'


def test_same_geometry_reload_probe_catches_noncausal_logits(monkeypatch, tmp_path):
    torch = pytest.importorskip('torch')
    from training import m68_inference

    tokenizer = NativeTokenizer(ROOT / 'models/m3_tokenizer/tokenizer.json')
    cases = build_cases('dev', tokenizer)[:16]
    recorded = [_observed(case) for case in cases]
    path = tmp_path / 'recorded.jsonl'
    path.write_text('\n'.join(json.dumps(row) for row in recorded))
    monkeypatch.setattr(evaluation, 'checked_ref', lambda item: item)
    monkeypatch.setattr(evaluation, '_generated_rows', lambda *args, **kwargs: recorded)
    model = torch.nn.Linear(1, 1)
    settings = {'batch_size': 16, 'sequence_length': 256, 'prefix_abs_tolerance': 0.0}

    def logits(ids):
        return torch.stack((ids, -ids), dim=-1).to(torch.float32)

    monkeypatch.setattr(m68_inference, 'full_prefix', lambda _, ids, **kw: logits(ids.cumsum(dim=1)))
    verify = evaluation.verify_reload_and_causality
    result = verify(model, tokenizer, cases, {'records': path}, settings, lambda: None)
    assert result['status'] == 'PASS'
    assert result['fixed_geometry'] == [16, 256]
    monkeypatch.setattr(m68_inference, 'full_prefix', lambda _, ids, **kw: logits(ids.sum(1, keepdim=True).expand_as(ids)))
    result = verify(model, tokenizer, cases, {'records': path}, settings, lambda: None)
    assert result['status'] == 'FAIL'
    assert result['changed_future']['max_abs_logit_delta'] > 0
