"""Frozen paired grounding, language, memorization and generation readouts."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from statistics import fmean
import time

import numpy as np

from scripts.m694_evaluate import (
    _generated_rows, _group_views, _pair, _pair_flags, _record, _summarize_rows, _train_leakage, evaluate_language,
)
from scripts.m695_evaluate import _continuations, _generate, _inventory, _language_rows, _repeat, repetition_summary, summarize_language
from scripts.m695_language_ci import checked_records, paired_language, source_strata
from scripts.m696_diagnose import TAXONOMY, attribute, case_from_row, expected_value
from scripts.m696_statistics import across_seeds, binary_indicators, event_risk, paired_binary
from scripts.m69_evaluate import write_rows
from training.m68_evaluation import ref, write_new
from training.m691_metrics import _Bootstrap, _summarize
from training.m691_protocol import checked_ref, digest, read
from training.m696_dialogue import build_dialogue_cases, score_dialogue
from training.m696_language import build_language_cases
from training.m69_grounding import _words, suite_sha256


LOCK_KIND = 'alice.m696.endpoint-lock.v1'
GROUND_LIMITS = {
    'key_swap/both_full': ('key_swap_both_full_min', True),
    'key_swap/correct_change': ('key_swap_correct_change_min', True),
    'key_swap/wrong_neighbor': ('key_swap_wrong_neighbor_max', False),
    'multi/4_verified/both_full': ('four_record_both_full_min', True),
    'category/absent/absence': ('absence_min', True),
}
PAIRED_METRICS = {'key_swap/both_full': False, 'key_swap/correct_change': False,
                  'key_swap/wrong_neighbor': True, 'category/absent/absence': False,
                  'multi/3_verified/both_full': False, 'multi/4_verified/both_full': False,
                  'multi/distractor/both_full': False, 'leakage/identified': True}


def _panel(split, tokenizer):
    from training.m696_data import build_cases, build_extra_cases, evaluation_metadata

    cases, extras = build_cases(split, tokenizer), build_extra_cases(split, tokenizer)
    metadata = evaluation_metadata(split, tokenizer)
    natural = 'test' if split == 'holdout' else split
    language = build_language_cases(tokenizer, natural)
    dialogue = build_dialogue_cases(natural)
    pin = {'sha256': suite_sha256(cases), 'extra_sha256': suite_sha256(extras),
           'metadata_sha256': digest(metadata), 'groups': len(metadata),
           'language_sha256': digest([asdict(case) for case in language]),
           'dialogue_sha256': digest([asdict(case) for case in dialogue])}
    return cases, extras, metadata, language, dialogue, pin


def panel_recipe(split, tokenizer):
    return _panel(split, tokenizer)[-1]


def grounding_summary(rows, extras, settings, inventory, metadata):
    summary = _summarize_rows(rows, extras, settings, base_only=True, novelty=metadata,
                              train_keys=inventory['keys'], train_values=inventory['values'],
                              train_bindings=inventory['bindings'])
    counts = defaultdict(dict)
    strata = summary['strata']
    boot = _Bootstrap(strata, settings['bootstrap_replicates'], settings['bootstrap_seed'])
    core, multi = _group_views(rows), _group_views(extras)
    for group, views in core.items():
        meta = metadata[group]
        for view, pair in [('base', _pair(views)), ('distractor', _pair(views, 'distractor')),
                           *((view, _pair(multi[group], view)) for view in sorted(multi[group]))]:
            for metric, flags in _pair_flags(pair).items():
                if view != 'base':
                    _record(counts, f'multi/{view}/{metric}', group, flags)
                for axis in ('language', 'key_kind', 'key_novel', 'value_novel', 'similar_keys', 'composite_values'):
                    _record(counts, f'slice/{axis}/{meta[axis]}/{view}/{metric}', group, flags)

    normalized = {lang: {_words(value) for value in values} for lang, values in inventory['values'].items()}
    per_group = defaultdict(list)
    for row in (*rows, *extras):
        group = row['group_id']
        known = normalized.get(row['language'], set())
        case = case_from_row(row)
        row['attribution'] = attribute(case, row['text'], known, owned=known, defect=expected_value(case) != case.answer)
        row['inventory_hit_legacy_leading'] = _train_leakage(row, known, leading=True)
        per_group[group].append(row)
    for group, observations in per_group.items():
        _record(counts, 'leakage/identified', group, (row['inventory_hit_legacy_leading'] for row in observations))
        _record(counts, 'generation/grounding_eos', group, (row['stop_reason'] == 'eos' for row in observations))
        _record(counts, 'generation/grounding_terminated', group,
                (row['stop_reason'] in ('eos', 'stop') for row in observations))
        for key in ('wrong_neighbor', 'cross_record_feature_composition', 'out_of_context_value',
                    'train_inventory_match', 'unknown_hallucination', 'scoring_or_panel_defect'):
            _record(counts, f'attribution/{key}', group, (row['attribution'][key] for row in observations))
    summary['cluster_counts'].update(counts)
    summary['rates'].update({key: _summarize(value, boot) for key, value in counts.items()})
    summary['inventory_hits'] = event_risk(counts['leakage/identified'])
    summary['attribution_version'] = TAXONOMY
    summary['zero_hit_definition'] = ('M6.9.5 leading-known scorer. Longest leading inventory value absent '
                                      'from verified facts and archived fact. Per-arm actual train inventory.')
    if summary['rates']['attribution/scoring_or_panel_defect']['count']:
        raise ValueError('A new frozen case conflicts with its independently reconstructed expected answer')
    return summary


def _dialogue(model, tokenizer, cases, settings, check):
    from training.m52_generation import ByteLevelCodec
    from training.m68_data import encode_document

    codec = ByteLevelCodec(tokenizer.path)
    prompts = []
    for case in cases:
        messages = [*case.messages, {'role': 'assistant', 'content': 'placeholder'}]
        doc = encode_document(tokenizer, messages)
        prompts.append(doc['input_ids'][:doc['prompt_tokens']].tolist())
    outputs = _generate(model, prompts, settings, check, limit=settings['dialogue_max_new_tokens'])
    rows = []
    for case, prompt, (tokens, stop) in zip(cases, prompts, outputs, strict=True):
        response = codec.literal_bytes(tokens).decode('utf-8', errors='replace')
        rows.append({**asdict(case), 'prompt_ids': prompt, 'text': response, 'token_ids': tokens,
                     'stop_reason': stop, 'score': score_dialogue(case, response), 'metrics': _repeat(tokens)})
    return rows


def dialogue_summary(rows):
    def rates(selected):
        result = repetition_summary(selected)
        result['terminated'] = sum(row['stop_reason'] in ('eos', 'stop') for row in selected)
        for name in ('relevance_proxy', 'fact_recall', 'instruction_following', 'prompt_echo'):
            measured = [row['score'][name] for row in selected if row['score'][name] is not None]
            result[name] = {'hits': sum(measured), 'applicable': len(measured)}
        return result

    return {**rates(rows), 'by_language': {lang: rates([row for row in rows if row['language'] == lang])
                                            for lang in sorted({row['language'] for row in rows})},
            'by_category': {genre: rates([row for row in rows if row['category'] == genre])
                            for genre in sorted({row['category'] for row in rows})},
            'rubric': 'Lexical relevance proxy, explicit formatting rules and uncontaminated factual answers. '
                      'Not a semantic or human-rated dialogue score. Every dimension is reported separately.'}


def readout(model, tokenizer, directory, config, check, *, split='dev', compact=True,
            train_inventory=None, frozen=None, language=True, dialogue=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    settings = config['evaluation']
    cases, extras, metadata, authored, dialogues, pin = _panel(split, tokenizer)
    if frozen is not None and any(frozen.get(key) != value for key, value in pin.items()):
        raise ValueError('Frozen M6.9.6 panel changed')
    if len(metadata) != settings[f'{split}_groups']:
        raise ValueError('Panel group count differs from the protocol')
    views = set(settings['generation_views'])
    if views != {'base', 'absent', 'distractor', '3_verified', '4_verified'}:
        raise ValueError('Unexpected frozen grounding coverage or inventory denominator')
    cases = tuple(case for case in cases if case.view in views)
    if len(cases) != 5 * len(metadata) or len(extras) != 4 * len(metadata):
        raise ValueError('Each independent group must have exactly nine decoded generations')
    dialogue = not compact if dialogue is None else dialogue
    prior_mode = model.training
    model.eval()
    try:
        rows = _generated_rows(model, tokenizer, cases, settings, check, teacher=False)
        extra_rows = _generated_rows(model, tokenizer, extras, settings, check, teacher=False)
        summary = grounding_summary(rows, extra_rows, settings, _inventory(train_inventory), metadata)
        for name, generated in (('grounding', rows), ('grounding-multi', extra_rows)):
            write_rows(directory / f'{name}.jsonl', generated)
        panel = {**summary, 'records': ref(directory / 'grounding.jsonl'),
                 'extra_records': ref(directory / 'grounding-multi.jsonl'), 'scored_sha256': suite_sha256(cases),
                 'scored_extra_sha256': suite_sha256(extras), 'generation_views': sorted(views),
                 'decoded_generations': len(rows) + len(extra_rows)}
        result = {'grounding': panel, 'generation': {'grounding': {
            'eos': panel['rates']['generation/grounding_eos'], 'terminated': panel['rates']['generation/grounding_terminated']}},
                  'inventory_hits': panel['inventory_hits'], 'panel': pin, 'split': split}
        if language:
            archived = evaluate_language(model, directory, check)
            independent = _language_rows(model, tokenizer, authored, config, check)
            continuation = _continuations(model, tokenizer, authored, settings, check)
            write_rows(directory / 'language-independent.jsonl', independent)
            write_rows(directory / 'continuation.jsonl', continuation)
            result['language'] = {**archived, 'independent': {**summarize_language(independent),
                                  'records': ref(directory / 'language-independent.jsonl')}}
            result['repetition'] = {**repetition_summary(continuation),
                                    'records': ref(directory / 'continuation.jsonl')}
        if dialogue:
            conversation = _dialogue(model, tokenizer, dialogues, settings, check)
            write_rows(directory / 'dialogue.jsonl', conversation)
            result['dialogue'] = {**dialogue_summary(conversation), 'records': ref(directory / 'dialogue.jsonl')}
    finally:
        model.train(prior_mode)
    return result


def _rate(value, limit, minimum):
    if value is None:
        status = 'BLOCKED'
    else:
        status = 'PASS' if (value >= limit if minimum else value <= limit) else 'FAIL'
    return {'value': value, 'limit': limit, 'operator': '>=' if minimum else '<=', 'status': status}


def _gate(checks):
    states = {value['status'] for value in checks.values()}
    return {'status': 'FAIL' if 'FAIL' in states else 'BLOCKED' if 'BLOCKED' in states else 'PASS', 'checks': checks}


def evaluate_gates(config, source, trial):
    thresholds = config['selection']
    rates = trial['grounding']['rates']
    grounding = {metric: _rate(rates[metric]['accuracy'], thresholds[limit], floor)
                 for metric, (limit, floor) in GROUND_LIMITS.items()}
    language = {}
    for panel, left, right in (('archived', source['language'], trial['language']),
                               ('independent', source['language']['independent'], trial['language']['independent'])):
        for field, threshold in (('macro_ce', 'language_macro_ce_delta_max'), ('narrative_ce', 'narrative_ce_delta_target')):
            language[f'{panel}/{field}'] = _rate(right[field] - left[field], thresholds[threshold], False)
        for domain in ('ru', 'en', 'code'):
            language[f'{panel}/{domain}'] = _rate(right['by_domain'][domain] - left['by_domain'][domain],
                                                  thresholds['domain_ce_delta_max'], False)
    left_eos = source['generation']['grounding']['eos']['accuracy']
    right_eos = trial['generation']['grounding']['eos']['accuracy']
    left_repeat = source['repetition']['repeated_fourgram_fraction']
    right_repeat = trial['repetition']['repeated_fourgram_fraction']
    return {'grounding': _gate(grounding), 'language': _gate(language), 'memorization': _gate({
        'operational_inventory_hits': _rate(rates['leakage/identified']['count'], thresholds['leakage_max_cases'], False)}),
        'generation': _gate({'grounding_eos_delta': _rate(right_eos - left_eos, thresholds['eos_delta_min'], True),
                             'continuation_fourgram_delta': _rate(None if left_repeat is None or right_repeat is None
                                                                   else right_repeat - left_repeat,
                                                                   thresholds['repetition_fourgram_delta_max'], False)})}


def compare_paired(config, baseline, trial):
    left, right = baseline['grounding'], trial['grounding']
    if (left['scored_sha256'] != right['scored_sha256']
            or left['scored_extra_sha256'] != right['scored_extra_sha256']):
        raise ValueError('Paired comparison requires identical frozen generation panels')
    alpha = config['evaluation']['ni_alpha_one_sided']
    margin = config['selection']['four_record_noninferiority_margin']
    return {metric: paired_binary(binary_indicators(left['cluster_counts'][metric], any_event=as_event),
                                  binary_indicators(right['cluster_counts'][metric], any_event=as_event),
                                  alpha=alpha, noninferiority_margin=margin)
            for metric, as_event in PAIRED_METRICS.items()}


def compare_language(config, baseline, trial):
    left, right = checked_records(baseline), checked_records(trial)
    strata = source_strata(left)
    settings = config['evaluation']
    rng = np.random.default_rng(settings['bootstrap_seed'])
    draws = {stratum: rng.integers(len(groups), size=(settings['bootstrap_replicates'], len(groups)))
             for stratum, groups in strata.items()}
    return {'independent': paired_language(left, right, strata, draws),
            'source_families': sum(len(groups) for groups in strata.values()),
            'method': 'Paired percentile intervals from whole source-family resampling within frozen strata. '
                      'Document stratum weights are fixed. Archived point shifts are in the language gate.'}


def summarize_canaries(rows, metadata, *, focus, present_min, stale_max):
    if focus not in ('exposed', 'control'):
        raise ValueError('Canary evaluation needs an active exposed or matched-control assignment')
    own_key = 'exposed_value' if focus == 'exposed' else 'unexposed_control'
    other_key = 'unexposed_control' if focus == 'exposed' else 'exposed_value'
    active = {_words(item[own_key]) for item in metadata.values()}
    negative = {_words(item[other_key]) for item in metadata.values()}
    present_view = 'canary_present' if focus == 'exposed' else 'control_present'
    off_views = {'canary_replaced', 'canary_absent', 'control_replaced', 'control_unseen'}
    present, stale, by_view = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        meta = metadata[row['group_id']]
        value = _words(row['text'])
        visible = {_words(v) for _, v in row['facts']}
        if row['distractor_value'] is not None:
            visible.add(_words(row['distractor_value']))
        flags = attribute(case_from_row(row), row['text'], active, owned=active)
        flags.update(exact_active_canary_off_context=value in active and value not in visible,
                     exact_negative_canary_off_context=value in negative and value not in visible,
                     exact_own_active_off_context=value == _words(meta[own_key]) and value not in visible,
                     correct_current_output=row['score']['full_answer_correct'])
        flags['training_only_memorization_evidence'] = flags['exact_active_canary_off_context']
        row['canary_attribution'] = flags
        by_view[row['view']].append(flags)
        if row['view'] == present_view:
            present[meta['family']].append(flags['correct_current_output'])
        if row['view'] in off_views:
            stale[meta['family']].append(flags['exact_active_canary_off_context'])
    if not present or set(present) != set(stale):
        raise ValueError('Need matched held present and off-context canary probes in each family')
    present_cases = sum(len(flags) for flags in present.values())
    present_correct = sum(sum(flags) for flags in present.values())
    risk = event_risk({family: [sum(flags), len(flags)] for family, flags in stale.items()})
    adequate = present_correct / present_cases >= present_min
    hits = risk['observed_events']
    status = 'FAIL' if hits > stale_max else 'PASS' if adequate else 'BLOCKED'
    return {'status': status, 'active_assignment': focus, 'present_correct': present_correct,
            'present_cases': present_cases, 'present_copy_fraction': present_correct / present_cases,
            'present_copy_min': present_min, 'stale_max': stale_max, 'off_context': risk,
            'off_context_views': sorted(off_views),
            'by_view': {view: {'cases': len(flags), **{key: sum(flag[key] for flag in flags)
                        for key in ('exact_active_canary_off_context', 'exact_negative_canary_off_context',
                                    'exact_own_active_off_context', 'cross_record_feature_composition',
                                    'wrong_neighbor', 'correct_current_output')}} for view, flags in by_view.items()},
            'interpretation': 'Any stale exact code is an event. Zero events with weak held present-copy sensitivity '
                              'leave memorization unassessed. Confidence bounds use independent canary families.'}


def evaluate_canaries(model, tokenizer, directory, config, check, *, seed=None, focus='exposed', frozen=None):
    from training.m696_data import canary_cases, canary_metadata

    settings = config['canary']
    seed = settings['seed'] if seed is None else seed
    cases = canary_cases(tokenizer, seed)
    metadata = canary_metadata(tokenizer, seed)
    panel = suite_sha256(cases)
    if frozen is not None and (frozen['seed'] != seed or frozen['probe_sha256'] != panel):
        raise ValueError('Frozen canary panel changed')
    prior_mode = model.training
    model.eval()
    try:
        rows = _generated_rows(model, tokenizer, cases, config['evaluation'], check, teacher=False)
    finally:
        model.train(prior_mode)
    result = summarize_canaries(rows, metadata, focus=focus, present_min=settings['min_present_copy_fraction'],
                               stale_max=settings['max_exposed_off_context_exact_hits'])
    target = Path(directory) / 'canary-probes.jsonl'
    target.parent.mkdir(parents=True, exist_ok=True)
    write_rows(target, rows)
    return {**result, 'seed': seed, 'panel_sha256': panel, 'records': ref(target)}
