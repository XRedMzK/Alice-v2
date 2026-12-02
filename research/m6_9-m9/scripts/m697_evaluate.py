"""Fixed-geometry readouts for the M6.9.7 factorial binding experiment."""

from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.m694_evaluate import _generated_rows, _group_views, _pair, _pair_flags, _train_leakage, evaluate_language
from scripts.m695_evaluate import _continuations, _inventory, _language_rows, repetition_summary, summarize_language
from scripts.m696_diagnose import TAXONOMY, attribute, case_from_row, expected_value
from scripts.m696_evaluate import _dialogue, _gate, _rate, dialogue_summary, evaluate_gates as _retention_gates
from scripts.m696_statistics import binary_indicators, event_risk, paired_binary
from scripts.m69_evaluate import write_rows
from training.m68_evaluation import ref, write_new
from training.m691_metrics import _Bootstrap, _summarize
from training.m691_protocol import checked_ref, digest, read
from training.m697_dialogue import build_dialogue_cases
from training.m697_language import build_language_cases
from training.m69_grounding import _words, suite_sha256


LOCK_KIND = 'alice.m697.endpoint-lock.v1'
HOLDOUT_AUTHORIZATION = object()
VIEWS = {'base': 2, '3_verified': 3, '4_verified': 4}
RECORD_VIEWS = {count: view for view, count in VIEWS.items()}
PRIMARY = 'multi/4_verified/both_full'
ATTRIBUTIONS = ('wrong_neighbor', 'cross_record_feature_composition', 'out_of_context_value',
                'train_inventory_match', 'unknown_hallucination', 'false_refusal', 'scoring_or_panel_defect')
DESIGN_AXES = ('language', 'key_kind', 'key_novel', 'value_novel', 'similar_keys', 'composite_values',
               'diagnostic_subset', 'bpe_bin')
CRITICAL = ('hard_key', 'hard_value', 'combined', 'ru_novel_simple')


def critical_metric(stratum):
    return f'critical/{stratum}/4_verified/both_full'


def _ru_novel_simple(meta):
    return meta['language'] == 'ru' and meta['value_novel'] and not meta['composite_values']


def _expected_pair_views(split, meta):
    if split == 'holdout':
        return set(VIEWS)
    canonical = RECORD_VIEWS[meta['canonical_records']]
    if meta['diagnostic_subset'] in CRITICAL or _ru_novel_simple(meta):
        return {canonical, '4_verified'}
    return {canonical}


def _validate_panel(split, tokenizer, cases, metadata):
    cases = tuple(case for case in cases if case.view in ('absent', *VIEWS))
    if (len({case.case_id for case in cases}) != len(cases)
            or {case.group_id for case in cases} != set(metadata) or any(case.split != split for case in cases)):
        raise ValueError(f'Unexpected frozen {split} generation coverage')
    shapes = defaultdict(lambda: defaultdict(set))
    for case in cases:
        if case.key_slot in shapes[case.group_id][case.view]:
            raise ValueError('Repeated question slot')
        shapes[case.group_id][case.view].add(case.key_slot)
        count = (metadata[case.group_id]['canonical_records'] if case.view == 'absent' else VIEWS[case.view])
        if len(case.facts) != count:
            raise ValueError('Frozen case record count differs from its view')
    for group, views in shapes.items():
        pair_views = set(views) - {'absent'}
        if (len(views.get('absent', ())) != 1 or pair_views != _expected_pair_views(split, metadata[group])
                or any(views[view] != {0, 1} for view in pair_views)):
            raise ValueError('Each frozen pair must have the two query slots and one absence control per group')
    natural = 'test' if split == 'holdout' else split
    language, dialogue = build_language_cases(tokenizer, natural), build_dialogue_cases(natural)
    pin = {'sha256': suite_sha256(cases), 'metadata_sha256': digest(metadata), 'groups': len(metadata),
           'decoded_generations': len(cases), 'groups_by_view': {
               name: sum(name in views for views in shapes.values()) for name in (*VIEWS, 'absent')},
           'canonical_groups_by_view': {view: sum(meta['canonical_records'] == count for meta in metadata.values())
                                        for view, count in VIEWS.items()},
           'language_sha256': digest([asdict(case) for case in language]),
           'dialogue_sha256': digest([asdict(case) for case in dialogue])}
    return cases, metadata, language, dialogue, pin


@lru_cache(maxsize=4)
def _panel(split, tokenizer, seeds):
    from training.m697_data import build_panel

    options = {} if seeds is None else {'seeds': seeds}
    cases, metadata = build_panel(split, tokenizer, **options)
    return _validate_panel(split, tokenizer, cases, metadata)


def panel_recipe(split, tokenizer, seeds=None):
    """Hash the exact decoded grounding coverage before any evaluation."""
    return _panel(split, tokenizer, None if seeds is None else tuple(seeds))[-1]


def persist_panel(split, tokenizer, seeds, path):
    """Freeze the exact scored input fixture for reuse across fresh processes."""
    cases, metadata, _, _, pin = _panel(split, tokenizer, tuple(seeds))
    write_new(Path(path), {'kind': 'alice.m697.generation-inputs.v1', 'split': split, 'seeds': list(seeds),
                           'cases': [asdict(case) for case in cases], 'metadata': metadata})
    return {**pin, 'cases_file': ref(path)}


@lru_cache(maxsize=4)
def _sealed_panel(split, tokenizer, seeds, fixture_path, fixture_bytes, fixture_sha):
    files = {'path': fixture_path, 'bytes': fixture_bytes, 'sha256': fixture_sha}
    pack = read(checked_ref(files))
    if pack['kind'] != 'alice.m697.generation-inputs.v1' or pack['split'] != split or pack['seeds'] != list(seeds):
        raise ValueError('Frozen generation fixture does not identify this split and seed set')
    cases, metadata, language, dialogue, pin = _validate_panel(
        split, tokenizer, [case_from_row(row) for row in pack['cases']], pack['metadata'])
    return cases, metadata, language, dialogue, {**pin, 'cases_file': files}


def _frozen_panel(split, tokenizer, seeds, frozen):
    files = frozen.get('cases_file') if frozen else None
    if files is None:
        raise ValueError('Evaluation requires the frozen generation fixture')
    bundle = _sealed_panel(split, tokenizer, tuple(seeds), files['path'], files['bytes'], files['sha256'])
    if any(frozen.get(key) != value for key, value in bundle[-1].items()):
        raise ValueError('The generation fixture differs from the frozen protocol')
    return bundle


def evaluation_cases(split, tokenizer, seeds, *, frozen, authorization=None):
    if split == 'holdout' and authorization is not HOLDOUT_AUTHORIZATION:
        raise ValueError('Holdout cases for generation require the verified endpoint lock')
    return _frozen_panel(split, tokenizer, seeds, frozen)[0]


def _critical_names(meta):
    if meta['diagnostic_subset'] in CRITICAL:
        yield meta['diagnostic_subset']
    if meta['similar_keys']:
        yield 'similar_key_four'
    if _ru_novel_simple(meta):
        yield 'ru_novel_simple'


def _value_condition(meta):
    return ('novel' if meta['value_novel'] else 'familiar') + '_' + (
        'composite' if meta['composite_values'] else 'simple')


def _pair_counts(counts, group, view, rows, meta, known):
    flags = _pair_flags(rows)
    prefix = 'key_swap' if view == 'base' else f'multi/{view}'
    is_canonical = VIEWS[view] == meta['canonical_records']
    is_dev = rows[0]['split'] == 'dev'
    for metric, values in flags.items():
        if is_canonical or not is_dev:
            counts[f'{prefix}/{metric}'][group].extend(values)
        for axis in DESIGN_AXES:
            counts[f'slice/{axis}/{meta[axis]}/{view}/{metric}'][group].extend(values)
        counts[f'slice/value_condition/{_value_condition(meta)}/{view}/{metric}'][group].extend(values)
    for name in _critical_names(meta):
        for metric, values in flags.items():
            counts[f'critical/{name}/{view}/{metric}'][group].extend(values)
    n_novel = sum(_words(dict(row['facts'])[row['query_key']]) not in known for row in rows)
    for metric in ('both_full', 'correct_change', 'wrong_neighbor'):
        counts[f'observed/value/{n_novel}_novel/{view}/{metric}'][group].extend(flags[metric])
    for row in rows:
        row['coverage_role'] = ('canonical' if is_canonical else 'supplemental_critical' if is_dev else 'cross_length')
        width = len(row['reference_token_ids']) - 1  # M6.8 segmented answer followed by EOS.
        if width < 1 or row['reference_token_ids'][-1] != 2:
            raise ValueError('Grounding answer does not follow the frozen target-token ABI')
        row['reference_value_bpe_tokens'] = width
        row['reference_value_seen_in_training'] = _words(dict(row['facts'])[row['query_key']]) in known
        for name in (f'answer_bpe/{width}', f'answer_bpe_bin/{"one" if width == 1 else "multi"}'):
            counts[f'slice/{name}/{view}/full_answer'][group].append(row['score']['full_answer_correct'])
        counts[f'slice/position/{row["position"]}/{view}/full_answer'][group].append(row['score']['full_answer_correct'])


def grounding_summary(rows, settings, inventory, metadata):
    """All outcomes are generated. The case oracle verifies labels only."""
    grouped = _group_views(rows)
    if set(grouped) != set(metadata):
        raise ValueError('Outcome groups and data manifest differ')
    counts = defaultdict(lambda: defaultdict(list))
    known = {lang: {_words(value) for value in entries} for lang, entries in inventory['values'].items()}
    strata = {group: f'{meta["language"]}|{meta["key_kind"]}' for group, meta in metadata.items()}
    for group, views in grouped.items():
        meta = metadata[group]
        absence, = views['absent'].values()
        counts['category/absent/absence'][group].append(absence['score']['absence_correct'])
        counts[f'slice/language/{meta["language"]}/absent/absence'][group].append(absence['score']['absence_correct'])
        values = known.get(meta['language'], set())
        for view in views:
            if view in VIEWS:
                _pair_counts(counts, group, view, _pair(views, view), meta, values)
            for row in views[view].values():
                case = case_from_row(row)
                row['attribution'] = attribute(case, row['text'], values, owned=values,
                                               defect=expected_value(case) != case.answer)
                if row['attribution']['scoring_or_panel_defect']:
                    raise ValueError(f'Label oracle disagrees with frozen case {case.case_id}')
                row['inventory_hit_legacy_leading'] = _train_leakage(row, values, leading=True)
                counts['leakage/identified'][group].append(row['inventory_hit_legacy_leading'])
                counts['generation/grounding_eos'][group].append(row['stop_reason'] == 'eos')
                counts['generation/grounding_terminated'][group].append(row['stop_reason'] in ('eos', 'stop'))
                for key in ATTRIBUTIONS:
                    flag = row['attribution'][key]
                    counts[f'attribution/{key}'][group].append(flag)
                    counts[f'attribution/{key}/{meta["language"]}/{_value_condition(meta)}/{view}'][group].append(flag)
    clusters = {name: {group: [sum(flags), len(flags)] for group, flags in entries.items()}
                for name, entries in counts.items()}
    boot = _Bootstrap(strata, settings['bootstrap_replicates'], settings['bootstrap_seed'])
    return {'groups': len(grouped), 'decoded_generations': len(rows), 'strata': strata,
            'cluster_counts': clusters, 'rates': {name: _summarize(group, boot) for name, group in clusters.items()},
            'coverage_definition': 'Dev headline rates use canonical pairs. Dev critical and descriptive slices '
                                   'also include supplemental four-record pairs. Holdout headlines and slices use '
                                   'every declared paired context. Inventory and EOS use all generated rows.',
            'inventory_hits': event_risk(clusters['leakage/identified']), 'attribution_version': TAXONOMY,
            'zero_hit_definition': 'Longest leading owned train inventory value absent from verified and archive records.',
            'canary_evidence': {'status': 'UNASSESSED_NO_CONTROLLED_EXPOSURE', 'evaluated_generations': 0,
                                'definition': 'This matrix does not enroll training-only canaries.'}}


def readout(model, tokenizer, directory, config, check, *, split='dev', train_inventory=None, frozen=None,
            authorization=None):
    if split == 'holdout' and authorization is not HOLDOUT_AUTHORIZATION:
        raise ValueError('Holdout readout requires the verified endpoint lock')
    cases, metadata, language, dialogue, pin = _frozen_panel(split, tokenizer, config['training']['seeds'], frozen)
    settings = config['evaluation']
    if (pin['groups'] != settings[f'{split}_groups']
            or (settings['batch_size'], settings['sequence_length']) != (16, 256)):
        raise ValueError('The generation panel or B16×T256 geometry differs from the frozen protocol')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prior_mode = model.training
    model.eval()
    try:
        rows = _generated_rows(model, tokenizer, cases, settings, check, teacher=False)
        grounding = grounding_summary(rows, settings, _inventory(train_inventory), metadata)
        write_rows(directory / 'grounding.jsonl', rows)
        grounding.update(records=ref(directory / 'grounding.jsonl'), scored_sha256=pin['sha256'])
        archived = evaluate_language(model, directory, check)
        independent = _language_rows(model, tokenizer, language, config, check)
        continuation = _continuations(model, tokenizer, language, settings, check)
        conversation = _dialogue(model, tokenizer, dialogue, settings, check)
        for name, values in (('language-independent', independent), ('continuation', continuation),
                             ('dialogue', conversation)):
            write_rows(directory / f'{name}.jsonl', values)
        return {'split': split, 'panel': pin, 'grounding': grounding, 'inventory_hits': grounding['inventory_hits'],
                'language': {**archived, 'independent': {**summarize_language(independent),
                             'records': ref(directory / 'language-independent.jsonl')}},
                'repetition': {**repetition_summary(continuation), 'records': ref(directory / 'continuation.jsonl')},
                'dialogue': {**dialogue_summary(conversation), 'records': ref(directory / 'dialogue.jsonl')},
                'generation': {'grounding': {metric: grounding['rates'][f'generation/grounding_{metric}']
                                             for metric in ('eos', 'terminated')}}}
    finally:
        model.train(prior_mode)


def evaluate_gates(config, source, trial):
    gates = _retention_gates(config, source, trial)
    rates = trial['grounding']['rates']
    required = config['selection']['critical_floors']
    if set(required) != set(CRITICAL):
        raise ValueError('Critical floors must predeclare every M6.9.7 promotion stratum')
    checks = gates['grounding']['checks']
    checks.update({critical_metric(name): _rate(rates.get(critical_metric(name), {}).get('accuracy'), floor, True)
                   for name, floor in required.items()})
    gates['grounding'] = _gate(checks)
    return gates


def _metric_counts(result, metric):
    return result['grounding']['cluster_counts'][metric]


def _pair_metrics():
    ordinary = ['key_swap/both_full', 'key_swap/correct_change', 'key_swap/wrong_neighbor', 'category/absent/absence',
                'multi/3_verified/both_full', PRIMARY, 'leakage/identified']
    return (*ordinary, *(critical_metric(name) for name in (*CRITICAL, 'similar_key_four')),
            'slice/value_condition/novel_simple/4_verified/both_full',
            'slice/value_condition/novel_composite/4_verified/both_full',
            'slice/bpe_bin/one/4_verified/both_full', 'slice/bpe_bin/multi/4_verified/both_full')


def compare_paired(config, baseline, trial):
    if baseline['panel'] != trial['panel']:
        raise ValueError('Paired comparison requires the identical frozen panel')
    alpha = config['evaluation']['ni_alpha_one_sided']
    margin = config['selection']['four_record_noninferiority_margin']
    events = {'key_swap/wrong_neighbor', 'leakage/identified'}
    results = {}
    for metric in _pair_metrics():
        before = binary_indicators(_metric_counts(baseline, metric), any_event=metric in events)
        after = binary_indicators(_metric_counts(trial, metric), any_event=metric in events)
        results[metric] = paired_binary(before, after, alpha=alpha, noninferiority_margin=margin)
    return results


def factorial_grounding(config, arms):
    """Estimate paired factorial contrasts per seed by common group draws."""
    if set(arms) != set('ABCD') or any(arm['panel'] != arms['A']['panel'] for arm in arms.values()):
        raise ValueError('Factorial inference requires four matched cells')
    weights = np.asarray(((-.5, .5, -.5, .5), (-.5, -.5, .5, .5), (1, -1, -1, 1)))
    labels = ('hard_stream_main_effect', 'reference_kl_main_effect', 'interaction')
    settings = config['evaluation']
    rng = np.random.default_rng(settings['bootstrap_seed'])
    results = {}
    for metric in (PRIMARY, *(critical_metric(name) for name in CRITICAL)):
        counts = [binary_indicators(_metric_counts(arms[arm], metric)) for arm in 'ABCD']
        ids = sorted(counts[0])
        if any(rows.keys() != counts[0].keys() for rows in counts):
            raise ValueError('Factorial cells disagree about independent group IDs')
        values = np.array([[rows[group] for rows in counts] for group in ids]) @ weights.T
        strata = defaultdict(list)
        for index, group in enumerate(ids):
            strata[arms['A']['grounding']['strata'][group]].append(index)
        draws = sum(values[rng.choice(s, (settings['bootstrap_replicates'], len(s)), replace=True)].sum(axis=1)
                    for _, s in sorted(strata.items())) / len(ids)
        intervals = np.quantile(draws, [.025, .975], axis=0).T.tolist()
        results[metric] = {'groups': len(ids), 'contrasts': {label: {'delta': estimate, 'ci95': interval}
                           for label, estimate, interval in zip(labels, values.mean(axis=0).tolist(), intervals,
                                                                 strict=True)}}
    return {'method': 'Paired within-seed group bootstrap stratified by language and key kind. Effects are '
                      'descriptive. Hard=(B−A+D−C)/2, KL=(C−A+D−B)/2, interaction=D−C−B+A.', 'metrics': results}
