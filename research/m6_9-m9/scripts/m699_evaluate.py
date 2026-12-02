"""Binding-specific readouts on sealed independent evaluation inputs."""

from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from scripts import m698_evaluate as previous
from scripts.m694_evaluate import _generated_rows, _group_views, _train_leakage, evaluate_language
from scripts.m695_evaluate import _inventory, _language_rows, summarize_language
from scripts.m696_diagnose import case_from_row, expected_value
from scripts.m696_statistics import binary_indicators, event_risk, paired_binary
from scripts.m697_evaluate import VIEWS
from scripts.m69_evaluate import write_rows
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m698_natural import generation_cases, language_cases
from training.m698_panels import panel_statistics
from training.m699_panels import COUNTERFACTUALS, M698, build_panel, validate_geometry
from training.m69_grounding import suite_sha256, _words


HOLDOUT_AUTHORIZATION = object()
_KIND = 'alice.m699.binding-evaluation-inputs.v1'
_BINDING_FLAGS = ('wrong_neighbor', 'out_of_context_value', 'false_refusal', 'first_token_error',
                  'recurrent_out_of_context')


def _critical_strata(item):
    subset = item['diagnostic_subset']
    if subset != 'control':
        yield subset
    if item['value_novel'] and not item['composite_values']:
        yield 'novel_simple'
    if item['similar_keys']:
        yield 'similar_keys'


def _bundle(split, tokenizer, cases, metadata):
    groups = defaultdict(dict)
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError('Duplicate binding-evaluation case ID')
    for case in cases:
        if case.split != split or case.group_id not in metadata or expected_value(case) != case.answer:
            raise ValueError(f'Case split, group, or label is invalid: {case.case_id}')
        row = groups[case.group_id].setdefault(case.view, {})
        if case.key_slot in row:
            raise ValueError(f'Duplicate query slot in {case.case_id}')
        row[case.key_slot] = case
    if set(groups) != set(metadata):
        raise ValueError('Scored binding groups do not cover the frozen cohort')
    for group, views in groups.items():
        item = metadata[group]
        count = item['canonical_records']
        pairs = set(VIEWS) if split == 'holdout' else {'4_verified', next(view for view in VIEWS if VIEWS[view] == count)}
        interventions = set(item.get('counterfactuals', ()))
        if set(views) != pairs | interventions | {'absent'} or not interventions <= set(COUNTERFACTUALS):
            raise ValueError(f'Wrong declared cohort coverage in {group}')
        for view, alternatives in views.items():
            fact_count = count if view == 'absent' else VIEWS.get(view, 4)
            slots = {0, 1} if view in VIEWS else {0}
            if alternatives.keys() != slots or any(len(case.facts) != fact_count for case in alternatives.values()):
                raise ValueError(f'Mismatched contextual coverage in {group}/{view}')
        if set(views['4_verified'][0].facts) != set(views['4_verified'][1].facts):
            raise ValueError(f'Four-record pair does not share the same visible facts in {group}')
    language = language_cases(split, tokenizer)
    generation = generation_cases(split, tokenizer, previous.PREFIX_TOKENS)
    pin = {'sha256': suite_sha256(cases), 'metadata_sha256': digest(metadata), 'groups': len(metadata),
           'decoded_generations': len(cases), 'groups_by_view': {view: sum(view in rows for rows in groups.values())
                                                               for view in ('absent', *VIEWS, *COUNTERFACTUALS)},
           'canonical_groups_by_view': {view: sum(item['canonical_records'] == count for item in metadata.values())
                                        for view, count in VIEWS.items()},
           'language_sha256': digest([asdict(case) for case in language]),
           'generation_sha256': digest([asdict(case) for case in generation]),
           'generation_prompts': len(generation),
           'language_protocol': 'Fixed independently authored M6.9.8 CE and generation anchors retained unchanged.',
           'lexical_coverage': panel_statistics(cases, metadata)['cells']}
    return cases, metadata, language, generation, pin


def _persist(split, tokenizer, seeds, path, cases, metadata):
    validate_geometry(cases, metadata, tokenizer)
    *_, pin = _bundle(split, tokenizer, cases, metadata)
    write_new(Path(path), {'kind': _KIND, 'split': split, 'seeds': list(seeds),
                           'cases': [asdict(case) for case in cases], 'metadata': metadata})
    return {**pin, 'cases_file': ref(path)}


def persist_panel(split, tokenizer, seeds, path, groups=None):
    cases, metadata = build_panel(split, tokenizer, tuple(seeds), groups)
    return _persist(split, tokenizer, seeds, path, cases, metadata)


def materialize_held(recipe, tokenizer, seeds, path, authorization=None):
    """After dev-lock, regenerate the fixed expansion and verify its exact historical prefix."""
    from training.m698_panels import _factual_plan
    from training.m699_panels import EXTENSION_OPTIONS

    if authorization is not HOLDOUT_AUTHORIZATION:
        raise ValueError('Materializing held inputs requires a verified positive lock')
    sizes = recipe['groups'], recipe['original_groups']
    if recipe['kind'] != 'alice.m699.closed-held-extension.v1' or sizes[1] != 1024 or sizes[0] not in EXTENSION_OPTIONS:
        raise ValueError('Invalid sealed extension recipe')
    for pin in recipe['input_pins']:
        checked_ref(pin)
    original = recipe['original_panel']
    expected = read(checked_ref(original['cases_file']))
    cases, metadata = _factual_plan('holdout', tokenizer, tuple(seeds), groups=sizes[0])
    prefix = cases[:len(expected['cases'])]
    # Use canonical JSON digest to normalize Python's tuple/list representation of the exact same row.
    if (suite_sha256(prefix) != original['sha256'] or digest([asdict(case) for case in prefix]) != digest(expected['cases'])
            or not expected['metadata'].keys() <= metadata.keys()
            or digest({key: metadata[key] for key in expected['metadata']}) != original['metadata_sha256']):
        raise ValueError('Larger holdout fails the original byte-identical prefix contract')
    return _persist('holdout', tokenizer, seeds, path, cases, metadata)


@lru_cache(maxsize=8)
def _sealed(split, tokenizer, seeds, file_path, byte_size, sha):
    pin = {'path': file_path, 'bytes': byte_size, 'sha256': sha}
    item = read(checked_ref(pin))
    if (item['kind'], item['split'], item['seeds']) != (_KIND, split, list(seeds)):
        raise ValueError('The frozen binding fixture records a different split or seed set')
    cases = tuple(case_from_row(case) for case in item['cases'])
    *components, found = _bundle(split, tokenizer, cases, item['metadata'])
    return (*components, {**found, 'cases_file': pin})


def _frozen_panel(split, tokenizer, seeds, frozen):
    if not frozen or 'cases_file' not in frozen:
        raise ValueError('Evaluation requires a sealed binding fixture')
    pin = frozen['cases_file']
    rows = _sealed(split, tokenizer, tuple(seeds), pin['path'], pin['bytes'], pin['sha256'])
    if rows[-1] != frozen:
        raise ValueError('The binding fixture differs from its frozen declaration')
    return rows


def evaluation_cases(split, tokenizer, seeds, *, frozen, authorization=None):
    if split == 'holdout' and authorization is not HOLDOUT_AUTHORIZATION:
        raise ValueError('Held evaluation cases require a verified positive dev-lock')
    return _frozen_panel(split, tokenizer, seeds, frozen)[0]


@lru_cache(maxsize=1)
def common_inventory():
    """Union of already frozen synthetic D0/D1 value inventories. Never uses panel outcomes."""
    freeze = read(M698/'freeze-v1.json')
    corpus = read(checked_ref(freeze['grounding_corpora']))
    values = {lang: set() for lang in ('ru', 'en')}
    for by_seed in corpus.values():
        for seed in by_seed.values():
            for lang in values:
                values[lang].update(_words(value) for value in seed['inputs'][lang])
    return values


def _supplemental(rows, meta, settings, lexical, recurrent):
    grouped = _group_views(rows)
    counts = defaultdict(lambda: defaultdict(list))
    affected = {case for item in recurrent['values'] for case in item['case_ids']}
    common = common_inventory()
    for group, views in grouped.items():
        item = meta[group]
        language = item['language']
        for view, alternatives in views.items():
            if view in VIEWS:
                tags = ('all', str(VIEWS[view]))
                both = all(row['score']['full_answer_correct'] for row in alternatives.values())
                for name in _critical_strata(item):
                    counts[f'critical/{name}/{language}/{view}/both_full'][group].append(both)
                if item.get('familiar_rebinding'):
                    counts[f'binding/rebinding/{language}/{view}/both_full'][group].append(both)
            elif view == 'absent':
                tags = ('all', 'absent', f'absent/{len(alternatives[0]["facts"])}')
                if 'near_absent' in item:
                    tags += ('absent/near' if item['near_absent'] else 'absent/far',)
                absence = alternatives[0]['score']['absence_correct']
                for tag in tags[1:]:
                    counts[f'binding/{tag}/correct_refusal'][group].append(absence)
            else:
                tags = ('all', f'counterfactual/{view}')
                now = alternatives[0]
                corresponding = views['4_verified'][0]
                correct = bool(now['score']['full_answer_correct'])
                consistent = _words(now['text']) == _words(corresponding['text'])
                expected_change = view == 'value_swap'
                jointly_correct = correct and corresponding['score']['full_answer_correct']
                counts[f'binding/counterfactual/{view}/correct'][group].append(correct)
                counts[f'binding/counterfactual/{view}/paired_pass'][group].append(
                    jointly_correct and (consistent != expected_change))
            for row in alternatives.values():
                flags = {key: bool(row['attribution'][key]) for key in _BINDING_FLAGS[:3]}
                flags['first_token_error'] = row['token_ids'][:1] != row['reference_token_ids'][:1]
                flags['recurrent_out_of_context'] = row['case_id'] in affected
                flags['common_inventory_hit'] = _train_leakage(row, common[language], leading=True)
                row['binding_flags'] = flags
                row['familiar_rebinding'] = item.get('familiar_rebinding')
                row['near_absent'] = item.get('near_absent') if view == 'absent' else None
                for tag in tags:
                    for flag, value in flags.items():
                        counts[f'binding/{tag}/{flag}'][group].append(value)
    cluster_counts = {name: {group: [sum(flags), len(flags)] for group, flags in members.items()}
                      for name, members in counts.items()}
    intervals = previous.LexicalIntervals(lexical, settings['bootstrap_replicates'], settings['bootstrap_seed'])
    return cluster_counts, intervals.summarize(cluster_counts)


def grounding_summary(rows, settings, inventory, metadata):
    result = previous.grounding_summary(rows, settings, inventory, metadata)
    counts, rates = _supplemental(rows, metadata, settings, result['lexical_clusters'], result['recurrent_errors'])
    result['cluster_counts'].update(counts)
    result['rates'].update(rates)
    result['common_inventory_hits'] = event_risk(counts['binding/all/common_inventory_hit'])
    result['binding_metric_scope'] = ('2/3/4 use every available focal pair of that context size. Absent includes '
                                      'any visible wrong answer and excludes valid refusals. All includes paired, '
                                      'absent, and control-intervention generations. Recurrent out-of-context rate uses '
                                      'all generations as denominator and repeated within-language value events as numerator.')
    return result


def readout(model, tokenizer, directory, config, check, *, split='dev', train_inventory=None, frozen=None,
            authorization=None):
    if split == 'holdout' and authorization is not HOLDOUT_AUTHORIZATION:
        raise ValueError('Holdout decoding requires a verified positive development lock')
    cases, metadata, authored, natural, pin = _frozen_panel(split, tokenizer, config['training']['seeds'], frozen)
    settings = config['evaluation']
    if ((settings['batch_size'], settings['sequence_length']) != (16, 256)
            or (split == 'dev' and pin['groups'] != settings['dev_groups'])):
        raise ValueError('Qualified B16×T256 geometry and sealed development coverage are required')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    prior_mode = model.training
    model.eval()
    try:
        rows = _generated_rows(model, tokenizer, cases, settings, check, teacher=False)
        grounding = grounding_summary(rows, settings, _inventory(train_inventory), metadata)
        write_rows(directory/'grounding.jsonl', rows)
        grounding.update(records=ref(directory/'grounding.jsonl'), scored_sha256=pin['sha256'])
        anchor = evaluate_language(model, directory, check)
        independent = _language_rows(model, tokenizer, authored, config, check)
        continued = previous._continuations(model, tokenizer, natural, settings, check)
        write_rows(directory/'language-independent.jsonl', independent)
        write_rows(directory/'continuation.jsonl', continued)
        repetition = {**previous._generation_summary(continued), 'records': ref(directory/'continuation.jsonl')}
        case_count = len(continued)
        return {'split': split, 'panel': pin, 'grounding': grounding, 'inventory_hits': grounding['inventory_hits'],
                'common_inventory_hits': grounding['common_inventory_hits'], 'recurrent_errors': grounding['recurrent_errors'],
                'language': {**anchor, 'independent': {**summarize_language(independent),
                                                      'records': ref(directory/'language-independent.jsonl')}},
                'repetition': repetition,
                'generation': {'grounding': {metric: grounding['rates'][f'generation/grounding_{metric}']
                                              for metric in ('eos', 'terminated')},
                               'independent': {metric: {'count': repetition[metric], 'total': case_count,
                                                       'accuracy': repetition[metric]/case_count}
                                               for metric in ('eos', 'terminated')}}}
    finally:
        model.train(prior_mode)


def evaluate_gates(config, source, trial):
    """Retain the existing absolute gates and add equal RU and EN critical floors."""
    inherited = {**config, 'selection': {**config['selection'], 'critical_floors': {
        name: config['selection']['critical_floors'][name] for name in previous.CRITICAL}}}
    gates = previous.evaluate_gates(inherited, source, trial)
    floor = config['selection'].get('bilingual_critical_floor', .85)
    for language in ('ru', 'en'):
        for stratum in ('hard_key', 'hard_value', 'combined', 'novel_simple'):
            key = f'critical/{stratum}/{language}/4_verified/both_full'
            point = trial['grounding']['rates'].get(key, {}).get('accuracy')
            gates['grounding']['checks'][key] = previous._rate(point, floor, True)
    gates['grounding'] = previous._gate(gates['grounding']['checks'])
    return gates


def _paired_supplement(config, left, right, metadata):
    settings = config['evaluation']
    keys = {key for key in left.keys() & right.keys()
            if key.startswith('binding/') or (key.startswith('critical/') and '/4_verified/both_full' in key
                                               and ('/ru/' in key or '/en/' in key))}
    paired, effects = {}, {}
    for key in sorted(keys):
        before, after = left[key], right[key]
        if before.keys() != after.keys() or any(row[1] != after[group][1] for group, row in before.items()):
            raise ValueError(f'Paired binding errors disagree on sealed group denominators: {key}')
        effects[key] = {group: (after[group][0] - count, width) for group, (count, width) in before.items()}
        before_count, total = map(sum, zip(*before.values(), strict=True))
        after_count = sum(row[0] for row in after.values())
        exact = paired_binary(binary_indicators(before, any_event=True), binary_indicators(after, any_event=True),
                              alpha=settings['ni_alpha_one_sided'],
                              noninferiority_margin=config['selection']['four_record_noninferiority_margin'])
        paired[key] = {'groups': len(before), 'observed_generations_or_pairs': total, 'baseline_count': before_count,
                       'trial_count': after_count, 'proportion_difference': (after_count - before_count) / total,
                       'exact_context_any_event': exact,
                       'estimand': ('Proportion of scored generations/pairs. The nested confidence interval retains '
                                    'matching within each context and lexical block. The exact result tests any event '
                                    'per context, which equals the rate estimand for a one-row-per-group metric.')}
        if total == len(before):
            paired[key].update(exact)
    intervals = previous.LexicalIntervals(metadata, settings['bootstrap_replicates'], settings['bootstrap_seed'])
    summary = intervals.summarize(effects)
    for key, row in paired.items():
        row.update({name: summary[key][name] for name in ('lexical_context_ci95', 'context_ci95', 'lexical_blocks')})
    return paired


def compare_paired(config, baseline, trial):
    paired = previous.compare_paired(config, baseline, trial)
    left, right = (item['grounding']['cluster_counts'] for item in (baseline, trial))
    return {**paired, **_paired_supplement(config, left, right, baseline['grounding']['lexical_clusters'])}
