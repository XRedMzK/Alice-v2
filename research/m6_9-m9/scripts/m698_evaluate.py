"""Frozen lexical grounding, retention and free-generation evaluation."""

from collections import defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from scripts.m694_evaluate import _generated_rows, _group_views, _pair, _pair_flags, _train_leakage, evaluate_language
from scripts.m695_evaluate import _generate, _inventory, _language_rows, _repeat, repetition_summary, summarize_language
from scripts.m696_diagnose import TAXONOMY, attribute, case_from_row, expected_value
from scripts.m696_evaluate import _gate, _rate
from scripts.m696_statistics import binary_indicators, event_risk, paired_binary
from scripts.m697_evaluate import (
    ATTRIBUTIONS, CRITICAL, PRIMARY, VIEWS, _critical_names, _expected_pair_views, _pair_counts, _pair_metrics,
    evaluate_gates as _grounding_language_gates,
)
from scripts.m69_evaluate import write_rows
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m698_natural import generation_cases, language_cases
from training.m698_panels import build_panel, panel_statistics
from training.m69_grounding import _words, suite_sha256


LOCK_KIND = 'alice.m698.endpoint-lock.v1'
HOLDOUT_AUTHORIZATION = object()
PREFIX_TOKENS = 32


def _bundle(split, tokenizer, cases, metadata):
    groups = defaultdict(lambda: defaultdict(set))
    if (len({case.case_id for case in cases}) != len(cases)
            or set(metadata) != {case.group_id for case in cases}
            or any(case.split != split for case in cases)):
        raise ValueError(f'Inconsistent frozen {split} panel')
    for case in cases:
        item = metadata[case.group_id]
        expected = item['canonical_records'] if case.view == 'absent' else VIEWS[case.view]
        if len(case.facts) != expected or case.key_slot in groups[case.group_id][case.view]:
            raise ValueError(f'Inconsistent group/view coverage {case.case_id}')
        groups[case.group_id][case.view].add(case.key_slot)
    for group, views in groups.items():
        if (len(views['absent']) != 1 or (set(views) - {'absent'}) != _expected_pair_views(split, metadata[group])
                or any(value != {0, 1} for view, value in views.items() if view != 'absent')):
            raise ValueError(f'Expected a paired query in every declared view: {group}')
    language = language_cases(split, tokenizer)
    generation = generation_cases(split, tokenizer, PREFIX_TOKENS)
    pin = {
        'sha256': suite_sha256(cases), 'metadata_sha256': digest(metadata),
        'groups': len(metadata), 'decoded_generations': len(cases),
        'groups_by_view': {view: sum(view in rows for rows in groups.values()) for view in ('absent', *VIEWS)},
        'canonical_groups_by_view': {view: sum(item['canonical_records'] == n for item in metadata.values())
                                     for view, n in VIEWS.items()},
        'language_sha256': digest([asdict(case) for case in language]),
        'generation_sha256': digest([asdict(case) for case in generation]),
        'generation_prompts': len(generation),
        'lexical_coverage': panel_statistics(cases, metadata)['cells'],
    }
    return cases, metadata, language, generation, pin


def panel_recipe(split, tokenizer, seeds=None, groups=None):
    kwargs = {} if seeds is None else {'seeds': tuple(seeds)}
    cases, metadata = build_panel(split, tokenizer, groups=groups, **kwargs)
    return _bundle(split, tokenizer, cases, metadata)[-1]


def persist_panel(split, tokenizer, seeds, path, groups=None):
    cases, metadata = build_panel(split, tokenizer, tuple(seeds), groups=groups)
    _, _, _, _, pin = _bundle(split, tokenizer, cases, metadata)
    write_new(Path(path), {'kind': 'alice.m698.generation-inputs.v1', 'split': split, 'seeds': list(seeds),
                           'cases': [asdict(case) for case in cases], 'metadata': metadata})
    return {**pin, 'cases_file': ref(path)}


@lru_cache(maxsize=4)
def _sealed(split, tokenizer, seeds, path, size, sha256):
    pin = {'path': path, 'bytes': size, 'sha256': sha256}
    content = read(checked_ref(pin))
    if (content['kind'], content['split'], content['seeds']) != (
            'alice.m698.generation-inputs.v1', split, list(seeds)):
        raise ValueError('The frozen panel has a different split or seed set')
    cases = tuple(case_from_row(row) for row in content['cases'])
    *rows, found = _bundle(split, tokenizer, cases, content['metadata'])
    return (*rows, {**found, 'cases_file': pin})


def _frozen_panel(split, tokenizer, seeds, frozen):
    if not frozen or 'cases_file' not in frozen:
        raise ValueError('Evaluation requires a sealed generation fixture')
    pin = frozen['cases_file']
    rows = _sealed(split, tokenizer, tuple(seeds), pin['path'], pin['bytes'], pin['sha256'])
    if any(frozen.get(key) != value for key, value in rows[-1].items()):
        raise ValueError('The generation fixture differs from the frozen protocol')
    return rows


def evaluation_cases(split, tokenizer, seeds, *, frozen, authorization=None):
    if split == 'holdout' and authorization is not HOLDOUT_AUTHORIZATION:
        raise ValueError('Holdout rows require a verified eligible development lock')
    return _frozen_panel(split, tokenizer, seeds, frozen)[0]


class LexicalIntervals:
    """Stratified context bootstrap and nested lexical-block/context bootstrap."""

    def __init__(self, metadata, replicates, seed):
        if type(replicates) is not int or replicates < 1:
            raise ValueError('A positive integer bootstrap replicate count is required')
        self.groups = tuple(sorted(metadata))
        self.column = {group: index for index, group in enumerate(self.groups)}
        self.families = {group: metadata[group]['lexical_block'] for group in self.groups}
        buckets = defaultdict(lambda: defaultdict(list))
        for group, index in self.column.items():
            item = metadata[group]
            buckets[item['lexical_sampling_stratum']][self.families[group]].append(index)
        self.context, self.lexical = (np.empty((replicates, len(metadata)), dtype=np.float32) for _ in range(2))
        context_rng = np.random.default_rng(seed)
        lexical_rng = np.random.default_rng(seed + 1)
        for _, family_map in sorted(buckets.items()):
            family_members = [indices for _, indices in sorted(family_map.items())]
            indices = [index for family in family_members for index in family]
            self.context[:, indices] = context_rng.multinomial(len(indices), [1 / len(indices)] * len(indices),
                                                               size=replicates)
            outer = lexical_rng.multinomial(len(family_members), [1 / len(family_members)] * len(family_members),
                                            size=replicates)
            for slot, members in enumerate(family_members):
                # Every sampled lexical block carries its empirically observed context count.
                # Replicated blocks receive new within-block draws, with Common Random Numbers
                # shared across compared models by applying these exact weights to differences.
                n = outer[:, slot] * len(members)
                self.lexical[:, members] = lexical_rng.multinomial(n, [1 / len(members)] * len(members))

    @staticmethod
    def _ci(values):
        masked = values[np.isfinite(values)]
        return np.quantile(masked, (0.025, 0.975)).tolist() if len(masked) else None

    def summarize(self, metrics):
        if not metrics:
            return {}
        output = {}
        # Keep the multiplied slabs small even for the full factorial series of slices.
        names = list(metrics)
        for start in range(0, len(names), 80):
            slab = names[start:start + 80]
            values = np.zeros((len(self.groups), 2 * len(slab)), dtype=np.float32)
            for column, name in enumerate(slab):
                indexed = metrics[name]
                values[[self.column[group] for group in indexed], 2*column:2*column+2] = list(indexed.values())
            with np.errstate(invalid='ignore', divide='ignore'):
                lexical = self.lexical @ values
                lexical = lexical[:, ::2] / lexical[:, 1::2]
                context = self.context @ values
                context = context[:, ::2] / context[:, 1::2]
            for column, name in enumerate(slab):
                indexed = metrics[name]
                count, total = map(sum, zip(*indexed.values(), strict=True))
                n_groups = len(indexed)
                families = len({self.families[group] for group in indexed})
                output[name] = {'count': count, 'total': total, 'accuracy': count / total, 'groups': n_groups,
                                'lexical_blocks': families,
                                'ci95': self._ci(lexical[:, column]) if families >= 2 else None,
                                'lexical_context_ci95': self._ci(lexical[:, column]) if families >= 2 else None,
                                'context_ci95': self._ci(context[:, column]) if n_groups >= 2 else None}
        return output


def repeated_errors(rows):
    found = defaultdict(lambda: {'group_ids': set(), 'case_ids': [], 'inventory_hits': 0})
    for row in rows:
        tags = row['attribution']
        if not tags['out_of_context_value']:
            continue
        identity = tuple(tags['normalized_value'])
        if not identity:
            continue
        event = found[row['language'], identity]
        event['group_ids'].add(row['group_id'])
        event['case_ids'].append(row['case_id'])
        event['inventory_hits'] += bool(row['inventory_hit_legacy_leading'])
    hits = [{'language': lang, 'normalized_value': ' '.join(value),
             **{name: sorted(data) if name.endswith('_ids') else data for name, data in item.items()}}
            for (lang, value), item in sorted(found.items()) if len(item['group_ids']) >= 2]
    return {'distinct_values': len(hits), 'affected_groups': len({g for item in hits for g in item['group_ids']}),
            'values': hits, 'definition': 'Identical normalized complete out-of-context generation in two or more '
                                         'distinct context groups of the same language. Refusals and valid visible '
                                         'values are excluded. Inventory overlap is checked separately.'}


def grounding_summary(rows, settings, inventory, metadata):
    groups = _group_views(rows)
    if set(groups) != set(metadata):
        raise ValueError('Scored generations do not cover the sealed group panel')
    counts = defaultdict(lambda: defaultdict(list))
    known = {lang: {_words(value) for value in values} for lang, values in inventory['values'].items()}
    for group, views in groups.items():
        item = metadata[group]
        lang = item['language']
        visible_training = known.get(lang, set())
        absent, = views['absent'].values()
        counts['category/absent/absence'][group].append(absent['score']['absence_correct'])
        counts[f'slice/language/{lang}/absent/absence'][group].append(absent['score']['absence_correct'])
        for view, alternatives in views.items():
            if view in VIEWS:
                pair = _pair(views, view)
                _pair_counts(counts, group, view, pair, item, visible_training)
                tags = item['lexical_sampling_stratum']
                for metric, flags in _pair_flags(pair).items():
                    counts[f'lexical/{tags}/{view}/{metric}'][group].extend(flags)
                    for critical in _critical_names(item):
                        counts[f'critical_lexical/{critical}/{tags}/{view}/{metric}'][group].extend(flags)
                if any(row['reference_value_bpe_tokens'] != item['value_width'] for row in pair):
                    raise ValueError(f'Scored factual width differs from the frozen value cell: {group}')
            for row in alternatives.values():
                case = case_from_row(row)
                row['lexical_block'] = item['lexical_block']
                row['lexical_types'] = item['lexical_types']
                row['attribution'] = attribute(case, row['text'], visible_training, owned=visible_training,
                                               defect=expected_value(case) != case.answer)
                if row['attribution']['scoring_or_panel_defect']:
                    raise ValueError(f'Label verifier disagrees with fixture {case.case_id}')
                row['inventory_hit_legacy_leading'] = _train_leakage(row, visible_training, leading=True)
                counts['leakage/identified'][group].append(row['inventory_hit_legacy_leading'])
                counts['generation/grounding_eos'][group].append(row['stop_reason'] == 'eos')
                counts['generation/grounding_terminated'][group].append(row['stop_reason'] in ('eos', 'stop'))
                for field in ATTRIBUTIONS:
                    flag = row['attribution'][field]
                    counts[f'attribution/{field}'][group].append(flag)
                    counts[f'attribution/{field}/{lang}/{item["type_condition"]}/{view}'][group].append(flag)
    clusters = {name: {group: [sum(flags), len(flags)] for group, flags in subset.items()}
                for name, subset in counts.items()}
    strata = {group: metadata[group]['lexical_sampling_stratum'] for group in groups}
    lexical = {group: {'lexical_block': metadata[group]['lexical_block'],
                       'lexical_sampling_stratum': strata[group]} for group in groups}
    intervals = LexicalIntervals(lexical, settings['bootstrap_replicates'], settings['bootstrap_seed'])
    return {
        'groups': len(groups), 'decoded_generations': len(rows), 'strata': strata,
        'lexical_clusters': lexical, 'cluster_counts': clusters, 'rates': intervals.summarize(clusters),
        'inventory_hits': event_risk(clusters['leakage/identified']), 'recurrent_errors': repeated_errors(rows),
        'attribution_version': TAXONOMY,
        'zero_hit_definition': 'Longest leading owned training inventory value absent from the visible records.',
        'cluster_method': ('Context-only stratified bootstrap and nested lexically disjoint block/context bootstrap. '
                           'Each queried lexical type appears in one block. Strata are language × BPE × type condition. '
                           'Cases repeated within an unchanged context remain in one context group.'),
        'coverage_definition': ('Dev headline record metrics use canonical counts. Dev critical and other slices also '
                                'include predeclared supplemental four-record pairs. Held metrics use every paired context.'),
        'canary_evidence': {'status': 'UNASSESSED_NO_CONTROLLED_EXPOSURE', 'evaluated_generations': 0},
    }


def _continuations(model, tokenizer, cases, settings, check):
    from training.m52_generation import ByteLevelCodec

    if settings.get('continuation_prompt_tokens', PREFIX_TOKENS) != PREFIX_TOKENS:
        raise ValueError('The independently sealed continuation prefix length is fixed')
    codec = ByteLevelCodec(tokenizer.path)
    prompts = [[tokenizer.bos_token_id, *tokenizer.encode_user_text(case.text)[:PREFIX_TOKENS]] for case in cases]
    outputs = _generate(model, prompts, settings, check, limit=settings['continuation_max_new_tokens'])
    return [{'case_id': case.case_id, 'domain': case.domain, 'category': case.category, 'source': case.source,
             'prompt_ids': prompt, 'token_ids': tokens, 'stop_reason': stop, 'metrics': _repeat(tokens),
             'text': codec.literal_bytes(tokens).decode('utf-8', errors='replace')}
            for case, prompt, (tokens, stop) in zip(cases, prompts, outputs, strict=True)]


def _generation_summary(rows):
    result = repetition_summary(rows)
    result['terminated'] = sum(row['stop_reason'] in ('eos', 'stop') for row in rows)
    for key, field in (('by_language', 'domain'), ('by_category', 'category')):
        result[key] = {category: repetition_summary([row for row in rows if row[field] == category])
                       for category in sorted({row[field] for row in rows})}
    return result


def readout(model, tokenizer, directory, config, check, *, split='dev', train_inventory=None, frozen=None,
            authorization=None):
    if split == 'holdout' and authorization is not HOLDOUT_AUTHORIZATION:
        raise ValueError('Holdout decoding requires the verified eligible development lock')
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
        continued = _continuations(model, tokenizer, natural, settings, check)
        write_rows(directory/'language-independent.jsonl', independent)
        write_rows(directory/'continuation.jsonl', continued)
        repetition = {**_generation_summary(continued), 'records': ref(directory/'continuation.jsonl')}
        case_count = len(continued)
        return {
            'split': split, 'panel': pin, 'grounding': grounding, 'inventory_hits': grounding['inventory_hits'],
            'recurrent_errors': grounding['recurrent_errors'],
            'language': {**anchor, 'independent': {**summarize_language(independent),
                         'records': ref(directory/'language-independent.jsonl')}},
            'repetition': repetition,
            'generation': {
                'grounding': {metric: grounding['rates'][f'generation/grounding_{metric}']
                              for metric in ('eos', 'terminated')},
                'independent': {metric: {'count': repetition[metric], 'total': case_count,
                                         'accuracy': repetition[metric]/case_count}
                                for metric in ('eos', 'terminated')},
            },
        }
    finally:
        model.train(prior_mode)


def evaluate_gates(config, source, trial):
    gates = _grounding_language_gates(config, source, trial)
    selection = config['selection']
    if min(source['repetition']['cases'], trial['repetition']['cases']) < 64:
        raise ValueError('Generation eligibility requires at least 64 independently authored prefixes per readout')
    checks = gates['generation']['checks']
    old_eos, new_eos = (report['generation']['independent']['eos']['accuracy'] for report in (source, trial))
    checks['independent_eos_delta'] = _rate(new_eos - old_eos, selection['generation_min_eos_delta'], True)
    old_repeat, new_repeat = (report['repetition']['repeated_fourgram_fraction'] for report in (source, trial))
    delta = None if old_repeat is None or new_repeat is None else new_repeat - old_repeat
    checks['continuation_fourgram_delta'] = _rate(delta, selection['generation_max_fourgram_delta'], False)
    gates['generation'] = _gate(checks)
    gates['recurrent_errors'] = _gate({'repeated_out_of_context_values': _rate(
        trial['recurrent_errors']['distinct_values'], selection.get('recurrent_value_groups_max', 0), False)})
    return gates


def compare_paired(config, baseline, trial):
    if baseline['panel'] != trial['panel'] or baseline['grounding']['lexical_clusters'] != trial['grounding']['lexical_clusters']:
        raise ValueError('Comparison requires identical sealed contexts and lexical clusters')
    left, right = (report['grounding']['cluster_counts'] for report in (baseline, trial))
    settings = config['evaluation']
    keys = set(_pair_metrics()) & left.keys() & right.keys()
    keys.update(name for name in left.keys() & right.keys()
                if name.startswith('lexical/') and name.endswith('/4_verified/both_full'))
    if PRIMARY not in keys:
        raise ValueError('The primary four-record paired metric is unavailable')
    events = {'key_swap/wrong_neighbor', 'leakage/identified'}
    effects, results = {}, {}
    for name in sorted(keys):
        before = binary_indicators(left[name], any_event=name in events)
        after = binary_indicators(right[name], any_event=name in events)
        results[name] = paired_binary(before, after, alpha=settings['ni_alpha_one_sided'],
                                      noninferiority_margin=config['selection']['four_record_noninferiority_margin'])
        effects[name] = {group: (after[group] - before[group], 1) for group in before}
    draws = LexicalIntervals(baseline['grounding']['lexical_clusters'], settings['bootstrap_replicates'],
                             settings['bootstrap_seed'])
    for name, interval in draws.summarize(effects).items():
        results[name].update({key: interval[key] for key in ('lexical_context_ci95', 'context_ci95', 'lexical_blocks')})
        results[name]['exact_scope'] = ('Matched context tests condition on the fixed lexical allocation. '
                                        'Nested lexical/context bootstrap additionally accounts for repeated types.')
    return results
