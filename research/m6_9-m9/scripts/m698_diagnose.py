"""Audit M6.9.7 inventory events and replay their lexical counterfactuals."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import groupby
import os
from pathlib import Path
from time import monotonic

from scripts.m694_evaluate import _train_leakage
from scripts.m696_diagnose import (
    DEFINITIONS, GEOMETRY, TAXONOMY, attribute, case_from_row, expected_value, gpu_generations,
    gpu_teacher, legacy_score, read_jsonl, token_spans,
)
from scripts.m697_diagnose import edit_distance, known_prefix, negative_controls, prefix_length, synthetic_controls
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m697_data import _EVAL_FORMS
from training.m69_grounding import _DIRECT_RULE, _MISSING_RULE, _words, suite_sha256


EXPERIMENTS = ROOT / 'experiments/m6_9_8'
ARCHIVE = ROOT / 'experiments/m6_9_7'
CONFIG = ROOT / 'configs/m6_9_7/experiment_v1.json'
EXPECTED_BY_BRANCH = {'B': 8, 'D': 7}


def render(case, name=None, *, facts=None, query=None):
    """Reconstruct the exact M6.9.7 held renderer before changing records."""
    heading, record, ask = _EVAL_FORMS[case.split][case.language]
    records = case.facts if facts is None else tuple(facts)
    key = case.query_key if query is None else query
    context = '\n'.join((heading, *(record.format(key=k, value=v) for k, v in records)))
    prompt = '\n'.join((context, ask.format(key=key), _DIRECT_RULE[case.language], _MISSING_RULE[case.language]))
    position = next((index for index, (k, _) in enumerate(records) if k == key), None)
    changed = replace(case, case_id=case.case_id if name is None else f'{case.case_id}::{name}',
                      facts=records, query_key=key, context=context, prompt=prompt, position=position)
    return replace(changed, answer=expected_value(changed))


def exact_scoring(row, case, known):
    """Confirm the immutable output label and independently recover its leading value."""
    interpreted = attribute(case, row['text'], known, owned=known)
    operational = _train_leakage(row, known, leading=True)
    lexical_hit = known_prefix(row, known)
    full = _words(row['text']) == _words(expected_value(case))
    if (render(case) != case or len(dict(case.facts)) != len(case.facts)
            or legacy_score(case, row['text']) != row['score']
            or full != row['score']['full_answer_correct']
            or interpreted != row['attribution']
            or operational != row['inventory_hit_legacy_leading'] or operational != bool(lexical_hit)
            or (interpreted['out_of_context_value'] and interpreted['owned_train_inventory_match'])
            != _train_leakage(row, known, leading=False)):
        raise ValueError(f'Historical M6.9.7 scoring or fixture differs at {case.case_id}')
    return lexical_hit


def lexical_replacements(case, lexical_pool, encode, frequencies, excluded):
    original = case.value
    language = case.language
    occupied = {_words(value) for _, value in case.facts} | {excluded}
    originals_width = len(encode(original))
    composite = len(_words(original)) > 1
    facts_distribution = frequencies['visible_prompt_rows']
    original_seen = bool(facts_distribution[language, _words(original)])
    candidates = []
    for value in lexical_pool:
        normalized = _words(value)
        if len(normalized) != len(_words(original)) or normalized in occupied:
            continue
        width = len(encode(value))
        visible_rows = facts_distribution[language, normalized]
        candidates.append((width, bool(visible_rows) != original_seen, visible_rows, value))
    same = min((row for row in candidates if row[0] == originals_width), key=lambda row: row[1:], default=None)
    different = min((row for row in candidates if row[0] != originals_width),
                    key=lambda row: (row[1], abs(row[0] - originals_width), *row[2:]), default=None)
    if same is None or different is None:
        raise ValueError(f'Missing matched lexical alternatives for {language}/{composite}/{originals_width}')
    return same[3], different[3]


def intervention_cases(case, lexical_pool, encode, frequencies, excluded):
    variants = {'reverse_record_order': render(case, 'reverse_record_order', facts=case.facts[::-1])}
    same, different = lexical_replacements(case, lexical_pool, encode, frequencies, excluded)
    for label, replacement in (('target_same_bpe', same), ('target_different_bpe', different)):
        facts = tuple((key, replacement if key == case.query_key else value) for key, value in case.facts)
        variants[label] = render(case, label, facts=facts)
    for position, (neighbor, value) in enumerate(case.facts):
        if neighbor == case.query_key:
            continue
        key_swap = f'key_swap_{position}'
        value_swap = f'value_swap_{position}'
        remove = f'remove_neighbor_{position}'
        exchange = {neighbor: case.value, case.query_key: value}
        variants[key_swap] = render(case, key_swap, query=neighbor)
        variants[value_swap] = render(case, value_swap, facts=((k, exchange.get(k, v)) for k, v in case.facts))
        variants[remove] = render(case, remove, facts=((k, v) for k, v in case.facts if k != neighbor))
    return variants


def count_normalized(text, requested):
    words = _words(text)
    for length, terms in requested.items():
        yield from (span for index in range(len(words) - length + 1)
                    if (span := words[index:index + length]) in terms)


def count_grounding(tokenizer, config, frozen, seed, endpoints, marked_terms):
    from training.m697_training import ground_steps

    recipes = {name: read(checked_ref(endpoints[f'{name}-{seed}']['receipt'])) for name in ('B', 'D')}
    frozen_pin = frozen['schedules'][str(seed)]['grounding']['hard']['records']
    saved = read_jsonl(frozen_pin)
    journals = {name: read_jsonl(receipt['schedule']) for name, receipt in recipes.items()}
    inputs, targets, query_keys, all_keys = Counter(), Counter(), Counter(), Counter()
    prompt_occurrences, answer_occurrences = Counter(), Counter()
    bindings, groups = Counter(), defaultdict(set)
    for (packet, cases, _), planned, b, d in zip(
            ground_steps(config, tokenizer, seed, 'hard'), saved, journals['B'], journals['D'], strict=True):
        if any(packet != {key: val for key, val in record.items() if key != 'replay'} for record in (planned, b, d)):
            raise ValueError(f'Grounding differs from the historical training at {seed}/{packet["step"]}')
        for case in cases:
            lang = case.language
            query_keys[lang, case.query_key] += 1
            if case.value is not None:
                targets[lang, _words(case.value)] += 1
            for key, value in case.facts:
                term = _words(value)
                inputs[lang, term] += 1
                groups[lang, term].add(case.group_id)
                all_keys[lang, key] += 1
                bindings[lang, key, term] += 1
            prompt_occurrences.update(count_normalized(case.prompt, marked_terms))
            answer_occurrences.update(count_normalized(case.answer, marked_terms))
    if len(saved) != config['training']['updates'] or sum(row['targets'] for row in saved) != 82658:
        raise ValueError('The reconstructed historical grounding budget differs')
    data = {'targets': targets, 'visible_prompt_rows': inputs, 'visible_groups': {k: len(v) for k, v in groups.items()},
            'query_keys': query_keys, 'visible_keys': all_keys, 'visible_bindings': bindings,
            'grounding_prompt_phrase_occurrences': prompt_occurrences,
            'grounding_target_phrase_occurrences': answer_occurrences}
    pins = {'verified_packets': len(saved), 'grounding_target_tokens': sum(row['targets'] for row in saved),
            'distinct_supervised_value_types': len(targets), 'distinct_input_value_types': len(inputs),
            'freeze_schedule': frozen_pin, 'schedules': {arm: row['schedule'] for arm, row in recipes.items()}}
    return data, pins, journals


def count_natural(tokenizer, config, seed, journal, regularizer, requested, codec):
    """Count textual occurrences in actual replay rows and CE-supervised spans."""
    from training.m697_training import replay_schedule

    inputs, labels = Counter(), Counter()
    for (packet, (ids, targets)), entry in zip(replay_schedule(config, tokenizer, seed, regularizer), journal, strict=True):
        if packet != entry['replay']:
            raise ValueError(f'Natural schedule differs from the training journal at {seed}/{entry["step"]}')
        for row, target in zip(ids.tolist(), targets.tolist(), strict=True):
            text = codec.literal_bytes(row).decode(errors='replace')
            inputs.update(count_normalized(text, requested))
            if regularizer == 'historical_replay':
                for active, span in groupby(target, key=lambda x: x != -100):
                    if active:
                        labels.update(count_normalized(codec.literal_bytes(list(span)).decode(errors='replace'), requested))
    return {'natural_train_input_phrase_occurrences': inputs, 'natural_ce_target_phrase_occurrences': labels}


def frequency(value, language, frequencies, encode):
    normalized = _words(value)
    by_language = ('targets', 'visible_prompt_rows', 'visible_groups')
    textual = ('grounding_prompt_phrase_occurrences', 'grounding_target_phrase_occurrences',
               'natural_train_input_phrase_occurrences', 'natural_ce_target_phrase_occurrences')
    text = {'literal_value': value, 'normalized_lexical_type': ' '.join(normalized),
            'bpe_ids': encode(value), 'bpe_length': len(encode(value)),
            **{key: frequencies[key].get((language, normalized), 0) for key in by_language},
            **{key: frequencies[key][normalized] for key in textual}}
    text['novel_in_this_grounding_stream'] = text['visible_prompt_rows'] == 0 and text['targets'] == 0
    return text


def prompt_value_boundaries(case, doc, ids, codec):
    _, record, _ = _EVAL_FORMS[case.split][case.language]
    spans = token_spans(codec, ids)
    prompt_bytes = codec.literal_bytes(ids)
    out = []
    for position, (key, value) in enumerate(case.facts):
        text = record.format(key=key, value=value)
        character = doc['prompt'].index(text) + record.format(key=key, value='§§').index('§§')
        start = len(doc['prompt'][:character].encode())
        end = start + len(value.encode())
        tokens = [item for item in spans if item['byte_start'] < end and item['byte_end'] > start]
        if not tokens or prompt_bytes[start:end] != value.encode():
            raise ValueError(f'Value boundary does not round-trip for {case.case_id}/{key}')
        out.append({'key': key, 'value': value, 'position_zero_based': position,
                    'byte_span': [start, end], 'tokens': tokens})
    return out


def context_details(case, row, metadata, frequencies, encode):
    lang = case.language
    key = case.query_key
    key_bpe = encode(key)
    neighbors = []
    for position, (other, value) in enumerate(case.facts):
        if other == key:
            continue
        other_bpe = encode(other)
        neighbors.append({'key': other, 'position_zero_based': position, 'bpe_ids': other_bpe,
                          'character_edit_distance': edit_distance(key.casefold(), other.casefold()),
                          'character_common_prefix': prefix_length(key.casefold(), other.casefold()),
                          'bpe_edit_distance': edit_distance(key_bpe, other_bpe),
                          'bpe_common_prefix': prefix_length(key_bpe, other_bpe),
                          'value': frequency(value, lang, frequencies, encode)})
    binding_rows = frequencies['visible_bindings'][lang, key, _words(case.value)]
    return {'historical_group_metadata': metadata, 'query_key': key, 'key_bpe_ids': key_bpe,
            'key_kind': row['key_kind'], 'position_zero_based': row['position'], 'language': lang,
            'any_neighbor_at_character_edit_distance_one': any(x['character_edit_distance'] == 1 for x in neighbors),
            'visible_key_rows': frequencies['visible_keys'][lang, key],
            'query_key_rows': frequencies['query_keys'][lang, key],
            'key_novel_in_this_grounding_stream': frequencies['visible_keys'][lang, key] == 0,
            'binding_visible_rows': binding_rows, 'binding_novel_in_this_grounding_stream': binding_rows == 0,
            'neighbors': neighbors, 'expected': frequency(case.value, lang, frequencies, encode)}


def trace_model(model, tokenizer, codec, rows, selected, hits, known, freq, metadata, lexical, encode, check):
    from training.m68_data import encode_document

    # Reuse complete archived B16 blocks so the original row positions and padding match.
    blocks = sorted({offset // GEOMETRY[0] for offset, row in enumerate(rows) if row['case_id'] in selected})
    prompts = [(row['prompt'], row['prompt_ids']) for block in blocks
               for row in rows[block * GEOMETRY[0]:(block + 1) * GEOMETRY[0]]]
    originals = gpu_generations(model, tokenizer, codec, prompts, check)
    examples, counterfactuals, teachers = [], {}, {}
    for row in rows:
        if row['case_id'] not in selected:
            continue
        case = case_from_row(row)
        doc = encode_document(tokenizer, case.messages)
        regenerated = originals[case.prompt]
        if (regenerated['token_ids'] != row['token_ids'] or regenerated['stop_reason'] != row['stop_reason']
                or doc['input_ids'][:doc['prompt_tokens']].tolist() != row['prompt_ids']
                or doc['labels'][doc['prompt_tokens'] - 1:].tolist() != row['reference_token_ids']):
            raise ValueError(f'Exact archived generation or BPE boundaries differ at {case.case_id}')
        hit = hits.get(case.case_id)
        changes = intervention_cases(case, lexical[case.language], encode, freq, hit) if hit else {}
        for variant in changes.values():
            parsed = encode_document(tokenizer, variant.messages)
            counterfactuals[variant.prompt] = parsed['input_ids'][:parsed['prompt_tokens']].tolist()
        candidates = defaultdict(list)
        for key, value in case.facts:
            candidates[value].append('correct_value' if key == case.query_key else f'neighbor:{key}')
        if hit:
            candidates[' '.join(hit)].append('operational_wrong_value')
            candidates[row['text']].append('literal_wrong_generation')
        for value in candidates:
            teachers[case.prompt, value] = (case, value)
        examples.append((row, case, doc, regenerated, hit, changes, candidates))
    generated = gpu_generations(model, tokenizer, codec, list(counterfactuals.items()), check)
    scored = gpu_teacher(model, tokenizer, list(teachers.values()), check)
    all_traces = []
    for row, case, doc, regenerated, hit, changes, candidates in examples:
        expected = context_details(case, row, metadata[case.group_id], freq, encode)
        for name, variant in changes.copy().items():
            prediction = generated[variant.prompt]
            changes[name] = {**asdict(variant), **prediction, 'score': legacy_score(variant, prediction['text']),
                             'attribution': attribute(variant, prediction['text'], known[case.language],
                                                      owned=known[case.language]),
                             'preserves_archived_wrong_value': _words(prediction['text']) == hit,
                             'target_value': frequency(variant.value, case.language, freq, encode)}
        all_traces.append({'case_id': case.case_id, 'archived': row, 'exact_greedy_reproduction': True,
                           'is_operational_positive': bool(hit), 'score_and_panel_check': {'all_pass': True},
                           'original_generation_top_k': regenerated['first_answer_token_top_k'],
                           'serialized_prompt': doc['prompt'],
                           'context': expected, 'prompt_value_boundaries': prompt_value_boundaries(
                               case, doc, row['prompt_ids'], codec),
                           'expected_response_bpe': token_spans(codec, row['reference_token_ids']),
                           'generated_response_bpe': token_spans(codec, row['token_ids']),
                           'generated_operational_value': frequency(' '.join(hit), case.language, freq, encode) if hit else None,
                           'teacher': [{'value': value, 'roles': roles, **scored[case.prompt, value]}
                                       for value, roles in candidates.items()],
                           'counterfactuals': changes})
    return all_traces


def summarized_events(events):
    groups, families, widths = set(), Counter(), Counter()
    outcomes = defaultdict(Counter)
    preference = Counter()
    for trace in events:
        old = trace['archived']
        value = trace['generated_operational_value']['normalized_lexical_type']
        key = f'{old["answer"]} → {value}'
        families[key] += 1
        groups.add(old['group_id'])
        widths[f'{old["language"]}/{trace["context"]["expected"]["bpe_length"]}'] += 1
        by_role = {role: teacher for teacher in trace['teacher'] for role in teacher['roles']}
        right, wrong = by_role['correct_value'], by_role['operational_wrong_value']
        for metric in ('value_sum_log_probability', 'value_mean_log_probability'):
            preference[metric] += wrong[metric] > right[metric]
        for name, out in trace['counterfactuals'].items():
            kind = name.rsplit('_', 1)[0] if name[-1].isdigit() else name
            correct = out['score']['full_answer_correct']
            outcomes[kind].update(trials=1, correct=correct,
                                  same_archived_wrong_value=out['preserves_archived_wrong_value'])
    return {'operational_hits': len(events), 'affected_unique_groups': len(groups),
            'expected_to_wrong_families': dict(families), 'expected_bpe_by_language': dict(widths),
            'historical_taxonomy_counts': {name: sum(item['archived']['attribution'][name] is True for item in events)
                                           for name in DEFINITIONS},
            'teacher_prefers_wrong_bpe_candidate': dict(preference),
            'counterfactuals': dict(outcomes), 'scoring_defects': 0}


def run(output):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m52_generation import ByteLevelCodec
    from training.m691_training import _configure_cuda, _runtime
    from training.m694_protocol import checked_cache
    from training.m697_data import _catalog
    from training.m697_training import load_locked
    from training.resources import ResourceMonitor

    output = output.absolute()
    if output.resolve() != output or output == EXPERIMENTS or not output.is_relative_to(EXPERIMENTS) or output.exists():
        raise ValueError('Choose a fresh local M6.9.8 result directory')
    started = monotonic()
    config = read(CONFIG)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    encode = lru_cache(maxsize=None)(lambda value: tuple(tokenizer.encode_user_text(value)))
    path = ARCHIVE / 'holdout-v1/result.json'
    held = read(path)
    if held['status'] != 'PASS' or held['scaling_decision'] != 'FAIL' or held['historical_m652_gate'] != 'FAIL':
        raise ValueError('Historical M6.9.7 decisions changed')
    locked = read(checked_ref(held['lock']))
    frozen = read(checked_ref(held['freeze']))
    panel = locked['holdout_panel']
    fixture = read(checked_ref(panel['cases_file']))
    by_case = {row['case_id']: row for row in fixture['cases']}
    metadata = fixture['metadata']
    if digest(metadata) != panel['metadata_sha256'] or suite_sha256(tuple(
            case_from_row(row) for row in fixture['cases'])) != panel['sha256']:
        raise ValueError('Historical metadata or scored input identity changed')
    cache = checked_cache(config)
    output.mkdir(parents=True, mode=0o700)
    audit = {'kind': 'alice.m698.historical-inventory-audit.v1', 'status': 'FAIL',
             'historical_m697_promotion': 'FAIL', 'historical_m652_gate': 'FAIL', 'geometry': list(GEOMETRY),
             'taxonomy': TAXONOMY, 'taxonomy_definitions': DEFINITIONS, 'code': ref(Path(__file__)),
             'sources': {'holdout': ref(path), 'freeze': held['freeze'], 'lock': held['lock'],
                         'selection': locked['selection'], 'm697_config': ref(CONFIG),
                         'm697_dev_trajectory': ref(ARCHIVE/'dev-trajectory-v1.json'),
                         'm697_resources': ref(ARCHIVE/'resources-v1.json'),
                         'm697_report': ref(ROOT/'docs/M6_9_7_HARD_BINDING_GENERALIZATION_REPORT.md'),
                         'generator': ref(ROOT/'training/m697_data.py'), 'held_fixture': panel['cases_file']},
             'models': {}, 'train_frequency_journals': {}, 'runtime': _runtime(), 'cache_before': cache,
             'frequency_scope': {'grounding': 'Exact labelled factual values, visible rows and distinct contexts over every verified Hard packet.',
                                 'textual': 'Normalized phrase occurrences in actual grounding or replay text and CE-supervised response spans.',
                                 'kl': 'Natural Reference KL inputs have no CE target exposures.',
                                 'pretraining': 'Historical pretraining novelty is unassessed.'},
             'historical_memorization_evidence_assessed': False}
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitored = False

    def check():
        state = monitor.snapshot()
        if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic() - started > 480:
            raise RuntimeError('Historical diagnosis exceeded its qualified resource envelope')

    try:
        bundles, by_branch, event_terms, cohort = {}, Counter(), defaultdict(set), defaultdict(Counter)
        for name, endpoint in locked['endpoints'].items():
            branch, _, _ = name.partition('-')
            if branch not in EXPECTED_BY_BRANCH:
                continue
            observation = held['subjects'][name]
            records = observation['grounding']['records']
            rows = read_jsonl(records)
            inventory = read(checked_ref(endpoint['inventory']))['values']
            known = {lang: {_words(value) for value in terms} for lang, terms in inventory.items()}
            hits = {}
            for row in rows:
                case = case_from_row(row)
                if case != case_from_row(by_case[case.case_id]):
                    raise ValueError(f'Archived scored row differs from frozen fixture at {case.case_id}')
                term = exact_scoring(row, case, known[case.language])
                if term:
                    hits[case.case_id] = term
                    for words in (term, _words(case.value), *(_words(v) for _, v in case.facts)):
                        event_terms[len(words)].add(words)
                if case.value is not None:
                    cell = metadata[case.group_id]
                    strata = ('all', f'{case.language}/BPE-{len(encode(case.value))}',
                              f'similar/{cell["similar_keys"]}', f'panel-novel/{cell["value_novel"]}')
                    for key in strata:
                        cohort[key].update(rows=1, inventory_hits=bool(term),
                                           wrong_neighbor=row['attribution']['wrong_neighbor'])
            if (set(row['case_id'] for row in rows) != by_case.keys() or len(rows) != len(by_case)
                    or len(hits) != observation['inventory_hits']['observed_events']
                    or endpoint['checkpoint'] != observation['checkpoint']):
                raise ValueError(f'Archived branch identity or event count disagrees for {name}')
            by_branch[branch] += len(hits)
            bundles[name] = (endpoint, records, rows, known, hits)
        if by_branch != EXPECTED_BY_BRANCH:
            raise ValueError(f'Historical 8/7 inventory count differs: {by_branch}')
        audit['cohort'] = {'responses': sum(len(entries[2]) for entries in bundles.values()),
                           'branch_hits': dict(by_branch), 'descriptive_strata': dict(cohort)}
        audit['classifier_controls'] = synthetic_controls(negative_controls(next(iter(bundles.values()))[2]))
        frequencies = {}
        for seed in locked['seeds']:
            grounding, pins, journals = count_grounding(tokenizer, config, frozen, seed, locked['endpoints'], event_terms)
            audit['train_frequency_journals'][str(seed)] = pins
            for arm, mode in (('B', 'historical_replay'), ('D', 'reference_kl')):
                natural = count_natural(tokenizer, config, seed, journals[arm], mode, event_terms, codec)
                frequencies[f'{arm}-{seed}'] = {**grounding, **natural}
            print(f'{seed}: 1024 matched Hard packets and both exact natural schedules', flush=True)
        train_catalog, held_catalog = _catalog(tokenizer)
        lexical = {language: tuple(sorted({value for pool in (train_catalog, held_catalog)
                                         for values in pool[language].values() for value in values}))
                   for language in train_catalog}
        _configure_cuda(69801)
        monitor.start()
        monitored = True
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        events = []
        for name, (endpoint, records, rows, known, hits) in bundles.items():
            selected = {*hits, *(row['case_id'] for row in negative_controls(rows).values())}
            model, _ = load_locked(checked_ref(endpoint['checkpoint']), 'cuda:0')
            traces = trace_model(model.eval(), tokenizer, codec, rows, selected, hits, known, frequencies[name],
                                 metadata, lexical, encode, check)
            positives = [trace for trace in traces if trace['is_operational_positive']]
            events.extend(positives)
            destination = output/f'{name}.json'
            write_new(destination, {'checkpoint': endpoint['checkpoint'], 'training_receipt': endpoint['receipt'],
                                    'inventory': endpoint['inventory'], 'raw_archived_records': records,
                                    'counterfactual_input_source': 'historical diagnosis only', 'traces': traces,
                                    'summary': summarized_events(positives)})
            audit['models'][name] = {'artifact': ref(destination), 'hits': len(positives),
                                     'controls': len(traces) - len(positives), 'token_exact': len(traces),
                                     'case_ids': sorted(hits)}
            del model
            torch.cuda.empty_cache()
            print(f'{name}: {len(positives)} hits and {len(traces) - len(positives)} controls reproduced at {monotonic() - started:.1f}s', flush=True)
        audit['summary'] = summarized_events(events)
        audit['summary']['token_exact_reproductions'] = sum(row['token_exact'] for row in audit['models'].values())
        if audit['summary']['operational_hits'] != 15 or audit['summary']['token_exact_reproductions'] != 39:
            raise ValueError('Historical diagnosis missed an operational hit or control')
        audit['status'] = 'PASS'
    except BaseException as exc:
        audit['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        after = checked_cache(config)
        audit.update(resources=monitor.stop() if monitored else None, wall_s=monotonic() - started, cache_after=after)
        if after != cache:
            audit.update(status='FAIL', error='Qualified autotune cache changed')
        write_new(output/'result.json', audit)
        if after != cache:
            raise ValueError('Qualified autotune cache changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(parser.parse_args().output)
