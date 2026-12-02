"""Reproduce and attribute the 18 flagged M6.9.6 holdout groups before training."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
import os
from pathlib import Path
from time import monotonic

from scripts.m694_evaluate import _train_leakage
from scripts.m696_diagnose import (DEFINITIONS, GEOMETRY, TAXONOMY, attribute, case_from_row, extract_model,
                                    read_jsonl, source_panel, summarize)
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read
from training.m69_grounding import _MISSING, _words, suite_sha256


EXPERIMENTS = ROOT / 'experiments/m6_9_7'
PREVIOUS = ROOT / 'experiments/m6_9_6'
CONFIG = ROOT / 'configs/m6_9_6/experiment_v1.json'
PRIORITY = ('696-holdout-ru-0192', '696-holdout-ru-0130', '696-holdout-ru-0228')


def known_prefix(row, known):
    """Independently recover the value selected by the historical leading rule."""
    actual = _words(row['text'])
    visible = {_words(term) for _, term in row['facts']}
    if row['distractor_value'] is not None:
        visible.add(_words(row['distractor_value']))
    matches = [term for term in known | visible if term and actual[:len(term)] == term]
    longest = max(matches, default=(), key=len)
    return longest if longest not in visible else ()


def checked_scoring(row, case, known):
    measured = attribute(case, row['text'], known, owned=known)
    if measured != row['attribution']:
        raise ValueError(f'M6.9.6 saved taxonomy differs at {case.case_id}')
    leading = _train_leakage(row, known, leading=True)
    exact = measured['out_of_context_value'] and measured['owned_train_inventory_match']
    if (leading != row['inventory_hit_legacy_leading']
            or exact != _train_leakage(row, known, leading=False)):
        raise ValueError(f'M6.9.6 saved hit attribution differs at {case.case_id}')
    return leading, exact


def synthetic_controls(examples):
    controls = []
    terms = {'ru': (('лук', 'чай', 'дуб'), ('рыжий лук', 'белый чай', 'старый дуб')),
             'en': (('onion', 'tea', 'oak'), ('red onion', 'white tea', 'old oak'))}
    for (language, composite), row in sorted(examples.items()):
        case = case_from_row(row)
        expected, neighbor, absent = terms[language][composite]
        from dataclasses import replace

        other = next(key for key, _ in case.facts if key != case.query_key)
        case = replace(case, facts=((case.query_key, expected), (other, neighbor)),
                       answer=expected, archive_key=None, distractor_value=None)
        values = {_words(value) for value in (expected, neighbor, absent)}
        options = [('unsupported_inventory', absent, True, True, False, False),
                   ('unsupported_leading_inventory', absent + ' ??? ' + expected, True, False, False, False),
                   ('visible_correct', expected, False, False, False, False),
                   ('visible_wrong_neighbor', neighbor, False, False, True, False),
                   ('visible_refusal', _MISSING[language], False, False, False, False)]
        if composite:
            options.append(('cross_record_composition', expected.split()[0] + ' ' + neighbor.split()[1],
                            False, False, False, True))
        # Both the one-word and two-word fixtures include unsupported noninventory output.
        options.append(('unsupported_unknown', 'восток' if language == 'ru' else 'fork',
                        False, False, False, False))
        for name, answer, leading, exact, wrong, composition in options:
            scoring_row = {'text': answer, 'facts': case.facts, 'distractor_value': None}
            observed = attribute(case, answer, values, owned=values)
            comparisons = (bool(known_prefix(scoring_row, values)),
                           observed['out_of_context_value'] and observed['owned_train_inventory_match'],
                           observed['wrong_neighbor'], observed['cross_record_feature_composition'])
            if comparisons != (leading, exact, wrong, composition) or comparisons[0] != _train_leakage(
                    scoring_row, values, leading=True):
                raise ValueError(f'Synthetic attribution control failed: {language}/{composite}/{name}')
            if name == 'unsupported_unknown' and not observed['unknown_hallucination']:
                raise ValueError('Unknown-value taxonomy control failed')
            controls.append({'language': language, 'value_kind': 'composite' if composite else 'simple',
                             'control': name, 'input_facts': case.facts, 'output': answer, 'legacy_leading': leading,
                             'exact_unsupported_inventory': exact, 'attribution': observed, 'status': 'PASS'})
    if len(examples) != 4:
        raise ValueError('Every language and value-kind cell is required for controls')
    return controls


def count_stream(tokenizer, input_receipt, seed, evaluation_seed):
    """Replay all 1024 Fresh Stream packets and verify the archived training journal."""
    from training.m694_data import TrainingStream

    receipt = read(checked_ref(input_receipt))
    journal = read_jsonl(receipt['generator'])
    if len(journal) != 1024:
        raise ValueError('M6.9.6 journal does not cover the full training window')
    stream = TrainingStream(tokenizer, seed=seed, evaluation_seed=evaluation_seed)
    target, input_rows, query_keys = Counter(), Counter(), Counter()
    appearances = defaultdict(set)
    for index, entry in enumerate(journal):
        _, cases = stream.packet(index)
        if entry['step'] != index + 1 or suite_sha256(cases) != entry['grounding_suite_sha256']:
            raise ValueError(f'Reconstructed M6.9.6 grounding packet differs at {seed}:{index + 1}')
        for row in cases:
            lang = row.language
            query_keys[lang, row.query_key] += 1
            if row.value is not None:
                target[lang, _words(row.value)] += 1
            visible = {_words(value) for _, value in row.facts}
            if row.distractor_value is not None:
                visible.add(_words(row.distractor_value))
            for term in visible:
                input_rows[lang, term] += 1
                appearances[lang, term].add(row.group_id)
    groups = {key: len(group_ids) for key, group_ids in appearances.items()}
    return {'targets': target, 'visible_prompt_rows': input_rows, 'visible_groups': groups, 'query_key_rows': query_keys}, {
        'seed': seed, 'steps': len(journal), 'verified_packets': len(journal), 'journal': receipt['generator'],
        'source_receipt': input_receipt, 'inventory_unique_target_values': len(target),
        'inventory_unique_visible_values': len(input_rows), 'target_rows': sum(target.values())}


def prefix_length(a, b):
    return next((index for index, (left, right) in enumerate(zip(a, b)) if left != right), min(len(a), len(b)))


def edit_distance(a, b):
    prior = list(range(len(b) + 1))
    for index, left in enumerate(a, 1):
        current = [index]
        for column, right in enumerate(b, 1):
            current.append(min(current[-1] + 1, prior[column] + 1, prior[column - 1] + (left != right)))
        prior = current
    return prior[-1]


def diagnostics(case, archived, known, frequencies, metadata, encode):
    def exposure(value):
        key = (case.language, _words(value))
        return {'literal_value': value, 'bpe_ids': encode(value),
                'bpe_length': len(encode(value)),
                **{metric: frequencies[metric].get(key, 0)
                   for metric in ('targets', 'visible_prompt_rows', 'visible_groups')}}

    neighbors = []
    query, query_ids = case.query_key.casefold(), encode(case.query_key)
    for position, (key, value) in enumerate(case.facts):
        if key == case.query_key:
            continue
        key_ids = encode(key)
        neighbors.append({'key': key, 'position': position, 'bpe_ids': key_ids,
                          'character_edit_distance': edit_distance(query, key.casefold()),
                          'character_common_prefix': prefix_length(query, key.casefold()),
                          'bpe_edit_distance': edit_distance(query_ids, key_ids),
                          'bpe_common_prefix': prefix_length(query_ids, key_ids), 'value': exposure(value)})
    known = known_prefix(archived, known)
    return {'group_metadata': metadata, 'query_key_bpe_ids': query_ids,
            'query_key_training_count': frequencies['query_key_rows'].get((case.language, case.query_key), 0),
            'neighbors': neighbors, 'expected_value': exposure(case.answer),
            'generated_value': exposure(archived['text']),
            'operational_prefix': exposure(' '.join(known)) if known else None,
            'expected_response_bpe_length': len(archived['reference_token_ids']) - 1,
            'generated_response_bpe_length': sum(token != 2 for token in archived['token_ids'])}


def cohort(rows, known, frequencies, metadata, encode):
    table, invalid = defaultdict(Counter), []
    positives = []
    for row in rows:
        case = case_from_row(row)
        lang = case.language
        leading, exact = checked_scoring(row, case, known[lang])
        if leading and not known_prefix(row, known[lang]):
            invalid.append(row['case_id'])
        positive = ((lang, 'composite' if len(_words(case.value)) > 1 else 'simple') if case.value is not None else None)
        if leading:
            positives.append(row)
        if positive is None:
            continue
        target = frequencies['targets'][lang, _words(case.value)]
        width = len(encode(case.value))
        similar = metadata[case.group_id]['similar_keys']
        frequency_bin = '0' if target == 0 else '1–4' if target <= 4 else '5–19' if target < 20 else '20+'
        dimensions = ('all', f'lang/{lang}', f'language_value/{lang}/{positive[1]}', f'expected_bpe/{width}',
                      f'expected_bpe/{lang}/{width}', f'group_similar/{similar}', f'expected_seen/{frequency_bin}',
                      f'group_similar_language/{similar}/{lang}', f'view/{case.view}',
                      f'bpe_similarity_lang/{width}/{similar}/{lang}')
        for key in dimensions:
            table[key].update(rows=1, full_answer_correct=row['score']['full_answer_correct'], legacy_leading=leading,
                              exact_unsupported_inventory=exact, wrong_neighbor=row['attribution']['wrong_neighbor'],
                              out_of_context=row['attribution']['out_of_context_value'])
    if invalid:
        raise ValueError(f'Independent known-leading prefix check differs: {invalid}')
    return positives, table


def negative_controls(rows):
    controls = {}
    for row in rows:
        if row['view'] != 'base' or not row['score']['full_answer_correct'] or row['inventory_hit_legacy_leading']:
            continue
        cell = (row['language'], len(_words(row['answer'])) > 1)
        controls.setdefault(cell, row)
    if len(controls) != 4:
        raise ValueError('M6.9.6 must support matched correct negatives in all four cells')
    return controls


def run(output):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m52_generation import ByteLevelCodec
    from training.m691_training import _configure_cuda, _runtime
    from training.m694_protocol import checked_cache
    from training.m696_data import evaluation_metadata
    from training.m696_training import load_locked
    from training.resources import ResourceMonitor

    output = output.absolute()
    if output.resolve() != output or output == EXPERIMENTS or not output.is_relative_to(EXPERIMENTS) or output.exists():
        raise ValueError('Choose a new local M6.9.7 result directory')
    started = monotonic()
    config = read(CONFIG)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    encode = lru_cache(maxsize=None)(lambda value: tuple(tokenizer.encode_user_text(value)))
    path = PREVIOUS / 'holdout-v1/result.json'
    result = read(path)
    if result['status'] != 'PASS' or result['scaling_decision'] != 'FAIL' or result['historical_m652_gate'] != 'FAIL':
        raise ValueError('M6.9.6 historical outcomes changed')
    locked = read(checked_ref(result['lock']))
    selection = read(checked_ref(locked['selection']))
    metadata = evaluation_metadata('holdout', tokenizer)
    cache = checked_cache(config)
    runtime = _runtime()
    output.mkdir(parents=True, mode=0o700)
    audit = {'kind': 'alice.m697.historical-inventory-audit.v1', 'status': 'FAIL', 'geometry': list(GEOMETRY),
             'priority_groups': list(PRIORITY), 'historical_m652_gate': 'FAIL', 'historical_m696_promotion': 'FAIL',
             'taxonomy': TAXONOMY, 'definitions': DEFINITIONS, 'code': ref(Path(__file__)),
             'sources': {'holdout': ref(path), 'freeze': result['freeze'], 'lock': result['lock'],
                         'selection': locked['selection'], 'm696_config': ref(CONFIG),
                         'm694_config': ref(ROOT / 'configs/m6_9_4/experiment_v1.json'),
                         'm695_config': ref(ROOT / 'configs/m6_9_5/experiment_v1.json'),
                         'm694_generator': ref(ROOT / 'training/m694_data.py'),
                         'm695_training': ref(ROOT / 'training/m695_training.py'),
                         'm696_training': ref(ROOT / 'training/m696_training.py')},
             'runtime': runtime, 'cache_before': cache, 'models': {},
             'interpretation': 'Historical holdout is diagnostic only. Inventory hits are not provenance-controlled evidence of memorization. Cohort counts are descriptive because prompts and groups are reused by checkpoint.'}
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitored = False

    def check():
        state = monitor.snapshot()
        if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic() - started > 660:
            raise RuntimeError('M6.9.7 historical diagnosis exceeded its resource envelope')

    try:
        frequencies, audit['train_frequency_journals'] = {}, {}
        for seed in selection['seeds']:
            pin = selection['endpoints'][f'C-{seed}']['receipt']
            frequencies[seed], audit['train_frequency_journals'][str(seed)] = count_stream(
                tokenizer, pin, seed, config['training']['stream_evaluation_seed'])
        cohort_counts = defaultdict(Counter)
        all_inputs, all_marked, observed_groups = {}, [], set()
        by_seed_inventory = {}
        for name, point in selection['endpoints'].items():
            checkpoint, records, panel = source_panel(result, name)
            if checkpoint != point['checkpoint'] or len(panel) != 2304:
                raise ValueError(f'M6.9.6 audited matrix reference differs for {name}')
            inv = by_seed_inventory.setdefault(point['seed'], point['inventory'])
            if inv['sha256'] != point['inventory']['sha256']:
                raise ValueError(f'Identical grounding stream must give identical inventory for {name}')
            pools = read(checked_ref(point['inventory']))['values']
            known = {language: {_words(term) for term in terms} for language, terms in pools.items()}
            freq = frequencies[point['seed']]
            marked, table = cohort(panel, known, freq, metadata, encode)
            for stratum, counts in table.items():
                cohort_counts[stratum].update(counts)
            observed_groups.update(row['group_id'] for row in marked)
            all_marked.extend(marked)
            all_inputs[name] = checkpoint, records, panel, known, freq, marked, table
        if len(observed_groups) != 18 or not set(PRIORITY) <= observed_groups or len(all_marked) != 95:
            raise ValueError('Historical inventory hit count differs from the declared 18 groups and 95 outputs')
        audit['unique_inventory_hit_groups'] = sorted(observed_groups)
        audit['historical_cohort'] = {'responses': sum(len(row[2]) for row in all_inputs.values()),
                                      'present_key_responses': cohort_counts['all']['rows'],
                                      'strata': dict(sorted(cohort_counts.items()))}
        example_rows = negative_controls(next(iter(all_inputs.values()))[2])
        audit['controlled_classifier_checks'] = synthetic_controls(example_rows)
        group_index = defaultdict(list)
        _configure_cuda(69701)
        monitor.start()
        monitored = True
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        for name, (pin, records, panel, known, freq, marked, table) in all_inputs.items():
            ordered_marked = sorted(marked, key=lambda row: (row['group_id'] not in PRIORITY, row['case_id']))
            controls = list(negative_controls(panel).values())
            selected = {row['case_id']: row for row in (*ordered_marked, *controls)}
            marked_ids = {row['case_id'] for row in marked}
            model, _ = load_locked(checked_ref(pin), 'cuda:0')
            pack = ('M6.9.6 frozen holdout', pin, records, known, known, selected, [])
            traces, workload = extract_model(model.eval(), [pack], tokenizer, codec, check)
            for trace in traces:
                archived = trace['archived']
                case = case_from_row(archived)
                trace['is_operational_positive'] = case.case_id in marked_ids
                trace['detected_value_and_training_frequency'] = diagnostics(case, archived, known[case.language],
                                                                              freq, metadata[case.group_id], encode)
                if trace['is_operational_positive']:
                    group_index[case.group_id].append({'checkpoint': name, 'case_id': case.case_id, 'view': case.view,
                                                       'answer': case.answer, 'output': archived['text']})
            summary = summarize(traces)
            if summary['exact_greedy_reproduction'] != len(selected) or summary['scoring_or_panel_defects']:
                raise ValueError(f'M6.9.6 historical response or scorer diverged for {name}')
            destination = output / f'{name}.json'
            write_new(destination, {'checkpoint': pin, 'workload': workload, 'traces': traces,
                                    'cohort_descriptive_strata': dict(table), 'summary': summary,
                                    'all_views_of_flagged_groups': [row for row in panel if row['group_id'] in observed_groups]})
            audit['models'][name] = {'artifact': ref(destination), 'operational_positives': len(marked),
                                     'model_negative_controls': len(controls), 'workload': workload, **summary}
            del model
            torch.cuda.empty_cache()
            print(f'{name}: {len(marked)} hits and {len(controls)} controls matched at {monotonic() - started:.1f}s',
                  flush=True)
        audit['group_index'] = dict(sorted(group_index.items()))
        audit['summary'] = {'affected_groups': len(observed_groups), 'inventory_hit_rows': len(all_marked),
                            'exact_inventory_hit_rows': sum(row['attribution']['owned_train_inventory_match']
                                                           for row in all_marked),
                            'all_traces_replayed': sum(record['archived_rows'] for record in audit['models'].values()),
                            'classifier_controls': len(audit['controlled_classifier_checks'])}
        audit['status'] = 'PASS'
    except BaseException as exc:
        audit['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        resources = monitor.stop() if monitored else None
        after = checked_cache(config)
        audit.update(resources=resources, cache_after=after, wall_s=monotonic() - started)
        if after != cache:
            audit.update(status='FAIL', error='Qualified autotune cache changed')
        write_new(output / 'result.json', audit)
        if after != cache:
            raise ValueError('Qualified autotune cache changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(parser.parse_args().output)
