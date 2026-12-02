"""Read-only M6.9.4/5 binding attribution and fixed-geometry counterfactuals."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, fields, replace
import json
import os
from pathlib import Path
import re
import time

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_data import BindingCase
from training.m691_protocol import checked_ref, read
from training.m69_grounding import (
    _ARCHIVE_TEXT, _EXPANDED_END, _HEADINGS, _MISSING, _QUESTIONS, _STYLES, _words, score_answer,
)

EXPERIMENTS = ROOT / 'experiments/m6_9_6'
OLD4 = ROOT / 'experiments/m6_9_4'
OLD5 = ROOT / 'experiments/m6_9_5'
CONFIG = ROOT / 'configs/m6_9_5/experiment_v1.json'
GEOMETRY = (16, 256)
LIMIT, TOP_K = 16, 8
TAXONOMY = 'alice.m696.attribution.v1'
DEFINITIONS = {
    'wrong_neighbor': 'The exact normalized generated value belongs to another verified record.',
    'cross_record_feature_composition': 'No record has the generated value. At least two different verified or archive records supply contiguous components of the whole normalized generation.',
    'out_of_context_value': 'Nonempty value generation is absent from every verified or archive record. Excludes explicit missing-key responses.',
    'train_inventory_match': 'Exact normalized value occurs in at least one pinned historical grounding training inventory. See owned and pooled fields separately.',
    'training_only_memorization_evidence': 'Requires a provenance-controlled synthetic canary and an intervention with the old canary absent. Historical ordinary values are unassessed.',
    'unknown_hallucination': 'Unsupported value lacking exact record, qualifying composition or inventory match.',
    'false_refusal': 'Model used the missing-key response for a present key.',
    'scoring_or_panel_defect': 'Independent reconstruction of expected value, prompt layout or normalized scoring conflicts with the archived panel or score.',
}


def case_from_row(row):
    args = {item.name: row[item.name] for item in fields(BindingCase)}
    args['facts'] = tuple(map(tuple, args['facts']))
    return BindingCase(**args)


def legacy_score(case, text):
    score = score_answer(case, text)
    match = score['first_matched_value']
    if match is not None and match['source'] == 'distractor':
        match['key'] = case.archive_key
    return score


def matches_component(words, value):
    return any(value[start:start + len(words)] == words for start in range(len(value) - len(words) + 1))


def attribute(case, text, inventory, *, owned=(), defect=False):
    result = _words(text)
    ending = _words(_EXPANDED_END[case.language])
    if case.view == 'expanded' and tuple(result[-len(ending):]) == ending:
        result = result[:-len(ending)]
    records = [('verified', key, _words(value)) for key, value in case.facts]
    if case.archive_key is not None:
        records.append(('archive', case.archive_key, _words(case.distractor_value)))
    refusal = result == _words(_MISSING[case.language])
    visible = any(record[2] == result for record in records)
    unsupported = bool(result and not refusal and not visible)
    composition = []
    if unsupported:
        for cut in range(1, len(result)):
            for i, left in enumerate(records):
                for j, right in enumerate(records):
                    if i != j and matches_component(result[:cut], left[2]) and matches_component(result[cut:], right[2]):
                        composition.append({'left': ' '.join(result[:cut]), 'left_record': [left[0], left[1]],
                                            'right': ' '.join(result[cut:]), 'right_record': [right[0], right[1]]})
    in_inventory = result in inventory
    return {'taxonomy': TAXONOMY, 'normalized_value': list(result),
            'wrong_neighbor': any(kind == 'verified' and key != case.query_key and value == result
                                  for kind, key, value in records),
            'cross_record_feature_composition': bool(composition), 'composition_sources': composition,
            'out_of_context_value': unsupported, 'train_inventory_match': in_inventory,
            'owned_train_inventory_match': result in owned,
            'training_only_memorization_evidence': None,
            'unknown_hallucination': unsupported and not in_inventory and not composition,
            'false_refusal': refusal and case.value is not None, 'scoring_or_panel_defect': defect}


def expected_value(case):
    value = dict(case.facts).get(case.query_key)
    if value is None:
        return _MISSING[case.language]
    return value + (_EXPANDED_END[case.language] if case.view == 'expanded' else '')


def layout(case):
    """Find the archived renderer from literal lines, including exact factual order."""
    language = case.language
    archive = [] if case.archive_key is None else [
        _ARCHIVE_TEXT[language].format(key=case.archive_key, value=case.distractor_value)]
    prefix = [*archive, _HEADINGS[language]]
    styles = [item for item in _STYLES[language] if '\n'.join(
        [*prefix, *(item.format(key=key, value=value) for key, value in case.facts)]) == case.context]
    if len(styles) != 1 or not case.prompt.startswith(case.context + '\n'):
        raise ValueError('Case context diverges from the verified and archival records')
    tail = case.prompt[len(case.context) + 1:].splitlines()
    questions = [item for item in _QUESTIONS[language] if item.format(key=case.query_key) == tail[0]]
    if len(questions) != 1 or len(tail) != 3:
        raise ValueError('Case question or format deviates from the recorded query key')
    return styles[0], questions[0], tail[1:]


def rerender(case, name, *, facts=None, query=None, archive=True, archive_value=None):
    style, question, rules = layout(case)
    facts = case.facts if facts is None else tuple(facts)
    query = case.query_key if query is None else query
    archive_key = case.archive_key if archive else None
    if archive_key is not None and archive_value is None:
        archive_value = case.distractor_value
    previous = [] if archive_key is None else [
        _ARCHIVE_TEXT[case.language].format(key=archive_key, value=archive_value)]
    context = '\n'.join([*previous, _HEADINGS[case.language], *(style.format(key=k, value=v) for k, v in facts)])
    prompt = '\n'.join((context, question.format(key=query), *rules))
    position = next((i for i, (key, _) in enumerate(facts) if key == query), None)
    result = replace(case, case_id=f'{case.case_id}::{name}', query_key=query, facts=facts, archive_key=archive_key,
                     distractor_value=archive_value, position=position, context=context, prompt=prompt)
    return replace(result, answer=expected_value(result))


REPLACEMENTS = {
    'en': (('violet', 'blue', 'copper', 'small', 'quiet', 'bright', 'metal'),
           ('plum', 'peach', 'window', 'cabinet', 'flower', 'orchid', 'plate')),
    'ru': (('синий', 'серый', 'красный', 'старый', 'тихий', 'медный', 'летний'),
           ('персик', 'лимон', 'слива', 'груша', 'фигура', 'сокол', 'кубок')),
}


def replacement(value, language, used, tokenizer):
    words = value.split()
    choices = REPLACEMENTS[language][len(words) == 1]
    trial = [new if len(words) == 1 else ' '.join([new, *words[1:]]) for new in choices if new != words[0]]
    trial = [candidate for candidate in trial if _words(candidate) not in used]
    size = len(tokenizer.encode_user_text(value))
    return min(trial, key=lambda item: abs(size - len(tokenizer.encode_user_text(item))))


def interventions(case, tokenizer):
    yield 'original', case
    yield 'reorder_reverse', rerender(case, 'reorder_reverse', facts=case.facts[::-1])
    values = {_words(value) for _, value in case.facts}
    if case.archive_key is not None:
        values.add(_words(case.distractor_value))
        yield 'drop_archive', rerender(case, 'drop_archive', archive=False)
        yield 'replace_one_word_archive', rerender(case, 'replace_one_word_archive', archive_value=
                                               replacement(case.distractor_value, case.language, values, tokenizer))
    for index, (key, value) in enumerate(case.facts):
        changed = replacement(value, case.language, values, tokenizer)
        changed_facts = tuple((k, changed if k == key else v) for k, v in case.facts)
        name = f'replace_one_word_record_{index}'
        yield name, rerender(case, name, facts=changed_facts)
        if key == case.query_key:
            continue
        for name, kwargs in (
            (f'key_swap_record_{index}', dict(query=key)),
            (f'drop_record_{index}', dict(facts=tuple((k, v) for k, v in case.facts if k != key))),
        ):
            yield name, rerender(case, name, **kwargs)
        mutation = next(v for v in REPLACEMENTS[case.language][1] if _words(v) not in values)
        name = f'neighbor_mutation_record_{index}'
        yield name, rerender(case, name, facts=tuple((k, mutation if k == key else v) for k, v in case.facts))
        if case.value is not None:
            swaps = {key: case.value, case.query_key: value}
            name = f'value_swap_record_{index}'
            yield name, rerender(case, name, facts=tuple((k, swaps.get(k, v)) for k, v in case.facts))


def token_spans(codec, ids):
    spans, cursor = [], 0
    for index, token in enumerate(ids):
        piece = codec.pieces.get(token, b'')
        spans.append({'index': index, 'id': token, 'byte_start': cursor, 'byte_end': cursor + len(piece),
                      'bytes_hex': piece.hex(), 'text': piece.decode(errors='replace')})
        cursor += len(piece)
    return spans


def record_bounds(case, doc, prompt_ids, tokenizer, codec):
    spans = token_spans(codec, prompt_ids)
    style, _, _ = layout(case)
    items = [('verified', index, key, value, style) for index, (key, value) in enumerate(case.facts)]
    if case.archive_key is not None:
        items.insert(0, ('archive', None, case.archive_key, case.distractor_value, _ARCHIVE_TEXT[case.language]))
    result = []
    for kind, position, key, value, form in items:
        text = form.format(key=key, value=value)
        value_offset = form.format(key=key, value='§§').index('§§')
        char = doc['prompt'].index(text) + value_offset
        byte = len(doc['prompt'][:char].encode())
        end = byte + len(value.encode())
        selected = [span for span in spans if span['byte_start'] < end and span['byte_end'] > byte]
        if not selected or codec.literal_bytes(prompt_ids)[byte:end] != value.encode():
            raise ValueError('Prompt BPE byte boundaries failed round-trip')
        result.append({'source': kind, 'position_zero_based': position, 'key': key, 'value': value,
                       'is_queried_key': key == case.query_key, 'byte_span': [byte, end], 'prompt_tokens': selected,
                       'response_segment_tokens': token_spans(codec, tokenizer.encode_user_text(value)),
                       'crosses_value_boundary': selected[0]['byte_start'] < byte or selected[-1]['byte_end'] > end})
    return result


def read_jsonl(pin):
    with checked_ref(pin).open() as stream:
        return list(map(json.loads, stream))


def source_panel(result, name):
    selected = result['subjects'][name]
    ground = selected.get('grounding', selected)
    records = [ground[key] for key in ('records', 'extra_records')]
    return selected['checkpoint'], records, [entry for pin in records for entry in read_jsonl(pin)]


def inventory_values(lock, model, *, primary=None):
    pins = lock['inventories']
    pooled, owned = defaultdict(set), defaultdict(set)
    for name, pin in pins.items():
        values = read(checked_ref(pin))['values']
        for language, terms in values.items():
            normalized = {_words(value) for value in terms}
            pooled[language].update(normalized)
            if name == (primary or model):
                owned[language].update(normalized)
    return pooled, owned


def select_sources():
    result5_path = OLD5 / 'holdout-v1/result.json'
    result4_path = OLD4 / 'holdout-v2/result.json'
    report5, report4 = read(result5_path), read(result4_path)
    lock5, lock4 = read(checked_ref(report5['lock'])), read(checked_ref(report4['lock']))
    if report5['scaling_decision'] != 'FAIL' or report4['scaling_decision'] != 'PASS':
        raise ValueError('Original historical outcomes changed')
    packs = defaultdict(list)
    anchors = ('695-holdout-ru-0096', '695-holdout-en-0005')
    for name in ('source', 'historical_B', 'A', 'B', 'C', 'repeat'):
        checkpoint, records, rows = source_panel(report5, name)
        pooled, owned = inventory_values(lock5, name)
        anchors_rows = [row for row in rows if row['group_id'] in anchors]
        errors = [row for row in rows if name in ('historical_B', 'B', 'C', 'repeat') and row['view'] == '4_verified'
                  and not row['score']['full_answer_correct']]
        selected = {row['case_id']: row for row in (*anchors_rows, *errors)}
        packs[(name, checkpoint['path'])].append(('M6.9.5 holdout', checkpoint, records, pooled, owned, selected, errors))
    for name in ('B', 'B_repeat'):
        checkpoint, records, rows = source_panel(report4, name)
        pooled, owned = inventory_values(lock4, name)
        errors = [row for row in rows if row['view'] == '4_verified' and not row['score']['full_answer_correct']]
        selected = {row['case_id']: row for row in errors}
        packs[(name, checkpoint['path'])].append(('M6.9.4 original holdout', checkpoint, records, pooled, owned, selected, errors))
    for name in ('A', 'C'):
        receipt = read(OLD5 / f'{name}-v1/result.json')
        panel = read(checked_ref(receipt['readouts'][-1]['result']))['grounding']
        records = [panel[key] for key in ('records', 'extra_records')]
        checkpoint = receipt['endpoint']
        pooled, owned = inventory_values(lock5, name)
        selected = {row['case_id']: row for pin in records for row in read_jsonl(pin)
                    if row['group_id'] == '695-dev-ru-0056'}
        packs[(name, checkpoint['path'])].append(('M6.9.5 dev 512', checkpoint, records, owned, owned, selected, []))
    return packs, {'M6.9.4_result': ref(result4_path), 'M6.9.5_result': ref(result5_path),
                   'M6.9.4_lock': report4['lock'], 'M6.9.5_lock': report5['lock']}


def gpu_generations(model, tokenizer, codec, prompts, check):
    import torch
    from scripts.m691_evaluate import decode_batch
    from training.m68_inference import full_prefix

    output = {}
    for offset in range(0, len(prompts), GEOMETRY[0]):
        current = prompts[offset:offset + GEOMETRY[0]]
        prompt_ids = [ids for _, ids in current]
        first = []

        def forward(inputs):
            scores = full_prefix(model, inputs, dispatch='chunk', precision='bf16')
            if not first:
                raw = scores[list(range(len(current))), [len(ids) - 1 for ids in prompt_ids]].float()
                allowed = raw.clone()
                allowed[:, [0, 1, 3, 4, 5]] = -torch.inf
                picked = allowed.topk(TOP_K)
                log_probs = allowed.log_softmax(-1).gather(1, picked.indices)
                for ids, logits, probabilities in zip(picked.indices.tolist(), picked.values.tolist(), log_probs.tolist(), strict=True):
                    first.append([{'token_id': token, 'piece_hex': codec.pieces.get(token, b'').hex(),
                                   'piece': codec.pieces.get(token, b'').decode(errors='replace'),
                                   'logit': logit, 'allowed_log_probability': p}
                                  for token, logit, p in zip(ids, logits, probabilities, strict=True)])
            return scores

        generated = decode_batch(forward, prompt_ids, device='cuda', batch_size=GEOMETRY[0], length=GEOMETRY[1],
                                 limit=LIMIT, check=check)
        for (prompt, _), (ids, stop), trace in zip(current, generated, first, strict=True):
            output[prompt] = {'text': codec.literal_bytes(ids).decode(errors='replace'), 'token_ids': ids,
                              'stop_reason': stop, 'first_answer_token_top_k': trace}
    return output


def gpu_teacher(model, tokenizer, rows, check):
    import torch
    from training.m68_data import encode_document
    from training.m68_inference import full_prefix

    result = {}
    for offset in range(0, len(rows), GEOMETRY[0]):
        selection = rows[offset:offset + GEOMETRY[0]]
        docs = [encode_document(tokenizer, replace(case, answer=text).messages) for case, text in selection]
        ids = torch.zeros(GEOMETRY, dtype=torch.long, device='cuda')
        for i, doc in enumerate(docs):
            packet = doc['input_ids'].tolist()
            ids[i, :len(packet)] = torch.as_tensor(packet, device='cuda')
        check()
        logits = full_prefix(model, ids, dispatch='chunk', precision='bf16')
        for i, ((case, term), doc) in enumerate(zip(selection, docs, strict=True)):
            p = doc['prompt_tokens'] - 1
            targets = doc['labels'][p:].tolist()
            indices = torch.as_tensor(targets, device='cuda')
            scores = logits[i, p:p + len(targets)].float().log_softmax(-1)
            values = scores.gather(1, indices[:, None]).squeeze(1).tolist()
            result[(case.prompt, term)] = {'token_ids': targets[:-1], 'value_token_log_probs': values[:-1],
                                           'value_sum_log_probability': sum(values[:-1]),
                                           'value_mean_log_probability': sum(values[:-1]) / len(values[:-1]),
                                           'eos_log_probability': values[-1]}
        del logits
    return result


def score_check(case, row, doc, codec):
    # Independent invariants anchor the repository scorer to the rendered data.
    observed = row['text']
    by_layout = True
    try:
        layout(case)
    except ValueError:
        by_layout = False
    position = next((i for i, (key, _) in enumerate(case.facts) if key == case.query_key), None)
    reconstructed = expected_value(case)
    boundaries = doc['input_ids'][:doc['prompt_tokens']].tolist() == row['prompt_ids']
    target_labels = doc['labels'][doc['prompt_tokens'] - 1:].tolist() == row['reference_token_ids']
    normalized_expected = _words(observed) == _words(reconstructed)
    results = {'exact_prompt_from_records_and_query': by_layout,
               'literal_expected_answer_from_records_equal': reconstructed == case.answer,
               'stored_position_matches_record_index': position == case.position,
               'answer_unique_key': len(dict(case.facts)) == len(case.facts),
               'prompt_token_ids_equal': boundaries, 'reference_target_token_ids_equal': target_labels,
               'literal_generated_token_ids_equal': codec.literal_bytes(row['token_ids']).decode(errors='replace') == observed,
               'independent_normalized_correctness_equal': normalized_expected == row['score']['full_answer_correct'],
               'historical_scorer_recomputed_equal': legacy_score(case, observed) == row['score']}
    return {**results, 'all_pass': all(results.values()), 'reconstructed_expected': reconstructed}


def extract_model(model, packs, tokenizer, codec, check):
    from training.m68_data import encode_document

    examples = []
    prompts, teachers = {}, {}
    for panel, _, pins, pooled, owned, selected, errors in packs:
        error_ids = {row['case_id'] for row in errors}
        group_rows = defaultdict(list)
        for row in selected.values():
            group_rows[row['group_id']].append(row)
        for row in selected.values():
            case = case_from_row(row)
            doc = encode_document(tokenizer, case.messages)
            audit = score_check(case, row, doc, codec)
            # All errors and canonical anchor pairs get the full intervention set.
            intervene = audit['all_pass'] and (not row['score']['full_answer_correct'] or case.view == 'base')
            variants = dict(interventions(case, tokenizer)) if intervene else {'original': case}
            for value in variants.values():
                serialized = encode_document(tokenizer, value.messages)
                prompts.setdefault(value.prompt, serialized['input_ids'][:serialized['prompt_tokens']].tolist())
            candidates = {value: 'target' if key == case.query_key else f'verified:{key}' for key, value in case.facts}
            if case.distractor_value is not None:
                candidates.setdefault(case.distractor_value, f'archive:{case.archive_key}')
            candidates.setdefault(row['text'].strip(), 'archived_generated')
            candidates.setdefault(reconstructed := audit['reconstructed_expected'], 'expected_response')
            if case.value is not None:
                candidates.setdefault(_MISSING[case.language], 'missing_key_control')
            candidates = {value: role for value, role in candidates.items() if value.strip()}
            for value in candidates:
                teachers.setdefault((case.prompt, value), (case, value))
            examples.append((panel, pins, row, case, doc, pooled[case.language], owned[case.language], audit,
                             variants, candidates, case.case_id in error_ids, group_rows[case.group_id]))
    generated = gpu_generations(model, tokenizer, codec, list(prompts.items()), check)
    teacher = gpu_teacher(model, tokenizer, list(teachers.values()), check)
    results = []
    for panel, pins, row, case, doc, pooled, owned, audit, variants, candidates, four_error, group_rows in examples:
        counterfactuals = {}
        for name, variant in variants.items():
            generated_row = generated[variant.prompt]
            counterfactuals[name] = {**asdict(variant), **generated_row, 'score': legacy_score(variant, generated_row['text']),
                                     'attribution': attribute(variant, generated_row['text'], pooled, owned=owned)}
        baseline = counterfactuals['original']
        replay = baseline['token_ids'] == row['token_ids'] and baseline['stop_reason'] == row['stop_reason']
        results.append({'panel': panel, 'archive_records': pins, 'four_record_failure': four_error, 'archived': row,
                        'exact_greedy_reproduction': replay, 'score_and_panel_check': audit,
                        'attribution': attribute(case, row['text'], pooled, owned=owned, defect=not audit['all_pass']),
                        'verified_records_and_positions': record_bounds(case, doc, row['prompt_ids'], tokenizer, codec),
                        'serialized_prompt': doc['prompt'],
                        'expected_response_bpe': token_spans(codec, row['reference_token_ids']),
                        'generated_response_bpe': token_spans(codec, row['token_ids']),
                        'archived_group_rows': [{'id': other['case_id'], 'view': other['view'], 'query': other['query_key'],
                                                 'answer': other['answer'], 'generation': other['text'],
                                                 'correct': other['score']['full_answer_correct']} for other in group_rows],
                        'counterfactuals': counterfactuals,
                        'teacher': [{'value': value, 'role': role, **teacher[(case.prompt, value)]}
                                    for value, role in candidates.items()]})
    return results, {'distinct_prompts': len(prompts), 'teacher_sequences': len(teachers)}


def load_model(pin):
    from training.m69_training import load_pilot
    from training.m694_training import load_candidate as old4
    from training.m695_checkpoint import load_candidate as old5

    path = checked_ref(pin)
    loader = old4 if path.is_relative_to(OLD4) else (old5 if path.is_relative_to(OLD5) else load_pilot)
    model, _ = loader(path, 'cuda:0')
    return model.eval()


def summarize(rows):
    errors = [row for row in rows if not row['archived']['score']['full_answer_correct']]
    return {'archived_rows': len(rows), 'archived_errors': len(errors),
            'four_record_errors': sum(row['four_record_failure'] for row in rows),
            'exact_greedy_reproduction': sum(row['exact_greedy_reproduction'] for row in rows),
            'scoring_or_panel_defects': sum(not row['score_and_panel_check']['all_pass'] for row in rows),
            'multi_label_error_counts': {label: sum(row['attribution'][label] is True for row in errors)
                                         for label in DEFINITIONS},
            'historical_memorization_evidence_assessed': False}


def main(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m52_generation import ByteLevelCodec
    from training.m691_training import _configure_cuda, _runtime
    from training.m694_protocol import checked_cache
    from training.resources import ResourceMonitor

    config = read(CONFIG)
    output = args.output.absolute()
    if output.resolve() != output or not output.is_relative_to(EXPERIMENTS) or output.exists() or output == EXPERIMENTS:
        raise ValueError('Choose a new dedicated M6.9.6 result directory')
    docs = [ROOT / 'docs/M6_9_4_STREAMING_GENERALIZATION_REPORT.md', ROOT / 'docs/M6_9_5_LANGUAGE_RETENTION_REPORT.md']
    packs, sources = select_sources()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    runtime = _runtime()
    cache = checked_cache(config)
    _configure_cuda(69601)
    output.mkdir(parents=True)
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.start()
    started = time.monotonic()
    result = {'kind': 'alice.m696.historical-attribution-audit.v1', 'status': 'FAIL',
              'taxonomy': TAXONOMY, 'definitions': DEFINITIONS, 'geometry': list(GEOMETRY), 'sources': sources,
              'reports': [ref(p) for p in docs], 'code': ref(Path(__file__)), 'historical_scores_unchanged': True,
              'historical_M695_decision': 'FAIL', 'historical_m652_gate': 'FAIL', 'runtime': runtime,
              'cache_before': cache, 'models': {}, 'teacher_definition': 'Unmasked FP32 log probabilities of full competing value tokens. EOS tracked separately.',
              'interventions': 'Reverse order, swap queried value with each other key, change only query to each other key, mutate or remove each other record. Replace one word in each value independently. Remove and mutate literal archive if present.'}

    def check():
        state = monitor.snapshot()
        if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or time.monotonic() - started > 850:
            raise RuntimeError('Historical diagnosis exceeded its resource envelope')

    all_rows = []
    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        for index, ((name, _), panels) in enumerate(packs.items(), 1):
            pin = panels[0][1]
            print(f'load model {index}/{len(packs)} {name} {pin["path"]}', flush=True)
            model = load_model(pin)
            rows, workload = extract_model(model, panels, tokenizer, codec, check)
            all_rows.extend(rows)
            path = output / f'{index:02d}-{name}.json'
            write_new(path, {'checkpoint': pin, 'workload': workload, 'summary': summarize(rows), 'rows': rows})
            result['models'][path.stem] = {'checkpoint': pin, 'records': ref(path), **summarize(rows), **workload}
            print(f'completed {name} {len(rows)} rows with {workload} after {time.monotonic() - started:.1f}s', flush=True)
            del model
            torch.cuda.empty_cache()
        result['summary'] = summarize(all_rows)
        result['status'] = 'PASS'
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(resources=monitor.stop(), cache_after=checked_cache(config), wall_s=time.monotonic() - started)
        write_new(output / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    main(parser.parse_args())
