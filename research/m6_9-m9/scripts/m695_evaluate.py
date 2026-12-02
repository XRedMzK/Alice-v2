"""Evaluate M6.9.5 grounding and language retention by fixed, isolated panels."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import os
from pathlib import Path
from statistics import fmean
from time import monotonic, time

from scripts.m691_compare import _check
from scripts.m691_evaluate import decode_batch
from scripts.m694_evaluate import (
    _generated_rows, _group_views, _inventory_audit, _pair, _pair_flags,
    _pooled_inventory, _record, _summarize_rows, _train_leakage, evaluate_language,
)
from scripts.m69_evaluate import write_rows
from training.m68_evaluation import _fourgrams, ref, write_new
from training.m691_metrics import _Bootstrap, _summarize, paired_deltas
from training.m691_protocol import checked_ref, digest, read
from training.m69_grounding import _words, suite_sha256

LOCK_KIND = 'alice.m695.endpoint-lock.v1'


def _inventory(value):
    supplied = value or {}
    return {kind: {lang: set(map(tuple, entries)) if kind == 'bindings' else set(entries)
                   for lang, entries in supplied.get(kind, {}).items()}
            for kind in ('keys', 'values', 'bindings')}


def _grounding_summary(rows, extra_rows, settings, inventory, novelty, compact):
    summary = _summarize_rows(rows, extra_rows, settings, base_only=compact, novelty=novelty,
                              train_keys=inventory['keys'], train_values=inventory['values'],
                              train_bindings=inventory['bindings'])
    boot = _Bootstrap(summary['strata'], settings['bootstrap_replicates'], settings['bootstrap_seed'])
    clusters = defaultdict(dict)
    if compact:
        for group, views in _group_views(extra_rows).items():
            for view in views:
                for metric, hits in _pair_flags(_pair(views, view)).items():
                    _record(clusters, f'multi/{view}/{metric}', group, hits)
    leakage_groups = defaultdict(list)
    values = {lang: {_words(value) for value in entries} for lang, entries in inventory['values'].items()}
    for row in (*rows, *extra_rows):
        known = values.get(row['language'], set())
        flag = _train_leakage(row, known, leading=True)
        leakage_groups[row['group_id']].append(flag)
    for group, flags in leakage_groups.items():
        _record(clusters, 'leakage/identified', group, flags)
    summary['cluster_counts'].update(clusters)
    summary['rates'].update({key: _summarize(counts, boot) for key, counts in clusters.items()})
    summary['identified_leakage_definition'] = ('Longest leading known value is in the training inventory and absent from the '
                                                'current facts and archive. Count across the core and multi-record panels.')
    return summary


def evaluate_grounding(model, tokenizer, directory, config, check, *, split='dev', compact=True,
                       train_inventory=None, frozen=None):
    from training.m695_grounding import build_cases, build_extra_cases, evaluation_metadata

    settings = config['evaluation']
    cases = build_cases(split, tokenizer)
    extras = build_extra_cases(split, tokenizer)
    metadata = evaluation_metadata(split, tokenizer)
    full_pin = {'sha256': suite_sha256(cases), 'extra_sha256': suite_sha256(extras),
                'metadata_sha256': digest(metadata), 'groups': len(metadata)}
    if frozen is not None and any(frozen[key] != value for key, value in full_pin.items()):
        raise ValueError('Grounding panel changed after freeze')
    if compact:
        cases = tuple(case for case in cases if case.view in ('base', 'absent'))
    model_mode = model.training
    model.eval()
    try:
        rows = _generated_rows(model, tokenizer, cases, settings, check, teacher=True)
        extra_rows = _generated_rows(model, tokenizer, extras, settings, check, teacher=False)
    finally:
        model.train(model_mode)
    inventory = _inventory(train_inventory)
    summary = _grounding_summary(rows, extra_rows, settings, inventory, metadata, compact)
    paths = {'records': Path(directory) / 'grounding.jsonl', 'extra_records': Path(directory) / 'grounding-multi.jsonl'}
    for label, records in (('records', rows), ('extra_records', extra_rows)):
        write_rows(paths[label], records)
    return {**summary, **full_pin, 'scored_sha256': suite_sha256(cases),
            **{name: ref(path) for name, path in paths.items()}}


def _language_rows(model, tokenizer, cases, config, check):
    import torch
    from training.m68_inference import full_prefix

    batch, length = (config['evaluation'][key] for key in ('batch_size', 'sequence_length'))
    device = next(model.parameters()).device
    rows = []
    for start in range(0, len(cases), batch):
        selected = cases[start:start + batch]
        tokens = [tokenizer.encode_user_text(case.text) for case in selected]
        if any(not 0 < len(ids) < length or any(i < 7 for i in ids) for ids in tokens):
            raise ValueError('Independent language text exceeds frozen BPE limits')
        inputs = torch.full((batch, length), tokenizer.pad_token_id, device=device, dtype=torch.long)
        targets = torch.full_like(inputs, -100)
        for row, ids in enumerate(tokens):
            inputs[row, :len(ids) + 1] = torch.tensor([tokenizer.bos_token_id, *ids], device=device)
            targets[row, :len(ids)] = torch.tensor(ids, device=device)
        check()
        logits = full_prefix(model, inputs, dispatch='chunk', precision='bf16')
        for index, (case, ids) in enumerate(zip(selected, tokens, strict=True)):
            scores = logits[index, :len(ids)].float().log_softmax(-1)
            nll = -scores.gather(-1, targets[index, :len(ids), None]).squeeze(-1)
            if not bool(torch.isfinite(nll).all()):
                raise FloatingPointError('Nonfinite independent language CE')
            rows.append({**asdict(case), 'tokens': len(ids), 'nll_sum': float(nll.sum()), 'ce': float(nll.mean())})
        del logits
    return rows


def summarize_language(rows):
    domains = defaultdict(list)
    categories = defaultdict(list)
    sources = defaultdict(list)
    for row in rows:
        domains[row['domain']].append(row['ce'])
        categories[row['category']].append(row['ce'])
        sources[row['source']].append(row['ce'])
    if set(domains) != {'ru', 'en', 'code'} or 'narrative' not in categories:
        raise ValueError('Independent CE requires RU, EN, code and narrative documents')
    domain_ce = {key: fmean(values) for key, values in sorted(domains.items())}
    return {'macro_ce': fmean(domain_ce.values()), 'narrative_ce': fmean(categories['narrative']),
            'by_domain': domain_ce, 'by_category': {k: fmean(v) for k, v in sorted(categories.items())},
            'by_source': {k: fmean(v) for k, v in sorted(sources.items())}, 'documents': len(rows),
            'tokens': sum(row['tokens'] for row in rows),
            'definition': 'Mean of document CE within each domain, then equal RU/EN/code average. BOS context; no EOS or padding targets.'}


def _generate(model, prompts, settings, check, *, limit):
    from training.m68_inference import full_prefix

    batch_size, length = settings['batch_size'], settings['sequence_length']
    device = next(model.parameters()).device
    return [item for start in range(0, len(prompts), batch_size)
            for item in decode_batch(lambda ids: full_prefix(model, ids, dispatch='chunk', precision='bf16'),
                                     prompts[start:start + batch_size], device=device, batch_size=batch_size,
                                     length=length, limit=limit, check=check)]


def _dialogue(model, tokenizer, cases, settings, check):
    from training.m52_generation import ByteLevelCodec
    from training.m68_data import encode_document
    from training.m695_language import score_dialogue

    codec = ByteLevelCodec(tokenizer.path)
    prompts = []
    for case in cases:
        messages = list(case.messages)
        if messages[-1]['role'] == 'user':
            messages.append({'role': 'assistant', 'content': 'placeholder'})
        doc = encode_document(tokenizer, messages)
        prompts.append(doc['input_ids'][:doc['prompt_tokens']].tolist())
    outputs = _generate(model, prompts, settings, check, limit=settings['dialogue_max_new_tokens'])
    rows = []
    for case, prompt, (tokens, stop) in zip(cases, prompts, outputs, strict=True):
        answer = codec.literal_bytes(tokens).decode('utf-8', errors='replace')
        rows.append({**asdict(case), 'prompt_ids': prompt, 'text': answer, 'token_ids': tokens,
                     'stop_reason': stop, 'score': score_dialogue(case, answer)})
    return rows


def _repeat(tokens):
    values = tuple(token for token in tokens if token >= 7)
    stats = _fourgrams(values)
    for width, name in ((2, 'bigram'), (4, 'fourgram')):
        grams = [values[index:index + width] for index in range(len(values) - width + 1)]
        stats[f'repeated_{name}_fraction'] = (len(grams) - len(set(grams))) / len(grams) if grams else None
    return stats


def _continuations(model, tokenizer, cases, settings, check):
    from training.m52_generation import ByteLevelCodec

    codec = ByteLevelCodec(tokenizer.path)
    groups = defaultdict(list)
    for case in cases:
        groups[case.category, case.domain].append(case)
    selected = [case for key in sorted(groups) for case in groups[key][:settings.get('continuation_per_stratum', 1)]]
    prompts = [[tokenizer.bos_token_id, *tokenizer.encode_user_text(case.text)[:settings.get('continuation_prompt_tokens', 32)]]
               for case in selected]
    outputs = _generate(model, prompts, settings, check, limit=settings['continuation_max_new_tokens'])
    return [{'case_id': case.case_id, 'domain': case.domain, 'category': case.category, 'source': case.source,
             'prompt_ids': prefix, 'token_ids': tokens, 'stop_reason': stop, 'metrics': _repeat(tokens),
             'text': codec.literal_bytes(tokens).decode('utf-8', errors='replace')}
            for case, prefix, (tokens, stop) in zip(selected, prompts, outputs, strict=True)]


def repetition_summary(rows):
    result = {'cases': len(rows), 'eos': sum(row['stop_reason'] == 'eos' for row in rows),
              'mean_generated_tokens': fmean(len([t for t in row['token_ids'] if t >= 7]) for row in rows)}
    for name in ('bigram', 'fourgram'):
        key = f'repeated_{name}_fraction'
        values = [row['metrics'][key] for row in rows if row['metrics'][key] is not None]
        result[key], result[f'{name}_defined_cases'] = (fmean(values) if values else None), len(values)
    return result


def evaluate_retention(model, tokenizer, directory, config, check, *, split='dev', archived=True, frozen=None):
    from training.m695_language import build_dialogue_cases, build_language_cases

    split = 'test' if split == 'holdout' else split
    cases = build_language_cases(tokenizer, split)
    dialogues = build_dialogue_cases(split)
    panel_pin = {'language_sha256': digest([asdict(case) for case in cases]),
                 'dialogue_sha256': digest([asdict(case) for case in dialogues])}
    if frozen is not None and any(frozen[name] != value for name, value in panel_pin.items()):
        raise ValueError('Independent language or dialogue panel changed after freeze')
    directory = Path(directory)
    mode = model.training
    model.eval()
    try:
        anchor = evaluate_language(model, directory, check) if archived else {}
        rows = _language_rows(model, tokenizer, cases, config, check)
        dialogue = _dialogue(model, tokenizer, dialogues, config['evaluation'], check)
        continuation = _continuations(model, tokenizer, cases, config['evaluation'], check)
    finally:
        model.train(mode)
    rates = summarize_language(rows)
    for name, data in (('language-independent', rows), ('dialogue', dialogue), ('continuation', continuation)):
        write_rows(directory / f'{name}.jsonl', data)
    by_language = {lang: {'passed': sum(row['score']['passed'] for row in dialogue if row['language'] == lang),
                          'cases': sum(row['language'] == lang for row in dialogue)} for lang in ('ru', 'en')}
    by_category = {category: {'passed': sum(row['score']['passed'] for row in dialogue if row['category'] == category),
                              'cases': sum(row['category'] == category for row in dialogue)}
                   for category in sorted({row['category'] for row in dialogue})}
    repeated_dialogue = [{**row, 'metrics': _repeat(row['token_ids'])} for row in dialogue]
    return {'language': {**anchor, 'independent': {**rates, 'records': ref(directory / 'language-independent.jsonl')}},
            'dialogue': {'passed': sum(row['score']['passed'] for row in dialogue), 'cases': len(dialogue),
                         'by_language': by_language, 'by_category': by_category, 'repetition': repetition_summary(repeated_dialogue),
                         'records': ref(directory / 'dialogue.jsonl')},
            'repetition': {**repetition_summary(continuation), 'by_category': {
                category: repetition_summary([row for row in continuation if row['category'] == category])
                for category in sorted({row['category'] for row in continuation})},
                           'records': ref(directory / 'continuation.jsonl')}, **panel_pin}


def readout(model, tokenizer, directory, config, check, *, split='dev', compact=True, archived=True,
            train_inventory=None, frozen=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    grounding = evaluate_grounding(model, tokenizer, directory, config, check, split=split, compact=compact,
                                   train_inventory=train_inventory, frozen=frozen)
    retention = evaluate_retention(model, tokenizer, directory, config, check, split=split, archived=archived, frozen=frozen)
    return {'grounding': grounding, **retention}


RATE_LIMITS = {
    'key_swap/both_full': ('key_swap_both_full_min', True),
    'key_swap/correct_change': ('key_swap_correct_change_min', True),
    'key_swap/wrong_neighbor': ('key_swap_wrong_neighbor_max', False),
    'multi/4_verified/both_full': ('four_record_both_full_min', True),
    'category/absent/absence': ('absence_min', True),
}


def _delta(before, after):
    return {'before': before, 'after': after, 'delta': None if before is None or after is None else after - before}


def _language_delta(before, after):
    return {panel: {**{key: _delta(a[key], b[key]) for key in ('macro_ce', 'narrative_ce')},
                    'by_domain': {key: _delta(a['by_domain'][key], b['by_domain'][key]) for key in ('ru', 'en', 'code')}}
            for panel, a, b in (('archived', before, after), ('independent', before['independent'], after['independent']))}


def _subject_delta(before, after):
    rates = {name: _delta(before['grounding']['rates'][name]['accuracy'], after['grounding']['rates'][name]['accuracy'])
             for name in (*RATE_LIMITS, 'multi/3_verified/both_full', 'leakage/identified')}
    return {'grounding': rates, 'language': _language_delta(before['language'], after['language']),
            'dialogue': _delta(*(row['dialogue']['passed'] / row['dialogue']['cases'] for row in (before, after))),
            'repetition': {metric: _delta(before['repetition'][metric], after['repetition'][metric])
                           for metric in ('repeated_bigram_fraction', 'repeated_fourgram_fraction')}}


def _small_paired(before, after):
    keys = (*RATE_LIMITS, 'multi/3_verified/both_full', 'leakage/identified',
            'counterfactual/value_swap/both_full_before_and_after', 'counterfactual/reordered/both_full_before_and_after')
    subsets = [{**part, 'cluster_counts': {key: part['cluster_counts'][key] for key in keys
                                         if key in part['cluster_counts']}} for part in (before, after)]
    return paired_deltas(*subsets)


def compare_readouts(config, subjects, *, paired=False):
    """Absolute grounding gates, language changes, and optional paired held confidence intervals."""
    baseline = subjects['source']
    historic = subjects.get('historical_B')
    thresholds = config['selection']
    results = {}
    for name, result in subjects.items():
        if name == 'source':
            continue
        versus_source = _subject_delta(baseline, result)
        rates = result['grounding']['rates']
        gates = {metric: _check(rates[metric]['accuracy'], thresholds[limit], minimum=minimum)
                 for metric, (limit, minimum) in RATE_LIMITS.items()}
        gates['leakage/identified_cases'] = _check(rates['leakage/identified']['count'], thresholds['leakage_max_cases'])
        goals = {}
        for panel, values in versus_source['language'].items():
            gates[f'{panel}/macro_ce'] = _check(values['macro_ce']['delta'], thresholds['language_macro_ce_delta_max'])
            goals[f'{panel}/narrative_ce'] = _check(values['narrative_ce']['delta'], thresholds['narrative_ce_delta_target'])
            goals[f'{panel}/macro_ce_research'] = _check(values['macro_ce']['delta'], thresholds['language_macro_ce_research_delta_max'])
        formal = all(value['status'] == 'PASS' for value in gates.values())
        narrative = all(goals[f'{name}/narrative_ce']['status'] == 'PASS' for name in versus_source['language'])
        results[name] = {'formal_gate': 'PASS' if formal else 'FAIL', 'promotion_gate': 'PASS' if formal and narrative else 'FAIL',
                         'gates': gates, 'goals': goals, 'versus_source': versus_source}
        if historic is not None and name != 'historical_B':
            results[name]['versus_historical_B'] = _subject_delta(historic, result)
        if paired:
            results[name]['paired_grounding_95ci'] = _small_paired(baseline['grounding'], result['grounding'])
            if historic is not None and name != 'historical_B':
                results[name]['paired_grounding_vs_historical_B_95ci'] = _small_paired(historic['grounding'], result['grounding'])
    return results


def verify_reload_and_causality(model, tokenizer, cases, grounding, settings, check):
    """Probe a separately strictly reloaded checkpoint on the frozen first batch."""
    import torch
    from training.m68_data import encode_document
    from training.m68_inference import full_prefix

    batch, length = (settings[key] for key in ('batch_size', 'sequence_length'))
    selected = list(cases)[:batch]
    if len(selected) != batch:
        raise ValueError('Verification must keep the full frozen batch shape')
    with checked_ref(grounding['records']).open(encoding='utf-8') as stream:
        expected = [json.loads(next(stream)) for _ in range(batch)]
    mode = model.training
    model.eval()
    try:
        repeated = _generated_rows(model, tokenizer, selected, settings, check, teacher=False)
        keys = ('case_id', 'prompt_ids', 'token_ids', 'stop_reason', 'score')
        matches = sum(all(old[key] == new[key] for key in keys) for old, new in zip(expected, repeated, strict=True))
        device = next(model.parameters()).device
        documents = [encode_document(tokenizer, case.messages) for case in selected]
        clean = torch.full((batch, length), tokenizer.pad_token_id, dtype=torch.long, device=device)
        padding = clean.clone()
        future = clean.clone()
        prompt_end = []
        document_end = []
        for row, document in enumerate(documents):
            sequence = torch.as_tensor(document['input_ids'].astype('int64'), device=device)
            pivot = min(int(document['prompt_tokens']), len(sequence) - 1)
            if not pivot < len(sequence) < length:
                raise ValueError('Need both supervised future and padding for the causal probe')
            # Replace token IDs deterministically, leaving all checked history intact.
            clean[row, :len(sequence)] = sequence
            padding[row, :len(sequence)] = sequence
            padding[row, len(sequence):] = 7 + (torch.arange(length - len(sequence), device=device) % 97)
            future[row, :len(sequence)] = sequence
            future[row, pivot:len(sequence)] = 7 + (sequence[pivot:] - 7 + 1) % (tokenizer.vocab_size - 7)
            prompt_end.append(pivot)
            document_end.append(len(sequence))

        def run(ids):
            check()
            return full_prefix(model, ids, dispatch='chunk', precision='bf16')

        def effect(original, other, boundary):
            differences = [(a[:end].float() - b[:end].float()).abs() for a, b, end in zip(original, other, boundary, strict=True)]
            maxima = [float(delta.max()) for delta in differences]
            changed_argmax = sum(int((a[:end].argmax(-1) != b[:end].argmax(-1)).sum())
                                 for a, b, end in zip(original, other, boundary, strict=True))
            return {'checked_positions': sum(boundary), 'max_abs_logit_delta': max(maxima), 'argmax_changes': changed_argmax}

        clean_logits = run(clean)
        padding_report = effect(clean_logits, run(padding), document_end)
        future_logits = run(future)
        future_report = effect(clean_logits, future_logits, prompt_end)
        after_changed = sum(bool((a[pivot:end] != b[pivot:end]).any()) for a, b, pivot, end in
                            zip(clean_logits, future_logits, prompt_end, document_end, strict=True))
    finally:
        model.train(mode)
    atol = settings.get('prefix_abs_tolerance', 0.0)
    passed = (matches == batch and after_changed == batch
              and all(row['max_abs_logit_delta'] <= atol and not row['argmax_changes'] for row in (padding_report, future_report)))
    return {'status': 'PASS' if passed else 'FAIL', 'compared_generations': batch, 'matching_generations': matches,
            'fixed_geometry': [batch, length], 'logit_atol': atol, 'right_padding': padding_report,
            'changed_future': future_report, 'future_positive_control_changed_rows': after_changed}


def _verified_selection(selection, config, freeze_pin):
    selected = read(checked_ref(ref(selection)))
    subjects = selected['subjects']
    candidate = selected['candidate']
    expected = {'source', 'historical_B', 'A', 'B', 'C'}
    if 'repeat' in subjects:
        expected.add('repeat')
    if (selected.get('status') != 'PASS' or selected.get('freeze') != freeze_pin or set(subjects) != expected
            or subjects['source'] != config['source'] or subjects['historical_B'] != config['historical_B']
            or candidate not in (None, 'A', 'B', 'C') or type(selected.get('promotion_requires_repeat')) is not bool
            or ('repeat' in subjects and candidate is None)
            or (candidate is not None and selected['promotion_requires_repeat'] and 'repeat' not in subjects)):
        raise ValueError('The holdout lock requires all frozen subjects and any required independent seed')
    for pin in (*subjects.values(), *selected['inventories'].values()):
        checked_ref(pin)
    if not selected['inventories'] or not set(selected['inventories']).issubset(expected | {'grounding'}):
        raise ValueError('A frozen grounding inventory is required for the retention experiment')
    if len({pin['sha256'] for pin in subjects.values()}) != len(subjects):
        raise ValueError('Each locked endpoint must have independently verified checkpoint bytes')
    return selected


def lock_endpoints(args):
    from training.m695_protocol import fresh_path, load_freeze

    config, _ = load_freeze(args.freeze)
    freeze = ref(args.freeze)
    selected = _verified_selection(args.selection, config, freeze)
    write_new(fresh_path(args.output), {'kind': LOCK_KIND, 'freeze': freeze,
                                        'selection': ref(args.selection), 'subjects': selected['subjects'],
                                        'inventories': selected['inventories'], 'candidate': selected['candidate'],
                                        'promotion_requires_repeat': selected['promotion_requires_repeat'],
                                        'sealed_unix': time()})


def _open_lock(path, config, freeze):
    pin = ref(path)
    lock = read(checked_ref(pin))
    if lock['kind'] != LOCK_KIND or lock['freeze'] != freeze:
        raise ValueError('Holdout requires the endpoint lock for this exact freeze')
    selected = _verified_selection(checked_ref(lock['selection']), config, freeze)
    if any(lock[key] != selected[key] for key in ('candidate', 'subjects', 'inventories', 'promotion_requires_repeat')):
        raise ValueError('Endpoint lock no longer matches the selected checkpoint and inventory bytes')
    return pin, lock


def _load_locked_model(name, pin, freeze):
    from training.m69_training import load_pilot
    from training.m694_training import load_candidate as load_historical
    from training.m695_training import load_candidate

    loader = {'source': load_pilot, 'historical_B': load_historical}.get(name, load_candidate)
    model, metadata = loader(checked_ref(pin), 'cuda:0')
    if name not in ('source', 'historical_B') and metadata.get('freeze', freeze) != freeze:
        raise ValueError('Checkpoint was not trained under the locked freeze')
    model.eval()
    return model, metadata


def holdout(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_training import _configure_cuda, _runtime
    from training.m695_grounding import build_cases, build_extra_cases
    from training.m695_protocol import checked_cache, fresh_path, load_freeze
    from training.resources import ResourceMonitor

    config, freeze = load_freeze(args.freeze)
    freeze_pin = ref(args.freeze)
    pin, lock = _open_lock(args.lock, config, freeze_pin)
    # Panel construction and model inference both follow verification of the sealed endpoints.
    cfg = config['evaluation']
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cases = build_cases('holdout', tokenizer)
    extras = build_extra_cases('holdout', tokenizer)
    inventories = {name: _inventory(read(checked_ref(item))) for name, item in lock['inventories'].items()}
    pooled = _pooled_inventory(inventories)
    audit = {name: _inventory_audit(cases, extras, item) for name, item in inventories.items()}
    if len({case.group_id for case in cases}) < 128:
        raise ValueError('Held outcomes require 128 independent groups')
    cache = checked_cache(config)
    runtime = _runtime()
    _configure_cuda(cfg.get('seed', 695051))
    directory = fresh_path(args.output)
    directory.mkdir()
    monitor = ResourceMonitor('cuda:0', max_vram_gib=cfg.get('max_vram_gib', 28), min_free_vram_gib=4)
    monitor.start()
    started = monotonic()
    result = {'kind': 'alice.m695.holdout-comparison.v1', 'status': 'FAIL', 'freeze': freeze_pin, 'lock': pin,
              'candidate': lock['candidate'], 'subjects': {}, 'readouts': {}, 'inventory_audit': audit,
              'runtime': runtime, 'cache_before': cache, 'historical_m652_gate': 'FAIL'}

    def check():
        snapshot = monitor.snapshot()
        if (snapshot['telemetry_status'] != 'nvml' or snapshot['memory_limit_exceeded']
                or monotonic() - started > cfg.get('wall_budget_s', 1900)):
            raise RuntimeError('Holdout exceeded its time, VRAM or telemetry bounds')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        metadata = {}
        for name, checkpoint in lock['subjects'].items():
            model, metadata[name] = _load_locked_model(name, checkpoint, freeze_pin)
            target = directory / name
            data = readout(model, tokenizer, target, config, check, split='holdout', compact=False, archived=True,
                           train_inventory=pooled, frozen=freeze['suites']['holdout'])
            result['subjects'][name] = {'checkpoint': checkpoint, **data}
            write_new(target / 'result.json', result['subjects'][name])
            result['readouts'][name] = ref(target / 'result.json')
            del model
            torch.cuda.empty_cache()
            print(f'{name} completed at {monotonic() - started:.1f}s', flush=True)
        result['comparisons'] = compare_readouts(config, result['subjects'], paired=True)
        selected = lock['candidate']
        verified = {}
        if selected is not None:
            names = [selected, 'repeat'] if 'repeat' in lock['subjects'] else [selected]
            if 'repeat' in names and metadata['repeat'].get('seed') == metadata[selected].get('seed'):
                raise ValueError('The repeat must use a different training seed')
            for name in names:
                model, second = _load_locked_model(name, lock['subjects'][name], freeze_pin)
                if second != metadata[name]:
                    raise ValueError('Strict reload changed checkpoint identity')
                verified[name] = verify_reload_and_causality(model, tokenizer, cases, result['subjects'][name]['grounding'], cfg, check)
                del model
                torch.cuda.empty_cache()
        result['verification'] = verified
        if selected is None:
            promotion = 'FAIL_NO_DEV_CANDIDATE'
        elif 'repeat' not in verified:
            promotion = 'BLOCKED_PENDING_REPEAT'
        elif all(result['comparisons'][name]['promotion_gate'] == 'PASS' and verified[name]['status'] == 'PASS'
                 for name in (selected, 'repeat')):
            promotion = 'PASS'
        else:
            promotion = 'FAIL'
        result.update(status='PASS', scaling_decision=promotion)
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(wall_s=monotonic() - started, resources=monitor.stop())
        after = checked_cache(config)
        result['cache_after'] = after
        if after != cache:
            result.update(status='FAIL', error='Triton autotune manifest changed during holdout')
        write_new(directory / 'result.json', result)
        if after != cache:
            raise ValueError(result['error'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest='command', required=True)
    for command, handler, extra in (('lock', lock_endpoints, 'selection'), ('holdout', holdout, 'lock')):
        CLI = subcommands.add_parser(command)
        for name in ('freeze', extra, 'output'):
            CLI.add_argument(f'--{name}', type=Path, required=True)
        CLI.set_defaults(handler=handler)
    args = parser.parse_args()
    args.handler(args)
