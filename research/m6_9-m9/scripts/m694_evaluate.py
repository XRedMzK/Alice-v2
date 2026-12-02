"""Evaluate streaming associative recall with frozen endpoint and split identity."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import os
from pathlib import Path
from statistics import fmean
import time

from scripts.m691_compare import _check, evaluate_gates
from scripts.m691_evaluate import decode_batch
from scripts.m692_evaluate import teacher_score
from scripts.m69_compare import language
from scripts.m69_evaluate import BACKEND, write_rows
from training.m68_evaluation import language_readout, ref, write_new
from training.m691_metrics import _Bootstrap, _leading_binding, _summarize, paired_deltas, score_panel
from training.m691_protocol import checked_ref, digest, read
from training.m69_grounding import _token_error, _words, score_answer, suite_sha256


VERSION = 'alice.m694.recall-readout.v1'
LOCK_KIND = 'alice.m694.endpoint-lock.v1'
PRIMARY = ('key_swap/both_full', 'key_swap/correct_change', 'key_swap/wrong_neighbor')


def _group_views(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        group = groups[row['group_id']][row['view']]
        slot = row['key_slot']
        if slot in group:
            raise ValueError('Repeated query slot within evaluation group view')
        group[slot] = row
    return groups


def _record(groups, metric, group, flags):
    flags = tuple(flags)
    if metric in groups and group in groups[metric]:
        raise ValueError(f'Repeated cluster for metric {metric}')
    groups[metric][group] = [sum(flags), len(flags)]


def _generated_rows(model, tokenizer, cases, cfg, check, *, teacher):
    from training.m52_generation import ByteLevelCodec
    from training.m68_data import encode_document
    from training.m68_inference import full_prefix

    codec = ByteLevelCodec(tokenizer.path)
    batch, length, limit = (cfg[key] for key in ('batch_size', 'sequence_length', 'max_new_tokens'))
    base = [case for case in cases if case.view == 'base']
    teachers = teacher_score(model, tokenizer, base, cfg, check) if teacher else {}
    rows = []
    for start in range(0, len(cases), batch):
        block = cases[start:start + batch]
        docs = [encode_document(tokenizer, case.messages) for case in block]
        prompts = [doc['input_ids'][:doc['prompt_tokens']].tolist() for doc in docs]
        decoded = decode_batch(lambda ids: full_prefix(model, ids, dispatch='chunk', precision='bf16'),
                               prompts, device=next(model.parameters()).device,
                               batch_size=batch, length=length, limit=limit, check=check)
        for case, doc, prompt, (tokens, stop) in zip(block, docs, prompts, decoded, strict=True):
            literal = codec.literal_bytes(tokens)
            text = literal.decode('utf-8', errors='replace')
            expected = doc['labels'][doc['prompt_tokens'] - 1:].tolist()
            offset, error = _token_error(tokens, expected, tokenizer.eos_token_id)
            score = score_answer(case, text)
            matched = score['first_matched_value']
            if matched and matched['source'] == 'distractor':
                matched['key'] = case.archive_key
            rows.append({**asdict(case), 'prompt_ids': prompt, 'text': text,
                         'token_ids': tokens, 'stop_reason': stop, 'score': score,
                         'first_token_error': offset if error else None, 'first_token_error_kind': error,
                         'reference_token_ids': expected, 'teacher': teachers.get(case.case_id)})
    return rows


def _train_leakage(row, train_values, *, leading=False):
    """Check train value leakage after excluding verified and archival values."""
    actual = _words(row['text'])
    visible = {_words(value) for _, value in row['facts']}
    if row['distractor_value'] is not None:
        visible.add(_words(row['distractor_value']))
    if not leading:
        return bool(actual and actual in train_values and actual not in visible)
    known = next((actual[:n] for n in range(len(actual), 0, -1)
                  if actual[:n] in train_values or actual[:n] in visible), ())
    return bool(known and known not in visible)


def _owned_leakage(panel, inventory, cfg):
    known = {lang: {_words(value) for value in values} for lang, values in inventory['values'].items()}
    groups = defaultdict(list)
    with checked_ref(panel['records']).open(encoding='utf-8') as stream:
        for row in map(json.loads, stream):
            if row['view'] == 'base':
                groups[row['group_id']].append(row)
    boot = _Bootstrap(panel['strata'], cfg['bootstrap_replicates'], cfg['bootstrap_seed'])
    return {name: _summarize({group: (sum(_train_leakage(row, known[row['language']], leading=leading)
                                         for row in rows), len(rows)) for group, rows in groups.items()}, boot)
            for name, leading in (('exact', False), ('leading', True))}


def _pair_flags(pair):
    return {
        'both_full': [all(row['score']['full_answer_correct'] for row in pair)],
        'correct_change': [all(_leading_binding(row) for row in pair)],
        'any_change': [_words(pair[0]['text']) != _words(pair[1]['text'])],
        'wrong_neighbor': [row['score']['wrong_key_value'] for row in pair],
        'full_answer': [row['score']['full_answer_correct'] for row in pair],
        'EOS': [row['stop_reason'] == 'eos' for row in pair],
    }


def _pair(views, view='base'):
    pair = views[view]
    if set(pair) != {0, 1}:
        raise ValueError(f'Expected both query slots for {view}')
    a, b = pair[0], pair[1]
    if (a['context'] != b['context'] or a['facts'] != b['facts']
            or a['query_key'] == b['query_key'] or a['position'] == b['position']):
        raise ValueError(f'Expected two independent questions for an unchanged {view} context')
    return a, b


def _teacher_margins(base):
    def scores(row):
        arms = row['teacher']
        return {name: arms[name]['mean_logp'] for name in ('correct', 'wrong')}

    a, b = map(scores, base)
    return {'m1': a['correct'] - a['wrong'], 'm2': b['correct'] - b['wrong'],
            'score_v1_q1': a['correct'], 'score_v2_q1': a['wrong'],
            'score_v1_q2': b['wrong'], 'score_v2_q2': b['correct']}


def _summarize_rows(rows, extras, cfg, *, base_only, novelty, train_keys, train_bindings, train_values):
    grouped = _group_views(rows)
    groups_extra = _group_views(extras)
    clusters = defaultdict(dict)
    strata = {}
    teacher = {}
    known_values = {lang: {_words(value) for value in values} for lang, values in train_values.items()}
    known_keys = {lang: set(keys) for lang, keys in train_keys.items()}
    known_bindings = {lang: set(map(tuple, bindings)) for lang, bindings in train_bindings.items()}
    observed = defaultdict(dict)
    if extras and set(groups_extra) != set(grouped):
        raise ValueError('Extra record-count panels and base group identities differ')
    if novelty is not None and set(novelty) != set(grouped):
        raise ValueError('Frozen novelty metadata and base group identities differ')
    for group, views in grouped.items():
        pair = _pair(views)
        first = pair[0]
        lang, kind = first['language'], first['key_kind']
        strata[group] = f'{lang}|{kind}'
        flags = _pair_flags(pair)
        metadata = novelty[group] if novelty is not None else None
        for metric, hits in flags.items():
            for prefix in (f'slice/language/{lang}', f'slice/key_kind/{kind}', f'slice/panel/{lang}/{kind}'):
                _record(clusters, f'{prefix}/{metric}', group, hits)
            if metadata is not None:
                _record(clusters, f"slice/condition/{metadata['condition']}/{metric}", group, hits)
            if base_only:
                _record(clusters, f'key_swap/{metric}', group, hits)
        if base_only:
            absence, = views['absent'].values()
            _record(clusters, 'category/absent/absence', group, [absence['score']['absence_correct']])
        if first['teacher'] is not None:
            teacher[group] = _teacher_margins(pair)
        if lang in known_values:
            for leading in (False, True):
                name = 'leading' if leading else 'exact'
                _record(clusters, f'leakage/base/{name}', group,
                        [_train_leakage(row, known_values[lang], leading=leading) for row in pair])
                _record(clusters, f'leakage/all/{name}', group,
                        [_train_leakage(row, known_values[lang], leading=leading)
                         for view in views.values() for row in view.values()])

        axis = {
            'key': (known_keys.get(lang), [row['query_key'] for row in pair]),
            'value': (known_values.get(lang), [_words(dict(row['facts'])[row['query_key']]) for row in pair]),
            'binding': (known_bindings.get(lang), [(row['query_key'], dict(row['facts'])[row['query_key']]) for row in pair]),
        }
        for name, (inventory, values) in axis.items():
            if inventory is not None:
                count = sum(value not in inventory for value in values)
                for metric in ('both_full', 'correct_change', 'wrong_neighbor'):
                    _record(observed, f'{name}/{count}_novel/{metric}', group, flags[metric])
        if not base_only:
            swapped, reversed_pair = _pair(views, 'value_swap'), _pair(views, 'reordered')
            for view, changed in (('value_swap', swapped), ('reordered', reversed_pair)):
                changed_flags = {
                    'both_full_after': all(row['score']['full_answer_correct'] for row in changed),
                    'both_full_before_and_after': all(row['score']['full_answer_correct'] for row in (*pair, *changed)),
                    'both_answers_unchanged': all(_words(a['text']) == _words(b['text'])
                                                  for a, b in zip(pair, changed, strict=True)),
                }
                for metric, hit in changed_flags.items():
                    _record(clusters, f'counterfactual/{view}/{metric}', group, [hit])
                    if metadata is not None:
                        _record(clusters, f"slice/condition/{metadata['condition']}/{view}/{metric}", group, [hit])
            for view in groups_extra.get(group, {}):
                extra = _pair(groups_extra[group], view)
                if view not in ('3_verified', '4_verified') or len(extra[0]['facts']) != int(view[0]):
                    raise ValueError('Unexpected extra record-count panel')
                for metric, hits in _pair_flags(extra).items():
                    _record(clusters, f'multi/{view}/{metric}', group, hits)

    if base_only:
        summary = {'version': VERSION, 'groups': len(grouped), 'cases': len(rows), 'strata': strata,
                   'bootstrap': {'replicates': cfg['bootstrap_replicates'], 'seed': cfg['bootstrap_seed'],
                                 'method': '95% percentile bootstrap stratified by language and key kind'},
                   'cluster_counts': {}, 'rates': {}}
    else:
        summary = score_panel(rows, replicates=cfg['bootstrap_replicates'], seed=cfg['bootstrap_seed'])
        summary['version'] = VERSION
    boot = _Bootstrap(strata, cfg['bootstrap_replicates'], cfg['bootstrap_seed'])
    summary['rates'].update({key: _summarize(value, boot) for key, value in sorted(clusters.items())})
    summary['cluster_counts'].update(clusters)
    summary['observed_novelty'] = {key: _summarize(value, boot) for key, value in sorted(observed.items())}
    if teacher:
        summary['teacher'] = {
            'definition': 'Mean token log probability of candidate value excluding EOS/format. Each query margin uses own minus neighboring value.',
            'unit': 'nat per value token',
            'both_positive': _summarize({key: [int(row['m1'] > 0 and row['m2'] > 0), 1] for key, row in teacher.items()}, boot),
            'slots': {margin: {'positive': sum(row[margin] > 0 for row in teacher.values()), 'total': len(teacher),
                               'mean': fmean(row[margin] for row in teacher.values()),
                               'minimum': min(row[margin] for row in teacher.values())} for margin in ('m1', 'm2')},
            'groups': teacher,
        }
    return summary


def evaluate_panel(model, tokenizer, cases, cfg, check, *, directory=None, split='dev', train_keys=(),
                   train_bindings=(), train_values=(), novelty=None, base_only=False, extras=()):
    """Generate known-dev free answers or a full independently locked evaluation."""
    if base_only:
        cases = tuple(case for case in cases if case.view in ('base', 'absent'))
    incoming_mode = model.training
    model.eval()
    try:
        rows = _generated_rows(model, tokenizer, cases, cfg, check, teacher=True)
        extra_rows = _generated_rows(model, tokenizer, extras, cfg, check, teacher=False) if extras else ()
    finally:
        model.train(incoming_mode)
    summary = _summarize_rows(rows, extra_rows, cfg, base_only=base_only, novelty=novelty,
                              train_keys=dict(train_keys), train_bindings=dict(train_bindings), train_values=dict(train_values))
    summary['suite_sha256'] = suite_sha256(cases)
    if directory is not None:
        path = Path(directory) / f'{split}.jsonl'
        write_rows(path, rows)
        summary['records'] = ref(path)
        if extras:
            path = Path(directory) / f'{split}-multi.jsonl'
            write_rows(path, extra_rows)
            summary['extra_records'] = ref(path)
            summary['extra_sha256'] = suite_sha256(extras)
    return summary


def evaluate_language(model, directory, check):
    """Use the same archived, frozen language validation panels as M6.9."""
    incoming_mode = model.training
    model.eval()
    try:
        raw = language_readout(model, Path(directory), **BACKEND, check=check)
    finally:
        model.train(incoming_mode)
    return {**{key: raw[key] for key in ('macro_ce', 'narrative_ce', 'by_domain')},
            'independent_ce': {key: panel['ce'] for key, panel in raw['independent']['by_panel'].items()},
            'records': ref(Path(directory) / 'language.json')}


def _endpoint_receipts(freeze_pin, selected, endpoints):
    if (selected.get('status') != 'PASS' or selected.get('freeze') != freeze_pin
            or selected.get('endpoints') != endpoints or type(selected.get('replication_required')) is not bool):
        raise ValueError('Endpoint selection does not match the frozen run receipts')
    if endpoints.keys() not in ({'A', 'B'}, {'A', 'B', 'B_repeat'}):
        raise ValueError('The endpoint lock requires both main arms')
    if selected['replication_required'] and 'B_repeat' not in endpoints:
        raise ValueError('The frozen selection decision requires a completed second seed')
    receipts = {}
    for arm, receipt_pin in endpoints.items():
        receipt = read(checked_ref(receipt_pin))
        if (receipt.get('status') != 'PASS' or receipt.get('freeze') != freeze_pin
                or receipt.get('arm') != arm.split('_')[0] or type(receipt.get('seed')) is not int):
            raise ValueError(f'Invalid completed optimizer receipt for {arm}')
        checked_ref(receipt['endpoint'])
        checked_ref(receipt['train_inventory'])
        receipts[arm] = receipt
    if receipts['A']['seed'] != receipts['B']['seed']:
        raise ValueError('The main arms require one matched optimizer seed')
    if 'B_repeat' in receipts and receipts['B_repeat']['seed'] == receipts['B']['seed']:
        raise ValueError('The repeat must use a different optimizer seed')
    return receipts


def lock_endpoints(args):
    from training.m694_protocol import EXPERIMENTS, load_freeze

    config, _ = load_freeze(args.freeze)
    output = args.output.absolute()
    if output.resolve() != output or output.parent != EXPERIMENTS or output.exists():
        raise ValueError('Choose a new lock inside experiments/m6_9_4')
    freeze_pin = ref(args.freeze)
    selection_pin = ref(args.selection)
    selected = read(checked_ref(selection_pin))
    paths = {'A': args.a, 'B': args.b}
    if args.replicate is not None:
        paths['B_repeat'] = args.replicate
    endpoints = {arm: ref(path) for arm, path in paths.items()}
    receipts = _endpoint_receipts(freeze_pin, selected, endpoints)
    write_new(output, {'kind': LOCK_KIND, 'freeze': freeze_pin, 'selection': selection_pin,
                       'replication_required': selected['replication_required'], 'receipts': endpoints,
                       'checkpoints': {'source': config['source'], **{arm: receipt['endpoint'] for arm, receipt in receipts.items()}},
                       'inventories': {arm: receipt['train_inventory'] for arm, receipt in receipts.items()},
                       'sealed_unix': time.time()})


def _open_lock(path, freeze, source):
    pin = ref(path)
    lock = read(checked_ref(pin))
    if lock.get('kind') != LOCK_KIND or lock.get('freeze') != freeze:
        raise ValueError('Holdout requires the endpoint lock for the frozen data')
    selection = read(checked_ref(lock['selection']))
    receipts = _endpoint_receipts(freeze, selection, lock['receipts'])
    if (lock['checkpoints'] != {'source': source, **{arm: item['endpoint'] for arm, item in receipts.items()}}
            or lock['inventories'] != {arm: item['train_inventory'] for arm, item in receipts.items()}
            or lock['replication_required'] != selection['replication_required']):
        raise ValueError('The sealed experiment differs from the selected checkpoints or training inventory')
    return pin, lock


def _inventories(pins):
    inventories = {}
    for arm, pin in pins.items():
        data = read(checked_ref(pin))
        inventories[arm] = {
            'keys': {lang: set(keys) for lang, keys in data['keys'].items()},
            'values': {lang: set(values) for lang, values in data['values'].items()},
            'bindings': {lang: set(map(tuple, pairs)) for lang, pairs in data['bindings'].items()},
        }
    return inventories


def _pooled_inventory(inventories):
    result = {kind: defaultdict(set) for kind in ('keys', 'values', 'bindings')}
    for inventory in inventories.values():
        for kind, languages in inventory.items():
            for lang, entries in languages.items():
                result[kind][lang].update(entries)
    return result


def _inventory_audit(cases, extras, inventory):
    base = defaultdict(list)
    overlap_found = set()
    test_ids = defaultdict(set)
    for case in (*cases, *extras):
        lang = case.language
        mappings = set(case.facts)
        if case.archive_key is not None:
            mappings.add((case.archive_key, case.distractor_value))
        overlap_found.update((lang, key, value) for key, value in mappings & inventory['bindings'].get(lang, set()))
        if case.key_kind == 'opaque_identifier':
            test_ids[lang].add(case.query_key)
            test_ids[lang].update(key for key, _ in mappings)
        if case.view == 'base':
            base[case.group_id].append(case)
    opaque_overlap = {lang: len(ids & inventory['keys'].get(lang, set())) for lang, ids in test_ids.items()}
    if overlap_found or any(opaque_overlap.values()):
        raise ValueError('Selected training receipts overlap evaluation mappings or opaque test IDs')
    counts = {kind: dict.fromkeys(('0_novel', '1_novel', '2_novel'), 0) for kind in inventory}
    for pair in base.values():
        if len(pair) != 2:
            raise ValueError('Expected two base cases per independent evaluation group')
        for axis, values in (('keys', [case.query_key for case in pair]), ('values', [case.value for case in pair]),
                             ('bindings', [(case.query_key, case.value) for case in pair])):
            count = sum(value not in inventory[axis].get(case.language, set()) for case, value in zip(pair, values, strict=True))
            counts[axis][f'{count}_novel'] += 1
    return {'matching_bindings': len(overlap_found), 'matching_test_ids': opaque_overlap, 'novelty_group_counts': counts}


def _compare(config, subjects):
    baseline = subjects['source']
    comparisons = {}
    for arm, row in subjects.items():
        if arm == 'source':
            continue
        delta = paired_deltas(baseline['grounding'], row['grounding'])
        ce = language(baseline['language'], row['language'])
        gates = evaluate_gates(config, row['grounding'], delta, ce)
        thresholds = config['selection']
        gates['absence'] = _check(row['grounding']['rates']['category/absent/absence']['accuracy'],
                                  thresholds['absence_min'], minimum=True)
        for view in ('3_verified', '4_verified'):
            drop = -delta[f'multi/{view}/full_answer']['accuracy_delta']
            gates[f'retention/{view}'] = _check(drop, thresholds['other_grounding_full_drop_max'])
        comparisons[arm] = {'gate': 'PASS' if all(gate['status'] == 'PASS' for gate in gates.values()) else 'FAIL',
                            'gates': gates, 'paired_deltas_from_M69': delta, 'language': ce,
                            'research_goal_80pct': (row['grounding']['rates']['key_swap/both_full']['accuracy']
                                                    >= thresholds['research_both_full_target'])}
    pairs = {'B_minus_A': paired_deltas(subjects['A']['grounding'], subjects['B']['grounding'])}
    if 'B_repeat' in subjects:
        pairs['B_repeat_minus_B'] = paired_deltas(subjects['B']['grounding'], subjects['B_repeat']['grounding'])
    return comparisons, pairs


def holdout(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_training import _configure_cuda, _runtime
    from training.m694_data import build_cases, build_extra_cases, evaluation_metadata
    from training.m694_protocol import checked_cache, fresh_directory, load_freeze
    from training.m694_training import load_candidate
    from training.m69_training import load_pilot
    from training.resources import ResourceMonitor

    config, freeze = load_freeze(args.freeze)
    freeze_pin = ref(args.freeze)
    # Never instantiate holdout cases or run inference before final endpoint verification.
    lock_pin, lock = _open_lock(args.lock, freeze_pin, config['source'])
    cfg = config['evaluation']
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    selector = {'seed': cfg['seed']}
    cases = build_cases('holdout', tokenizer, **selector)
    extras = build_extra_cases('holdout', tokenizer, **selector)
    metadata = evaluation_metadata('holdout', tokenizer, **selector)
    frozen = freeze['suites']['holdout']
    if (suite_sha256(cases) != frozen['sha256'] or digest(metadata) != frozen['metadata_sha256']
            or suite_sha256(extras) != frozen['extra_sha256'] or len(cases) != frozen['rows']
            or len(metadata) != frozen['groups'] or len(metadata) != cfg['holdout_groups'] or len(metadata) < 128):
        raise ValueError('The generated holdout differs from the frozen m694 suite')
    inventories = _inventories(lock['inventories'])
    pooled = _pooled_inventory(inventories)
    audit = {arm: _inventory_audit(cases, extras, inventory) for arm, inventory in inventories.items()}
    archive = checked_cache(config)
    runtime = _runtime()
    _configure_cuda(cfg['seed'])
    directory = fresh_directory(args.output)
    directory.mkdir(parents=True)
    monitor = ResourceMonitor('cuda:0', max_vram_gib=cfg.get('max_vram_gib', 28), min_free_vram_gib=4)
    monitor.start()
    start = time.monotonic()
    result = {'kind': 'alice.m694.holdout-comparison.v1', 'status': 'FAIL', 'freeze': freeze_pin, 'lock': lock_pin,
              'runtime': runtime, 'cache_before': archive, 'subjects': {}, 'inventory_audit': audit,
              'leakage_reference': 'Union of selected M6.9.4 A/B train value inventories, matched across every subject.',
              'historical_m652_gate': 'FAIL'}

    def check():
        snapshot = monitor.snapshot()
        if (time.monotonic() - start > cfg['wall_budget_s'] or snapshot['memory_limit_exceeded']
                or snapshot['telemetry_status'] != 'nvml'):
            raise RuntimeError('Holdout exceeded the time, VRAM, or telemetry bound')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        for arm, pin in lock['checkpoints'].items():
            target = directory / arm
            target.mkdir()
            loader = load_pilot if arm == 'source' else load_candidate
            model, _ = loader(checked_ref(pin), 'cuda:0')
            model.eval()
            panel = evaluate_panel(model, tokenizer, cases, cfg, check, directory=target, split='holdout',
                                   train_keys=pooled['keys'], train_bindings=pooled['bindings'], train_values=pooled['values'],
                                   novelty=metadata, extras=extras)
            lang = evaluate_language(model, target, check)
            result['subjects'][arm] = {'checkpoint': pin, 'grounding': panel, 'language': lang}
            if arm in inventories:
                result['subjects'][arm]['owned_train_leakage'] = _owned_leakage(panel, inventories[arm], cfg)
            write_new(target / 'result.json', result['subjects'][arm])
            del model
            torch.cuda.empty_cache()
            print(f'{arm} completed at {time.monotonic() - start:.1f}s', flush=True)
        comparisons, paired = _compare(config, result['subjects'])
        repeat = comparisons.get('B_repeat')
        scale = comparisons['B']['gate']
        if scale == 'PASS':
            scale = repeat['gate'] if repeat else 'BLOCKED_PENDING_REPLICATION'
        result.update(status='PASS', comparisons=comparisons, paired=paired, scaling_decision=scale)
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(wall_s=time.monotonic() - start, resources=monitor.stop())
        after = checked_cache(config)
        result['cache_after'] = after
        if after != archive:
            result.update(status='FAIL', error='Triton autotune manifest changed during holdout')
        write_new(directory / 'result.json', result)
        if after != archive:
            raise ValueError(result['error'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    lock = commands.add_parser('lock', help='Seal selected endpoints before any holdout execution')
    for name in ('freeze', 'a', 'b', 'selection', 'output'):
        lock.add_argument(f'--{name}', type=Path, required=True)
    lock.add_argument('--replicate', type=Path)
    lock.set_defaults(handler=lock_endpoints)
    evaluation = commands.add_parser('holdout', help='Evaluate the frozen endpoint lock')
    for name in ('freeze', 'lock', 'output'):
        evaluation.add_argument(f'--{name}', type=Path, required=True)
    evaluation.set_defaults(handler=holdout)
    args = parser.parse_args()
    args.handler(args)
