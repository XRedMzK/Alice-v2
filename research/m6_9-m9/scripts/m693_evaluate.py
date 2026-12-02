"""Freeze independent data, then evaluate only proven M6.9.3 overfit endpoints."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.m691_compare import evaluate_gates
from scripts.m691_evaluate import decode_batch
from scripts.m692_evaluate import grounding
from scripts.m69_compare import language
from scripts.m69_evaluate import BACKEND, write_rows
from training.m68_evaluation import language_readout, ref, write_new
from training.m691_metrics import _Bootstrap, _summarize, paired_deltas
from training.m691_protocol import checked_ref, read
from training.m693_protocol import CONFIG, ROOT, check_archived_cache, fresh_directory, load_config, load_freeze


def freeze_data(path):
    from alice.native.tokenizer import NativeTokenizer
    from training.m69_grounding import suite_sha256
    from training.m693_data import audit_splits, build_cases, build_extra_cases

    config = load_config()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    audit = audit_splits(tokenizer)
    suites = {}
    for split in ('train', 'holdout'):
        for level in (1, 2, 3):
            cases = build_cases(split, level, tokenizer)
            groups = len({case.group_id for case in cases})
            if groups != (16 if split == 'train' else config['evaluation']['holdout_groups']):
                raise ValueError('Unexpected number of fixed or holdout groups')
            suites[f'{split}_{level}'] = {'sha256': suite_sha256(cases), 'rows': len(cases), 'groups': groups}
        cases = build_extra_cases(split, tokenizer)
        suites[f'{split}_extras'] = {'sha256': suite_sha256(cases), 'rows': len(cases)}
    code = ('training/m693_data.py', 'training/m693_protocol.py', 'alice/native/model.py',
            'alice/native/config.py', 'training/m68_data.py', 'training/m68_inference.py',
            'training/m691_metrics.py', 'scripts/m692_evaluate.py')
    write_new(path, {'kind': 'alice.m693.data-freeze.v1', 'config': ref(CONFIG), 'suites': suites, 'audit': audit,
                     'code': {name: ref(ROOT / name) for name in code}, 'created_unix': time.time()})
    return suites


def simple_panel(model, tokenizer, codec, cases, config, check, path):
    from training.m68_data import encode_document
    from training.m68_inference import full_prefix
    from training.m69_grounding import score_answer, suite_sha256

    batch, length, limit = (config[key] for key in ('batch_size', 'sequence_length', 'max_new_tokens'))
    out = []
    for i in range(0, len(cases), batch):
        block = cases[i:i + batch]
        documents = [encode_document(tokenizer, case.messages) for case in block]
        prompts = [doc['input_ids'][:doc['prompt_tokens']].tolist() for doc in documents]
        choices = decode_batch(lambda ids: full_prefix(model, ids), prompts, device=next(model.parameters()).device,
                               batch_size=batch, length=length, limit=limit, check=check)
        for case, prompt, (tokens, stop) in zip(block, prompts, choices, strict=True):
            text = codec.literal_bytes(tokens).decode('utf-8', errors='replace')
            out.append({**asdict(case), 'prompt_ids': prompt, 'text': text, 'token_ids': tokens,
                        'stop_reason': stop, 'score': score_answer(case, text)})
    write_rows(path, out)
    groups = defaultdict(list)
    for row in out:
        groups[row['group_id']].append(row)
    strata = {name: f'{group[0]["language"]}|{group[0]["key_kind"]}' for name, group in groups.items()}
    boot = _Bootstrap(strata, config['bootstrap_replicates'], config['bootstrap_seed'])
    rates = {}
    for metric, predicate in (
            ('full_answer', lambda r: r['score']['full_answer_correct']),
            ('wrong_neighbor', lambda r: r['score']['wrong_key_value']),
            ('EOS', lambda r: r['stop_reason'] == 'eos')):
        rates[metric] = _summarize({name: (sum(predicate(r) for r in rows), len(rows)) for name, rows in groups.items()}, boot)
    full_pairs = {name: (int(all(r['score']['full_answer_correct'] for r in rows)), 1) for name, rows in groups.items()}
    rates['all_correct_by_group'] = _summarize(full_pairs, boot)
    return {'suite_sha256': suite_sha256(cases), 'records': ref(path), 'rates': rates,
            'by_language': {lang: {'full_answer': sum(r['score']['full_answer_correct'] for r in out if r['language'] == lang),
                                   'cases': sum(r['language'] == lang for r in out)} for lang in ('ru', 'en')}}


def check_suite(freeze, key, cases):
    from training.m69_grounding import suite_sha256

    if suite_sha256(cases) != freeze['suites'][key]['sha256']:
        raise ValueError(f'Frozen {key} case identities differ')


def decision(config, results):
    source = results['source']['panels']
    comparisons = {}
    for name, outcome in results.items():
        if name == 'source':
            continue
        candidate = outcome['panels']
        deltas = paired_deltas(source['L3'], candidate['L3'])
        ce = language(source['language'], candidate['language'])
        checks = evaluate_gates(config, candidate['L3'], deltas, ce)
        l1_change = candidate['L1']['rates']['full_answer']['accuracy'] - source['L1']['rates']['full_answer']['accuracy']
        limit = config['selection']['other_grounding_full_drop_max']
        checks['retention/L1'] = {'value': -l1_change, 'limit': limit, 'operator': '<=',
                                  'status': 'PASS' if -l1_change <= limit else 'FAIL'}
        comparisons[name] = {'gates': checks, 'status': 'PASS' if all(x['status'] == 'PASS' for x in checks.values()) else 'FAIL',
                             'L3_minus_source': deltas, 'L1_full_delta': l1_change, 'language': ce}
    return comparisons


def run(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m693_overfit import load_candidate, passed_endpoint
    from training.m52_generation import ByteLevelCodec
    from training.m69_training import load_pilot
    from training.m693_data import build_cases, build_extra_cases
    from training.resources import ResourceMonitor

    config, freeze = load_freeze(args.freeze)
    # This assertion precedes holdout case construction or any model evaluation.
    endpoint = passed_endpoint(args.gate)
    checkpoints = {'source': config['source'], 'no_replay': endpoint}
    if args.replay:
        replay = read(args.replay)
        if replay['status'] != 'PASS' or replay['parent_gate'] != ref(args.gate):
            raise ValueError('Replay comparator did not complete on the matched source and schedule')
        checkpoints['with_replay'] = replay['endpoint']
    for value in checkpoints.values():
        checked_ref(value)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    l1 = build_cases('holdout', 1, tokenizer)
    l2 = build_cases('holdout', 2, tokenizer)
    l3 = build_cases('holdout', 3, tokenizer)
    extras = build_extra_cases('holdout', tokenizer)
    for key, cases in (('holdout_1', l1), ('holdout_2', l2), ('holdout_3', l3), ('holdout_extras', extras)):
        check_suite(freeze, key, cases)
    if {(x.prompt, x.answer) for x in l2} != {(x.prompt, x.answer) for x in l3 if x.view == 'base'}:
        raise ValueError('Level 3 base prompts do not reproduce the Level 2 binding pairs')
    rebound = tuple(case for case in build_cases('train', 3, tokenizer) if case.view == 'value_swap')
    cache = check_archived_cache(config)
    directory = fresh_directory(args.output)
    directory.mkdir(parents=True)
    write_new(directory / 'pins.json', {'gate': ref(args.gate), 'freeze': ref(args.freeze), 'checkpoints': checkpoints})

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.start()
    started = time.monotonic()
    result = {'kind': 'alice.m693.independent-comparison.v1', 'status': 'FAIL', 'freeze': ref(args.freeze),
              'gate': ref(args.gate), 'subjects': {}, 'cache_before': cache, 'historical_m652_gate': 'FAIL'}

    def check():
        snap = monitor.snapshot()
        if time.monotonic() - started > 1100 or snap['memory_limit_exceeded'] or snap['telemetry_status'] != 'nvml':
            raise RuntimeError('Held-out evaluation exceeded a resource bound')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        for name, pin in checkpoints.items():
            target = directory / name
            target.mkdir()
            model, _ = (load_pilot if name == 'source' else load_candidate)(checked_ref(pin), 'cuda:0')
            model.eval()
            cfg = config['evaluation']
            panels = {'L1': simple_panel(model, tokenizer, codec, l1, cfg, check, target / 'L1.jsonl'),
                      'L3': grounding(model, tokenizer, codec, l3, cfg, check, target, 'holdout'),
                      'L3_multi': simple_panel(model, tokenizer, codec, extras, cfg, check, target / 'L3-multi.jsonl'),
                      'seen_key_rebinding': simple_panel(model, tokenizer, codec, rebound, cfg, check, target / 'seen-rebinding.jsonl')}
            lang = language_readout(model, target, **BACKEND, check=check)
            panels['language'] = {k: lang[k] for k in ('macro_ce', 'by_domain', 'narrative_ce')}
            panels['language'].update(records=ref(target / 'language.json'), independent_ce={
                key: value['ce'] for key, value in lang['independent']['by_panel'].items()})
            result['subjects'][name] = {'checkpoint': pin, 'panels': panels}
            write_new(target / 'result.json', result['subjects'][name])
            del model
            torch.cuda.empty_cache()
            print(f'{name} complete at {time.monotonic() - started:.1f}s', flush=True)
        result['decisions'] = decision(config, result['subjects'])
        result['generalization_gate'] = result['decisions']['no_replay']['status']
        result['status'] = 'PASS'
    finally:
        result.update(wall_s=time.monotonic() - started, resources=monitor.stop(), cache_after=check_archived_cache(config))
        write_new(directory / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze-data', type=Path)
    parser.add_argument('--freeze', type=Path)
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.freeze_data:
        path = args.freeze_data.absolute()
        if path.parent != ROOT / 'experiments/m6_9_3' or path.exists():
            parser.error('Choose a new data freeze in experiments/m6_9_3')
        path.parent.mkdir(parents=True, exist_ok=True)
        print(freeze_data(path))
    elif args.freeze and args.gate and args.output:
        run(args)
    else:
        parser.error('Use --freeze-data or --freeze, --gate, and --output')
