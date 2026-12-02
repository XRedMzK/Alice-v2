"""Run isolated readouts, lock decisions on dev, then score the new shared inputs."""

import argparse
from dataclasses import asdict
from hashlib import sha256
import os
from pathlib import Path
from statistics import mean
from time import monotonic, time

import torch

from scripts.m6910_evaluate import compare, native_output, score_case, summarize
from scripts.m695_evaluate import _generate
from training.m51_engine import tensor_hash
from training.m52_generation import ByteLevelCodec
from training.m68_evaluation import ref, write_new
from training.m68_inference import full_prefix
from training.m6910_copy import extract
from training.m6910_protocol import fresh, load_freeze, read_split
from training.m6910_train import (FrozenFeatures, all_scores, blocks, cuda_clock, decisions, infer, overfit, prepare_cases,
                                   prompt_ids, reload_head, render_noncopy, timed, train_head)
from training.m691_protocol import checked_ref, read
from training.m691_training import _configure_cuda, _monitor, _runtime, _start_monitor
from training.m694_protocol import checked_cache
from training.m698_training import load_locked


DEV_LOCK = 'alice.m6910.dev-lock.v1'


def frozen_model(pointer):
    model, _ = load_locked(checked_ref(pointer))
    return model.eval().requires_grad_(False)


def _snapshot(engine, tokenizer, rows, settings, check):
    prefixes = [prompt_ids(case['prompt'], tokenizer) for case in rows]
    logits = engine.regression_logits(prefixes, tokenizer.pad_token_id)
    generation = _generate(engine.model, prefixes, settings, check, limit=settings['max_new_tokens'])
    return logits, generation


def _regression(engine, tokenizer, rows, settings, before, checkpoint, check):
    baseline_logits, baseline_outputs, parameter_sha = before
    after_logits, after_outputs = _snapshot(engine, tokenizer, rows, settings, check)
    safe = not any(p.requires_grad or p.grad is not None for p in engine.model.parameters())
    current = tensor_hash(engine.model)
    delta = float((baseline_logits-after_logits).abs().max())
    identical = sum(a == b for a, b in zip(baseline_outputs, after_outputs, strict=True))
    checked_ref(checkpoint)
    copied = {'status': 'PASS' if safe and current == parameter_sha and delta == 0 and identical == len(rows) else 'FAIL',
              'core_tensor_sha256_before': parameter_sha, 'core_tensor_sha256_after': current,
              'frozen_parameters_without_gradients': safe, 'max_abs_logit_delta': delta,
              'identical_generation_token_and_stop_sequences': identical, 'cases': len(rows),
              'case_ids': [row['case_id'] for row in rows],
              'logits_sha256': sha256(after_logits.numpy().tobytes()).hexdigest(),
              'generations': [{'token_ids': tokens, 'stop': stop} for tokens, stop in after_outputs]}
    if copied['status'] != 'PASS':
        raise ValueError('Native Core output or frozen parameters changed')
    return copied


def train_source(source, checkpoint, tokenizer, config, freeze, output, training, dev, small,
                 prepared_train, prepared_dev, prepared_small, check):
    settings, plan = config['evaluation'], config['training']
    model = frozen_model(checkpoint)
    engine = FrozenFeatures(model, config)
    test = sorted(dev, key=lambda row: sha256(row['case_id'].encode()).digest())[:settings['regression_prompts']]
    baseline = (*_snapshot(engine, tokenizer, test, settings, check), tensor_hash(model))
    seeds = plan['seeds']
    trials = {str(seed): overfit(engine, tokenizer, config, small, prepared_small[0], prepared_small[1], seed, check)
              for seed in seeds}
    modes = [layer for layer in plan['layers'] if all(trials[str(seed)]['layers'].get(layer, {}).get('status') == 'PASS'
                                                    for seed in seeds)]
    result = {'core': checkpoint, 'overfit': trials, 'eligible_layers': modes, 'fresh': {}}
    print(f'{source} overfit {'/'.join(modes) or "no qualifying layer"}', flush=True)
    if modes:
        for seed in seeds:
            check()
            directory = output/f'head-{source}-{seed}'
            directory.mkdir()
            result['fresh'][str(seed)] = train_head(engine, tokenizer, config, training, prepared_train[0], prepared_train[1],
                dev, prepared_dev[0], prepared_dev[1], modes, seed, source, checkpoint, freeze, directory, check)
    result['native_regression'] = _regression(engine, tokenizer, test, settings, baseline, checkpoint, check)
    return result


def lock_development(config, freeze, training, output):
    end = str(config['training']['updates'])
    layers = config['training']['layers']
    seeds = [str(seed) for seed in config['training']['seeds']]
    sources = {}
    for source, receipt in training.items():
        scores = {}
        for layer in receipt['eligible_layers']:
            points = [receipt['fresh'][seed]['readouts'][end]['layers'][layer] for seed in seeds]
            summaries = [point['summary'] for point in points]
            rank = [float(all(item['gate'] == 'PASS' for item in summaries)),
                    min(item['worst_required_stratum_exact'] for item in summaries),
                    mean(item['metrics']['exact']['value'] for item in summaries), -layers.index(layer)]
            scores[layer] = {'rank': rank, 'dev_gates_passed': [item['gate'] for item in summaries],
                             'heads': {seed: {'head': point['head'], 'margin': point['margin'], 'dev': point['raw_dev']}
                                       for seed, point in zip(seeds, points, strict=True)}}
        winner = max(scores, key=lambda layer: scores[layer]['rank'], default=None)
        sources[source] = {'layer': winner, 'dev_choices': scores, 'locked': scores[winner]['heads'] if winner else {}}
    lock = {'kind': DEV_LOCK, 'status': 'PASS', 'locked_before_final': True, 'locked_unix': time(),
            'freeze': freeze, 'training': training, 'selected': sources, 'endpoint': int(end)}
    write_new(output, lock)
    return read(checked_ref(ref(output)))


def _timing(seconds, n, **components):
    return {'wall_s': seconds, 'wall_ms_per_request_amortized': 1000*seconds/n, 'requests_per_s': n/seconds, **components}


def _peak():
    return {'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()}


def _native(model, tokenizer, cases, config, check):
    settings = config['evaluation']
    codec = ByteLevelCodec(tokenizer.path)
    ids, tokenize = timed(lambda: [prompt_ids(case['prompt'], tokenizer) for case in cases])
    engine = FrozenFeatures(model, config)
    torch.cuda.reset_peak_memory_stats()
    one_forward = 0.
    for chunk in blocks(ids, settings['batch_size']):
        check()
        batch = engine.prefix_batch(chunk, tokenizer.pad_token_id)
        _, seconds = cuda_clock(lambda: full_prefix(model, batch, logits_to_keep=1))
        one_forward += seconds
    decoded, duration = timed(lambda: _generate(model, ids, settings, check, limit=settings['max_new_tokens']))
    rows = []
    for signals, (tokens, stop), case in zip(ids, decoded, cases, strict=True):
        literal = codec.literal_bytes(tokens)
        text = literal.decode('utf-8', errors='replace')
        status = native_output(case, text, config)
        rows.append(score_case(case, {'status': status, 'text': text, 'raw_utf8_hex': literal.hex(), 'token_ids': tokens,
                                      'stop': stop, 'prompt_ids': signals}, config))
    return rows, _timing(duration + tokenize, len(cases), core_forward_cuda_s_single_prefix_control=one_forward,
                         tokenize_wall_s=tokenize, free_generation_wall_s=duration,
                         generated_tokens=sum(len(tokens) for tokens, _ in decoded), **_peak())


def _extractor(cases, config):
    start = monotonic()
    outputs = [extract(case['prompt']) for case in cases]
    end = monotonic()
    rows = [score_case(case, render_noncopy(case['prompt'], {**asdict(output), 'parsed': output.status != 'unsupported'}, config), config)
            for case, output in zip(cases, outputs, strict=True)]
    seconds = end-start
    return rows, _timing(seconds, len(cases), parser_wall_s=seconds, core_forward_cuda_s=0., head_cuda_s=0.,
                         additional_parameters=0, cuda_peak_allocated_bytes=0, cuda_peak_reserved_bytes=0)


def _pointer(model, tokenizer, cases, config, locked, layer, check):
    torch.cuda.reset_peak_memory_stats()
    head = reload_head(locked['head'], next(model.parameters()).device)
    engine = FrozenFeatures(model, config)
    prepared, invalid, cand_seconds = prepare_cases(cases, tokenizer, config)
    (scores, parts), model_time = timed(lambda: all_scores(engine, tokenizer, config, prepared, torch.nn.ModuleDict({layer: head}), check))
    score = scores[layer]
    started = monotonic()
    predicted = infer(prepared, invalid, score, config, locked['margin'])
    decision_time = monotonic()-started
    rows = decisions(cases, prepared, invalid, score, config, locked['margin'], predictions=predicted)
    return rows, _timing(cand_seconds + model_time + decision_time, len(cases), candidate_generation_wall_s=cand_seconds,
                         pointer_decode_wall_s=decision_time, full_feature_and_head_wall_s=model_time,
                         additional_parameters=locked['head']['trainable_parameters'],
                         candidate_spans=sum(len(row.candidates) for row in prepared), **parts, **_peak())


def _put(output, name, rows, timing, config):
    destination = output/f'{name}.json'
    write_new(destination, rows)
    return {'raw': ref(destination), 'timing': timing, 'summary': summarize(rows, config)}


def evaluate(config, frozen, lock, tokenizer, output, check):
    settings, freeze = config['evaluation'], lock['freeze']
    if lock['kind'] != DEV_LOCK or lock['status'] != 'PASS':
        raise ValueError('Final readout requires sealed research choices')
    inputs = {name: read_split(frozen, name, selection=lock) for name in ('final', 'stress')}
    readouts, raw = {split: {} for split in inputs}, {split: {} for split in inputs}
    torch.cuda.empty_cache()

    def store(split, arm, rows, timing):
        raw[split][arm] = rows
        readouts[split][arm] = _put(output, f'{split}-{arm}', rows, timing, config)

    for split, cases in inputs.items():
        store(split, 'C', *_extractor(cases, config))
    for name, checkpoint in frozen['checkpoints'].items():
        model = frozen_model(checkpoint)
        for split, cases in inputs.items():
            store(split, name, *_native(model, tokenizer, cases, config, check))
        for source, decision in lock['selected'].items():
            if source != name or not decision['locked']:
                continue
            for seed, locked in decision['locked'].items():
                if (locked['head']['core'] != checkpoint or locked['head']['freeze'] != freeze
                        or locked['head']['layer'] != decision['layer']):
                    raise ValueError('Selected head does not belong to this frozen Core and layer')
                for split, cases in inputs.items():
                    store(split, f'B-{source}-{seed}', *_pointer(model, tokenizer, cases, config, locked, decision['layer'], check))
        del model
        torch.cuda.empty_cache()
        print(f'{name} final and stress compared', flush=True)
    paired = {}
    for split, by_arm in raw.items():
        contrasts = {}
        for name, after in by_arm.items():
            if name.startswith('B-A0-'):
                seed = name.removeprefix('B-A0-')
                base = ('A0', f'D0-{seed}', f'D1-{seed}', 'C')
                if f'B-D1-69411-{seed}' in by_arm:
                    base += (f'B-D1-69411-{seed}',)
                contrasts[name] = {key: compare(by_arm[key], after, settings) for key in base}
            elif name.startswith(('D0-', 'D1-')) or name == 'C':
                contrasts[name] = {'A0': compare(by_arm['A0'], after, settings)}
        paired[split] = contrasts
    return readouts, paired


def _criteria(config, lock, final):
    chosen = [readout['summary'] for name, readout in final.items() if name.startswith('B-A0-')]
    expected = len(config['training']['seeds'])
    def all_seed(test):
        return 'PASS' if len(chosen) == expected and all(test(score) for score in chosen) else (
            'FAIL' if chosen else 'NOT_EVALUATED_OVERFIT_GATE')
    ranking = config['selection']['neural_ranking_min']
    gates = {'execution': 'PASS', 'mechanistic_diagnosis': 'PASS',
             'candidate_coverage': all_seed(lambda row: row['system_gates']['candidate_recall']['status'] == 'PASS'),
             'neural_ranking': all_seed(lambda row: (row['metrics']['ranking_conditional']['value'] or 0.) >= ranking),
             'extractive_system_gate': all_seed(lambda row: row['gate'] == 'PASS'),
             'native_core_regression': 'PASS' if all(result['native_regression']['status'] == 'PASS'
                                                      for result in lock['training'].values()) else 'FAIL'}
    gates['system_promotion'] = 'PASS' if all(gates[key] == 'PASS' for key in ('extractive_system_gate', 'native_core_regression')) else 'FAIL'
    return gates


def main(args):
    from alice.native.tokenizer import NativeTokenizer
    from training.m698_protocol import load_config as prior_recipe

    config, frozen = load_freeze(args.freeze)
    freeze = ref(args.freeze)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    _configure_cuda(config['evaluation']['bootstrap_seed'])
    cache, runtime = checked_cache(config), _runtime()
    output = fresh(args.output)
    output.mkdir()
    recipe = prior_recipe()[2]
    monitor = _monitor(recipe)
    start = monotonic()
    result = {'kind': 'alice.m6910.system-comparison.v1', 'status': 'FAIL', 'freeze': freeze,
              'runtime': runtime, 'cache_before': cache, 'historical_holdouts': 'CLOSED', 'historical_m652_gate': 'FAIL'}

    def check():
        state = monitor.snapshot()
        if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic()-start > 2800:
            raise RuntimeError('Qualified resource envelope exceeded')

    try:
        _start_monitor(monitor, recipe)
        train, dev, small = (read_split(frozen, name) for name in ('train', 'dev', 'overfit'))
        ptrain, pdev, psmall = (prepare_cases(cases, tokenizer, config) for cases in (train, dev, small))
        results = {}
        for subject in config['training']['sources']:
            at = monotonic()
            energy = monitor.snapshot()['gpu_energy_wh']
            results[subject] = train_source(subject, frozen['checkpoints'][subject], tokenizer, config, freeze,
                output, train, dev, small, ptrain, pdev, psmall, check)
            results[subject]['resources'] = {'wall_s': monotonic()-at, 'gpu_energy_wh': monitor.snapshot()['gpu_energy_wh']-energy}
            torch.cuda.empty_cache()
        lock_path = output/'dev-lock.json'
        locked = lock_development(config, freeze, results, lock_path)
        evaluations, paired = evaluate(config, frozen, locked, tokenizer, output, check)
        result.update(status='PASS', dev_lock=ref(lock_path), evaluation=evaluations, paired=paired,
                      criteria=_criteria(config, locked, evaluations['final']), core_checkpoints=frozen['checkpoints'])
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        result.update(cache_after=checked_cache(config), resources=monitor.stop(), wall_s=monotonic()-start)
        if result['cache_after'] != cache:
            result['status'] = 'FAIL'
        write_new(output/'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    main(parser.parse_args())
