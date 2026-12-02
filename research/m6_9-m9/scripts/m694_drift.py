"""Compare replay-on and replay-off AdamW drift from one saturated state."""

from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import replace
import json
import math
import os
from pathlib import Path
from time import monotonic

from scripts.m694_evaluate import _generated_rows, _open_lock, _teacher_margins, evaluate_language
from scripts.m692_evaluate import teacher_score
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m691_training import GEOMETRY, _configure_cuda, _monitor, _runtime, _start_monitor
from training.m694_protocol import checked_cache, digest, fresh_directory, load_freeze
from training.m694_training import (
    block_stats, global_norm, load_candidate, make_optimizer, packets, replay_rows,
    restore_optimizer, save_candidate, take_step,
)
from training.m69_grounding import suite_sha256
from training.m69_training import _loss_by_source


def source_packets(config, freeze, tokenizer, receipt):
    """Recover step one exactly and replace only the two replay rows afterward."""
    import numpy as np
    from training.m694_data import TrainingStream

    cfg = config['training']
    total = 1 + config['drift']['updates']
    if receipt['seed'] != cfg['seed'] or receipt['steps'] < total or receipt['phase'] not in ('pilot', 'continue'):
        raise ValueError('Drift requires the completed primary B arm')
    stream = TrainingStream(tokenizer, seed=receipt['seed'], evaluation_seed=config['evaluation']['seed'])
    _, cases = stream.packet(0)
    schedule = []
    with checked_ref(receipt['generator']).open(encoding='utf-8') as file:
        for line in file:
            schedule.append(json.loads(line))
            if len(schedule) == total:
                break
    replay = replay_rows(cfg, receipt['seed'], config['tokenizer'])[:total]
    if (len(schedule) != total or len(replay) != total or receipt['freeze'] != freeze
            or [row['step'] for row in schedule] != list(range(1, total + 1))
            or [row['replay_ids'] for row in schedule] != [[source[0] for source in step] for step in replay]
            or any(len({step[source][0] for step in replay}) != total for source in (0, 1))):
        raise ValueError('Expected the same distinct replay draws as in the primary B journal')
    restored = [packets(tokenizer, (cases, cases), rows) for rows in replay]
    original_batches, original_schedules = restored[0]
    first_ids, first_labels = original_batches[0]
    original = original_schedules[0]
    if digest({key: schedule[0][key] for key in original}) != digest(original):
        raise ValueError('The exposed B training packet differs from the original journal')
    steps = []
    for batch, pinned in restored[1:]:
        ids, labels = batch[0]
        if not (np.array_equal(ids[:-2], first_ids[:-2]) and np.array_equal(labels[:-2], first_labels[:-2])):
            raise ValueError('Drift probes must keep grounding tokens and masks fixed')
        steps.append((batch[0], pinned[0]))
    return cases, (first_ids, first_labels), original, steps


def batch_losses(model, batch):
    import torch
    from training.m68_inference import full_prefix

    ids, labels = (torch.as_tensor(x, device='cuda:0') for x in batch)
    model.eval()
    logits = full_prefix(model, ids)
    losses = {name: float(value) for name, value in _loss_by_source(logits, labels).items()}
    if not all(math.isfinite(value) for value in losses.values()):
        raise FloatingPointError('Nonfinite drift readout loss')
    return losses


def crossed_pairs(cases):
    groups = defaultdict(list)
    for case in cases:
        if case.view == 'base':
            groups[case.group_id].append(case)
    selected = []
    for items in groups.values():
        if len(items) != 2:
            raise ValueError('Expected two queries per source fact block')
        a, b = sorted(items, key=lambda case: case.key_slot)
        keys = {a.query_key, b.query_key}
        if (a.context != b.context or a.facts != b.facts or {a.key_slot, b.key_slot} != {0, 1}
                or len(keys) != 2 or any(case.value is None for case in (a, b))):
            raise ValueError('Source base pair changed the fact block')
        # Teacher scoring accepts one distractor value. Keep the complete prompts.
        selected.extend(replace(case, facts=tuple(record for record in case.facts if record[0] in keys))
                        for case in (a, b))
    return tuple(selected)


def grounding_readout(model, tokenizer, cases, base, config, check, batch, path):
    from scripts.m69_evaluate import write_rows

    losses = batch_losses(model, batch)
    cfg = config['evaluation']
    scores = teacher_score(model, tokenizer, base, cfg, check)
    rows = _generated_rows(model, tokenizer, cases, cfg, check, teacher=False)
    groups = {}
    for i in range(0, len(base), 2):
        a, b = base[i:i + 2]
        margins = _teacher_margins([{'teacher': scores[case.case_id]} for case in (a, b)])
        groups[a.group_id] = {'request_keys': [a.query_key, b.query_key], **margins}
    rows_path = path.with_suffix('.jsonl')
    write_rows(rows_path, rows)
    outcome = {'CE': losses, 'sample_answers_correct': sum(row['score']['full_answer_correct'] for row in rows),
               'sample_answers': len(rows), 'teacher_pairs': groups, 'records': ref(rows_path)}
    write_new(path, outcome)
    return {'grounding_ce': losses['grounding'], 'full_answers': outcome['sample_answers_correct'],
            'both_teacher_positive': sum(row['m1'] > 0 and row['m2'] > 0 for row in groups.values()), 'report': ref(path)}


def saturation(model, optimizer, saturation_batch, config, check, log, off):
    cfg = config['drift']
    threshold = cfg['saturation_grounding_ce_max']
    consecutive = 0
    for step in range(1, cfg['max_saturation_updates'] + 1):
        check()
        metrics = take_step(model, optimizer, saturation_batch, cfg['lr'], off,
                            config['training']['optimizer']['clip_norm'], diagnostic=step in (1, 16, 32, 64))
        post_ce = batch_losses(model, saturation_batch)['grounding']
        consecutive = consecutive + 1 if post_ce <= threshold else 0
        log.write(json.dumps({'update': step, **metrics, 'post_update_grounding_ce': post_ce,
                              'saturation_consecutive': consecutive}, allow_nan=False) + '\n')
        log.flush()
        if consecutive == cfg['saturation_consecutive']:
            break
    return {'attained': consecutive == cfg['saturation_consecutive'], 'steps': step,
            'last_grounding_ce': post_ce, 'last_consecutive': consecutive}


def describe_drift(on, off, starting_weight, saturated):
    if not all(math.isfinite(x) and x >= 0 for x in (on, off, starting_weight)) or starting_weight == 0:
        raise ValueError('Invalid replay drift norms')
    relative = on / starting_weight
    ratio = on / off if off else None
    if not saturated:
        conclusion = 'INCONCLUSIVE_UNSATURATED'
    elif on >= 1.5 * off and relative >= 0.001:
        conclusion = 'SUBSTANTIAL'
    else:
        conclusion = 'BELOW_THRESHOLD'
    return {'outcome': conclusion, 'on_over_off': ratio, 'on_relative_to_shared_weights': relative,
            'off_relative_to_shared_weights': off / starting_weight, 'shared_parameter_l2': starting_weight,
            'replay_on_delta_l2': on, 'replay_off_delta_l2': off}


def run_clone(label, directory, shared, tokenizer, cases, base, eval_batch, steps, weights, config, check):
    from training.m51_engine import tensor_hash

    cfg = config['drift']
    directory.mkdir()
    path = checked_ref(shared)
    model, metadata = load_candidate(path)
    optimizer = make_optimizer(model, config['training'], cfg['lr'])
    restore_optimizer(path, optimizer)
    if tensor_hash(model) != metadata['model_tensor_sha256']:
        raise ValueError('Cloned shared parameters changed on reload')
    starting = {name: value.detach().clone() for name, value in model.named_parameters()}
    start_l2 = float(global_norm(starting.values()))
    baseline_blocks = block_stats(model, optimizer, starting)
    readouts = []
    metrics_path = directory / 'metrics.jsonl'
    with metrics_path.open('x', encoding='utf-8') as log:
        for index, (batch, plan) in enumerate(steps, 1):
            check()
            metrics = take_step(model, optimizer, batch, cfg['lr'], weights,
                                config['training']['optimizer']['clip_norm'], diagnostic=True)
            distance = float(global_norm(value.detach() - starting[name] for name, value in model.named_parameters()))
            log.write(json.dumps({'update': index, **metrics, 'from_shared_weights_l2': distance,
                                  'relative_to_shared_weights': distance / start_l2, 'replay_ids': plan['replay_ids'],
                                  'batch_sha256': plan['batch_sha256']}, allow_nan=False) + '\n')
            log.flush()
            if index in (4, 8, len(steps)):
                current = grounding_readout(model, tokenizer, cases, base, config, check, eval_batch,
                                            directory / f'fixed-{index:04d}.json')
                readouts.append({'update': index, **current})
    language = evaluate_language(model, directory, check)
    end_blocks = block_stats(model, optimizer, starting)
    endpoint = save_candidate(directory / 'endpoint.pt', model, optimizer,
                              {'step': metadata['step'] + len(steps), 'source': config['source'],
                               'probe': label, 'shared': shared})
    actual_backends = model.execution_backends()
    if actual_backends.count('fla') != 12 or actual_backends.count('pytorch_sdpa') != 4:
        raise ValueError('The replay drift backend differs from qualified Core')
    return {'endpoint': endpoint, 'readouts': readouts, 'metrics': ref(metrics_path), 'language': language,
            'loss_weights': dict(weights),
            'shared_parameter_l2': start_l2, 'from_shared_weights_l2': distance,
            'start_optimizer_blocks': baseline_blocks, 'end_from_start_blocks': end_blocks,
            'observed_backends': actual_backends}


def run(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer

    config, _ = load_freeze(args.freeze)
    cfg, drift = config['training'], config['drift']
    freeze = ref(args.freeze)
    lock_pin, lock = _open_lock(args.lock, freeze, config['source'])
    receipt = read(checked_ref(lock['receipts']['B']))
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cases, first, original, steps = source_packets(config, freeze, tokenizer, receipt)
    base = crossed_pairs(cases)
    runtime, cache = _runtime(), checked_cache(config)
    _configure_cuda(receipt['seed'])
    output = fresh_directory(args.output)
    output.mkdir(parents=True)
    monitor, started = _monitor(cfg), monotonic()
    result = {'kind': 'alice.m694.optimizer-drift.v1', 'status': 'FAIL', 'frozen_config': drift,
              'code': ref(Path(__file__)), 'runtime': runtime, 'freeze': freeze, 'endpoint_lock': lock_pin,
              'source_B': lock['checkpoints']['B'], 'cache_before': cache, 'geometry': list(GEOMETRY),
              'source_training_receipt': lock['receipts']['B'], 'historical_m652_gate': 'FAIL',
              'grounding_rows_sha256': suite_sha256(cases), 'exposed_B_packet': original,
              'probe_steps': [{'update': i, **plan} for i, (_, plan) in enumerate(steps, 1)],
              'replay_off_weight_definition': 'Zero replay coefficients, identical inputs and unchanged grounding coefficient'}

    def check():
        state = monitor.snapshot()
        if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic() - started > cfg['wall_budget_s']:
            raise RuntimeError('Drift probe exceeded its resource bound')

    try:
        _start_monitor(monitor, cfg)
        source_path = checked_ref(result['source_B'])
        model, metadata = load_candidate(source_path)
        if metadata['step'] != receipt['steps'] or metadata['arm'] != 'B' or model.bridge_reader is not None:
            raise ValueError('Drift requires the locked, unchanged primary B endpoint')
        optimizer = make_optimizer(model, cfg, drift['lr'])
        restore_optimizer(source_path, optimizer)
        off = {key: value if key == 'grounding' else 0.0 for key, value in cfg['loss_weights'].items()}
        source_ce = batch_losses(model, first)['grounding']
        saturation_log = output / 'saturation.jsonl'
        with saturation_log.open('x', encoding='utf-8') as log:
            saturated = saturation(model, optimizer, first, config, check, log, off)
        result['saturation'] = {'source_grounding_ce': source_ce, **saturated, 'metrics': ref(saturation_log)}
        shared = save_candidate(output / 'shared.pt', model, optimizer,
                                {'source': config['source'], 'step': metadata['step'] + saturated['steps'],
                                 'probe': 'shared_saturation', 'source_B': result['source_B'], 'freeze': freeze})
        result['shared_checkpoint'] = shared
        result['shared_readout'] = grounding_readout(model, tokenizer, cases, base, config, check, first,
                                                    output / 'shared-grounding.json')
        result['shared_language'] = evaluate_language(model, output, check)
        del model, optimizer
        torch.cuda.empty_cache()
        arms = {}
        for label, weights in (('replay_off', off), ('replay_on', cfg['loss_weights'])):
            arms[label] = run_clone(label, output / label, shared, tokenizer, cases, base, first, steps,
                                    weights, config, check)
            torch.cuda.empty_cache()
        left, right = arms['replay_off'], arms['replay_on']
        if left['start_optimizer_blocks'] != right['start_optimizer_blocks']:
            raise ValueError('Restored clone parameter norms and Adam moments differ')
        result['clones'] = arms
        result['language_delta_from_shared'] = {
            label: {metric: arm['language'][metric] - result['shared_language'][metric]
                    for metric in ('macro_ce', 'narrative_ce')} for label, arm in arms.items()}
        result['decision'] = describe_drift(right['from_shared_weights_l2'], left['from_shared_weights_l2'],
                                            right['shared_parameter_l2'], saturated['attained'])
        result['status'] = 'PASS'
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(resources=monitor.stop(), cache_after=checked_cache(config), wall_s=monotonic() - started)
        write_new(output / 'result.json', result)
    print(json.dumps({'status': result['status'], 'saturation': result['saturation'],
                      'decision': result['decision']}, allow_nan=False), flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ('freeze', 'lock', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
