"""The frozen M6.9.7 two-by-two training matrix on the qualified chunk backend."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import monotonic

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m691_training import _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m694_training import Inventory, learning_rate, make_optimizer, take_step as historical_step
from training.m695_checkpoint import KIND, save
from training.m695_training import batch_sha, grounding_batch, kl_support, language_batch, take_step as kl_step
from training.m69_grounding import suite_sha256


def load_locked(path, device='cuda:0'):
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model
    from training.m69_training import load_pilot
    from training.m697_protocol import EXPERIMENTS, ROOT

    path = Path(path).absolute()
    if path == ROOT / 'experiments/m6_9/pilot-v1/pilot.pt':
        return load_pilot(path, device)
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS):
        raise ValueError('Expected a declared local M6.9.7 checkpoint')
    metadata = read(path.with_suffix('.json'))
    if metadata['kind'] != KIND or checked_ref(metadata['checkpoint']) != path:
        raise ValueError('Checkpoint receipt or serialization differs')
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if saved['metadata'] != {key: value for key, value in metadata.items() if key != 'checkpoint'}:
        raise ValueError('Checkpoint metadata differs from the receipt')
    model = build_model('A')
    model.load_state_dict(saved['model'], strict=True)
    model.set_bridge_reader(None)
    if tensor_hash(model) != metadata['model_tensor_sha256']:
        raise ValueError('Strict reload changed Core weights')
    return model.to(device), metadata


def ground_steps(config, tokenizer, seed, stream, *, steps=None, focus=None):
    from training.m694_data import TrainingStream
    from training.m697_data import HardGroundingStream

    training = config['training']
    original = TrainingStream(tokenizer, seed=seed, evaluation_seed=training['stream_evaluation_seed'])
    hard = HardGroundingStream(tokenizer, seed, focus=focus) if stream == 'hard' and focus else None
    if stream == 'hard' and hard is None:
        hard = HardGroundingStream(tokenizer, seed)
    seen = set()
    for index in range(steps or training['updates']):
        cases = original.packet(index)[1]
        batch = grounding_batch(tokenizer, cases)
        reference_targets = int((batch[1] != -100).sum())
        if hard is not None:
            cases = hard.packet(index, target_tokens=reference_targets,
                                target_expanded=sum(case.view == 'expanded' for case in cases))
            batch = grounding_batch(tokenizer, cases)
        groups = sorted({case.group_id for case in cases})
        if len(groups) != 3 or seen.intersection(groups):
            raise ValueError('Each packet needs three previously unseen independent groups')
        seen.update(groups)
        packet = {'step': index + 1, 'groups': groups, 'suite_sha256': suite_sha256(cases),
                  'batch_sha256': batch_sha(batch), 'reference_targets': reference_targets,
                  'targets': int((batch[1] != -100).sum())}
        yield packet, cases, batch


def replay_schedule(config, tokenizer, seed, regularizer):
    from training.m694_training import replay_rows
    from training.m696_protocol import replay_pairs
    from training.m697_protocol import ROOT

    if regularizer == 'reference_kl':
        packets, _ = replay_pairs(config, seed)
        for rows in packets:
            batch = language_batch(tokenizer, rows)
            yield {'ids': [row[0] for part in rows for row in part], 'sha256': batch_sha(batch)}, batch
    else:
        recipe = read(ROOT / config['training']['historical_recipe'])['training']
        for rows in replay_rows(recipe, seed, config['tokenizer']):
            from training.m69_training import _batch
            batch = _batch(rows, config['evaluation']['sequence_length'], tokenizer.pad_token_id)
            yield {'ids': [row[0] for row in rows], 'sha256': batch_sha(batch)}, batch


def join_replay(ground, replay):
    import numpy as np

    return tuple(np.concatenate((matrix[:-2], rows), axis=0) for matrix, rows in zip(ground, replay, strict=True))


def _read_rows(path):
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def train(args, config, frozen, cfg):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m697_evaluate import readout
    from training.m51_engine import tensor_hash
    from training.m697_protocol import ROOT, checked_cache, fresh

    plan = config['training']
    arm = plan['arms'][args.arm]
    if args.seed not in plan['seeds']:
        raise ValueError('Use a predeclared paired seed')
    source = checked_ref(config['source'])
    historical = read(ROOT / plan['historical_recipe'])['training']
    cache, runtime = checked_cache(config), _runtime()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    output = fresh(args.output)
    output.mkdir()
    focus = args.focus
    if focus:
        if args.arm not in ('B', 'D') or args.seed != plan['seeds'][0]:
            raise ValueError('The conditional probe uses the selected hard arm and first preregistered seed')
        steps = config['selection']['ablation_steps']
        readouts = (steps,)
    else:
        steps, readouts = plan['updates'], plan['readouts']
    seal = ref(args.freeze)
    result = {'kind': 'alice.m697.training-result.v1', 'status': 'FAIL', 'arm': args.arm, 'seed': args.seed,
              'stream': arm['stream'], 'regularizer': arm['regularizer'], 'exploratory_focus': focus,
              'freeze': seal, 'source': config['source'], 'runtime': runtime, 'cache_before': cache,
              'checkpoints': {}, 'inventories': {}, 'dev': {}, 'token_counts': {}, 'updates': 0,
              'optimizer_wall_s': 0.0, 'training_energy_wh': 0.0}
    _configure_cuda(args.seed)
    monitor, started = _monitor(cfg), monotonic()

    def check():
        snapshot = monitor.snapshot()
        if (snapshot['telemetry_status'] != 'nvml' or snapshot['memory_limit_exceeded']
                or monotonic() - started > plan['per_arm_wall_s']):
            raise RuntimeError('M6.9.7 arm exceeded the frozen telemetry, memory or duration envelope')

    timing, tokens, inventory = Counter(), Counter(), Inventory()
    pin = frozen['schedules'][str(args.seed)]
    grounding_pin = pin['focused'][focus] if focus else pin['grounding'][arm['stream']]
    grounding_path = checked_ref(grounding_pin['records'])
    replay_path = checked_ref(pin['replay'][arm['regularizer']]['records'])
    regularizer = arm['regularizer']
    try:
        _start_monitor(monitor, cfg)
        model, _ = load_locked(source)
        optimizer = make_optimizer(model, cfg, cfg['peak_lr'])
        teacher = None
        if regularizer == 'reference_kl':
            teacher, _ = _m69_source('cuda:0')
            teacher.eval().requires_grad_(False)
            teacher_sha = tensor_hash(teacher)
        updates = ground_steps(config, tokenizer, args.seed, arm['stream'], steps=steps, focus=focus)
        natural = replay_schedule(config, tokenizer, args.seed, regularizer)
        approved_replay = _read_rows(replay_path)
        approved_grounding = _read_rows(grounding_path)
        current_energy = monitor.snapshot()['gpu_energy_wh']
        with (output/'grounding.jsonl').open('x', encoding='utf-8') as journal, (output/'metrics.jsonl').open('x', encoding='utf-8') as metrics:
            for packet, cases, ground in updates:
                check()
                step = packet['step']
                replay_receipt, replay = next(natural)
                if packet != next(approved_grounding) or replay_receipt != next(approved_replay):
                    raise ValueError(f'Frozen grounding or natural replay packet changed at optimizer step {step}')
                inventory.update(cases, {'groups': packet['groups']})
                tokens.update(grounding=packet['targets'], original_grounding=packet['reference_targets'])
                rate = learning_rate(step, cfg['peak_lr'], cfg)
                diagnostic = step in (1, 32, *readouts)
                at = monotonic()
                if teacher is None:
                    joint = join_replay(ground, replay)
                    tokens.update(clm=int((replay[1][0] != -100).sum()), assistant=int((replay[1][1] != -100).sum()))
                    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    begin.record()
                    record = historical_step(model, optimizer, joint, rate, historical['loss_weights'],
                                             cfg['optimizer']['clip_norm'], diagnostic=diagnostic)
                    end.record()
                    end.synchronize()
                    timing['joint_grounding_and_historical_replay'] += begin.elapsed_time(end) * .001
                else:
                    tokens['kl_positions'] += int(kl_support(replay[1], cfg['kl_positions_per_row']).sum())
                    record = kl_step(model, optimizer, ground, rate, cfg, 'C', replay=replay, teacher=teacher,
                                     kl_weight=plan['kl_weight'], diagnostic=diagnostic)
                    timing.update(record['cuda_seconds'])
                result['optimizer_wall_s'] += monotonic() - at
                result['updates'] = step
                journal.write(json.dumps({**packet, 'replay': replay_receipt}, ensure_ascii=False, allow_nan=False) + '\n')
                metrics.write(json.dumps({'step': step, **record}, allow_nan=False) + '\n')
                if step not in readouts:
                    continue
                result['training_energy_wh'] += monitor.snapshot()['gpu_energy_wh'] - current_energy
                journal.flush()
                metrics.flush()
                gap = abs(tokens['grounding'] - tokens['original_grounding']) / tokens['original_grounding']
                if gap > plan['max_grounding_relative_gap']:
                    raise ValueError(f'Matched token budget exceeded at step {step}: {gap:.3%}')
                point = str(step)
                folder = output / f'dev-{step:04d}'
                folder.mkdir()
                actual_inventory = inventory.as_dict()
                if step == steps and not focus:
                    result['checkpoints'][point] = save(output / f'step-{step:04d}.pt', model, {'freeze': seal,
                        'source': config['source'], 'arm': args.arm, 'seed': args.seed, 'step': step})
                    write_new(folder/'inventory.json', actual_inventory)
                    result['inventories'][point] = ref(folder/'inventory.json')
                evaluation_start = monotonic()
                score = readout(model, tokenizer, folder, config, check, train_inventory=actual_inventory,
                                frozen=frozen['suites']['dev'])
                write_new(folder/'result.json', score)
                result['dev'][point] = ref(folder/'result.json')
                result['token_counts'][point] = {**tokens, 'relative_gap': gap}
                print(f'{args.arm} {args.seed} step {step} completed, dev {monotonic() - evaluation_start:.1f}s', flush=True)
                current_energy = monitor.snapshot()['gpu_energy_wh']
        if teacher is not None and tensor_hash(teacher) != teacher_sha:
            raise ValueError('Reference model no longer matches the unchanged M6.9 teacher')
        result.update(status='PASS', cuda_seconds=dict(timing), schedule=ref(output/'grounding.jsonl'),
                      metrics=ref(output/'metrics.jsonl'), teacher_unchanged=True if teacher is not None else None)
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        cache_after = checked_cache(config)
        result.update(cache_after=cache_after, resources=monitor.stop(), wall_s=monotonic() - started)
        write_new(output/'result.json', result)


if __name__ == '__main__':
    from training.m697_protocol import load_freeze

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--arm', choices=tuple('ABCD'), required=True)
    parser.add_argument('--focus', choices=('hard_key', 'hard_value'))
    options = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    train(options, *load_freeze(options.freeze))
