"""Equal-budget M6.9.6 objectives with verified reuse of exact historical prefixes."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import monotonic

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m691_training import GEOMETRY, _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m694_training import (Inventory, learning_rate, load_candidate as load_694, make_optimizer,
                                    packets as historical_packets, replay_rows, restore_optimizer,
                                    take_step as historical_step)
from training.m695_checkpoint import KIND, load_candidate as load_695, save
from training.m695_training import batch_sha, grounding_batch, kl_support, language_batch, take_step
from training.m696_protocol import EXPERIMENTS, LEGACY, ROOT, checked_cache, fresh, load_freeze
from training.m69_grounding import suite_sha256
from training.m69_training import load_pilot


def load_locked(path, device='cuda:0'):
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model

    path = Path(path).absolute()
    if path == ROOT / 'experiments/m6_9/pilot-v1/pilot.pt':
        return load_pilot(path, device)
    if path.is_relative_to(ROOT / 'experiments/m6_9_4'):
        return load_694(path, device)
    if path.is_relative_to(LEGACY):
        return load_695(path, device)
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS):
        raise ValueError('Expected a declared local M6.9.6 checkpoint')
    metadata = read(path.with_suffix('.json'))
    if metadata['kind'] != KIND or checked_ref(metadata['checkpoint']) != path:
        raise ValueError('The saved checkpoint differs from its receipt')
    saved = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
    if saved['metadata'] != {key: value for key, value in metadata.items() if key != 'checkpoint'}:
        raise ValueError('The checkpoint receipt and saved metadata differ')
    model = build_model('A')
    model.load_state_dict(saved['model'], strict=True)
    model.set_bridge_reader(None)
    if tensor_hash(model) != metadata['model_tensor_sha256']:
        raise ValueError('The strict Core tensor digest differs')
    return model.to(device), metadata


def lines(pin):
    with checked_ref(pin).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def archived_prefix(frozen, arm, seed):
    pin = frozen['historical'].get(f'{arm}-{seed}')
    if pin is None:
        return None, {}, 0
    original = read(checked_ref(pin))
    if arm == 'D':
        if seed != 69411:
            return original, {}, 0
        reconstruction = read(LEGACY / 'reconstruct-v1/result.json')
        if not reconstruction['reproduced_archived_endpoint'] or reconstruction['archived_endpoint'] != original['endpoint']:
            raise ValueError('D source was not exactly reconstructed')
        return original, {512: reconstruction['snapshots']['512'], 1024: original['endpoint']}, 1024
    if original['arm'] != arm or original['steps'] != 512 or (arm == 'C' and (
            original['kl_weight'] != .30 or not original['teacher']['unchanged'])):
        raise ValueError('The M6.9.5 starting checkpoint differs from this arm or budget')
    return original, {int(row['step']): row['checkpoint'] for row in original['readouts']}, 512


def main(args):
    import numpy as np
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m696_evaluate import readout
    from training.m51_engine import tensor_hash
    from training.m694_data import TrainingStream
    from training.m696_protocol import replay_pairs

    config, frozen, cfg = load_freeze(args.freeze)
    train = config['training']
    if args.seed not in train['seeds']:
        raise ValueError('Use a preregistered common seed')
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cache, runtime = checked_cache(config), _runtime()
    _configure_cuda(args.seed)
    stream = TrainingStream(tokenizer, seed=args.seed, evaluation_seed=train['stream_evaluation_seed'])
    prior, reuse, start_step = archived_prefix(frozen, args.arm, args.seed)
    old_schedule = lines(prior['generator']) if prior else ()
    old_metrics = lines(prior['optimizer_log']) if prior and args.arm == 'D' and not start_step else ()
    historical_cfg = read(ROOT / 'configs/m6_9_4/experiment_v1.json')['training']
    readouts = set(train['early_readouts_B_seed_69411'] if args.arm == 'B' and args.seed == train['seeds'][0] else train['readouts'])
    natural = None
    if args.arm in ('B', 'C'):
        natural, audit = replay_pairs(config, args.seed)
        if digest(audit) != digest(frozen['replay'][str(args.seed)]):
            raise ValueError('Natural replay schedule differs from freeze')
    historical_replay = replay_rows(historical_cfg, args.seed, config['tokenizer']) if args.arm == 'D' else None
    output = fresh(args.output)
    output.mkdir()
    monitor, started = _monitor(cfg), monotonic()
    result = {'kind': 'alice.m696.training-result.v1', 'status': 'FAIL', 'freeze': ref(args.freeze),
              'source': config['source'], 'arm': args.arm, 'seed': args.seed, 'resume_step': start_step,
              'historical_reuse': frozen['historical'].get(f'{args.arm}-{args.seed}'), 'cache_before': cache,
              'runtime': runtime, 'dev': {}, 'checkpoints': {}, 'inventories': {}, 'token_counts': {},
              'steps_optimized_here': 0, 'shared_prefix_steps_verified': 0, 'cuda_seconds_here': {},
              'training_energy_here_Wh': 0.0, 'optimizer_wall_s_here': 0.0, 'historical_m652_gate': 'FAIL',
              'historical_m695_decision': 'FAIL'}

    def check():
        current = monitor.snapshot()
        if (current['telemetry_status'] != 'nvml' or current['memory_limit_exceeded']
                or monotonic() - started > train['per_arm_wall_s']):
            raise RuntimeError('The preregistered resource bound was exceeded')

    try:
        _start_monitor(monitor, cfg)
        teacher = teacher_sha = model = optimizer = None
        if start_step < 1024:
            model, _ = load_locked(checked_ref(reuse[512] if start_step else config['source']))
            optimizer = make_optimizer(model, cfg, cfg['peak_lr'])
            if args.arm == 'C':
                teacher, _ = _m69_source('cuda:0')
                teacher.eval().requires_grad_(False)
                teacher_sha = tensor_hash(teacher)
            if start_step:
                restore_optimizer(checked_ref(reuse[512]), optimizer)
        inventory, token_counts, cuda_time = Inventory(), Counter(), Counter()
        metrics_path, schedule_path = output / 'metrics.jsonl', output / 'grounding.jsonl'
        training_start = None
        seen = set()
        with schedule_path.open('x') as journal, metrics_path.open('x') as metrics:
            for step in range(1, 1025):
                check()
                pair = stream.packet(step - 1)
                cases = pair[1]
                groups = sorted({case.group_id for case in cases})
                if len(groups) != 3 or seen.intersection(groups):
                    raise ValueError('Fresh Stream must introduce three new groups at each step')
                seen.update(groups)
                inventory.update(cases, {'groups': groups})
                ground = grounding_batch(tokenizer, cases)
                targets = int((ground[1] != -100).sum())
                token_counts['grounding'] += targets
                record = {'step': step, 'groups': groups, 'grounding_packet_sha256': batch_sha(ground),
                          'grounding_suite_sha256': suite_sha256(cases), 'grounding_targets': targets}
                replay = None
                if args.arm in ('B', 'C'):
                    rows = natural[step - 1]
                    replay = language_batch(tokenizer, rows)
                    record['natural'] = {'packet_sha256': batch_sha(replay), 'ids': [row[0] for pack in rows for row in pack]}
                    if args.arm == 'B':
                        token_counts['clm'] += int((replay[1][:4] != -100).sum())
                        token_counts['assistant'] += int((replay[1][4:8] != -100).sum())
                    else:
                        token_counts['kl_positions'] += int(kl_support(replay[1], cfg['kl_positions_per_row']).sum())
                elif args.arm == 'D':
                    data, layouts = historical_packets(tokenizer, pair, historical_replay[step - 1])
                    replay, layout = data[1], layouts[1]
                    if any(not np.array_equal(a[:14], b[:14]) for a, b in zip(ground, replay, strict=True)):
                        raise ValueError('D changed the grounding rows or masks')
                    record['natural'] = {'ids': layout['replay_ids'], 'joint_packet_sha256': layout['batch_sha256']}
                    token_counts['clm'] += layout['targets']['language_replay']
                    token_counts['assistant'] += layout['targets']['assistant_replay']
                if step <= len(old_schedule):
                    entry = old_schedule[step - 1]
                    if args.arm == 'D':
                        matched = entry['batch_sha256'] == record['natural']['joint_packet_sha256']
                    else:
                        matched = all(entry[key] == record[key] for key in (
                            'groups', 'grounding_packet_sha256', 'grounding_suite_sha256'))
                        matched = matched and entry.get('natural') == record.get('natural')
                    if not matched:
                        raise ValueError(f'Archived training packet differs at step {step}')
                    result['shared_prefix_steps_verified'] += 1
                journal.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
                if step > start_step:
                    if training_start is None:
                        training_start = monitor.snapshot()['gpu_energy_wh']
                    at = monotonic()
                    lr = learning_rate(step, cfg['peak_lr'], cfg)
                    if args.arm == 'D':
                        event = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        event.record()
                        log = historical_step(model, optimizer, replay, lr, historical_cfg['loss_weights'],
                                              cfg['optimizer']['clip_norm'], diagnostic=step in (1, 32, *historical_cfg['readouts']))
                        end.record()
                        end.synchronize()
                        cuda_time['joint_grounding_and_historical_replay'] += event.elapsed_time(end) * .001
                        if old_metrics and {'step': step, **log} != old_metrics[step - 1]:
                            raise ValueError(f'Historic D optimizer replay diverged at step {step}')
                    else:
                        log = take_step(model, optimizer, ground, lr, cfg, args.arm, replay=replay, teacher=teacher,
                                        kl_weight=train['kl_weight'], diagnostic=step in (1, 32, 512, 768, 1024))
                        cuda_time.update(log['cuda_seconds'])
                    result['optimizer_wall_s_here'] += monotonic() - at
                    result['steps_optimized_here'] += 1
                    metrics.write(json.dumps({'step': step, **log}, allow_nan=False) + '\n')
                if step in readouts:
                    if training_start is not None:
                        result['training_energy_here_Wh'] += monitor.snapshot()['gpu_energy_wh'] - training_start
                        training_start = None
                    journal.flush()
                    metrics.flush()
                    label = str(step)
                    if step <= start_step:
                        point = reuse[step]
                        evaluation_model, _ = load_locked(checked_ref(point))
                    else:
                        evaluation_model = model
                        point = save(output / f'step-{step:04d}.pt', model, {'freeze': ref(args.freeze),
                            'source': config['source'], 'arm': args.arm, 'seed': args.seed, 'step': step})
                    folder = output / f'dev-{step:04d}'
                    folder.mkdir()
                    record = readout(evaluation_model, tokenizer, folder, config, check, train_inventory=inventory.as_dict(),
                                     frozen=frozen['suites']['dev'], compact=True)
                    write_new(folder / 'result.json', record)
                    write_new(folder / 'inventory.json', inventory.as_dict())
                    result['checkpoints'][label] = point
                    result['dev'][label] = ref(folder / 'result.json')
                    result['inventories'][label] = ref(folder / 'inventory.json')
                    result['token_counts'][label] = dict(token_counts)
                    del evaluation_model
                    print(f'{args.arm} {args.seed} step {step} completed', flush=True)
        if teacher is not None and tensor_hash(teacher) != teacher_sha:
            raise ValueError('The M6.9 KL teacher changed')
        if old_metrics and len(old_metrics) == 1024:
            expected = read(checked_ref(prior['endpoint']).with_suffix('.json'))['model_tensor_sha256']
            if tensor_hash(model) != expected:
                raise ValueError('Exact D reproduction changed the final Core digest')
            result['historical_final_tensor_reproduced'] = True
        result.update(status='PASS', metrics=ref(metrics_path), generator=ref(schedule_path),
                      cuda_seconds_here=dict(cuda_time), teacher_unchanged=True if teacher is not None else None)
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(resources=monitor.stop(), wall_s=monotonic() - started, cache_after=checked_cache(config))
        write_new(output / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arm', choices='ABCD', required=True)
    parser.add_argument('--seed', type=int, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    main(parser.parse_args())
