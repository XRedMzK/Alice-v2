"""Replay the audited D2 packets and save every predeclared research readout."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import monotonic

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m691_training import _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m694_training import Inventory, learning_rate, make_optimizer
from training.m695_training import kl_support, take_step
from training.m697_training import replay_schedule
from training.m698_training import rows
from training.m699_checkpoint import load_locked, load_restart, restore_restart, save_readout
from training.m699_protocol import checked_cache, fresh, load_freeze


RUN_KIND = 'alice.m699.run-result.v1'


def _dev(model, tokenizer, directory, config, check, inventory, panel, *, diagnostics):
    from scripts.m699_diagnose import development_probes
    from scripts.m699_evaluate import evaluation_cases, readout

    observation = readout(model, tokenizer, directory, config, check, train_inventory=inventory, frozen=panel)
    if diagnostics:
        cases = evaluation_cases('dev', tokenizer, config['training']['seeds'], frozen=panel)
        prior_mode = model.training
        model.eval()
        try:
            probes = development_probes(model, tokenizer, cases, check, count=config['evaluation']['diagnostic_cases'])
        finally:
            model.train(prior_mode)
        probe_path = directory/'binding-probes.json'
        write_new(probe_path, probes)
        observation['binding_probes'] = ref(probe_path)
    write_new(directory/'result.json', observation)
    return observation


def _verify(model, tokenizer, observation, config, panel, check):
    from scripts.m695_evaluate import verify_reload_and_causality
    from scripts.m699_evaluate import evaluation_cases

    cases = evaluation_cases('dev', tokenizer, config['training']['seeds'], frozen=panel)
    return verify_reload_and_causality(model, tokenizer, cases, observation['grounding'], config['evaluation'], check)


def _archived(args, config, frozen, tokenizer, output, result, check):
    panel = frozen['suites']['dev']
    source = args.arm == 'source'
    subject = f'{args.arm}-{args.seed}'
    endpoint = {'checkpoint': config['source']} if source else frozen['controls'][subject]
    model, _ = load_locked(checked_ref(endpoint['checkpoint']))
    inventory = None if source else read(checked_ref(endpoint['inventory']))
    step = 0 if source else 1024
    directory = output/f'dev-{step:04d}'
    observation = _dev(model, tokenizer, directory, config, check, inventory, panel, diagnostics=not source)
    del model
    result.update(dev={str(step): ref(directory/'result.json')}, checkpoint=endpoint['checkpoint'])
    if not source:
        loaded, _ = load_locked(checked_ref(endpoint['checkpoint']))
        verification = _verify(loaded, tokenizer, observation, config, panel, check)
        result.update(inventory=endpoint['inventory'], historical=endpoint['receipt'], verification=verification)
        if verification['status'] != 'PASS':
            raise ValueError('Archived control failed strict causal reload')


def _train(args, config, frozen, legacy, recipe, old, tokenizer, output, result, check, monitor):
    import torch
    from training.m51_engine import tensor_hash
    from training.m699_data import paired_packets

    seed, settings, panel = args.seed, config['training'], frozen['suites']['dev']
    baseline = old['baseline'][str(seed)]
    fixed = rows(frozen['d2_schedules'][str(seed)]['records'])
    fixed_replay = rows(baseline['replay'])
    archived = frozen['controls'][f'D1-{seed}']
    packets = paired_packets(legacy, tokenizer, seed, baseline['grounding'], old['d1_schedules'][str(seed)]['records'],
                             d1_inventory=archived['inventory'])
    natural = replay_schedule(legacy, tokenizer, seed, 'reference_kl')
    model, _ = load_locked(checked_ref(config['source']))
    teacher, _ = _m69_source('cuda:0')
    teacher.eval().requires_grad_(False)
    teacher_sha = tensor_hash(teacher)
    optimizer = make_optimizer(model, recipe, recipe['peak_lr'])
    timing, tokens, inventory = Counter(), Counter(), Inventory()
    result.update(dev={}, token_counts={}, checkpoints={}, restart_states={}, training_energy_wh=0., optimizer_wall_s=0.)
    energy = monitor.snapshot()['gpu_energy_wh']
    schedule_path, metrics_path = output/'schedule.jsonl', output/'metrics.jsonl'
    with schedule_path.open('x', encoding='utf-8') as schedule, metrics_path.open('x', encoding='utf-8') as metrics:
        for (receipt, cases, batch), (replay_pin, replay) in zip(packets, natural, strict=True):
            check()
            step = receipt['step']
            if receipt != next(fixed) or replay_pin != next(fixed_replay):
                raise ValueError(f'D2 packet or unchanged natural KL replay differs at step {step}')
            inventory.update(cases, {'groups': receipt['groups']})
            tokens['grounding'] += receipt['targets']
            tokens['kl_positions'] += int(kl_support(replay[1], recipe['kl_positions_per_row']).sum())
            start = monotonic()
            record = take_step(model, optimizer, batch, learning_rate(step, recipe['peak_lr'], recipe), recipe, 'C',
                               replay=replay, teacher=teacher, kl_weight=settings['kl_weight'],
                               diagnostic=step in (1, 32, *settings['readouts']))
            result['optimizer_wall_s'] += monotonic() - start
            result['updates'] = step
            timing.update(record['cuda_seconds'])
            schedule.write(json.dumps({**receipt, 'replay': replay_pin}, ensure_ascii=False, allow_nan=False) + '\n')
            metrics.write(json.dumps({'step': step, **record}, allow_nan=False) + '\n')
            if step not in settings['readouts']:
                continue
            result['training_energy_wh'] += monitor.snapshot()['gpu_energy_wh'] - energy
            schedule.flush()
            metrics.flush()
            start = monotonic()
            metadata = {'arm': 'D2', 'source': config['source'], 'freeze': ref(args.freeze), 'seed': seed, 'step': step}
            checkpoint, restart = save_readout(output, model, optimizer, metadata)
            result['token_counts'][str(step)] = dict(tokens)
            result['checkpoints'][str(step)] = checkpoint
            result['restart_states'][str(step)] = restart
            directory = output/f'dev-{step:04d}'
            directory.mkdir()
            values = inventory.as_dict()
            observation = _dev(model, tokenizer, directory, config, check, values, panel, diagnostics=True)
            result['dev'][str(step)] = ref(directory/'result.json')
            if step == settings['updates']:
                result['checkpoint'] = checkpoint
                write_new(directory/'inventory.json', values)
                result['inventory'] = ref(directory/'inventory.json')
            print(f'D2 {seed} step {step} complete, checkpoint and dev {monotonic()-start:.1f}s', flush=True)
            energy = monitor.snapshot()['gpu_energy_wh']
    if (result['updates'] != settings['updates'] or tokens['grounding'] != settings['grounding_targets']
            or next(fixed, None) is not None or next(fixed_replay, None) is not None
            or tensor_hash(teacher) != teacher_sha):
        raise ValueError('Exact D2 budget, replay or immutable KL teacher verification failed')
    historical = read(checked_ref(archived['receipt']))
    if dict(tokens) != historical['token_counts']['1024']:
        raise ValueError('D2 and D1 consumed different supervised or natural target budgets')
    del model, teacher, optimizer
    torch.cuda.empty_cache()
    endpoint = result['checkpoint']
    model, _ = load_locked(checked_ref(endpoint))
    restarted = make_optimizer(model, recipe, recipe['peak_lr'])
    state = load_restart(result['restart_states']['1024'], endpoint, 1024)
    restore_restart(state, restarted, 'cuda:0')
    adam_steps = sorted({int(item['step']) for item in restarted.state.values()})
    if adam_steps != [1024]:
        raise ValueError('Restored AdamW steps differ from the endpoint')
    del state, restarted
    verification = _verify(model, tokenizer, observation, config, panel, check)
    if verification['status'] != 'PASS':
        raise ValueError('D2 failed strict causal reload')
    result.update(verification=verification, restart_verification={'status': 'PASS', 'adam_steps': adam_steps},
                  cuda_seconds=dict(timing), schedule=ref(schedule_path), metrics=ref(metrics_path), teacher_unchanged=True)


def main(args):
    from alice.native.tokenizer import NativeTokenizer

    config, frozen, legacy, recipe, old = load_freeze(args.freeze)
    if (args.arm == 'source' and args.seed is not None) or (args.arm != 'source' and args.seed not in config['training']['seeds']):
        raise ValueError('Only the frozen paired seeds are eligible')
    output = fresh(args.output)
    output.mkdir()
    runtime, cache = _runtime(), checked_cache(config)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    _configure_cuda(args.seed if args.seed is not None else config['evaluation']['bootstrap_seed'])
    result = {'kind': RUN_KIND, 'status': 'FAIL', 'arm': args.arm, 'seed': args.seed, 'updates': 0,
              'freeze': ref(args.freeze), 'source': config['source'], 'runtime': runtime, 'cache_before': cache}
    monitor, start = _monitor(recipe), monotonic()

    def check():
        state = monitor.snapshot()
        if (state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded']
                or monotonic() - start > config['training']['per_arm_wall_s']):
            raise RuntimeError('M6.9.9 exceeded its qualified runtime envelope')

    try:
        _start_monitor(monitor, recipe)
        if args.arm == 'D2':
            _train(args, config, frozen, legacy, recipe, old, tokenizer, output, result, check, monitor)
        else:
            _archived(args, config, frozen, tokenizer, output, result, check)
        result['status'] = 'PASS'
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
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--arm', choices=('source', 'D0', 'D1', 'D2'), required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    main(parser.parse_args())
