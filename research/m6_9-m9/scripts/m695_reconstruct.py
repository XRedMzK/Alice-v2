"""Reconstruct the absent M6.9.4 snapshots on the original AdamW trajectory."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read
from training.m691_training import _configure_cuda, _monitor, _runtime, _start_monitor
from training.m694_protocol import checked_cache, digest, load_freeze
from training.m694_training import learning_rate, load_candidate, make_optimizer, packets, replay_rows, restore_optimizer, take_step
from training.m695_checkpoint import EXPERIMENTS, save

HISTORICAL_ROOT = ROOT / 'experiments/m6_9_4'
WANTED = (512, 768)


def run(directory):
    from alice.native.tokenizer import NativeTokenizer
    from training.m51_engine import tensor_hash
    from training.m694_data import TrainingStream

    directory = directory.absolute()
    if not directory.is_relative_to(EXPERIMENTS) or directory == EXPERIMENTS or directory.resolve() != directory or directory.exists():
        raise ValueError('Choose a fresh directory in experiments/m6_9_5')
    old_freeze = HISTORICAL_ROOT / 'freeze-v1.json'
    config, _ = load_freeze(old_freeze)
    lock = read(HISTORICAL_ROOT / 'endpoint-lock-v1.json')
    final = read(checked_ref(lock['receipts']['B']))
    start = read(checked_ref(final['prior']))
    if (start['steps'] != 256 or final['steps'] != 1024 or start['status'] != 'PASS' or final['status'] != 'PASS'
            or start['seed'] != final['seed'] or final['endpoint'] != lock['checkpoints']['B']):
        raise ValueError('The historical positive Fresh Stream trajectory differs')
    initial_path, final_path = (checked_ref(row['endpoint']) for row in (start, final))
    runtime, cache = _runtime(), checked_cache(config)
    cfg, seed, peak = config['training'], final['seed'], final['peak_lr']
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    _configure_cuda(seed)
    source = TrainingStream(tokenizer, seed=seed, evaluation_seed=config['evaluation']['seed'])
    replay = replay_rows(cfg, seed, config['tokenizer'])
    schedule = list(map(json.loads, checked_ref(final['generator']).read_text().splitlines()))
    journal = list(map(json.loads, checked_ref(final['optimizer_log']).read_text().splitlines()))
    directory.mkdir(parents=True)
    monitor, started = _monitor(cfg), monotonic()
    result = {'kind': 'alice.m695.exact-m694-reconstruction.v1', 'status': 'FAIL', 'runtime': runtime,
              'cache_before': cache, 'historical_freeze': ref(old_freeze), 'historical_lock': ref(HISTORICAL_ROOT / 'endpoint-lock-v1.json'),
              'historical_m652_gate': 'FAIL', 'start': start['endpoint'], 'archived_endpoint': final['endpoint'],
              'archive_generator': final['generator'], 'archive_optimizer_log': final['optimizer_log'],
              'archived_seed': seed, 'matched_schedule_steps': 0, 'exact_optimizer_readouts': 0, 'snapshots': {}}
    try:
        _start_monitor(monitor, cfg)
        model, _ = load_candidate(initial_path)
        optimizer = make_optimizer(model, cfg, peak)
        restore_optimizer(initial_path, optimizer)
        log_path = directory / 'metrics.jsonl'
        with log_path.open('x') as stream:
            for step, archived in enumerate(schedule, 1):
                state = monitor.snapshot()
                if state['memory_limit_exceeded'] or state['telemetry_status'] != 'nvml' or monotonic() - started > 900:
                    raise RuntimeError('The historical reconstruction exceeded its bounded resource envelope')
                pair = source.packet(step - 1)
                arrays, entries = packets(tokenizer, pair, replay[step - 1])
                entry = entries[1]
                entry.update(step=step, match_sha256=digest({key: entry[key] for key in ('design', 'targets', 'replay_ids')}))
                # JSON round-trip normalizes the tuple layout exactly as in the historical log.
                if json.loads(json.dumps(entry)) != archived:
                    raise ValueError(f'Historical packet changed at step {step}')
                result['matched_schedule_steps'] += 1
                if step <= start['steps']:
                    continue
                metric = {'step': step, **take_step(model, optimizer, arrays[1], learning_rate(step, peak, cfg),
                                                   cfg['loss_weights'], cfg['optimizer']['clip_norm'],
                                                   diagnostic=step in (1, 32, *cfg['readouts']))}
                if metric != journal[step - start['steps'] - 1]:
                    differences = [key for key, value in metric.items() if journal[step - start['steps'] - 1].get(key) != value]
                    raise ValueError(f'Original optimizer readout differs at step {step}: {differences}')
                result['exact_optimizer_readouts'] += 1
                stream.write(json.dumps(metric, allow_nan=False) + '\n')
                stream.flush()
                if step in WANTED:
                    result['snapshots'][str(step)] = save(directory / f'step-{step:04d}.pt', model, {
                        'arm': 'historical_B_reconstructed', 'step': step, 'seed': seed, 'source': start['source'],
                        'exact_resume_from': start['endpoint'], 'archive_generator': final['generator']}, optimizer)
                    print(f'Reconstructed historical step {step}', flush=True)
        result['metrics'] = ref(log_path)
        expected = read(final_path.with_suffix('.json'))['model_tensor_sha256']
        actual = tensor_hash(model)
        if expected != actual:
            raise ValueError('The reconstructed final Core tensor digest differs from the sealed historical B')
        result.update(status='PASS', final_tensor_sha256=actual, reproduced_archived_endpoint=True)
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(cache_after=checked_cache(config), resources=monitor.stop(), wall_s=monotonic() - started)
        write_new(directory / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(args.output)
