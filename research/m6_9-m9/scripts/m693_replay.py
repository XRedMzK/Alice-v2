"""Matched Level 2 comparator with an additional fixed replay gradient."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m693_protocol import CONFIG, check_archived_cache, fresh_directory, load_freeze


def ce(logits, labels):
    import torch.nn.functional as F

    mask = labels.ne(-100)
    return F.cross_entropy(logits[mask].float(), labels[mask])


def replay_packet(language, assistant, batch_size, length, pad):
    import numpy as np

    inputs = np.full((batch_size, length), pad, dtype=np.int64)
    targets = np.full_like(inputs, -100)
    for index, (_, row, labels) in enumerate((language, assistant)):
        if len(row) != len(labels) or len(row) > length or not (labels != -100).any():
            raise ValueError('Replay row is empty or exceeds qualified geometry')
        inputs[index, :len(row)] = row
        targets[index, :len(labels)] = labels
    return inputs, targets


def run(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import random

    import numpy as np
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m693_overfit import _gate, _make_packets, _save, evaluate_training, load_candidate, passed_endpoint
    from training.m51_engine import tensor_hash
    from training.m69_grounding import suite_sha256
    from training.m69_training import _assistant_rows, _language_rows
    from training.m693_data import build_cases
    from training.native_task import adamw_groups
    from training.resources import ResourceMonitor

    config, freeze = load_freeze(args.freeze)
    endpoint = passed_endpoint(args.gate)
    original = read(args.gate)
    plan = read(checked_ref(original['plan']))
    actual = original['steps'] - plan['single_steps']
    transition = checked_ref(original['transition'])
    cfg = config['training']
    seed = cfg['seed']
    batch_size, length = cfg['batch_size'], cfg['sequence_length']
    weights = config['replay']['weights']
    if (not 0 < actual <= cfg['extended_budget'] - cfg['level1_updates'] or plan['protocol'] != ref(CONFIG)
            or plan['data_freeze'] != ref(args.freeze)):
        raise ValueError('Replay comparator requires the original frozen L2 schedule')
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cases = build_cases('train', 2, tokenizer)
    if suite_sha256(cases) != freeze['suites']['train_2']['sha256']:
        raise ValueError('Grounding corpus does not match the no-replay control')
    packets = _make_packets(cases, tokenizer, actual, plan['optimizer']['seed'] + 2)
    consumed = [list(groups) for _, _, groups in packets]
    schedule = [{'groups': list(group), 'targets': int((labels != -100).sum()),
                 'packet_sha256': hashlib.sha256(ids.tobytes() + labels.tobytes()).hexdigest()}
                for ids, labels, group in packets]
    if schedule != plan['schedule']['2'][:actual]:
        raise ValueError('Grounding group order differs from the control')
    replay_cfg = {**cfg, 'updates': actual}
    rows = list(zip(_language_rows(replay_cfg, config['tokenizer']), _assistant_rows(replay_cfg, config['tokenizer']), strict=True))
    cache = check_archived_cache(config)
    directory = fresh_directory(args.output)
    directory.mkdir(parents=True)
    pinned = {'kind': 'alice.m693.replay-plan.v1', 'config': ref(CONFIG), 'parent_gate': ref(args.gate),
              'source_transition': original['transition'], 'control_endpoint': endpoint,
              'grounding_groups': consumed, 'shape': [batch_size, length], 'weights': weights,
              'language_ids': [clm[0] for clm, _ in rows], 'assistant_ids': [sft[0] for _, sft in rows],
              'updates': actual, 'grounding_sha256': suite_sha256(cases), 'cache': cache}
    write_new(directory / 'plan.json', pinned)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    start = time.monotonic()
    monitor = ResourceMonitor('cuda:0', max_vram_gib=cfg['max_vram_gib'], min_free_vram_gib=4)
    monitor.start()
    result = {'kind': 'alice.m693.replay-comparison.v1', 'status': 'FAIL', 'parent_gate': ref(args.gate),
              'plan': ref(directory / 'plan.json'), 'optimizer_updates': 0, 'targets': dict.fromkeys(weights, 0),
              'checkpoints': [], 'CUDA_optimizer_s': 0.0}

    def check():
        snap = monitor.snapshot()
        if time.monotonic() - start > 900 or snap['telemetry_status'] != 'nvml' or snap['memory_limit_exceeded']:
            raise RuntimeError('Replay comparator exceeded its time, VRAM, or telemetry guard')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        model, _ = load_candidate(transition, 'cuda:0')
        initial = tensor_hash(model)
        saved = torch.load(transition, map_location='cpu', weights_only=True, mmap=True)
        if saved['level'] != 1 or saved['step'] != plan['single_steps']:
            raise ValueError('Replay must begin at the exact single-binding transition')
        groups, _ = adamw_groups(model, cfg['weight_decay'])
        optimizer = torch.optim.AdamW(groups, lr=plan['optimizer']['lr'], betas=tuple(cfg['adam_betas']), eps=cfg['adam_eps'], foreach=False)
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['torch_rng']['cpu'])
        torch.cuda.set_rng_state_all(saved['torch_rng']['cuda'])
        del saved
        with (directory / 'metrics.jsonl').open('x') as log:
            for step, ((data, labels, _), (clm, sft)) in enumerate(zip(packets, rows, strict=True), 1):
                check()
                model.train()
                optimizer.zero_grad(set_to_none=True)
                begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                ids, targets = (torch.as_tensor(x, device='cuda:0') for x in (data, labels))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(ids)
                ground = ce(logits, targets)
                ground_value = float(ground.detach())
                ground.backward()
                result['targets']['grounding'] += int((labels != -100).sum())
                del logits, ground
                replay_ids, replay_labels = replay_packet(clm, sft, batch_size, length, tokenizer.pad_token_id)
                ids, targets = (torch.as_tensor(x, device='cuda:0') for x in (replay_ids, replay_labels))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    logits = model(ids)
                language = ce(logits[0], targets[0])
                assistant = ce(logits[1], targets[1])
                loss = weights['language'] * language + weights['assistant'] * assistant
                values = [ground_value, float(language.detach()), float(assistant.detach())]
                if not all(math.isfinite(x) for x in values):
                    raise FloatingPointError('Nonfinite replay or grounding CE')
                loss.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['gradient_clip'], error_if_nonfinite=True))
                optimizer.step()
                end.record()
                end.synchronize()
                result['optimizer_updates'] = step
                result['CUDA_optimizer_s'] += begin.elapsed_time(end) / 1000
                for i, key in enumerate(('language', 'assistant')):
                    result['targets'][key] += int((replay_labels[i] != -100).sum())
                log.write(json.dumps({'update': step, 'CE': dict(zip(weights, values, strict=True)), 'gradient_norm': norm},
                                     allow_nan=False) + '\n')
                log.flush()
                del logits, language, assistant, loss, ids, targets
                if step % cfg['evaluation_interval'] == 0 or step == actual:
                    model.eval()
                    panel = evaluate_training(model, tokenizer, cases, 2, check)
                    write_new(directory / f'readout-{step:04d}.json', panel)
                    result['checkpoints'].append({'step': step, 'readout': ref(directory / f'readout-{step:04d}.json'),
                                                  **{key: panel[key] for key in ('both_full', 'correct_change', 'same_answer', 'both_teacher_positive')}})
        if tensor_hash(model) == initial:
            raise ValueError('Replay optimizer produced no Core tensor update')
        path = directory / 'endpoint.pt'
        pin = _save(model, None, directory, path.name, original['steps'], 2, ref(directory / 'plan.json'))
        outcome_model, _ = load_candidate(path, 'cuda:0')
        outcome_model.eval()
        reloaded = evaluate_training(outcome_model, tokenizer, cases, 2, check)
        if reloaded != panel:
            raise ValueError('Replay endpoint changed its outputs after strict reload')
        write_new(directory / 'reload.json', reloaded)
        result.update(status='PASS', train_gate='PASS' if _gate(result['checkpoints']) else 'FAIL',
                      endpoint=pin, reload=ref(directory / 'reload.json'))
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        result.update(wall_s=time.monotonic() - start, resources=monitor.stop(), cache_after=check_archived_cache(config))
        write_new(directory / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'gate', 'output'):
        parser.add_argument(f'--{field}', required=True, type=Path)
    run(parser.parse_args())
