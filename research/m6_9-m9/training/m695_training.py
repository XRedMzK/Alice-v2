"""Identical Fresh Stream grounding with three language-retention objectives."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m691_training import GEOMETRY, _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m694_training import Inventory, block_stats, global_norm, learning_rate, make_optimizer, restore_optimizer
from training.m695_checkpoint import load_candidate, save
from training.m695_protocol import checked_cache, fresh_path, load_freeze
from training.m69_grounding import suite_sha256
from training.m69_training import _batch


def padded_batch(tokenizer, rows):
    import numpy as np

    batch, width = GEOMETRY
    if not 0 < len(rows) <= batch:
        raise ValueError('Independent document count exceeds qualified geometry')
    ids, labels = _batch(rows, width, tokenizer.pad_token_id)
    inputs = np.full((batch, width), tokenizer.pad_token_id, dtype=np.int64)
    targets = np.full_like(inputs, -100)
    inputs[:len(rows)] = ids
    targets[:len(rows)] = labels
    return inputs, targets


def grounding_batch(tokenizer, cases):
    from training.m68_data import encode_document

    documents = [encode_document(tokenizer, case.messages) for case in cases]
    if len(cases) != 14 or len({case.group_id for case in cases}) != 3:
        raise ValueError('Expected three independent groups and 14 supervised grounding rows')
    rows = [(case.case_id, doc['input_ids'], doc['labels']) for case, doc in zip(cases, documents, strict=True)]
    return padded_batch(tokenizer, rows)


def language_batch(tokenizer, rows):
    clm, assistant = rows
    if len(clm) != 4 or len(assistant) != 4 or len({row[0] for row in (*clm, *assistant)}) != 8:
        raise ValueError('Expected four distinct CLM and four distinct assistant replay documents')
    return padded_batch(tokenizer, (*clm, *assistant))


def batch_sha(batch):
    ids, labels = batch
    return hashlib.sha256(ids.tobytes() + labels.tobytes()).hexdigest()


def kl_support(labels, max_per_row):
    """Use the middle of equal-width intervals over each document's eligible positions."""
    import numpy as np

    mask = np.zeros_like(labels, dtype=bool)
    for i, row in enumerate(labels):
        valid = np.flatnonzero(row != -100)
        count = min(max_per_row, len(valid))
        if count:
            selected = valid[(2 * np.arange(count) + 1) * len(valid) // (2 * count)]
            mask[i, selected] = True
    if not mask.any():
        raise ValueError('No natural positions eligible for teacher KL')
    return mask


def kl_loss(student_logits, teacher_log_probs, mask, temperature):
    import torch.nn.functional as F

    student = F.log_softmax(student_logits[mask].float() / temperature, dim=-1)
    return F.kl_div(student, teacher_log_probs, reduction='batchmean', log_target=True) * temperature ** 2


def cross_entropy(logits, labels):
    import torch.nn.functional as F

    active = labels.ne(-100)
    return F.cross_entropy(logits[active].float(), labels[active])


def gradient_stats(parameters, ground, raw_norms, ground_weight, regularizer_weight):
    import torch

    g_norm = float(global_norm(ground))
    regularizer = tuple(parameter.grad.detach() - before if before is not None else parameter.grad.detach()
                        for parameter, before in zip(parameters, ground, strict=True) if parameter.grad is not None)
    r_norm = float(global_norm(regularizer))
    denominator = g_norm * r_norm
    cosine = None
    if denominator:
        products = [torch.sum(prior * after) for prior, after in zip(ground, regularizer, strict=True) if prior is not None]
        cosine = float(torch.stack(products).sum()) / denominator
    return {'raw_components_l2': {'grounding': g_norm / ground_weight, **raw_norms},
            'weighted_grounding_l2': g_norm, 'weighted_regularizer_l2': r_norm,
            'raw_regularizer_mixture_l2': r_norm / regularizer_weight if regularizer_weight else None,
            'grounding_regularizer_cosine': cosine}


def take_step(model, optimizer, ground, rate, cfg, arm, *, replay=None, teacher=None, kl_weight=None, diagnostic=False):
    import torch
    import torch.nn.functional as F
    from training.m68_inference import full_prefix

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = rate
    params = tuple(model.parameters())
    before = {name: p.detach().clone() for name, p in model.named_parameters()} if diagnostic else None
    ids, targets = (torch.as_tensor(x, device='cuda:0') for x in ground)
    events = [('start', torch.cuda.Event(enable_timing=True))]
    events[-1][1].record()

    def mark(name):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        events.append((name, event))

    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(ids)
    gc = cross_entropy(logits, targets)
    ce = {'grounding': float(gc.detach())}
    (cfg['grounding_weight'] * gc).backward()
    del logits, gc
    ground_grad = tuple(p.grad.detach().clone() for p in params) if diagnostic else None
    mark('grounding')
    norms, regularizer_weight = {}, 0.0
    if arm in ('B', 'C'):
        replay_ids, labels = (torch.as_tensor(x, device='cuda:0') for x in replay)
        if arm == 'C':
            if teacher.training or any(parameter.requires_grad for parameter in teacher.parameters()):
                raise ValueError('Reference teacher must be frozen in eval mode')
            support = torch.as_tensor(kl_support(replay[1], cfg['kl_positions_per_row']), device='cuda:0')
            temperature = cfg['kl_temperature']
            with torch.no_grad():
                reference = full_prefix(teacher, replay_ids)
                teacher_log_probs = F.log_softmax(reference[support].float() / temperature, dim=-1)
            del reference
            mark('teacher')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            natural = model(replay_ids)
        if arm == 'B':
            losses = {'clm': cross_entropy(natural[:4], labels[:4]),
                      'assistant': cross_entropy(natural[4:8], labels[4:8])}
            weights = cfg['diverse_weights']
        else:
            losses = {'kl': kl_loss(natural, teacher_log_probs, support, temperature)}
            weights = {'kl': kl_weight}
        ce.update({key: float(value.detach()) for key, value in losses.items()})
        if diagnostic:
            for name, value in losses.items():
                gradients = torch.autograd.grad(value, params, retain_graph=True)
                norms[name] = float(global_norm(gradients))
                del gradients
        sum(weights[key] * value for key, value in losses.items()).backward()
        regularizer_weight = sum(weights.values())
        del natural, losses
        mark('regularizer_student')
    if not all(math.isfinite(x) for x in ce.values()) or ce.get('kl', 0.0) < -1e-5:
        raise FloatingPointError('The grounding or language objective is nonfinite or KL is invalid')
    gradients = gradient_stats(params, ground_grad, norms, cfg['grounding_weight'], regularizer_weight) if diagnostic else None
    pre = float(torch.nn.utils.clip_grad_norm_(params, cfg['optimizer']['clip_norm'], error_if_nonfinite=True))
    post = float(global_norm(p.grad for p in params))
    optimizer.step()
    mark('optimizer_and_diagnostics')
    events[-1][1].synchronize()
    times = {name: previous.elapsed_time(event) * 0.001
             for (_, previous), (name, event) in zip(events, events[1:])}
    return {'CE': ce, 'learning_rate': rate, 'gradient_pre_clip_l2': pre, 'gradient_post_clip_l2': post,
            'gradients': gradients, 'optimizer_blocks': block_stats(model, optimizer, before) if diagnostic else None,
            'cuda_seconds': times}


def phase(args, cfg, frozen_ref):
    seed = cfg['repeat_seed'] if args.phase == 'repeat' else cfg['seed']
    if args.phase == 'tune':
        if args.arm != 'C' or args.kl_weight not in cfg['kl_weights']:
            raise ValueError('Dev weight trials are only allowed for the frozen KL weights')
        return seed, cfg['kl_tune_updates'], args.kl_weight, None
    prior, weight = None, None
    if args.arm == 'C':
        pin = read(args.kl_selection)
        if pin['status'] != 'PASS' or pin['freeze'] != frozen_ref or pin['weight'] not in cfg['kl_weights']:
            raise ValueError('The KL weight must be selected on the frozen dev')
        weight = pin['weight']
        if args.phase == 'main':
            prior = read(checked_ref(pin['winning_trial']))
    if args.phase == 'repeat':
        chosen = read(args.decision)
        if chosen['status'] != 'PASS' or chosen['freeze'] != frozen_ref or chosen['candidate'] != args.arm:
            raise ValueError('Only the dev finalist may be repeated on the independent seed')
    return seed, cfg['updates'], weight, prior


def run(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m695_evaluate import readout
    from training.m51_engine import tensor_hash
    from training.m694_data import TrainingStream
    from training.m695_language import build_replay_plan

    config, frozen = load_freeze(args.freeze)
    cfg, freeze_ref = config['training'], ref(args.freeze)
    seed, updates, weight, prior = phase(args, cfg, freeze_ref)
    start = prior['steps'] if prior else 0
    if prior and (start != cfg['kl_tune_updates'] or prior['freeze'] != freeze_ref or prior['status'] != 'PASS'
                  or prior['seed'] != seed or prior['kl_weight'] != weight or prior['phase'] != 'tune'):
        raise ValueError('KL continuation requires the exact winning dev state')
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    source = TrainingStream(tokenizer, seed=seed, evaluation_seed=cfg['stream_evaluation_seed'])
    runtime, cache = _runtime(), checked_cache(config)
    _configure_cuda(seed)
    natural = None
    if args.arm != 'A':
        natural = build_replay_plan(config['tokenizer'], seed, cfg['updates'])
        if digest(natural.audit) != digest(frozen['replay_audits'][str(seed)]):
            raise ValueError('Replay plan differs from the frozen train-only schedule')
    output = fresh_path(args.output)
    output.mkdir(parents=True)
    monitor, started = _monitor(cfg), monotonic()
    totals = Counter(grounding=0, clm=0, assistant=0, kl_positions=0)
    cuda_time, inventory = Counter(prior['cuda_seconds'] if prior else {}), Inventory()
    result = {'kind': 'alice.m695.training-result.v1', 'status': 'FAIL', 'freeze': freeze_ref, 'arm': args.arm,
              'phase': args.phase, 'seed': seed, 'steps': start, 'start_step': start, 'planned_steps': updates,
              'source': config['source'], 'kl_weight': weight, 'grounding_weight': cfg['grounding_weight'],
              'geometry': list(GEOMETRY), 'runtime': runtime, 'cache_before': cache, 'historical_m652_gate': 'FAIL',
              'readouts': prior['readouts'].copy() if prior else [], 'tokens': {}, 'training_GPU_energy_Wh': 0.0,
              'prior': read(args.kl_selection)['winning_trial'] if prior else None}

    def check():
        state = monitor.snapshot()
        if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic() - started > cfg['wall_budget_s']:
            raise RuntimeError('M6.9.5 training exceeded its resource bound')

    try:
        _start_monitor(monitor, cfg)
        model, _ = load_candidate(checked_ref(prior['endpoint'])) if prior else _m69_source('cuda:0')
        optimizer = make_optimizer(model, cfg, cfg['peak_lr'])
        teacher, teacher_sha = None, None
        if args.arm == 'C':
            teacher, _ = _m69_source('cuda:0')
            teacher.eval().requires_grad_(False)
            teacher_sha = tensor_hash(teacher)
            result['teacher'] = {**config['source'], 'initial_tensor_sha256': teacher_sha}
        if prior:
            restore_optimizer(checked_ref(prior['endpoint']), optimizer)
        metric_path, generator_path = output / 'metrics.jsonl', output / 'generator.jsonl'
        prior_lines = checked_ref(prior['generator']).read_text().splitlines() if prior else ()
        seen = set()
        training_start_energy = None
        with metric_path.open('x') as log, generator_path.open('x') as journal:
            for index in range(updates):
                check()
                step = index + 1
                _, cases = source.packet(index)
                groups = sorted({case.group_id for case in cases})
                if seen.intersection(groups):
                    raise ValueError('Fresh Stream unexpectedly reused a group')
                seen.update(groups)
                inventory.update(cases, {'groups': groups})
                ground = grounding_batch(tokenizer, cases)
                valid_targets = int((ground[1] != -100).sum())
                totals['grounding'] += valid_targets
                schedule = {'step': step, 'groups': groups, 'grounding_suite_sha256': suite_sha256(cases),
                            'grounding_packet_sha256': batch_sha(ground), 'grounding_supervised_targets': valid_targets}
                replay = None
                if natural is not None:
                    rows = natural.packets[index]
                    replay = language_batch(tokenizer, rows)
                    schedule['natural'] = {'ids': [row[0] for portion in rows for row in portion],
                                           'packet_sha256': batch_sha(replay)}
                    if args.arm == 'B':
                        totals['clm'] += int((replay[1][:4] != -100).sum())
                        totals['assistant'] += int((replay[1][4:8] != -100).sum())
                    else:
                        totals['kl_positions'] += int(kl_support(replay[1], cfg['kl_positions_per_row']).sum())
                text = json.dumps(schedule, ensure_ascii=False, allow_nan=False)
                journal.write(text + '\n')
                if step <= start:
                    if text != prior_lines[index]:
                        raise ValueError('KL continuation rewrote its selected data prefix')
                    continue
                if training_start_energy is None:
                    training_start_energy = monitor.snapshot()['gpu_energy_wh']
                metric = take_step(model, optimizer, ground, learning_rate(step, cfg['peak_lr'], cfg), cfg,
                                   args.arm, replay=replay, teacher=teacher, kl_weight=weight,
                                   diagnostic=step in cfg['diagnostic_steps'])
                result['steps'] = step
                cuda_time.update(metric['cuda_seconds'])
                log.write(json.dumps({'step': step, **metric}, allow_nan=False) + '\n')
                log.flush()
                journal.flush()
                if step in cfg['readouts']:
                    result['training_GPU_energy_Wh'] += monitor.snapshot()['gpu_energy_wh'] - training_start_energy
                    training_start_energy = None
                    folder = output / f'dev-{step:04d}'
                    record = readout(model, tokenizer, folder, config, check, train_inventory=inventory.as_dict(),
                                     frozen=frozen['suites']['dev'])
                    write_new(folder / 'result.json', record)
                    checkpoint = save(output / f'step-{step:04d}.pt', model, {'arm': args.arm, 'step': step,
                                      'seed': seed, 'freeze': freeze_ref, 'source': config['source'], 'kl_weight': weight},
                                      optimizer if step == updates else None)
                    rates = record['grounding']['rates']
                    result['readouts'].append({'step': step, 'result': ref(folder / 'result.json'), 'checkpoint': checkpoint,
                                               'both_full': rates['key_swap/both_full']['count'],
                                               'four_records': rates['multi/4_verified/both_full']['count'],
                                               'macro_ce': record['language']['macro_ce'],
                                               'narrative_ce': record['language']['narrative_ce']})
                    print(json.dumps({k: v for k, v in result['readouts'][-1].items() if k not in ('result', 'checkpoint')}), flush=True)
        if teacher is not None and tensor_hash(teacher) != teacher_sha:
            raise ValueError('The fixed M6.9 reference teacher was modified')
        if teacher is not None:
            result['teacher']['unchanged'] = True
        write_new(output / 'inventory.json', inventory.as_dict())
        result.update(status='PASS', endpoint=result['readouts'][-1]['checkpoint'], generator=ref(generator_path),
                      metrics=ref(metric_path), train_inventory=ref(output / 'inventory.json'),
                      tokens=dict(totals), cuda_seconds=dict(cuda_time))
        if prior:
            result['training_GPU_energy_Wh'] += prior['training_GPU_energy_Wh']
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(resources=monitor.stop(), cache_after=checked_cache(config), wall_s=monotonic() - started)
        write_new(output / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', choices=('A', 'B', 'C'), required=True)
    parser.add_argument('--phase', choices=('tune', 'main', 'repeat'), required=True)
    parser.add_argument('--kl-weight', type=float)
    for field in ('freeze', 'output', 'kl_selection', 'decision'):
        parser.add_argument(f'--{field.replace("_", "-")}', type=Path, required=field in ('freeze', 'output'))
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(parser.parse_args())
