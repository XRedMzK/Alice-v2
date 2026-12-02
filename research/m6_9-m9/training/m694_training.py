"""Matched Fixed Pool and Fresh Stream training on the archived Core runtime."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
from time import monotonic

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m691_training import GEOMETRY, _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m694_protocol import EXPERIMENTS, checked_cache, checked_cases, digest, fresh_directory, load_freeze
from training.m69_training import SOURCES, _assistant_rows, _batch, _language_rows, _loss_by_source

KIND = 'alice.m694.streaming-model.v1'


def learning_rate(step, peak, config, preflight=False):
    warmup = config['warmup_updates']
    if step <= warmup:
        return peak * step / warmup
    pilot = config['preflight_updates'] if preflight else config['pilot_updates']
    if step <= pilot:
        start, end, low, high = warmup, pilot, config['lr_factors']['at_pilot_end'], 1.0
    else:
        start, end = pilot, config['extended_updates']
        low, high = config['lr_factors']['at_extended_end'], config['lr_factors']['at_pilot_end']
    progress = (step - start) / (end - start)
    return peak * (low + (high - low) * (1 + math.cos(math.pi * progress)) / 2)


def packets(tokenizer, pair, replay):
    from training.m68_data import encode_document

    batches, schedules = [], []
    for cases in pair:
        if len(cases) != GEOMETRY[0] - len(replay):
            raise ValueError('Training rows violate qualified B16 geometry')
        documents = [encode_document(tokenizer, case.messages) for case in cases]
        rows = [(case.case_id, doc['input_ids'], doc['labels']) for case, doc in zip(cases, documents, strict=True)]
        ids, labels = _batch([*rows, *replay], GEOMETRY[1], tokenizer.pad_token_id)
        design = [(case.language, case.key_kind, case.category, len(case.facts), case.position,
                   int((doc['labels'] != -100).sum())) for case, doc in zip(cases, documents, strict=True)]
        groups = sorted({case.group_id for case in cases})
        batches.append((ids, labels))
        schedules.append({'groups': groups, 'grounding_case_ids': [case.case_id for case in cases],
                          'categories': dict(Counter(case.category for case in cases)), 'design': design,
                          'replay_ids': [row[0] for row in replay],
                          'targets': {key: int((part != -100).sum()) for key, part in
                                      zip(SOURCES, (labels[:-2], labels[-2:-1], labels[-1:]), strict=True)},
                          'nonpadding': int((ids != tokenizer.pad_token_id).sum()),
                          'grounding_token_lengths': [len(doc['input_ids']) for doc in documents],
                          'batch_sha256': hashlib.sha256(ids.tobytes() + labels.tobytes()).hexdigest()})
    left, right = schedules
    if left['design'] != right['design'] or left['targets'] != right['targets'] or left['replay_ids'] != right['replay_ids']:
        raise ValueError('A/B packets differ in grounding strata, supervised tokens or replay')
    return batches, schedules


class Inventory:
    def __init__(self):
        self.groups = Counter()
        self.rows = Counter()
        self.contexts = set()
        self.keys = defaultdict(set)
        self.values = defaultdict(set)
        self.bindings = defaultdict(set)

    def update(self, cases, schedule):
        self.groups.update(schedule['groups'])
        self.rows.update(case.case_id for case in cases)
        for case in cases:
            lang = case.language
            self.contexts.add((lang, case.context))
            for key, value in case.facts:
                self.keys[lang].add(key)
                self.values[lang].add(value)
                self.bindings[lang].add((key, value))

    def as_dict(self):
        pools = {name: {lang: sorted(items) for lang, items in getattr(self, name).items()}
                 for name in ('keys', 'values', 'bindings')}
        return {**pools, 'unique_groups': len(self.groups), 'group_exposures': sum(self.groups.values()),
                'group_reuse_histogram': dict(Counter(self.groups.values())), 'contexts': len(self.contexts),
                'unique_rows': len(self.rows), 'row_exposures': sum(self.rows.values())}


def make_optimizer(model, config, lr):
    import torch
    from training.native_task import adamw_groups

    opts = config['optimizer']
    groups, _ = adamw_groups(model, opts['weight_decay'])
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(opts['betas']), eps=opts['eps'], foreach=opts['foreach'])


def global_norm(tensors):
    import torch

    norms = [torch.linalg.vector_norm(x.detach()) for x in tensors if x is not None]
    return torch.linalg.vector_norm(torch.stack(norms))


def block_stats(model, optimizer, before):
    from scripts.m693_mechanism import family

    grouped = defaultdict(list)
    for name, parameter in model.named_parameters():
        grouped[family(name, model)].append((name, parameter))
    result = {}
    for block, entries in grouped.items():
        delta = float(global_norm(p.detach() - before[name] for name, p in entries))
        weight = float(global_norm(before[name] for name, _ in entries))
        result[block] = {'update_l2': delta, 'before_parameter_l2': weight, 'relative_update_l2': delta / weight,
                         'exp_avg_l2': float(global_norm(optimizer.state[p]['exp_avg'] for _, p in entries)),
                         'exp_avg_sq_l2': float(global_norm(optimizer.state[p]['exp_avg_sq'] for _, p in entries)),
                         'adam_steps': sorted({int(optimizer.state[p]['step']) for _, p in entries})}
    return result


def take_step(model, optimizer, batch, lr, weights, clip, *, diagnostic=False):
    import torch

    model.train()
    optimizer.zero_grad(set_to_none=True)
    for group in optimizer.param_groups:
        group['lr'] = lr
    ids, labels = (torch.as_tensor(x, device='cuda:0') for x in batch)
    params = tuple(model.parameters())
    before = {name: p.detach().clone() for name, p in model.named_parameters()} if diagnostic else None
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(ids)
    losses = _loss_by_source(logits, labels)
    ce = {key: float(value.detach()) for key, value in losses.items()}
    if not all(math.isfinite(value) for value in ce.values()):
        raise FloatingPointError('Nonfinite per-source CE')
    norms = {}
    if diagnostic:
        for key, value in losses.items():
            grad = torch.autograd.grad(value, params, retain_graph=True, allow_unused=True)
            norms[key] = float(global_norm(grad))
            del grad
    sum(weights[key] * value for key, value in losses.items() if weights[key]).backward()
    pre_clip = float(torch.nn.utils.clip_grad_norm_(params, clip, error_if_nonfinite=True))
    post_clip = float(global_norm(p.grad for p in params))
    optimizer.step()
    return {'learning_rate': lr, 'CE': ce, 'gradient_pre_clip_l2': pre_clip, 'gradient_post_clip_l2': post_clip,
            'source_gradient_l2': norms if diagnostic else None,
            'optimizer_blocks': block_stats(model, optimizer, before) if diagnostic else None}


def save_candidate(path, model, optimizer, metadata):
    import torch
    from training.checkpoint import save_checkpoint
    from training.m43_task import cpu_tree
    from training.m51_engine import tensor_hash

    meta = {**metadata, 'kind': KIND, 'model_tensor_sha256': tensor_hash(model)}
    payload = {'metadata': meta, 'model': cpu_tree(model.state_dict())}
    if optimizer is not None:
        payload.update(optimizer=cpu_tree(optimizer.state_dict()), torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all())
    save_checkpoint(path, payload)
    pin = ref(path)
    write_new(path.with_suffix('.json'), {**meta, 'checkpoint': pin})
    return pin


def load_candidate(path, device='cuda:0'):
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model

    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS):
        raise ValueError('Use an M6.9.4 checkpoint')
    metadata = read(path.with_suffix('.json'))
    if checked_ref(metadata['checkpoint']) != path or metadata['kind'] != KIND:
        raise ValueError('Invalid M6.9.4 endpoint receipt')
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if saved['metadata'] != {key: value for key, value in metadata.items() if key != 'checkpoint'}:
        raise ValueError('Checkpoint metadata differs from its receipt')
    model = build_model('A')
    model.load_state_dict(saved['model'], strict=True)
    model.set_bridge_reader(None)
    if tensor_hash(model) != metadata['model_tensor_sha256']:
        raise ValueError('Strict checkpoint load changed Core tensors')
    return model.to(device), metadata


def restore_optimizer(path, optimizer):
    import torch

    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    torch.cuda.set_rng_state_all(saved['cuda_rng'])


def replay_rows(config, seed, tokenizer_ref):
    count = config['replay_cycle_updates']
    rows = []
    for offset in range(0, config['extended_updates'], count):
        spec = {**config, 'seed': seed + offset, 'updates': count}
        rows.extend(zip(_language_rows(spec, tokenizer_ref), _assistant_rows(spec, tokenizer_ref), strict=True))
    return tuple(rows)


def readout(model, tokenizer, cases, metadata, config, check, directory, step, inventory, language):
    from scripts.m694_evaluate import evaluate_language, evaluate_panel

    destination = directory / f'dev-{step:04d}'
    destination.mkdir()
    model.eval()
    panel = evaluate_panel(model, tokenizer, cases, config['evaluation'], check, directory=destination,
                           split='dev', train_keys=inventory['keys'], train_bindings=inventory['bindings'],
                           train_values=inventory['values'], novelty=metadata, base_only=True)
    if language:
        panel['language'] = evaluate_language(model, destination, check)
    write_new(destination / 'result.json', panel)
    summary = {key: panel['rates'][key]['count'] for key in ('key_swap/both_full', 'key_swap/correct_change',
                                                            'key_swap/wrong_neighbor', 'category/absent/absence')}
    return {'step': step, **summary, 'result': ref(destination / 'result.json')}


def run(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m694_data import TrainingStream

    config, frozen = load_freeze(args.freeze)
    cfg = config['training']
    freeze_ref = ref(args.freeze)
    seed = cfg['replicate_seed'] if args.phase == 'replicate' else cfg['seed']
    pilot, extended = cfg['pilot_updates'], cfg['extended_updates']
    peak, updates, start_step, prior = resolve_phase(args, freeze_ref, cfg)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cases, novelty, _ = checked_cases('dev', config, frozen, tokenizer)
    runtime, cache = _runtime(), checked_cache(config)
    _configure_cuda(seed)
    output = fresh_directory(args.output)
    output.mkdir(parents=True)
    monitor, started = _monitor(cfg), monotonic()
    result = {'kind': 'alice.m694.training-result.v1', 'status': 'FAIL', 'freeze': freeze_ref,
              'arm': args.arm, 'phase': args.phase, 'seed': seed, 'source': config['source'], 'runtime': runtime,
              'peak_lr': peak, 'planned_updates': updates, 'start_step': start_step, 'steps': start_step, 'eval': [],
              'historical_m652_gate': 'FAIL', 'cache_before': cache, 'targets': dict.fromkeys(SOURCES, 0),
              'nonpadding_inputs': 0, 'geometry': list(GEOMETRY), 'optimizer': cfg['optimizer'],
              'loss_weights': cfg['loss_weights'], 'prior': ref(args.resume) if args.resume else None}

    def check():
        state = monitor.snapshot()
        if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic() - started > cfg['wall_budget_s']:
            raise RuntimeError('Run exceeded its resource bound')

    try:
        _start_monitor(monitor, cfg)
        model, _ = (load_candidate(checked_ref(prior['endpoint'])) if prior else _m69_source('cuda:0'))
        if model.config.layer_types.count('kda') != 12 or model.config.layer_types.count('gqa') != 4 or model.bridge_reader:
            raise ValueError('The historical Core topology or Bridge setting differs')
        inventory = Inventory()
        if not updates:
            result['eval'].append(readout(model, tokenizer, cases, novelty, config, check, output, 0,
                                          inventory.as_dict(), language=True))
        else:
            optimizer = make_optimizer(model, cfg, peak)
            if prior:
                restore_optimizer(checked_ref(prior['endpoint']), optimizer)
            corpus = TrainingStream(tokenizer, seed=seed, evaluation_seed=config['evaluation']['seed'])
            replay = replay_rows(cfg, seed, config['tokenizer'])
            arm_index = ('A', 'B').index(args.arm)
            seen = set()
            schedule_path = output / 'generator.jsonl'
            with schedule_path.open('x') as schedule_file, (output / 'metrics.jsonl').open('x') as metric_file:
                for index in range(updates):
                    check()
                    step = index + 1
                    pair = corpus.packet(index)
                    batches, schedules = packets(tokenizer, pair, replay[index])
                    fixed, fresh = schedules
                    fresh_ids = set(fresh['groups'])
                    if (len(fresh_ids) < cfg['min_fresh_groups_per_step'] or seen & fresh_ids
                            or len(fixed['groups']) != len(fresh_ids)):
                        raise ValueError('The fresh stream must emit independent new groups each step')
                    seen.update(fresh_ids)
                    schedule = schedules[arm_index]
                    inventory.update(pair[arm_index], schedule)
                    for key, count in schedule['targets'].items():
                        result['targets'][key] += count
                    result['nonpadding_inputs'] += schedule['nonpadding']
                    match = {key: schedule[key] for key in ('design', 'targets', 'replay_ids')}
                    schedule.update(step=step, match_sha256=digest(match))
                    schedule_file.write(json.dumps(schedule, ensure_ascii=False, allow_nan=False) + '\n')
                    if step <= start_step:
                        continue
                    rate = learning_rate(step, peak, cfg, preflight=args.phase == 'preflight')
                    diagnostic = step in (1, 32, *cfg['readouts'])
                    metrics = take_step(model, optimizer, batches[arm_index], rate, cfg['loss_weights'],
                                        cfg['optimizer']['clip_norm'], diagnostic=diagnostic)
                    metric_file.write(json.dumps({'step': step, **metrics}, allow_nan=False) + '\n')
                    metric_file.flush()
                    schedule_file.flush()
                    result['steps'] = step
                    if step == updates or step in cfg['readouts']:
                        entry = readout(model, tokenizer, cases, novelty, config, check, output, step, inventory.as_dict(),
                                        language=args.phase != 'preflight' and step in (pilot, extended))
                        result['eval'].append({**entry, 'learning_rate': rate})
                        print(json.dumps(result['eval'][-1]), flush=True)
            write_new(output / 'train-inventory.json', inventory.as_dict())
            result['train_inventory'] = ref(output / 'train-inventory.json')
            result['generator'] = ref(schedule_path)
            result['optimizer_log'] = ref(output / 'metrics.jsonl')
            result['endpoint'] = save_candidate(output / 'endpoint.pt', model,
                                                None if args.phase == 'preflight' else optimizer,
                                                {'freeze': freeze_ref, 'source': config['source'], 'step': updates,
                                                 'arm': args.arm, 'seed': seed, 'peak_lr': peak})
        result['status'] = 'PASS'
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(resources=monitor.stop(), cache_after=checked_cache(config), wall_s=monotonic() - started)
        write_new(output / 'result.json', result)


def resolve_phase(args, freeze, config):
    phase = args.phase
    if phase == 'source':
        if args.arm is not None:
            raise ValueError('Source is independent of Arm A or B')
        return None, 0, 0, None
    if args.arm not in ('A', 'B') or (phase in ('preflight', 'replicate') and args.arm != 'B'):
        raise ValueError('Use the prescribed arm for this phase')
    if phase == 'preflight':
        if args.lr not in config['peak_lrs']:
            raise ValueError('Expected one of the two frozen preflight rates')
        return args.lr, config['preflight_updates'], 0, None
    calibration = read(args.calibration)
    if calibration['freeze'] != freeze or calibration['status'] != 'PASS' or calibration['selected_lr'] not in config['peak_lrs']:
        raise ValueError('Main training requires a matching dev LR selection')
    rate, pilot, extended = calibration['selected_lr'], config['pilot_updates'], config['extended_updates']
    if phase == 'pilot':
        return rate, pilot, 0, None
    decision = read(args.decision)
    if decision['freeze'] != freeze or decision['status'] != 'PASS':
        raise ValueError('Continuation or replication requires a matching dev decision')
    if phase == 'replicate':
        if not decision['replication_required'] or decision['steps'] not in (pilot, extended):
            raise ValueError('Replication is reserved for a qualifying B endpoint')
        return rate, decision['steps'], 0, None
    prior = read(args.resume)
    if (not decision['extend'] or decision['endpoints'][args.arm] != ref(args.resume) or prior['freeze'] != freeze
            or prior['status'] != 'PASS' or prior['steps'] != pilot or prior['arm'] != args.arm or prior['peak_lr'] != rate):
        raise ValueError('Extended training requires an admitted exact pilot checkpoint')
    return rate, extended, pilot, prior


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('source', 'preflight', 'pilot', 'continue', 'replicate'), required=True)
    parser.add_argument('--arm', choices=('A', 'B'))
    parser.add_argument('--lr', type=float)
    for name in ('freeze', 'output', 'calibration', 'decision', 'resume'):
        parser.add_argument(f'--{name}', type=Path, required=name in ('freeze', 'output'))
    arguments = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(arguments)
