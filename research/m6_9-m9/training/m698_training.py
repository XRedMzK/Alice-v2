"""Evaluate the sealed D0 checkpoints and train the value-only D1 arm."""

import argparse
from collections import Counter, defaultdict
from dataclasses import fields
import json
import os
from pathlib import Path
from time import monotonic

from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m691_training import _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m694_training import Inventory, learning_rate, make_optimizer
from training.m695_checkpoint import KIND, save
from training.m695_training import batch_sha, grounding_batch, kl_support, take_step
from training.m697_training import ground_steps, replay_schedule
from training.m69_grounding import _EXPANDED_END, _HEADINGS, _MISSING, _STYLES, suite_sha256


def rows(pin):
    with checked_ref(pin).open(encoding='utf-8') as stream:
        for line in stream:
            yield json.loads(line)


def _context(language, style, facts):
    return '\n'.join((_HEADINGS[language], *(style.format(key=key, value=value) for key, value in facts)))


def shape(case):
    mutable = {'facts', 'prompt', 'answer', 'context'}
    return ({key.name: getattr(case, key.name) for key in fields(case) if key.name not in mutable},
            tuple(key for key, _ in case.facts), case.prompt.removeprefix(case.context))


def verify_value_only(tokenizer, before, after):
    """Enforce mechanics, answer formatting and value identity across interventions."""
    forward, backward = defaultdict(dict), defaultdict(dict)
    original_shapes = []
    changed = facts = expanded = 0
    for left, right in zip(before, after, strict=True):
        skeleton = shape(left)
        if (skeleton != shape(right) or not left.prompt.startswith(left.context + '\n')
                or not right.prompt.startswith(right.context + '\n')):
            raise ValueError(f'Key, prompt rule or query layout differs in {left.case_id}')
        lang = left.language
        if not any(_context(lang, style, left.facts) == left.context
                   and _context(lang, style, right.facts) == right.context for style in _STYLES[lang]):
            raise ValueError(f'Context template changed in {left.case_id}')
        suffix = _EXPANDED_END[lang] if left.category == 'expanded' else ''
        for case in (left, right):
            answer = dict(case.facts).get(case.query_key, _MISSING[lang]) + suffix
            if case.answer != answer:
                raise ValueError(f'Gold value or expanded answer format differs in {case.case_id}')
        expanded += bool(suffix)
        group = left.group_id
        for (_, old), (_, new) in zip(left.facts, right.facts, strict=True):
            if (forward[group].setdefault(old, new) != new or backward[group].setdefault(new, old) != old
                    or len(tokenizer.encode_user_text(old)) != len(tokenizer.encode_user_text(new))
                    or (len(old.split()) == 1) != (len(new.split()) == 1)):
                raise ValueError(f'Value mapping, BPE width or simple/composite type changed in {left.case_id}')
            changed += old != new
            facts += 1
        original_shapes.append(skeleton)
    return {'layout_sha256': digest(original_shapes), 'changed_fact_occurrences': changed,
            'fact_occurrences': facts, 'expanded_rows': expanded}


def paired_packets(legacy_config, tokenizer, seed, baseline_schedule):
    from training.m698_data import LexicallyDiverseHardStream
    from training.m68_data import encode_document

    stream = LexicallyDiverseHardStream(tokenizer, seed)
    for approved, (old_pin, original, old_batch) in zip(rows(baseline_schedule),
            ground_steps(legacy_config, tokenizer, seed, 'hard'), strict=True):
        if approved != old_pin:
            raise ValueError(f'D0 grounding packet differs at optimizer step {old_pin["step"]}')
        after = stream.remap(old_pin['step'] - 1, original)
        shape_check = verify_value_only(tokenizer, original, after)
        new_batch = grounding_batch(tokenizer, after)
        if not ((old_batch[1] != -100).sum(axis=1) == (new_batch[1] != -100).sum(axis=1)).all():
            raise ValueError(f'D1 supervised row width differs at optimizer step {old_pin["step"]}')
        length_deltas = [int(encode_document(tokenizer, y.messages)['prompt_tokens']) -
                         int(encode_document(tokenizer, x.messages)['prompt_tokens'])
                         for x, y in zip(original, after, strict=True)]
        yield {**shape_check, 'step': old_pin['step'], 'groups': old_pin['groups'],
               'd0_suite_sha256': old_pin['suite_sha256'], 'd1_suite_sha256': suite_sha256(after),
               'd1_batch_sha256': batch_sha(new_batch), 'targets': int((new_batch[1] != -100).sum()),
               'prompt_token_length_deltas': length_deltas}, after, new_batch


def load_locked(path, device='cuda:0'):
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model
    from training.m697_training import load_locked as legacy_load
    from training.m698_protocol import EXPERIMENTS

    path = Path(path).absolute()
    if not path.is_relative_to(EXPERIMENTS):
        return legacy_load(path, device)
    if path.resolve() != path:
        raise ValueError('Checkpoint must use its sealed local path')
    metadata = read(path.with_suffix('.json'))
    if metadata['kind'] != KIND or checked_ref(metadata['checkpoint']) != path or metadata['arm'] != 'D1':
        raise ValueError('D1 checkpoint receipt differs')
    blob = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if blob['metadata'] != {key: value for key, value in metadata.items() if key != 'checkpoint'}:
        raise ValueError('Checkpoint payload and receipt differ')
    model = build_model('A')
    model.load_state_dict(blob['model'], strict=True)
    model.set_bridge_reader(None)
    if tensor_hash(model) != metadata['model_tensor_sha256']:
        raise ValueError('Strict reload changed D1 weights')
    return model.to(device), metadata


def _verification(tokenizer, checkpoint, result, frozen, config, check):
    from scripts.m695_evaluate import verify_reload_and_causality
    from scripts.m698_evaluate import evaluation_cases

    cases = evaluation_cases('dev', tokenizer, config['training']['seeds'], frozen=frozen['suites']['dev'])
    model, _ = load_locked(checked_ref(checkpoint))
    return verify_reload_and_causality(model, tokenizer, cases, result['grounding'], config['evaluation'], check)


def _archived(args, config, frozen, output, tokenizer, result, check):
    from scripts.m698_evaluate import readout

    source = args.arm == 'source'
    pin = {'checkpoint': config['source']} if source else frozen['baseline'][str(args.seed)]
    model, _ = load_locked(checked_ref(pin['checkpoint']))
    inventory = None if source else read(checked_ref(pin['inventory']))
    evaluation = output/'dev-0000' if source else output/'dev-1024'
    observation = readout(model, tokenizer, evaluation, config, check, train_inventory=inventory,
                          frozen=frozen['suites']['dev'])
    write_new(evaluation/'result.json', observation)
    del model
    result.update(dev={'0' if source else '1024': ref(evaluation/'result.json')}, checkpoint=pin['checkpoint'], updates=0)
    if not source:
        result.update(inventory=pin['inventory'], historical=pin['receipt'],
                      verification=_verification(tokenizer, pin['checkpoint'], observation, frozen, config, check))


def _train(args, config, frozen, legacy_config, recipe, output, tokenizer, result, check, monitor):
    import torch
    from scripts.m698_evaluate import readout
    from training.m51_engine import tensor_hash

    seed, plan = args.seed, config['training']
    baseline = frozen['baseline'][str(seed)]
    schedule = frozen['d1_schedules'][str(seed)]
    approved = rows(schedule['records'])
    approved_natural = rows(baseline['replay'])
    natural = replay_schedule(legacy_config, tokenizer, seed, 'reference_kl')
    packets = paired_packets(legacy_config, tokenizer, seed, baseline['grounding'])
    model, _ = load_locked(checked_ref(config['source']))
    teacher, _ = _m69_source('cuda:0')
    teacher.eval().requires_grad_(False)
    teacher_sha = tensor_hash(teacher)
    optimizer = make_optimizer(model, recipe, recipe['peak_lr'])
    timing, tokens, inventory = Counter(), Counter(), Inventory()
    result.update(dev={}, token_counts={}, training_energy_wh=0.0, optimizer_wall_s=0.0)
    energy = monitor.snapshot()['gpu_energy_wh']
    schedule_path, metrics_path = output/'schedule.jsonl', output/'metrics.jsonl'
    with schedule_path.open('x', encoding='utf-8') as log, metrics_path.open('x', encoding='utf-8') as metrics:
        for (receipt, cases, batch), (replay_pin, replay) in zip(packets, natural, strict=True):
            check()
            step = receipt['step']
            if receipt != next(approved) or replay_pin != next(approved_natural):
                raise ValueError(f'D1 grounding or shared KL changed at step {step}')
            inventory.update(cases, {'groups': receipt['groups']})
            tokens['grounding'] += receipt['targets']
            tokens['kl_positions'] += int(kl_support(replay[1], recipe['kl_positions_per_row']).sum())
            at = monotonic()
            record = take_step(model, optimizer, batch, learning_rate(step, recipe['peak_lr'], recipe), recipe, 'C',
                               replay=replay, teacher=teacher, kl_weight=plan['kl_weight'],
                               diagnostic=step in (1, 32, *plan['readouts']))
            result['optimizer_wall_s'] += monotonic() - at
            result['updates'] = step
            timing.update(record['cuda_seconds'])
            log.write(json.dumps({**receipt, 'replay': replay_pin}, ensure_ascii=False, allow_nan=False) + '\n')
            metrics.write(json.dumps({'step': step, **record}, allow_nan=False) + '\n')
            if step not in plan['readouts']:
                continue
            result['training_energy_wh'] += monitor.snapshot()['gpu_energy_wh'] - energy
            log.flush()
            metrics.flush()
            directory = output/f'dev-{step:04d}'
            directory.mkdir()
            values = inventory.as_dict()
            result['token_counts'][str(step)] = dict(tokens)
            if step == plan['updates']:
                result['checkpoint'] = save(output/f'step-{step:04d}.pt', model, {'arm': 'D1', 'freeze': ref(args.freeze),
                    'source': config['source'], 'seed': seed, 'step': step})
                write_new(directory/'inventory.json', values)
                result['inventory'] = ref(directory/'inventory.json')
            dev_start = monotonic()
            observation = readout(model, tokenizer, directory, config, check, train_inventory=values,
                                  frozen=frozen['suites']['dev'])
            write_new(directory/'result.json', observation)
            result['dev'][str(step)] = ref(directory/'result.json')
            print(f'D1 {seed} step {step} completed, dev {monotonic()-dev_start:.1f}s', flush=True)
            energy = monitor.snapshot()['gpu_energy_wh']
    if (result['updates'] != plan['updates'] or tokens['grounding'] != plan['grounding_targets']
            or tensor_hash(teacher) != teacher_sha):
        raise ValueError('Training budget or frozen KL teacher changed')
    del model, teacher, optimizer
    torch.cuda.empty_cache()
    result.update(cuda_seconds=dict(timing), schedule=ref(schedule_path), metrics=ref(metrics_path), teacher_unchanged=True,
                  verification=_verification(tokenizer, result['checkpoint'], observation, frozen, config, check))


def main(args):
    from alice.native.tokenizer import NativeTokenizer
    from training.m698_protocol import checked_cache, fresh, load_freeze

    config, frozen, legacy_config, recipe = load_freeze(args.freeze)
    if (args.arm == 'source' and args.seed is not None) or (args.arm != 'source' and args.seed not in config['training']['seeds']):
        raise ValueError('Only the frozen paired seeds can be used for D0 and D1')
    runtime, cache = _runtime(), checked_cache(config)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    _configure_cuda(args.seed if args.seed is not None else config['evaluation']['bootstrap_seed'])
    output = fresh(args.output)
    output.mkdir()
    result = {'kind': 'alice.m698.run-result.v1', 'status': 'FAIL', 'arm': args.arm, 'seed': args.seed, 'updates': 0,
              'freeze': ref(args.freeze), 'source': config['source'], 'runtime': runtime, 'cache_before': cache}
    monitor, started = _monitor(recipe), monotonic()

    def check():
        state = monitor.snapshot()
        if (state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded']
                or monotonic() - started > config['training']['per_arm_wall_s']):
            raise RuntimeError('M6.9.8 run exceeded the CUDA telemetry, memory or duration envelope')

    try:
        _start_monitor(monitor, recipe)
        if args.arm == 'D1':
            _train(args, config, frozen, legacy_config, recipe, output, tokenizer, result, check, monitor)
        else:
            _archived(args, config, frozen, output, tokenizer, result, check)
        result['status'] = 'PASS'
    except BaseException as exc:
        result['error'] = f'{type(exc).__name__}: {exc}'
        raise
    finally:
        resources = monitor.stop()
        result.update(cache_after=checked_cache(config), resources=resources, wall_s=monotonic()-started)
        if result['cache_after'] != cache:
            result['status'] = 'FAIL'
        write_new(output/'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--arm', choices=('source', 'D0', 'D1'), required=True)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    main(args)
