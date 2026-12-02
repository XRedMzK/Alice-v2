"""Measure the effect of replay on CE from one saturated M6.9.5 B state."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
from time import monotonic

from scripts.m694_drift import crossed_pairs
from scripts.m694_evaluate import _generated_rows, _teacher_margins, evaluate_language
from scripts.m692_evaluate import teacher_score
from scripts.m695_evaluate import _language_rows, summarize_language
from scripts.m69_evaluate import write_rows
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m691_training import GEOMETRY, _configure_cuda, _monitor, _runtime, _start_monitor
from training.m694_protocol import checked_cache
from training.m694_training import block_stats, global_norm, make_optimizer, restore_optimizer
from training.m695_checkpoint import load_candidate, save
from training.m69_grounding import suite_sha256


def _exclusive_index(rows, used, *, id_key, text_key, admit):
    used_text = {row[text_key] for row in rows if row[id_key] in used}
    seen = set(used_text)
    result = []
    for i, row in enumerate(rows):
        if row[id_key] not in used and row[text_key] not in seen and admit(row):
            result.append(i)
            seen.add(row[text_key])
    return result


def replay_complement(config, seed):
    """Draw different train documents from the same admitted sources as B."""
    from training.m695_language import _clm, _fair_order, _sft, build_replay_plan

    cfg = config['training']
    updates = config['drift']['steps']
    primary = build_replay_plan(config['tokenizer'], seed, cfg['updates'], cfg['sequence_length'])
    used_clm = {row[0] for clm_rows, _ in primary.packets for row in clm_rows}
    used_sft = {row[0] for _, sft_rows in primary.packets for row in sft_rows}
    if len(used_clm) != 4 * cfg['updates'] or len(used_sft) != 4 * cfg['updates']:
        raise ValueError('Expected the full unique M6.9.5 B replay assignment')
    rng = random.Random(seed + 695000)
    _, rows, ids, labels = _clm()
    sft = _sft()
    clm_by_category = defaultdict(list)
    for i in _exclusive_index(rows, used_clm, id_key='id', text_key='content_sha256', admit=lambda row: True):
        clm_by_category[rows[i]['category']].append(i)
    sampled_clm = _fair_order(clm_by_category, rng)[:4 * updates]
    assistant_by_language = defaultdict(lambda: defaultdict(list))
    for i in _exclusive_index(sft.records, used_sft, id_key='id', text_key='messages_sha256',
                              admit=lambda row: row['split'] == 'train' and row['positions'] <= GEOMETRY[1]):
        row = sft.records[i]
        assistant_by_language[row['language']][row['category']].append(i)
    assistants = tuple(_fair_order(assistant_by_language[lang], rng)[:2 * updates] for lang in ('ru', 'en'))
    if len(sampled_clm) != 4 * updates or any(len(items) != 2 * updates for items in assistants):
        raise ValueError('Insufficient train-only replay outside the primary B assignment')
    sampled_sft = [i for pair in zip(*assistants, strict=True) for i in pair]
    clm_triplets = tuple((rows[i]['id'], ids[i], labels[i]) for i in sampled_clm)
    assistant = tuple(sft.get_document(i) for i in sampled_sft)
    assistant_triplets = tuple((row['record_id'], row['input_ids'], row['labels']) for row in assistant)
    if ({row[0] for row in clm_triplets} & used_clm or {row[0] for row in assistant_triplets} & used_sft
            or len({row[0] for row in clm_triplets}) != 4 * updates
            or len({row[0] for row in assistant_triplets}) != 4 * updates):
        raise ValueError('Replay contrast reused a document')
    packets = tuple((clm_triplets[i:i + 4], assistant_triplets[i:i + 4]) for i in range(0, 4 * updates, 4))
    plan = {'seed': seed + 695000, 'updates': updates,
            'prior_B': primary.audit, 'prior_B_overlap': {'clm': 0, 'assistant': 0},
            'categories': {'clm': dict(Counter(rows[i]['category'] for i in sampled_clm)),
                           'assistant': dict(Counter(sft.records[i]['category'] for i in sampled_sft))},
            'languages': dict(Counter(sft.records[i]['language'] for i in sampled_sft)),
            'source_families': {'clm': dict(Counter(rows[i]['source_family'] for i in sampled_clm)),
                                'assistant': dict(Counter(sft.records[i]['source_family'] for i in sampled_sft))},
            'ids': [{key: [row[0] for row in group] for key, group in zip(('clm', 'assistant'), packet, strict=True)}
                    for packet in packets]}
    return packets, plan


def verify_primary_assignment(journal, plan, updates):
    from training.m695_language import digest as replay_digest

    by_source = {key: [] for key in ('clm', 'assistant')}
    with journal.open(encoding='utf-8') as stream:
        for count, line in enumerate(stream, 1):
            row = json.loads(line)
            ids = row['natural']['ids']
            if row['step'] != count or len(ids) != 8 or len(set(ids)) != 8:
                raise ValueError('Primary B journal no longer identifies its per-step replay assignment')
            by_source['clm'].extend(ids[:4])
            by_source['assistant'].extend(ids[4:])
    if any(len(ids) != 4 * updates or replay_digest(ids) != plan[key]['order_sha256']
           for key, ids in by_source.items()):
        raise ValueError('Primary B replay assignment differs from the frozen plan')


def source_packet(config, tokenizer, receipt):
    from training.m694_data import TrainingStream
    from training.m695_training import batch_sha, grounding_batch

    cfg = config['training']
    stream = TrainingStream(tokenizer, seed=receipt['seed'], evaluation_seed=cfg['stream_evaluation_seed'])
    _, cases = stream.packet(0)
    batch = grounding_batch(tokenizer, cases)
    with checked_ref(receipt['generator']).open(encoding='utf-8') as file:
        first = json.loads(file.readline())
    expected = {'step': 1, 'grounding_packet_sha256': batch_sha(batch),
                'grounding_suite_sha256': suite_sha256(cases)}
    if any(first[key] != value for key, value in expected.items()):
        raise ValueError('Saturation packet differs from the one used to train B')
    return cases, batch, first


def _grounding_ce(model, batch):
    import torch
    from torch.nn.functional import cross_entropy
    from training.m68_inference import full_prefix

    device = next(model.parameters()).device
    ids, labels = (torch.as_tensor(array, device=device) for array in batch)
    keep = labels != -100
    model.eval()
    logits = full_prefix(model, ids, dispatch='chunk', precision='bf16')
    loss = float(cross_entropy(logits[keep].float(), labels[keep]))
    if not math.isfinite(loss):
        raise FloatingPointError('Nonfinite fixed-packet grounding CE')
    return loss


def _grounding_readout(model, tokenizer, cases, base, config, check, batch, path):
    ce = _grounding_ce(model, batch)
    settings = config['evaluation']
    scores = teacher_score(model, tokenizer, base, settings, check)
    rows = _generated_rows(model, tokenizer, cases, settings, check, teacher=False)
    groups = {}
    for left, right in zip(base[::2], base[1::2], strict=True):
        groups[left.group_id] = _teacher_margins([{'teacher': scores[case.case_id]} for case in (left, right)])
    out = path.with_suffix('.jsonl')
    write_rows(out, rows)
    return {'grounding_ce': ce, 'sample_answers_correct': sum(row['score']['full_answer_correct'] for row in rows),
            'sample_answers': len(rows), 'teacher_pairs': groups,
            'both_teacher_positive': sum(row['m1'] > 0 and row['m2'] > 0 for row in groups.values()), 'records': ref(out)}


def language_readout(model, tokenizer, directory, config, frozen_dev, check):
    from training.m695_language import build_language_cases

    directory.mkdir(parents=True)
    cases = build_language_cases(tokenizer, 'dev')
    if digest([asdict(case) for case in cases]) != frozen_dev['language_sha256']:
        raise ValueError('Drift language dev cases differ from the freeze')
    model.eval()
    anchor = evaluate_language(model, directory, check)
    rows = _language_rows(model, tokenizer, cases, config, check)
    out = directory / 'language-independent.jsonl'
    write_rows(out, rows)
    return {'archived': anchor, 'independent_dev': {**summarize_language(rows), 'records': ref(out)}}


def language_delta(before, after):
    return {panel: {key: after[panel][key] - before[panel][key] for key in ('macro_ce', 'narrative_ce')}
            for panel in ('archived', 'independent_dev')}


def optimizer_state_sha256(optimizer):
    """Pin all optimizer slots, including dormant moments and Adam counters."""
    state = optimizer.state_dict()
    out = hashlib.sha256(json.dumps(state['param_groups'], sort_keys=True).encode())
    for order, entries in sorted(state['state'].items()):
        out.update(str(order).encode() + b'\0')
        for key, value in sorted(entries.items()):
            value = value.detach().cpu().contiguous()
            out.update(json.dumps([key, str(value.dtype), list(value.shape)]).encode())
            out.update(memoryview(value.numpy().reshape(-1)))
    return out.hexdigest()


def rng_sha256():
    import torch

    return hashlib.sha256(torch.get_rng_state().numpy().tobytes() + b''.join(
        state.numpy().tobytes() for state in torch.cuda.get_rng_state_all())).hexdigest()


def _saturation(model, optimizer, batch, config, check, log):
    from training.m695_training import take_step

    cfg, params = config['training'], config['drift']
    consecutive = 0
    post_ce = _grounding_ce(model, batch)
    for index in range(1, params['lead_in_steps_max'] + 1):
        check()
        metrics = take_step(model, optimizer, batch, params['learning_rate'], cfg, 'A',
                            diagnostic=index in (1, 16, 32, 48))
        post_ce = _grounding_ce(model, batch)
        consecutive = consecutive + 1 if post_ce <= params['saturation_ce'] else 0
        log.write(json.dumps({'lead_in_step': index, **metrics, 'post_update_grounding_ce': post_ce,
                              'consecutive_below_ce_threshold': consecutive}, allow_nan=False) + '\n')
        log.flush()
        if consecutive >= params['saturation_consecutive']:
            return {'attained': True, 'steps': index, 'last_grounding_ce': post_ce, 'consecutive': consecutive}
    return {'attained': False, 'steps': params['lead_in_steps_max'], 'last_grounding_ce': post_ce,
            'consecutive': consecutive}


def _clone(label, directory, shared, tokenizer, cases, batch, replay_batches, plan, config, frozen_dev, check):
    from training.m695_training import take_step

    cfg, params = config['training'], config['drift']
    replay_on = label == 'replay_on'
    weights = {key: value if replay_on else 0.0 for key, value in cfg['diverse_weights'].items()}
    arm = {**cfg, 'diverse_weights': weights}
    directory.mkdir()
    model, metadata = load_candidate(checked_ref(shared))
    optimizer = make_optimizer(model, cfg, params['learning_rate'])
    restore_optimizer(checked_ref(shared), optimizer)
    initial = {'model': metadata['model_tensor_sha256'], 'optimizer': optimizer_state_sha256(optimizer),
               'rng': rng_sha256()}
    starting = {name: value.detach().clone() for name, value in model.named_parameters()}
    before = float(global_norm(starting.values()))
    start_blocks = block_stats(model, optimizer, starting)
    journal = directory / 'metrics.jsonl'
    with journal.open('x', encoding='utf-8') as log:
        for hp_step, (replay, replay_ids) in enumerate(zip(replay_batches, plan['ids'], strict=True), 1):
            check()
            metrics = take_step(model, optimizer, batch, params['learning_rate'], arm, 'B', replay=replay, diagnostic=True)
            distance = float(global_norm(value.detach() - starting[name] for name, value in model.named_parameters()))
            log.write(json.dumps({'update': hp_step, **metrics, 'from_shared_weights_l2': distance,
                                  'relative_to_shared_weights': distance / before, 'replay_ids': replay_ids,
                                  'language_packet_sha256': plan['packet_sha256'][hp_step - 1]}, allow_nan=False) + '\n')
            log.flush()
    grounding = _grounding_readout(model, tokenizer, cases, crossed_pairs(cases), config, check, batch,
                                    directory / 'grounding.json')
    language = language_readout(model, tokenizer, directory / 'dev-language', config, frozen_dev, check)
    blocks = block_stats(model, optimizer, starting)
    last = save(directory / 'endpoint.pt', model,
                {'step': metadata['step'] + params['steps'], 'source': config['source'], 'probe': label,
                 'shared': shared, 'freeze': metadata['freeze']}, optimizer)
    backends = model.execution_backends()
    if backends.count('fla') != 12 or backends.count('pytorch_sdpa') != 4 or model.bridge_reader is not None:
        raise ValueError('Replay drift left qualified Core dispatch')
    return {'endpoint': last, 'initial_fingerprints': initial, 'replay_weights': weights, 'metrics': ref(journal),
            'language': language, 'grounding': grounding, 'shared_parameter_l2': before,
            'endpoint_delta_l2': distance, 'relative_endpoint_delta_l2': distance / before,
            'start_optimizer_blocks': start_blocks, 'end_optimizer_blocks': blocks,
            'observed_backends': backends}


def run(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m695_protocol import fresh_path, load_freeze
    from training.m695_training import batch_sha, language_batch

    config, frozen = load_freeze(args.freeze)
    cfg = config['training']
    params = config['drift']
    freeze_pin = ref(args.freeze)
    frozen_dev = frozen['suites']['dev']
    receipt_pin = ref(args.b_receipt)
    receipt = read(checked_ref(receipt_pin))
    if (receipt['status'] != 'PASS' or receipt['arm'] != 'B' or receipt['seed'] != cfg['seed']
            or receipt['steps'] != cfg['updates'] or receipt['freeze'] != freeze_pin):
        raise ValueError('Drift must start from the completed primary M6.9.5 B checkpoint')
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cases, batch, exposed = source_packet(config, tokenizer, receipt)
    packets, plan = replay_complement(config, receipt['seed'])
    if digest(plan['prior_B']) != digest(frozen['replay_audits'][str(receipt['seed'])]):
        raise ValueError('Primary B replay audit differs from the protocol freeze')
    verify_primary_assignment(checked_ref(receipt['generator']), plan['prior_B'], cfg['updates'])
    replay_batches = tuple(language_batch(tokenizer, packet) for packet in packets)
    plan['packet_sha256'] = [batch_sha(replay) for replay in replay_batches]
    runtime, cache = _runtime(), checked_cache(config)
    _configure_cuda(receipt['seed'])
    output = fresh_path(args.output)
    output.mkdir(parents=True)
    monitor, started = _monitor(cfg), monotonic()
    result = {'kind': 'alice.m695.optimizer-drift.v1', 'status': 'FAIL', 'historical_m652_gate': 'FAIL',
              'freeze': freeze_pin, 'code': ref(Path(__file__)), 'source_B_receipt': receipt_pin,
              'source_B': receipt['endpoint'], 'frozen_config': params, 'grounding_rows_sha256': suite_sha256(cases),
              'cache_before': cache, 'runtime': runtime, 'geometry': list(GEOMETRY), 'exposed_grounding': exposed,
              'probe_replay': plan, 'probe_scope': 'single exposed grounding packet and independent dev only'}

    def check():
        state = monitor.snapshot()
        if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic() - started > cfg['wall_budget_s']:
            raise RuntimeError('Drift exceeded its resource bound')

    try:
        _start_monitor(monitor, cfg)
        source = checked_ref(result['source_B'])
        model, original = load_candidate(source)
        if (original['step'] != cfg['updates'] or original['arm'] != 'B' or original['seed'] != receipt['seed']
                or original['freeze'] != freeze_pin or original['source'] != config['source']):
            raise ValueError('B checkpoint metadata differs from its frozen endpoint receipt')
        optimizer = make_optimizer(model, cfg, params['learning_rate'])
        restore_optimizer(source, optimizer)
        source_ce = _grounding_ce(model, batch)
        saturation_path = output / 'saturation.jsonl'
        with saturation_path.open('x', encoding='utf-8') as log:
            saturation = _saturation(model, optimizer, batch, config, check, log)
        result['saturation'] = {'source_grounding_ce': source_ce, **saturation, 'metrics': ref(saturation_path)}
        if not saturation['attained']:
            result['status'] = 'BLOCKED_UNSATURATED'
            return
        shared = save(output / 'shared.pt', model,
                      {'step': original['step'] + saturation['steps'], 'source': config['source'],
                       'probe': 'shared_saturation', 'source_B': result['source_B'], 'freeze': freeze_pin}, optimizer)
        result['shared_checkpoint'] = shared
        result['shared_grounding'] = _grounding_readout(model, tokenizer, cases, crossed_pairs(cases), config, check,
                                                        batch, output / 'shared-grounding.json')
        result['shared_language'] = language_readout(model, tokenizer, output / 'shared-dev-language', config,
                                                      frozen_dev, check)
        del model, optimizer
        torch.cuda.empty_cache()
        clones = {}
        for label in ('replay_off', 'replay_on'):
            clones[label] = _clone(label, output / label, shared, tokenizer, cases, batch, replay_batches, plan,
                                   config, frozen_dev, check)
            torch.cuda.empty_cache()
        left, right = clones['replay_off'], clones['replay_on']
        if left['initial_fingerprints'] != right['initial_fingerprints']:
            raise ValueError('The contrast did not start from identical model, moments and RNG')
        result['clones'] = clones
        result['language_delta_from_shared'] = {label: language_delta(result['shared_language'], arm['language'])
                                                 for label, arm in clones.items()}
        result['causal_contrast'] = {'language_ce_on_minus_off': language_delta(left['language'], right['language']),
                                     'parameter_delta_on_over_off': right['endpoint_delta_l2'] / left['endpoint_delta_l2']
                                     if left['endpoint_delta_l2'] else None,
                                     'relative_parameter_delta': {k: arm['relative_endpoint_delta_l2']
                                                                  for k, arm in clones.items()},
                                     'scope': 'Fixed equal starting Core, AdamW, RNG, grounding and replay inputs. '
                                              'Conclusions are conditional on this single starting state and budget.'}
        result['status'] = 'PASS'
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(resources=monitor.stop(), cache_after=checked_cache(config), wall_s=monotonic() - started)
        write_new(output / 'result.json', result)
    print(json.dumps({'status': result['status'], 'saturation': result['saturation'],
                      'causal_contrast': result['causal_contrast']}, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('freeze', 'b-receipt', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
