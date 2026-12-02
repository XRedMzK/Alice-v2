"""Bounded single-to-dual paired-CE learnability gate, without replay."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.m68_evaluation import ref, write_new
from training.m691_protocol import ROOT, cache_manifest, checked_ref, read
from training.m691_training import (GEOMETRY, M69_CHECKPOINT, M69_TENSORS, _configure_cuda,
                                    _m69_source, _monitor, _runtime, _same_cache, _start_monitor)
from training.m693_protocol import CONFIG, EXPERIMENTS, check_archived_cache, load_freeze


SOURCE_FREEZE = ROOT / 'experiments/m6_9_2/freeze-v1.json'
CHECKPOINT_KIND = 'alice.m693.overfit-checkpoint.v1'
PARAMETERS = 137942672
READOUT_INTERVAL = 32
SINGLE_STEPS = 64
INITIAL_MAX = 256
THRESHOLD = 15


def _groups(cases):
    groups = defaultdict(list)
    for case in cases:
        groups[case.group_id].append(case)
    if len(groups) != 16 or any(len(pair) != 2 for pair in groups.values()):
        raise ValueError('Expected sixteen fixed groups with two independent rows each')
    for pair in groups.values():
        a, b = pair
        if a.language not in ('ru', 'en') or a.language != b.language or a.query_key == b.query_key or a.value == b.value:
            raise ValueError('Expected two distinct queried values and keys per group')
    if sum(pair[0].language == 'ru' for pair in groups.values()) != 8:
        raise ValueError('The fixed learnability packet must balance RU and EN')
    return groups


def _make_packets(cases, tokenizer, steps, seed):
    from training.m68_data import encode_document
    from training.m69_training import _batch

    groups = _groups(cases)
    documents = {}
    for group, pair in groups.items():
        docs = [encode_document(tokenizer, case.messages) for case in pair]
        for doc in docs:
            offset = doc['prompt_tokens'] - 1
            if (offset < 0 or (doc['labels'][:offset] != -100).any()
                    or int(doc['labels'][-1]) != tokenizer.eos_token_id):
                raise ValueError('Prompt/answer labels fail the independent-row contract')
        documents[group] = [(case.case_id, doc['input_ids'], doc['labels']) for case, doc in zip(pair, docs, strict=True)]
    per_language = [[group for group, pair in groups.items() if pair[0].language == lang] for lang in ('ru', 'en')]
    rng = random.Random(seed)
    packets = []
    for start in range(0, steps, 2):
        for partition in per_language:
            rng.shuffle(partition)
        for part in range(min(2, steps - start)):
            group_ids = tuple(group for partition in per_language for group in partition[part * 4:(part + 1) * 4])
            arrays = _batch([row for group in group_ids for row in documents[group]], GEOMETRY[1], tokenizer.pad_token_id)
            if arrays[0].shape != GEOMETRY:
                raise ValueError('Overfit batch differs from the qualified BF16 chunk geometry')
            packets.append((*arrays, group_ids))
    return packets


def _teacher_candidates(model, tokenizer, groups, check):
    import torch
    from scripts.m692_evaluate import teacher_document
    from training.m68_inference import full_prefix

    device = next(model.parameters()).device
    requests = [(case.case_id, kind, *teacher_document(tokenizer, case, value))
                for group in groups.values() for case, other in (group, group[::-1])
                for kind, value in (('correct', case.value), ('wrong', other.value))]
    results = defaultdict(dict)
    for start in range(0, len(requests), GEOMETRY[0]):
        batch = requests[start:start + GEOMETRY[0]]
        inputs = torch.zeros(GEOMETRY, dtype=torch.long, device=device)
        for row, (_, _, doc, _, _) in enumerate(batch):
            size = len(doc['input_ids'])
            if size > GEOMETRY[1]:
                raise ValueError('Teacher sequence exceeds the qualified context')
            inputs[row, :size] = torch.as_tensor(doc['input_ids'], device=device, dtype=torch.long)
        check()
        logits = full_prefix(model, inputs)
        for row, (case_id, kind, doc, offset, size) in enumerate(batch):
            positions = [*range(offset, offset + size), len(doc['labels']) - 1]
            targets = torch.as_tensor(doc['labels'][positions], device=device, dtype=torch.long)
            token_logp = logits[row, positions].float().log_softmax(-1).gather(-1, targets[:, None]).flatten()
            if not bool(torch.isfinite(token_logp).all()):
                raise FloatingPointError('Nonfinite teacher likelihood')
            results[case_id][kind] = {'mean_logp': float(token_logp[:-1].mean()),
                                      'total_logp': float(token_logp[:-1].sum()), 'eos_logp': float(token_logp[-1])}
        del logits
    return results


def evaluate_training(model, tokenizer, cases, level, check, *, max_new_tokens=16):
    """Independent free answers and crossed candidate likelihoods per paired group."""
    from scripts.m691_evaluate import decode_batch
    from training.m52_generation import ByteLevelCodec
    from training.m68_data import encode_document
    from training.m68_inference import full_prefix
    from training.m69_grounding import _words, score_answer

    groups = _groups(cases)
    codec = ByteLevelCodec(tokenizer.path)
    device = next(model.parameters()).device
    original_mode = model.training
    model.eval()
    try:
        teacher = _teacher_candidates(model, tokenizer, groups, check)
        rows = defaultdict(list)
        for start in range(0, len(cases), GEOMETRY[0]):
            batch = cases[start:start + GEOMETRY[0]]
            docs = [encode_document(tokenizer, case.messages) for case in batch]
            prefixes = [doc['input_ids'][:doc['prompt_tokens']].tolist() for doc in docs]
            predictions = decode_batch(lambda ids: full_prefix(model, ids), prefixes, device=device,
                                       batch_size=GEOMETRY[0], length=GEOMETRY[1], limit=max_new_tokens, check=check)
            for case, (ids, reason) in zip(batch, predictions, strict=True):
                generated = codec.literal_bytes(ids).decode('utf-8', errors='replace')
                scores = teacher[case.case_id]
                rows[case.group_id].append({'case_id': case.case_id, 'language': case.language,
                                            'query_key': case.query_key, 'key_slot': case.key_slot,
                                            'expected': case.answer, 'value': case.value, 'generated': generated,
                                            'ids': ids, 'stop': reason, 'score': score_answer(case, generated),
                                            'teacher': scores,
                                            'margin': scores['correct']['mean_logp'] - scores['wrong']['mean_logp']})
    finally:
        model.train(original_mode)

    pairs = {}
    for group, values in rows.items():
        a, b = values
        pairs[group] = {'both_full': all(row['score']['full_answer_correct'] for row in values),
                        'correct_change': all(row['score']['value_correct'] for row in values),
                        'same_answer': _words(a['generated']) == _words(b['generated']),
                        'both_teacher_positive': all(row['margin'] > 0 for row in values), 'rows': values}
    overall = {'level': level, 'groups': len(pairs), 'answers': len(cases),
               'both_full': sum(pair['both_full'] for pair in pairs.values()),
               'correct_change': sum(pair['correct_change'] for pair in pairs.values()),
               'same_answer': sum(pair['same_answer'] for pair in pairs.values()),
               'both_teacher_positive': sum(pair['both_teacher_positive'] for pair in pairs.values()),
               'full_answers': sum(row['score']['full_answer_correct'] for pair in rows.values() for row in pair),
               'wrong_neighbor': sum(row['score']['wrong_key_value'] for pair in rows.values() for row in pair),
               'eos': sum(row['stop'] == 'eos' for pair in rows.values() for row in pair)}
    overall['per_language'] = {
        lang: {'groups': sum(v['rows'][0]['language'] == lang for v in pairs.values()),
               'both_full': sum(v['rows'][0]['language'] == lang and v['both_full'] for v in pairs.values())}
        for lang in ('ru', 'en')}
    return {**overall, 'pairs': pairs}


def _gate(sequence):
    return len(sequence) >= 2 and all(row['both_full'] >= THRESHOLD and row['correct_change'] >= THRESHOLD
                                      and row['same_answer'] <= 16 - THRESHOLD for row in sequence[-2:])


def _extension_reason(sequence):
    if len(sequence) < 3:
        return None
    baseline, final = sequence[0], sequence[-1]
    if final['both_full'] - baseline['both_full'] >= 2:
        return 'At least two additional fully correct free-generation pairs'
    if (final['both_teacher_positive'] - baseline['both_teacher_positive'] >= 4
            and final['both_teacher_positive'] >= 8):
        return 'At least four additional two-sided teacher preferences and eight such groups overall'
    return None


def _save(model, optimizer, output, name, step, level, plan):
    from training.checkpoint import save_checkpoint
    from training.m43_task import cpu_tree
    from training.m51_engine import tensor_hash

    path = output / name
    if path.exists():
        raise FileExistsError(path)
    state = {'checkpoint_kind': CHECKPOINT_KIND, 'model': cpu_tree(model.state_dict()),
             'model_tensor_sha256': tensor_hash(model), 'source': M69_CHECKPOINT,
             'level': level, 'step': step, 'plan': plan}
    if optimizer is not None:
        import torch

        state['optimizer'] = cpu_tree(optimizer.state_dict())
        state['torch_rng'] = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all()}
    save_checkpoint(path, state)
    identity = ref(path)
    write_new(path.with_suffix('.json'), {'checkpoint': identity, 'model_tensor_sha256': state['model_tensor_sha256'],
                                         'source': M69_CHECKPOINT, 'level': level, 'step': step, 'plan': plan})
    return identity


def load_candidate(path, device='cuda:0'):
    """Verified strict reload of a saved M6.9.3 W_core checkpoint."""
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model

    path = Path(path).absolute()
    if path.resolve() != path or not path.is_relative_to(EXPERIMENTS):
        raise ValueError('Expected an explicitly owned M6.9.3 checkpoint')
    metadata = read(path.with_suffix('.json'))
    if metadata['checkpoint'] != ref(path) or metadata['source'] != M69_CHECKPOINT:
        raise ValueError('Checkpoint identity does not match its receipt')
    checked_ref(metadata['plan'])
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if saved['checkpoint_kind'] != CHECKPOINT_KIND or any(saved[key] != metadata[key] for key in (
            'model_tensor_sha256', 'source', 'level', 'step', 'plan')):
        raise ValueError('Checkpoint payload does not match its receipt')
    model = build_model('A', {})
    model.load_state_dict(saved['model'], strict=True)
    model.set_bridge_reader(None)
    if tensor_hash(model) != metadata['model_tensor_sha256']:
        raise ValueError('Strictly loaded W_core tensor digest differs')
    return model.to(device), metadata


def passed_endpoint(gate_path):
    """Expose only the L2 endpoint justified by the locked successes and strict reload."""
    result = read(gate_path)
    dual = [row for row in result['readouts'] if row['level'] == 2 and 'checkpoint' in row]
    if (result['execution_status'] != 'PASS' or result['status'] != 'PASS'
            or result['stops'] != {'L1': 'PASS', 'L2': 'PASS'} or not _gate(dual)
            or result['confirmed_steps'] != [row['step'] for row in dual[-2:]]
            or result['endpoint'] != dual[-1]['checkpoint']):
        raise ValueError('Level 2 has not passed two consecutive checkpointed observations')
    repeated = read(checked_ref(result['reload']))
    if (repeated['status'] != 'PASS' or repeated['checkpoint'] != result['endpoint']
            or repeated['metrics'] != read(checked_ref(dual[-1]['assessment']))):
        raise ValueError('The strict reload did not reproduce the terminal assessment')
    checked_ref(result['endpoint'])
    return result['endpoint']


def _journal_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    stream.flush()


def run(output, *, lr, seed, maximum, freeze_path):
    import torch
    from torch.nn import functional as F
    from alice.native.tokenizer import NativeTokenizer
    from training.m51_engine import tensor_hash
    from training.m69_grounding import suite_sha256
    from training.m693_data import build_cases
    from training.native_task import adamw_groups

    config, data_freeze = load_freeze(freeze_path)
    cfg = config['training']
    if ((cfg['batch_size'], cfg['sequence_length']) != GEOMETRY or cfg['seed'] != seed
            or cfg['level1_updates'] != SINGLE_STEPS or cfg['initial_budget'] != INITIAL_MAX
            or cfg['evaluation_interval'] != READOUT_INTERVAL or cfg['min_pairs'] != THRESHOLD):
        raise ValueError('The training schedule differs from the frozen config')
    frozen = read(SOURCE_FREEZE)
    if frozen['sources']['m69'] != M69_CHECKPOINT or frozen['historical_m652_gate'] != 'FAIL':
        raise ValueError('Expected original M6.9 checkpoint and open mixed-dispatch gate')
    diagnosis = read(checked_ref(frozen['diagnosis']))
    if (diagnosis['status'] != 'PASS' or diagnosis['checkpoint_refs']['m69'] != M69_CHECKPOINT
            or diagnosis['geometry'] != list(GEOMETRY) or not diagnosis['pinned_autotune_records_unchanged']):
        raise ValueError('Previous B16 BF16 chunk qualification must be available')
    tokenizer = NativeTokenizer(checked_ref(frozen['sources']['tokenizer']))
    datasets = {level: build_cases('train', level, tokenizer) for level in (1, 2)}
    schedules = {level: _make_packets(cases, steps=(SINGLE_STEPS if level == 1 else maximum - SINGLE_STEPS),
                                     tokenizer=tokenizer, seed=seed + level) for level, cases in datasets.items()}
    case_hashes = {str(level): suite_sha256(cases) for level, cases in datasets.items()}
    for level, digest in case_hashes.items():
        if data_freeze['suites'][f'train_{level}']['sha256'] != digest:
            raise ValueError('The training case list differs from the data freeze')
    cache_dir = Path(os.environ['TRITON_CACHE_DIR']).absolute()
    if cache_dir.resolve() != cache_dir or not cache_dir.is_relative_to(ROOT / '.scratch'):
        raise ValueError('Use a separate exact archive copy under .scratch')
    before = cache_manifest(cache_dir)
    if before != frozen['training_autotune']:
        raise ValueError('Working cache differs from the previously qualified 34-entry archive')
    check_archived_cache(config)
    runtime = _runtime()
    plan = {'kind': 'alice.m693.overfit-plan.v1', 'source': M69_CHECKPOINT, 'tokenizer': frozen['sources']['tokenizer'],
            'qualification': frozen['diagnosis'], 'geometry': list(GEOMETRY), 'historical_m652_gate': 'FAIL',
            'code': ref(Path(__file__)), 'protocol': ref(CONFIG), 'data_freeze': ref(freeze_path), 'case_sha256': case_hashes,
            'optimizer': {'name': 'AdamW', 'lr': lr, 'warmup_updates': 8, 'seed': seed, 'weight_decay': 0.1,
                          'betas': [0.9, 0.999], 'eps': 1e-8, 'clip_norm': 1.0, 'foreach': False},
            'initial_max': INITIAL_MAX, 'absolute_max': maximum, 'single_steps': SINGLE_STEPS,
            'readout_interval': READOUT_INTERVAL, 'required_pairs': THRESHOLD, 'runtime': runtime,
            'archived_cache': before['sha256'], 'replay': False, 'ranking': False,
            'case_ids': {str(level): {group: [case.case_id for case in pair] for group, pair in _groups(cases).items()}
                         for level, cases in datasets.items()},
            'schedule': {str(level): [{'groups': list(group_ids), 'targets': int((labels != -100).sum()),
                                       'packet_sha256': hashlib.sha256(ids.tobytes() + labels.tobytes()).hexdigest()}
                                      for ids, labels, group_ids in schedule] for level, schedule in schedules.items()}}
    output.mkdir(parents=True)
    write_new(output / 'plan.json', plan)
    plan_ref = ref(output / 'plan.json')
    resource = {'max_vram_gib': 28, 'minimum_free_vram_gib': 8, 'allocator_cap_gib': 24}
    _configure_cuda(seed)
    monitor = _monitor(resource)
    start = monotonic()
    result = {'kind': 'alice.m693.overfit-result.v1', 'status': 'FAIL', 'execution_status': 'FAIL',
              'plan': plan_ref, 'source': M69_CHECKPOINT, 'historical_m652_gate': 'FAIL', 'steps': 0,
              'supervised_targets': 0, 'CUDA_optimizer_s': 0.0, 'readouts': [], 'stops': {}}

    def check():
        stats = monitor.snapshot()
        if (monotonic() - start > 780 or stats['memory_limit_exceeded'] or stats['telemetry_status'] != 'nvml'):
            raise RuntimeError('Overfit run exceeded its time, memory or telemetry bound')

    def readout(model, level, step, *, save=True):
        outcome = evaluate_training(model, tokenizer, datasets[level], level, check)
        record = {key: value for key, value in outcome.items() if key != 'pairs'}
        stamp = f'L{level}-step-{step:04d}'
        file = output / f'{stamp}-assessment.json'
        write_new(file, outcome)
        record.update(step=step, assessment=ref(file))
        if save:
            record['checkpoint'] = _save(model, None, output, f'{stamp}.pt', step, level, plan_ref)
        result['readouts'].append(record)
        write_new(output / f'{stamp}-receipt.json', record)
        print(json.dumps({key: value for key, value in record.items() if key != 'assessment'}), flush=True)
        return record

    try:
        _start_monitor(monitor, resource)
        model, origin = _m69_source('cuda:0')
        model.train()
        layers = (layer.mixer.layer for kind, layer in zip(model.config.layer_types, model.layers, strict=True)
                  if kind == 'kda')
        if (sum(p.numel() for p in model.parameters() if p.requires_grad) != PARAMETERS
                or model.bridge_reader is not None or any(not layer.training or layer.mode != 'chunk' for layer in layers)):
            raise ValueError('Paired CE must train all Core parameters')
        groups, _ = adamw_groups(model, 0.1)
        opt = torch.optim.AdamW(groups, lr=lr, foreach=False)
        result['origin'] = origin
        result['trainable_parameters'] = PARAMETERS
        result['initial'] = {str(level): readout(model, level, 0, save=False) for level in (1, 2)}
        with (output / 'metrics.jsonl').open('x') as stream:
            for level, schedule in schedules.items():
                checkpoints = []
                if level == 2:
                    checkpoints.append(readout(model, 2, SINGLE_STEPS, save=False))
                for local_step, (ids, labels, group_ids) in enumerate(schedule, 1):
                    check()
                    step = result['steps'] + 1
                    rate = lr * min(step / 8, 1.0)
                    opt.zero_grad(set_to_none=True)
                    for group in opt.param_groups:
                        group['lr'] = rate
                    dev_ids = torch.as_tensor(ids, device='cuda:0')
                    dev_labels = torch.as_tensor(labels, device='cuda:0')
                    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    begin.record()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        output_logits = model(dev_ids)
                    mask = dev_labels != -100
                    loss = F.cross_entropy(output_logits[mask].float(), dev_labels[mask])
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite overfit CE')
                    loss.backward()
                    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
                    opt.step()
                    end.record()
                    end.synchronize()
                    result['steps'] = step
                    targets = int((labels != -100).sum())
                    result['supervised_targets'] += targets
                    seconds = begin.elapsed_time(end) / 1000
                    result['CUDA_optimizer_s'] += seconds
                    _journal_row(stream, {'step': step, 'level': level, 'level_step': local_step, 'train_CE': float(loss),
                                          'gradient_norm': norm, 'lr': rate, 'groups': list(group_ids),
                                          'targets': targets, 'CUDA_step_s': seconds})
                    del output_logits, loss
                    if local_step % READOUT_INTERVAL:
                        continue
                    current = readout(model, level, step)
                    checkpoints.append(current)
                    if level == 2 and _gate(checkpoints[1:]):
                        candidate = ROOT / current['checkpoint']['path']
                        reloaded, pin = load_candidate(candidate)
                        repeated = evaluate_training(reloaded, tokenizer, datasets[2], 2, check)
                        prior = read(ROOT / current['assessment']['path'])
                        if repeated != prior:
                            raise AssertionError('The strictly reloaded checkpoint must reproduce pair scoring and generation')
                        write_new(output / 'reload-check.json', {'status': 'PASS', **pin, 'metrics': repeated})
                        result.update(status='PASS', endpoint=current['checkpoint'],
                                      confirmed_steps=[row['step'] for row in checkpoints[-2:]],
                                      reload=ref(output / 'reload-check.json'))
                        del reloaded
                        break
                    if level == 2 and step == INITIAL_MAX and maximum > INITIAL_MAX:
                        reason = _extension_reason(checkpoints)
                        write_new(output / 'extension.json', {'admitted': reason is not None, 'reason': reason,
                                                             'step': step, 'observations': checkpoints})
                        result['extension'] = ref(output / 'extension.json')
                        if reason is None:
                            break
                        print(f'Extending within the diagnostic ceiling. {reason}', flush=True)
                if level == 1:
                    last = checkpoints[-1]
                    single_pass = last['both_full'] >= THRESHOLD and last['correct_change'] >= THRESHOLD and last['same_answer'] <= 16 - THRESHOLD
                    result['stops']['L1'] = 'PASS' if single_pass else 'FAIL'
                    result['transition'] = _save(model, opt, output, 'transition.pt', result['steps'], 1, plan_ref)
                    if not single_pass:
                        result['stops']['L2'] = 'BLOCKED'
                        break
                else:
                    result['stops']['L2'] = result['status']
                    if result['status'] != 'PASS':
                        result['endpoint'] = checkpoints[-1]['checkpoint']
        result['execution_status'] = 'PASS'
        if result['steps'] and tensor_hash(model) == M69_TENSORS:
            raise AssertionError('Optimizer executed but Core tensor digest is identical to source')
    finally:
        snapshot = monitor.stop()
        after = cache_manifest(cache_dir)
        _same_cache(before, after)
        result.update(wall_s=monotonic() - start, resources=snapshot, cache_before=before['sha256'],
                      cache_after=after['sha256'], archived_cache_equal=before == after)
        write_new(output / 'result.json', result)
    print(json.dumps({key: result.get(key) for key in ('status', 'execution_status', 'steps', 'stops', 'endpoint',
                                                      'confirmed_steps', 'wall_s', 'CUDA_optimizer_s')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=69311)
    parser.add_argument('--max-updates', type=int, default=INITIAL_MAX)
    parser.add_argument('--freeze', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    if (output.resolve() != output or not output.is_relative_to(EXPERIMENTS) or output.exists()
            or not math.isfinite(args.lr) or not 1e-5 <= args.lr <= 1e-4
            or not INITIAL_MAX <= args.max_updates <= 768 or args.max_updates % READOUT_INTERVAL):
        parser.error('Choose a fresh local run, LR 1e-5 to 1e-4, and a 32-step multiple from 256 to 768')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(output, lr=args.lr, seed=args.seed, maximum=args.max_updates, freeze_path=args.freeze)
