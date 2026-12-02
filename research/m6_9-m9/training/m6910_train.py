"""Experiment-only frozen Core feature capture and position-supervised heads."""

from contextlib import ExitStack
from dataclasses import asdict
import re
from time import monotonic

import torch

from scripts.m6910_evaluate import score_case, summarize
from training.checkpoint import save_checkpoint
from training.m51_engine import tensor_hash
from training.m52_generation import ByteLevelCodec
from training.m68_evaluation import ref, write_new
from training.m68_inference import full_prefix
from training.m6910_copy import (ByteAlignmentError, Output, PointerHead, PreparedCopy, decode_pointer, pointer_loss,
                                  pointer_scores, prepare_prompt, render_prompt, span_tensors, supervision)
from training.m691_protocol import checked_ref


HEAD_KIND = 'alice.m6910.pointer.v1'


def prompt_ids(raw, tokenizer):
    return (tokenizer.bos_token_id, *tokenizer.encode_user_text(render_prompt(raw)))


def synchronize():
    torch.cuda.synchronize()


def timed(function):
    synchronize()
    start = monotonic()
    result = function()
    synchronize()
    return result, monotonic()-start


def cuda_clock(function):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    result = function()
    end.record()
    end.synchronize()
    return result, begin.elapsed_time(end)/1000


class FrozenFeatures:
    """Read-only hooks that disappear after the intact qualified forward."""

    def __init__(self, model, config):
        if model.training or model.bridge_reader is not None or any(p.requires_grad for p in model.parameters()):
            raise ValueError('Feature capture requires a frozen Core with Bridge disabled')
        if model.config.layer_types[7] != 'gqa':
            raise ValueError('Expected the historical GQA layer 7 at the zero-based site')
        self.model = model
        self.device = next(model.parameters()).device
        self.settings = config['evaluation']
        self.sites = {'gqa7': model.layers[7].mixer, 'final': model.norm, 'embedding': model.embed_tokens}

    def prefix_batch(self, ids, pad):
        width = self.settings['sequence_length']
        batch = self.settings['batch_size']
        if not 0 < len(ids) <= batch or any(not 0 < len(row) <= width for row in ids):
            raise ValueError('Raw prefix lies outside the fixed B16×T256 budget')
        padded = [list(row) + [pad]*(width-len(row)) for row in ids]
        return torch.as_tensor(padded + [[pad]*width]*(batch-len(ids)), device=self.device, dtype=torch.long)

    def pooled(self, prepared, pad, layers):
        ids = self.prefix_batch([row.ids for row in prepared], pad)
        captured = {}
        def store(name):
            def hook(_module, _arguments, value):
                captured[name] = value.detach()[:len(prepared)]
            return hook
        with ExitStack() as hooks:
            for layer in layers:
                handle = self.sites[layer].register_forward_hook(store(layer))
                hooks.callback(handle.remove)
            _, forward = cuda_clock(lambda: full_prefix(self.model, ids, logits_to_keep=1))
        if set(captured) != set(layers):
            raise RuntimeError('Did not capture every preregistered feature site')
        result, pooling = timed(lambda: {layer: span_tensors(captured[layer], prepared) for layer in layers})
        return result, forward, pooling

    def regression_logits(self, prompts, pad):
        ids = self.prefix_batch(prompts, pad)
        logits = full_prefix(self.model, ids, logits_to_keep=0)
        rows = torch.arange(len(prompts), device=self.device)
        positions = torch.as_tensor([len(row)-1 for row in prompts], device=self.device)
        result = logits[rows, positions].float().cpu()
        del logits
        return result


def prepare_cases(cases, tokenizer, config):
    allowed = config['evaluation']
    codec = ByteLevelCodec(tokenizer.path)
    prepared, invalid = [], []
    start = monotonic()
    for row in cases:
        raw = row['prompt']
        try:
            value = prepare_prompt(raw, tokenizer, codec, max_span_words=allowed['max_span_words'],
                                   max_span_bytes=allowed['max_span_bytes'])
            error = False
        except ByteAlignmentError:
            ids = prompt_ids(raw, tokenizer)
            value = PreparedCopy(raw, render_prompt(raw), ids, (), len(ids)-1, raw.encode('utf-8'))
            error = True
        if len(value.ids) + allowed['max_new_tokens'] > allowed['sequence_length']:
            raise ValueError(f'Input exceeds qualified context geometry: {row["case_id"]}')
        prepared.append(value)
        invalid.append(error)
    return prepared, invalid, monotonic()-start


def infer(prepared, invalid, scores, config, margin):
    return [render_noncopy(row.raw, asdict(Output('unsupported') if failed else decode_pointer(
            row, score, absence_margin=margin)), config)
            for row, failed, score in zip(prepared, invalid, scores, strict=True)]


def decisions(cases, prepared, invalid, scores, config, margin, *, predictions=None):
    if predictions is None:
        predictions = infer(prepared, invalid, scores, config, margin)
    output = []
    for case, raw, failed, logits, prediction in zip(cases, prepared, invalid, scores, predictions, strict=True):
        observation = {**prediction, 'alignment_error': failed}
        if case['status'] == 'value':
            correct = set(supervision(raw, 'value', case['spans'])) if not failed else set()
            observation.update(candidate_present=bool(correct), rank_correct=bool(correct) and (
                max(range(len(raw.candidates)), key=logits.__getitem__) in correct))
        observation['candidates'] = len(raw.candidates)
        output.append(score_case(case, observation, config))
    return output


def render_noncopy(raw, output, config):
    if output['status'] == 'value':
        return output
    line = next((line for line in reversed(raw.splitlines()) if line.strip()), raw)
    cyrillic = len(re.findall(r'[А-Яа-яЁё]', line))
    latin = len(re.findall(r'[A-Za-z]', line))
    lang = 'ru' if cyrillic > latin else 'en'
    return {**output, 'text': config['outputs'][lang][output['status']][0]}


def _layers(engine, config, modes):
    dims, width = engine.model.config.hidden_size, config['training']['projection']
    return torch.nn.ModuleDict({name: PointerHead(dims, width).to(engine.device) for name in modes})


def _optimizer(heads, config):
    training = config['training']
    return torch.optim.AdamW(heads.parameters(), lr=training['lr'], weight_decay=training['weight_decay'], foreach=False)


def update(heads, optimizer, pooled, targets, clip):
    def step():
        heads.train()
        optimizer.zero_grad(set_to_none=True)
        losses = {name: pointer_loss(head(*pooled[name]), targets) for name, head in heads.items()}
        sum(losses.values()).backward()
        for head in heads.values():
            torch.nn.utils.clip_grad_norm_(head.parameters(), clip, error_if_nonfinite=True)
        optimizer.step()
        return {name: float(loss.detach()) for name, loss in losses.items()}
    return cuda_clock(step)


def label_positions(cases, prepared, invalid):
    return [() if failed else supervision(row, case['status'], case['spans'])
            for row, case, failed in zip(prepared, cases, invalid, strict=True)]


def blocks(items, size):
    return (items[start:start+size] for start in range(0, len(items), size))


def overfit(engine, tokenizer, config, cases, prepared, invalid, seed, check):
    from training.m691_training import _configure_cuda

    plan = config['training']
    _configure_cuda(seed)
    heads = _layers(engine, config, plan['layers'])
    optimizer = _optimizer(heads, config)
    targets = label_positions(cases, prepared, invalid)
    if not all(targets):
        return {'status': 'FAIL_COVERAGE', 'steps': 0, 'unavailable': sum(not row for row in targets), 'layers': {}}
    cached = []
    for numbers in blocks(list(range(len(cases))), config['evaluation']['batch_size']):
        p = [prepared[i] for i in numbers]
        features, _, _ = engine.pooled(p, tokenizer.pad_token_id, tuple(heads))
        cached.append((p, features, [targets[i] for i in numbers]))
    for step in range(plan['overfit_updates']):
        check()
        _, features, labels = cached[step % len(cached)]
        update(heads, optimizer, features, labels, plan['clip_norm'])
    modes = {}
    heads.eval()
    with torch.no_grad():
        for name, head in heads.items():
            hits = total = 0
            for p, features, labels in cached:
                logits = head(*features[name]).detach().cpu()
                for row, scores, gold in zip(p, logits, labels, strict=True):
                    compact = pointer_scores(row, scores)
                    predicted = max(range(len(compact)), key=compact.__getitem__)
                    hits += predicted in {label % len(compact) for label in gold}
                    total += 1
            accuracy = hits/total
            modes[name] = {'status': 'PASS' if accuracy >= plan['overfit_accuracy_min'] else 'FAIL',
                           'correct_target_or_status': hits, 'total': total, 'accuracy': accuracy}
    return {'status': 'PASS' if any(row['status'] == 'PASS' for row in modes.values()) else 'FAIL',
            'steps': plan['overfit_updates'], 'layers': modes}


def all_scores(engine, tokenizer, config, prepared, heads, check):
    scores = {name: [] for name in heads}
    heads.eval()
    timing = {'core_forward_cuda_s': 0., 'span_pool_wall_s': 0., 'head_cuda_s': 0.}
    with torch.no_grad():
        for batch in blocks(prepared, config['evaluation']['batch_size']):
            check()
            posed, core, pooling = engine.pooled(batch, tokenizer.pad_token_id, tuple(heads))
            tensors, pointer = cuda_clock(lambda: {key: head(*posed[key]).detach() for key, head in heads.items()})
            for key, logits in tensors.items():
                scores[key].extend(pointer_scores(row, output) for row, output in zip(batch, logits.cpu(), strict=True))
            timing['core_forward_cuda_s'] += core
            timing['span_pool_wall_s'] += pooling
            timing['head_cuda_s'] += pointer
    return scores, timing


def calibrate(cases, prepared, invalid, scores, config):
    grid = config['evaluation']['absence_margins']
    results = []
    for index, margin in enumerate(grid):
        rows = decisions(cases, prepared, invalid, scores, config, margin)
        summary = summarize(rows, config, full=False)
        rank = (summary['gate_count'], summary['worst_required_stratum_exact'],
                summary['metrics']['exact']['value'], -abs(margin), -index)
        results.append((rank, margin, rows, summary))
    _, margin, chosen, _ = max(results, key=lambda row: row[0])
    return {'margin': margin, 'threshold_grid': [{'margin': item[1], 'gates_passed': item[3]['gate_count'],
            'exact': item[3]['metrics']['exact']['value'], 'worst_required_stratum_exact': item[3]['worst_required_stratum_exact']}
            for item in results], 'summary': summarize(chosen, config), 'raw': chosen}


def save_head(path, head, details):
    state = {key: val.detach().cpu() for key, val in head.state_dict().items()}
    metadata = {'kind': HEAD_KIND, **details, 'hidden_size': head.hidden_size, 'projection': head.projection,
                'trainable_parameters': sum(p.numel() for p in head.parameters()), 'tensor_sha256': tensor_hash(head)}
    if path.exists() or metadata['trainable_parameters'] >= 1_000_000:
        raise ValueError('Unexpected existing or oversized research head')
    save_checkpoint(path, {'metadata': metadata, 'head': state})
    return {**metadata, 'weights': ref(path)}


def reload_head(details, device):
    payload = torch.load(checked_ref(details['weights']), map_location='cpu', weights_only=True)
    if payload['metadata'] != {key: value for key, value in details.items() if key != 'weights'}:
        raise ValueError('Head checkpoint metadata mismatch')
    head = PointerHead(details['hidden_size'], details['projection'])
    head.load_state_dict(payload['head'], strict=True)
    if tensor_hash(head) != details['tensor_sha256']:
        raise ValueError('Head strict reload altered parameters')
    return head.to(device).eval()


def train_head(engine, tokenizer, config, training, training_prepared, training_invalid, dev, dev_prepared,
               dev_invalid, modes, seed, source, checkpoint, freeze, directory, check):
    import json
    import random
    from training.m691_training import _configure_cuda

    _configure_cuda(seed)
    plan = config['training']
    targets = label_positions(training, training_prepared, training_invalid)
    stream = list(range(len(training)))
    random.Random(seed).shuffle(stream)
    stream = stream[:plan['updates']*plan['batch_size']]
    if len(stream) != plan['updates']*plan['batch_size'] or len({training[i]['case_id'] for i in stream}) != len(stream):
        raise ValueError('Fresh training rows were exhausted or reused')
    heads = _layers(engine, config, modes)
    optimizer = _optimizer(heads, config)
    readouts, skipped = {}, 0
    totals = {'core_forward_cuda_s': 0., 'span_pool_wall_s': 0., 'head_step_cuda_s': 0.}
    start = monotonic()
    log_path = directory/'optimizer.jsonl'
    with log_path.open('x', encoding='utf-8') as log:
        for step, chunk in enumerate(blocks(stream, plan['batch_size']), 1):
            check()
            found = [i for i in chunk if targets[i]]
            if not found:
                raise ValueError('A fresh-stream update has no available supervised rows')
            skipped += len(chunk)-len(found)
            data = [training_prepared[i] for i in found]
            features, core, pool = engine.pooled(data, tokenizer.pad_token_id, tuple(heads))
            loss, head_time = update(heads, optimizer, features, [targets[i] for i in found], plan['clip_norm'])
            log.write(json.dumps({'step': step, 'loss': loss, 'case_ids': [training[i]['case_id'] for i in chunk],
                                  'missing_candidate_training': len(chunk)-len(found)}, allow_nan=False)+'\n')
            totals['core_forward_cuda_s'] += core
            totals['span_pool_wall_s'] += pool
            totals['head_step_cuda_s'] += head_time
            if step not in plan['readouts']:
                continue
            log.flush()
            mode_scores, timing = all_scores(engine, tokenizer, config, dev_prepared, heads, check)
            results = {}
            for name, head in heads.items():
                outcome = calibrate(dev, dev_prepared, dev_invalid, mode_scores[name], config)
                path = directory/f'{name}-step-{step:04d}.pt'
                details = {'source': source, 'core': checkpoint, 'freeze': freeze, 'seed': seed, 'layer': name, 'step': step}
                saved = save_head(path, head, details)
                reopened = reload_head(saved, engine.device)
                with torch.no_grad():
                    repeat = torch.equal(head(*features[name]), reopened(*features[name]))
                if not repeat:
                    raise ValueError('Strict reloaded pointer logits differ')
                raw = directory/f'{name}-step-{step:04d}-dev.json' if step == plan['updates'] else None
                if raw:
                    write_new(raw, outcome['raw'])
                results[name] = {'head': saved, 'strict_reload': 'PASS', 'margin': outcome['margin'],
                                 'threshold_grid': outcome['threshold_grid'], 'summary': outcome['summary'],
                                 'raw_dev': ref(raw) if raw else None}
            readouts[str(step)] = {'layers': results, 'dev_timing': timing}
            print(f'{source} seed {seed} update {step} dev ' + ', '.join(
                f'{name}={value["summary"]["metrics"]["exact"]["value"]:.3f}' for name, value in results.items()), flush=True)
    return {'status': 'PASS', 'updates': plan['updates'], 'planned_fresh_rows': len(stream), 'skipped_rows': skipped,
            'readouts': readouts, 'optimizer_log': ref(log_path), 'timing': totals, 'wall_s': monotonic()-start}
