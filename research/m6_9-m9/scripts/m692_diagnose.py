"""Trace query-token delivery, causal padding and answer gradients on the old M6.9.1 panel."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
import os
from pathlib import Path
from statistics import mean
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.m68_evaluation import ref, write_new
from training.m691_protocol import cache_manifest, checked_ref, fla_origin, read


CHECKPOINTS = {
    'm69': {'path': 'experiments/m6_9/pilot-v1/pilot.pt',
            'sha256': 'd6c3b211578c70d26b903faa9ed9c4da9661c34824795407879b11627dbc1cf3', 'bytes': 551900967},
    'control_a': {'path': 'experiments/m6_9_1/train-v1/A/candidate.pt',
                  'sha256': '96e4b2fe0686640fdbc15e16c30424922acd07db11b9bdc563bb00f5fdc1999c', 'bytes': 551900583},
    'balanced_b': {'path': 'experiments/m6_9_1/train-v1/B/candidate.pt',
                   'sha256': 'd8c2574077c45e512597fbd996d162e2354dcd74de38a2283abc8ab3e4b3e09f', 'bytes': 551900583},
}
GEOMETRY = (16, 256)
EXPERIMENTS = ROOT / 'experiments/m6_9_2'
FREEZE = ROOT / 'experiments/m6_9_1/freeze-v1.json'
FORBIDDEN = (0, 1, 3, 4, 5)


def checked_document(case, tokenizer, codec):
    from training.m68_data import encode_document

    doc = encode_document(tokenizer, case.messages)
    p = doc['prompt_tokens']
    inputs, labels = doc['input_ids'].tolist(), doc['labels'].tolist()
    prompt, target = inputs[:p], labels[p - 1:]
    tail = inputs[p:]
    if (prompt != [tokenizer.bos_token_id, *tokenizer.encode_user_text(doc['prompt'])]
            or codec.literal_bytes(prompt).decode('utf-8') != doc['prompt']
            or codec.literal_bytes(tail).decode('utf-8') != case.answer
            or target != [*tail, tokenizer.eos_token_id] or labels[:p - 1] != [-100] * (p - 1)
            or any(label != inputs[index + 1] for index, label in enumerate(labels[:-1]) if label != -100)
            or tokenizer.pad_token_id in inputs or len(prompt) + 24 > GEOMETRY[1]):
        raise ValueError(f'Query, mask, or shifted labels violate SFT ABI for {case.case_id}')
    return doc


def pair_layout(a, b, da, db, codec):
    if (a.context != b.context or a.facts != b.facts or a.query_key == b.query_key
            or a.prompt[len(a.context):].replace(a.query_key, b.query_key, 1) != b.prompt[len(b.context):]):
        raise ValueError('Only the queried key may change after the identical fact context')
    ids = [d['input_ids'][:d['prompt_tokens']].tolist() for d in (da, db)]
    prefix = next((i for i, (x, y) in enumerate(zip(*ids)) if x != y), min(map(len, ids)))
    tail = next((i for i, (x, y) in enumerate(zip(ids[0][::-1], ids[1][::-1])) if x != y),
                min(map(len, ids)) - prefix)
    if len(ids[0]) != len(ids[1]) or prefix + tail >= len(ids[0]):
        raise ValueError('Expected differing query tokens at equal prefix length')
    end = len(ids[0]) - tail
    return {'first_changed_position': prefix, 'changed_span_end_exclusive': end,
            'left_query_token_ids': ids[0][prefix:end], 'right_query_token_ids': ids[1][prefix:end],
            'left_query_token_bytes_hex': codec.literal_bytes(ids[0][prefix:end]).hex(),
            'right_query_token_bytes_hex': codec.literal_bytes(ids[1][prefix:end]).hex(),
            'last_nonpadding_index': len(ids[0]) - 1, 'length': len(ids[0]), 'input_ids': ids}


def packed(rows, fill=0):
    import torch

    batch = torch.full(GEOMETRY, fill, dtype=torch.long, device='cuda')
    for row, values in enumerate(rows):
        if len(values) > GEOMETRY[1] or row >= GEOMETRY[0]:
            raise ValueError('Probe exceeds the qualified B16×T256 geometry')
        batch[row, :len(values)] = torch.as_tensor(values, dtype=torch.long, device='cuda')
    return batch


def difference(a, b):
    a, b = a.detach().float(), b.detach().float()
    delta = a - b
    return {'nrms': float(delta.norm() / b.norm().clamp_min(1e-8)), 'max_abs': float(delta.abs().max()),
            'cosine': float((a.flatten() @ b.flatten()) / (a.norm() * b.norm()).clamp_min(1e-8)),
            'equal': bool(a.equal(b)), 'finite': bool(a.isfinite().all() and b.isfinite().all())}


def scored_rows(logits, docs):
    import torch

    records = []
    for row, doc in enumerate(docs):
        begin = doc['prompt_tokens'] - 1
        end = len(doc['input_ids'])
        ids = torch.as_tensor(doc['labels'][begin:end], dtype=torch.long, device=logits.device)
        values = logits[row, begin:end].float().log_softmax(-1).gather(1, ids[:, None]).flatten()
        records.append({'response_sum': float(values[:-1].sum()), 'response_mean': float(values[:-1].mean()),
                        'eos_log_probability': float(values[-1]), 'answer_tokens': len(values) - 1,
                        'each_log_probability': values.detach().tolist()})
    return records


def raw_prefix(model, inputs, *, logits_to_keep=0):
    from training.m68_inference import full_prefix

    return full_prefix(model, inputs, dispatch='chunk', precision='bf16', logits_to_keep=logits_to_keep)


def greedy_unpadded(model, prompt):
    import torch

    tokens = []
    for _ in range(24):
        inputs = torch.tensor([prompt + tokens], device='cuda', dtype=torch.long)
        logits = raw_prefix(model, inputs, logits_to_keep=1)[0, -1].float()
        logits[list(FORBIDDEN)] = -torch.inf
        value = int(logits.argmax())
        tokens.append(value)
        if value in (2, 6):
            return tokens, 'eos' if value == 2 else 'stop'
    return tokens, 'max_new_tokens'


def layer_trace(model, prompts, layouts):
    import torch

    hidden = {}
    rows = list(range(len(prompts)))
    last = [len(p) - 1 for p in prompts]
    traces = []

    def inspect(name):
        def hook(_module, _args, out):
            hidden[name] = (out[rows, last].clone(), [out[2 * i:2 * i + 2, :line['first_changed_position']].clone()
                                                       for i, line in enumerate(layouts)])
        return hook

    handles = [model.embed_tokens.register_forward_hook(inspect('embedding'))]
    # Depth-mix output at site 2*(i+1) reads the cumulative residual after
    # both branches of layer i. The module's .forward isn't used in Core.
    for index, kind in enumerate(model.config.layer_types):
        name = f'{index:02d}:{kind}'
        handles.append(model.depth_mixes[2 * (index + 1)].register_forward_hook(inspect(name)))
    try:
        logits = raw_prefix(model, packed(prompts))[rows, last].clone()
    finally:
        for handle in handles:
            handle.remove()
    if len(hidden) != len(model.layers) + 1:
        raise RuntimeError('A requested Core layer was not exercised')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        for name, (residual, context) in hidden.items():
            lens = model.lm_head(model.norm(residual))
            traces.append({'layer': name, 'pairs': [
                {'hidden_last': difference(residual[2 * i + 1], residual[2 * i]),
                 'common_context': difference(prefix[1], prefix[0]),
                 'logit_lens_last': difference(lens[2 * i + 1], lens[2 * i])}
                for i, prefix in enumerate(context)]})
    return logits, traces


def teacher_probe(model, pairs, tokenizer, codec):
    groups = []
    for start in range(0, len(pairs), GEOMETRY[0] // 4):
        selected = pairs[start:start + GEOMETRY[0] // 4]
        docs = [checked_document(replace(case, answer=answer), tokenizer, codec)
                for a, b in selected for case in (a, b) for answer in (a.answer, b.answer)]
        logits = raw_prefix(model, packed([d['input_ids'] for d in docs]))
        scores = scored_rows(logits, docs)
        for index, (a, b) in enumerate(selected):
            aa, ab, ba, bb = scores[4 * index:4 * index + 4]
            ca, cb = aa['response_mean'] - ab['response_mean'], bb['response_mean'] - ba['response_mean']
            groups.append({'group_id': a.group_id, 'Q0_V0': aa, 'Q0_V1': ab, 'Q1_V0': ba, 'Q1_V1': bb,
                           'correct_minus_wrong_mean': [ca, cb],
                           'correct_minus_wrong_sum': [aa['response_sum'] - ab['response_sum'],
                                                       bb['response_sum'] - ba['response_sum']],
                           'q_switch_preference_shift': ca + cb})
        del logits
    return groups


def gradient_probe(model, pairs, layouts, tokenizer, codec):
    import torch
    import torch.nn.functional as F

    # Four rows per group implement the complete crossed Q0/Q1 × V0/V1 control.
    # One row loss contributes to only that row's embedding activation gradient.
    docs = [checked_document(replace(case, answer=answer), tokenizer, codec)
            for a, b in pairs for case in (a, b) for answer in (a.answer, b.answer)]
    inputs = packed([d['input_ids'] for d in docs])
    labels = packed([d['labels'] for d in docs], -100)
    eval_logits = raw_prefix(model, inputs)[labels.ne(-100)].clone()
    embedded = []
    handle = model.embed_tokens.register_forward_hook(lambda _m, _a, out: embedded.append(out))
    model.train()
    try:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = model(inputs)
        valid = labels.ne(-100)
        eq = difference(logits[valid], eval_logits)
        loss = F.cross_entropy(logits[valid].float(), labels[valid], reduction='sum')
        gradient, weight_gradient = torch.autograd.grad(loss, (embedded[0], model.layers[0].mixer.layer.q_proj.weight))
        result = []
        for i, layout in enumerate(layouts):
            begin, end = layout['first_changed_position'], layout['changed_span_end_exclusive']
            a, b, c, d = gradient[4 * i:4 * i + 4].float()
            def compare_pairs(left, right):
                return {'query_span': difference(left[begin:end], right[begin:end]),
                        'common_context': difference(left[:begin], right[:begin])}
            result.append({'query_span_norms': [float(v[begin:end].norm()) for v in (a, b, c, d)],
                           'common_context_norms': [float(v[:begin].norm()) for v in (a, b, c, d)],
                           'change_only_query_same_answer_v0': compare_pairs(c, a),
                           'change_only_query_same_answer_v1': compare_pairs(d, b),
                           'change_only_answer_same_query_q0': compare_pairs(b, a),
                           'change_only_answer_same_query_q1': compare_pairs(d, c)})
        padded_gradient_zero = all(not gradient[i, len(doc['input_ids']):].count_nonzero()
                                   for i, doc in enumerate(docs))
        return {'train_eval_supervised_logit_parity': eq, 'loss_sum': float(loss.detach()),
                'all_finite': bool(torch.isfinite(gradient).all() and torch.isfinite(weight_gradient).all()),
                'layer0_q_projection_gradient_norm': float(weight_gradient.float().norm()),
                'all_padded_position_gradients_zero': padded_gradient_zero, 'pairs': result}
    finally:
        handle.remove()
        model.eval()


def summarize(name, layer, paired, unpadded, teacher, outputs, score_ok):
    from training.m69_grounding import _words

    pairs = len(paired)
    return {'checkpoint': name, 'pair_groups': pairs, 'B1_to_B16_max_logit_nrms': max(x['nrms'] for x in unpadded),
            'query_swap_mean_final_logit_nrms': mean(x['nrms'] for x in paired),
            'first_layer_query_mean_hidden_nrms': mean(row['hidden_last']['nrms'] for row in layer[1]['pairs']),
            'last_layer_query_mean_hidden_nrms': mean(row['hidden_last']['nrms'] for row in layer[-1]['pairs']),
            'raw_output_mode_matches': sum(row['B1']['tokens'] == row['B16']['tokens']
                                           and row['B1']['reason'] == row['B16']['reason'] for row in outputs),
            'same_answer_query_swap_B1': sum(_words(a['B1']['text']) == _words(b['B1']['text'])
                                             for a, b in zip(outputs[::2], outputs[1::2], strict=True)),
            'same_answer_query_swap_B16': sum(_words(a['B16']['text']) == _words(b['B16']['text'])
                                              for a, b in zip(outputs[::2], outputs[1::2], strict=True)),
            'correct_margin_mean': mean(m for row in teacher for m in row['correct_minus_wrong_mean']),
            'correct_margin_positive_questions': sum(m > 0 for row in teacher for m in row['correct_minus_wrong_mean']),
            'teacher_both_correct_groups': sum(min(row['correct_minus_wrong_mean']) > 0 for row in teacher),
            'teacher_mean_query_preference_shift': mean(row['q_switch_preference_shift'] for row in teacher),
            'archived_scoring_recalculated': score_ok}


def diagnose_model(model, name, groups, tokenizer, codec, archive_rows, check):
    from scripts.m691_evaluate import decode_batch
    from training.m69_grounding import score_answer
    import torch

    pairs = [tuple(sorted((c for c in group if c.view == 'base'), key=lambda c: c.key_slot)) for group in groups]
    docs = [[checked_document(c, tokenizer, codec) for c in pair] for pair in pairs]
    layouts = [pair_layout(*pair, *row, codec) for pair, row in zip(pairs, docs, strict=True)]
    prompts = [p for item in layouts for p in item['input_ids']]
    base_cases = [c for pair in pairs for c in pair]
    check()
    logits, layers = layer_trace(model, prompts, layouts)
    unpadded = [raw_prefix(model, torch.tensor([p], dtype=torch.long, device='cuda'), logits_to_keep=1)[0, -1]
                for p in prompts]
    geometry = [difference(x, y) for x, y in zip(unpadded, logits, strict=True)]
    paired = [difference(logits[2 * i + 1], logits[2 * i]) for i in range(len(pairs))]
    future = packed(prompts)
    other_row = future.clone()
    for i, p in enumerate(prompts):
        future[i, len(p):] = (13 * i + 7) % 32761 + 7
    other_row[0] = (torch.arange(GEOMETRY[1], device='cuda') + 103) % 32761 + 7
    lookup = [len(p) - 1 for p in prompts]
    modified = raw_prefix(model, future)[list(range(len(prompts))), lookup]
    changed_row = raw_prefix(model, other_row)[list(range(len(prompts))), lookup]
    causal = difference(modified, logits)
    isolation = difference(changed_row[1:], logits[1:])
    teacher = teacher_probe(model, pairs, tokenizer, codec)
    check()
    b16 = decode_batch(lambda ids: raw_prefix(model, ids), prompts, device='cuda',
                       batch_size=16, length=256, limit=24, check=check)
    outputs = []
    def rendered(case, generated):
        ids, reason = generated
        text = codec.literal_bytes(ids).decode('utf-8', errors='replace')
        return {'tokens': ids, 'reason': reason, 'text': text, 'score': score_answer(case, text)}
    for case, p, batched in zip(base_cases, prompts, b16, strict=True):
        check()
        outputs.append({'case_id': case.case_id, 'B1': rendered(case, greedy_unpadded(model, p)),
                        'B16': rendered(case, batched),
                        'archived_tokens': archive_rows[case.case_id]['token_ids']})
    score_ok = all(score_answer(c, c.answer)['full_answer_correct']
                   and score_answer(c, archive_rows[c.case_id]['text']) == archive_rows[c.case_id]['score']
                   for c in base_cases)
    score_ok = score_ok and all(score_answer(a, b.answer)['wrong_key_value']
                                and score_answer(b, a.answer)['wrong_key_value'] for a, b in pairs)
    controls = []
    for group, pair in zip(groups, pairs, strict=True):
        a, _ = pair
        displaced_key = 'X-MISSING-692'
        swapped = a.prompt[:len(a.context)] + a.prompt[len(a.context):].replace(a.query_key, displaced_key, 1)
        absent = replace(a, case_id=a.group_id + '-query-only-absent', query_key=displaced_key, prompt=swapped,
                         category='absent', view='absent', position=None,
                         answer='Неизвестно.' if a.language == 'ru' else 'Unknown.')
        for view in ('value_swap', 'reordered', 'neighbor_mutation'):
            slot = a.focal_slot if view == 'neighbor_mutation' else a.key_slot
            case = next(c for c in group if c.view == view and c.key_slot == slot)
            controls.append((pair[slot], case))
        controls.append((a, absent))
    control_outputs = []
    for start in range(0, len(controls), 16):
        packet = controls[start:start + 16]
        documents = [checked_document(case, tokenizer, codec) for _, case in packet]
        control_prompts = [d['input_ids'][:d['prompt_tokens']].tolist() for d in documents]
        predicted = decode_batch(lambda ids: raw_prefix(model, ids), control_prompts, device='cuda',
                                 batch_size=16, length=256, limit=24, check=check)
        for (base, case), prompt, out in zip(packet, control_prompts, predicted, strict=True):
            base_idx = base_cases.index(base)
            if case.view == 'absent':
                assert base.context == case.context and base.facts == case.facts and base.query_key != case.query_key
            else:
                assert base.query_key == case.query_key and base.facts != case.facts
            # Controls are packed to the same qualified geometry as the base.
            control_outputs.append({'kind': case.view, 'case_id': case.case_id, 'base_case_id': base.case_id,
                                    'same_query': base.query_key == case.query_key,
                                    'same_verified_facts': base.facts == case.facts,
                                    'prompt_ids': prompt, 'base': outputs[base_idx]['B16'],
                                    'perturbed': rendered(case, out)})
    torch.cuda.empty_cache()
    check()
    grad_indices = (0, 2, 4, 6)
    gradients = gradient_probe(model, [pairs[i] for i in grad_indices], [layouts[i] for i in grad_indices], tokenizer, codec)
    gradients['group_ids'] = [pairs[i][0].group_id for i in grad_indices]
    summary = summarize(name, layers, paired, geometry, teacher, outputs, score_ok)
    ready = (score_ok and causal['equal'] and isolation['equal'] and gradients['all_finite']
             and gradients['all_padded_position_gradients_zero'] and gradients['train_eval_supervised_logit_parity']['equal']
             and all(min(row['query_span_norms']) > 0 and row['change_only_query_same_answer_v0']['common_context']['nrms'] > 0
                     for row in gradients['pairs']) and all(row['nrms'] <= .03 for row in geometry)
             and all(row['hidden_last']['finite'] and row['common_context']['equal']
                     for layer in layers for row in layer['pairs']))
    return {'status': 'PASS' if ready else 'FAIL', 'summary': summary, 'same_shape_future_mutation': causal,
            'same_shape_other_row_mutation': isolation, 'requested_key_token_delivery': layouts,
            'per_layer': layers, 'B1_to_B16': geometry, 'query_swap_final_logits': paired,
            'teacher_forced': teacher, 'free_generations': outputs, 'perturbation_controls': control_outputs,
            'gradient_probe': gradients}


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    path = args.output.absolute()
    if path.exists() or path.resolve() != path or not path.is_relative_to(EXPERIMENTS):
        parser.error('Choose a new diagnostic directory under experiments/m6_9_2')

    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m51_engine import tensor_hash
    from training.m52_generation import ByteLevelCodec
    from training.m69_training import load_pilot
    from training.m691_data import build_evaluation_cases, suite_sha256
    from training.m691_training import load_candidate
    from training.resources import ResourceMonitor

    frozen = read(FREEZE)
    tokenizer = NativeTokenizer(checked_ref(frozen['sources']['tokenizer']))
    release = fla_origin()
    if (release != frozen['fla'] or os.environ.get('TRITON_F32_DEFAULT') is not None
            or os.environ.get('NVIDIA_TF32_OVERRIDE') is not None):
        raise RuntimeError('Expected frozen FLA with the previous Triton precision knobs')
    cache = Path(os.environ['TRITON_CACHE_DIR']).absolute()
    before = cache_manifest(cache)
    archived = frozen['training_autotune']['records']
    if not cache.is_relative_to(ROOT / '.scratch') or before['records'] != archived:
        raise ValueError('Diagnostics require a fresh working copy of prior training autotune records')
    cases = build_evaluation_cases('holdout', tokenizer)
    if suite_sha256(cases) != frozen['holdout_sha256']:
        raise ValueError('Historical diagnostic regression examples changed')
    strata = defaultdict(lambda: defaultdict(list))
    for case in cases:
        strata[(case.language, case.key_kind)][case.group_id].append(case)
    groups = [group for stratum in sorted(strata) for group in list(strata[stratum].values())[:2]]

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(69201)
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    codec = ByteLevelCodec(tokenizer.path)
    comparison = ROOT / 'experiments/m6_9_1/comparison-v1.json'
    historical = read(comparison)
    names = {'m69': 'source', 'control_a': 'control', 'balanced_b': 'balanced'}
    path.mkdir(parents=True)
    result = {'kind': 'alice.m692.query-diagnostic.v1', 'status': 'FAIL',
              'historical_m652_gate': 'FAIL', 'historical_data_sha256': frozen['holdout_sha256'],
              'historical_comparison': ref(comparison), 'checkpoint_refs': CHECKPOINTS,
              'code': ref(Path(__file__)), 'fla': release, 'geometry': GEOMETRY,
              'precision': {'dispatch': 'chunk', 'autocast': 'bf16', 'tf32_torch': False,
                            'padding_attention': 'implicit causal GQA mask and causal KDA, right padding only',
                            'labels_on_prefix': '-100 except final prefix position predicts first answer token',
                            'weights': 'fp32'},
              'gpu': torch.cuda.get_device_name(), 'torch': str(torch.__version__),
              'cuda': torch.version.cuda, 'triton_cache_before': before, 'models': {}}
    monitor.start()
    started = monotonic()

    def check():
        snap = monitor.snapshot()
        if monotonic() - started > 480 or snap['memory_limit_exceeded'] or snap['telemetry_status'] != 'nvml':
            raise RuntimeError('Diagnostic time, memory or telemetry guard failed')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        for name, checkpoint in CHECKPOINTS.items():
            check()
            loader = load_pilot if name == 'm69' else load_candidate
            model, info = loader(checked_ref(checkpoint), 'cuda:0')
            if info['checkpoint'] != checkpoint or model.bridge_reader is not None:
                raise RuntimeError('Unexpected checkpoint or active Bridge')
            recorded_panel = checked_ref(historical['subjects'][names[name]]['holdout']['records'])
            archive_rows = {row['case_id']: row for line in recorded_panel.read_text().splitlines()
                            if (row := json.loads(line))['view'] == 'base'}
            model.eval()
            response = diagnose_model(model, name, groups, tokenizer, codec, archive_rows, check)
            if tensor_hash(model) != info['model_tensor_sha256']:
                raise RuntimeError('Diagnostic changed source tensors')
            result['models'][name] = response
            write_new(path / f'{name}.json', response)
            print(json.dumps({'status': response['status'], **response['summary']}), flush=True)
            del model
            torch.cuda.empty_cache()
        if all(record['status'] == 'PASS' for record in result['models'].values()):
            result['status'] = 'PASS'
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        after = cache_manifest(cache)
        unchanged = all(after['records'].get(key) == value for key, value in before['records'].items())
        if not unchanged:
            result['status'] = 'FAIL'
        result.update(wall_s=monotonic() - started, optimizer_updates=0, resources=monitor.stop(),
                      triton_cache_after=after, pinned_autotune_records_unchanged=unchanged)
        write_new(path / 'result.json', result)
    return 0 if result['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
