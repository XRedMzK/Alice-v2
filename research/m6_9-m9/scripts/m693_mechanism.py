"""Paired gradient alignment and activation interchange on the M6.9.3 train fixture."""

import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, fla_origin
from training.m693_protocol import EXPERIMENTS, check_archived_cache, load_freeze

TOKENIZER = ROOT / 'models/m3_tokenizer/tokenizer.json'
SOURCE = ROOT / 'experiments/m6_9/pilot-v1/pilot.pt'
GEOMETRY = (16, 256)


def select_pairs(cases, groups):
    by_group, by_language = defaultdict(list), defaultdict(list)
    for case in cases:
        by_group[case.group_id].append(case)
    for rows in by_group.values():
        a, b = sorted(rows, key=lambda case: case.key_slot)
        if a.facts != b.facts or a.context != b.context or a.query_key == b.query_key or a.value == b.value:
            raise ValueError('Expected two distinct queried values on the same dual binding block')
        by_language[a.language].append((a, b))
    if groups % 2 or set(by_language) != {'ru', 'en'} or min(map(len, by_language.values())) < groups // 2:
        raise ValueError('Use a balanced RU/EN slice of the train fixture')
    return [pair for pair_set in zip(by_language['ru'], by_language['en']) for pair in pair_set][:groups]


def crossed_documents(tokenizer, pair):
    from scripts.m692_evaluate import teacher_document

    a, b = pair
    documents = [teacher_document(tokenizer, case, value) for case in pair for value in (a.value, b.value)]
    prefixes = [d['input_ids'][:d['prompt_tokens']].tolist() for d, _, _ in documents]
    if prefixes[0] != prefixes[1] or prefixes[2] != prefixes[3] or len(prefixes[0]) != len(prefixes[2]):
        raise ValueError('Crossed rows require identical candidate-independent and equal-length query prefixes')
    changes = [index for index, (left, right) in enumerate(zip(prefixes[0], prefixes[2], strict=True)) if left != right]
    if not changes or len({length for _, _, length in documents}) != 1:
        raise ValueError('Crossed rows require distinct query tokens and balanced value BPE lengths')
    for left, right in ((0, 2), (1, 3)):
        if documents[left][0]['input_ids'][len(prefixes[left]):].tolist() != documents[right][0]['input_ids'][len(prefixes[right]):].tolist():
            raise ValueError('Query donor differs in its forced candidate continuation')
    return documents, {'begin': changes[0], 'end': changes[-1] + 1, 'prefix_end': len(prefixes[0]),
                       'value_tokens': documents[0][2]}


def pack(rows, device, pad):
    import torch

    ids = torch.full(GEOMETRY, pad, dtype=torch.long, device=device)
    targets = torch.full(GEOMETRY, -100, dtype=torch.long, device=device)
    if len(rows) > GEOMETRY[0]:
        raise ValueError('Too many independent rows')
    for index, (inputs, labels) in enumerate(rows):
        if len(inputs) != len(labels) or not 0 < len(inputs) <= GEOMETRY[1]:
            raise ValueError('Inconsistent document and target geometry')
        ids[index, :len(inputs)] = torch.tensor(inputs, dtype=torch.long, device=device)
        targets[index, :len(labels)] = torch.tensor(labels, dtype=torch.long, device=device)
    return ids, targets


def family(name, model):
    if name == 'embed_tokens.weight' or name.startswith('lm_head.'):
        return 'tied_embedding_lm_head' if model.embed_tokens.weight is model.lm_head.weight else (
            'embedding' if name.startswith('embed_tokens') else 'lm_head')
    parts = name.split('.')
    if parts[0] == 'layers':
        if parts[2] == 'mixer':
            return model.config.layer_types[int(parts[1])]
        if parts[2] == 'ffn':
            return 'ffn'
    return 'normalization_and_depth_mix'


def selected_parameters(model):
    indices = {}
    for kind in ('kda', 'gqa'):
        found = [index for index, name in enumerate(model.config.layer_types) if kind == name]
        indices[kind] = {found[0], found[len(found) // 2], found[-1]}
    all_layers = set(indices['kda']) | set(indices['gqa'])
    result = {}
    for name, parameter in model.named_parameters():
        block = family(name, model)
        if block in ('embedding', 'lm_head', 'tied_embedding_lm_head'):
            result[name] = (block, parameter)
        elif block in indices and int(name.split('.')[1]) in indices[block] and name.endswith(('q_proj.weight', 'o_proj.weight')):
            result[name] = (block, parameter)
        elif block == 'ffn' and int(name.split('.')[1]) in all_layers and name.endswith('down_proj.weight'):
            result[name] = (block, parameter)
    if not {'kda', 'gqa', 'ffn'} <= {block for block, _ in result.values()}:
        raise ValueError('Selected parameters do not cover the required Core blocks')
    return result


def value_scores(logits, targets, documents):
    losses = []
    eos = []
    for row, (doc, offset, count) in enumerate(documents):
        labels = targets[row, offset:offset + count]
        probabilities = logits[row, offset:offset + count].float().log_softmax(-1)
        losses.append(probabilities.gather(-1, labels[:, None]).mean())
        end = len(doc['input_ids']) - 1
        eos.append(logits[row, end].detach().float().log_softmax(-1)[targets[row, end]])
    return losses, eos


def crossed_summary(scores, eos):
    names = ('Q1_V1', 'Q1_V2', 'Q2_V1', 'Q2_V2')
    floats = [float(value.detach()) for value in scores]
    if any(not math.isfinite(value) for value in floats):
        raise FloatingPointError('Nonfinite crossed teacher score')
    return {'value_logp': dict(zip(names, floats, strict=True)),
            'eos_logp': {name: float(value) for name, value in zip(names, eos, strict=True)},
            'm1': floats[0] - floats[1], 'm2': floats[3] - floats[2]}


def gradient_summary(first, second, *, descent=False):
    """Cosine and sign-resolved mass, with optional descent against a margin gradient."""
    import torch

    a_sq = b_sq = dot = negative = l1 = 0.0
    opposed = active = 0
    for a, b in zip(first, second, strict=True):
        a_sq += float(torch.dot(a, a))
        b_sq += float(torch.dot(b, b))
        product = a * b
        dot += float(product.sum())
        if descent:
            # A positive g_loss*g_margin inhibits m under plain gradient descent.
            negative += float(product.clamp_min(0).sum())
            l1 += float(product.abs().sum())
            opposed += int((product > 0).sum())
            active += int(product.count_nonzero())
    scale = math.sqrt(a_sq * b_sq)
    result = {'first_norm': math.sqrt(a_sq), 'second_norm': math.sqrt(b_sq), 'dot': dot,
              'cosine': dot / scale if scale else None}
    if descent:
        result.update(margin_derivative_along_descent=-dot,
                      opposed_absolute_mass_fraction=negative / l1 if l1 else None,
                      opposed_nonzero_coordinate_fraction=opposed / active if active else None)
    return result


def get_gradients(loss, selected, *, retain_graph):
    import torch

    gradients = torch.autograd.grad(loss, tuple(parameter for _, parameter in selected.values()), retain_graph=retain_graph)
    result = tuple(gradient.detach().flatten().to(dtype=torch.float32, device='cpu') for gradient in gradients)
    if not all(bool(torch.isfinite(gradient).all()) for gradient in result):
        raise FloatingPointError('Nonfinite Core parameter gradient')
    return result


def alignment_probe(model, pairs, tokenizer, check, replay_weights, replay_seed):
    import torch
    from torch.nn import functional as F
    from training.m69_training import _assistant_rows, _language_rows

    selected = selected_parameters(model)
    protocol = {'updates': len(pairs), 'seed': replay_seed, 'sequence_length': GEOMETRY[1]}
    replay = zip(_language_rows(protocol, ref(TOKENIZER)), _assistant_rows(protocol, ref(TOKENIZER)), strict=True)
    device = next(model.parameters()).device
    output = []
    model.train()
    try:
        for pair, replay_rows in zip(pairs, replay, strict=True):
            check()
            documents, layout = crossed_documents(tokenizer, pair)
            rows = [(doc['input_ids'], doc['labels']) for doc, _, _ in documents]
            rows.extend((ids, labels) for _, ids, labels in replay_rows)
            ids, targets = pack(rows, device, tokenizer.pad_token_id)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                logits = model(ids)
            teacher, eos = value_scores(logits, targets, documents)
            teacher_snapshot = crossed_summary(teacher, eos)
            losses = {}
            for label, row in (('query_1', 0), ('query_2', 3), ('clm', 4), ('assistant', 5)):
                mask = targets[row] != -100
                losses[label] = F.cross_entropy(logits[row, mask].float(), targets[row, mask])
            losses['m1'], losses['m2'] = teacher[0] - teacher[1], teacher[3] - teacher[2]
            gradients = {label: get_gradients(loss, selected, retain_graph=label != 'm2') for label, loss in losses.items()}
            del logits, teacher, eos, losses
            gradients['grounding'] = tuple(.5 * (a + b) for a, b in zip(gradients['query_1'], gradients['query_2'], strict=True))
            gradients['replay'] = tuple(replay_weights['language'] * a + replay_weights['assistant'] * b
                                        for a, b in zip(gradients['clm'], gradients['assistant'], strict=True))
            q1, q2, g, replay_grad = (gradients[key] for key in ('query_1', 'query_2', 'grounding', 'replay'))
            gradients['combined'] = tuple(replay_weights['grounding'] * a + b for a, b in zip(g, replay_grad, strict=True))
            directions = {name: {margin: gradient_summary(values, gradients[margin], descent=True)
                                 for margin in ('m1', 'm2')}
                          for name, values in gradients.items() if name not in ('m1', 'm2')}
            family_alignment = {}
            for name in sorted({block for block, _ in selected.values()}):
                order = [index for index, (block, _) in enumerate(selected.values()) if block == name]
                ground = [g[i] for i in order]
                family_alignment[name] = {
                    'query_cosine': gradient_summary([q1[i] for i in order], [q2[i] for i in order]),
                    'grounding_clm_cosine': gradient_summary(ground, [gradients['clm'][i] for i in order]),
                    'grounding_assistant_cosine': gradient_summary(ground, [gradients['assistant'][i] for i in order]),
                    'grounding_replay_cosine': gradient_summary(ground, [replay_grad[i] for i in order]),
                }
            del gradients, q1, q2, g, replay_grad
            output.append({'group_id': pair[0].group_id, 'language': pair[0].language,
                           'query_keys': [case.query_key for case in pair], 'layout': layout,
                           **teacher_snapshot, 'replay_ids': [row[0] for row in replay_rows],
                           'alignment': family_alignment, 'directions': directions})
    finally:
        model.eval()
    return {'rows': output, 'selected_parameters': {name: {'category': block, 'elements': parameter.numel()}
                                                     for name, (block, parameter) in selected.items()},
            'directional_derivative': 'First order signed change under minus the indicated loss gradient. Not a simulated AdamW step.',
            'replay_row_seed': replay_seed,
            'gradient_weights': {'grounding': '.5*(query_1+query_2)', 'replay_and_combined': replay_weights}}


def exchange(out, spans):
    """Every target uses the original donor row, including in cyclic swaps."""
    patched = out.clone()
    for destination, donor, start, end in spans:
        patched[destination, start:end] = out[donor, start:end]
    return patched


def patch_spans(layout, control):
    regions = {'query': (layout['begin'], layout['prefix_end']),
               'context': (0, layout['begin']),
               'self': (layout['begin'], layout['prefix_end'])}
    start, end = regions[control]
    donors = (0, 1, 2, 3) if control == 'self' else (2, 3, 0, 1)
    return [(row, donor, start, end) for row, donor in enumerate(donors)]


def future_perturbation(out, from_position):
    patched = out.clone()
    patched[:4, from_position:] += .375
    return patched


def causal_sites(model):
    result = {'embedding': model.embed_tokens}
    for kind in ('kda', 'gqa'):
        layers = [i for i, label in enumerate(model.config.layer_types) if label == kind]
        for index in sorted({layers[0], layers[len(layers) // 2], layers[-1]}):
            result[f'{kind}_{index}_mixer'] = model.layers[index].mixer
            result[f'{kind}_{index}_following_depth_mix'] = model.depth_mixes[2 * (index + 1)]
    return result


def causal_probe(model, pairs, tokenizer, check):
    import torch
    from scripts.m692_diagnose import difference
    from training.m68_inference import full_prefix

    sites = causal_sites(model)
    reports = []
    for pair in pairs:
        documents, layout = crossed_documents(tokenizer, pair)
        documents_ids = [(doc['input_ids'], doc['labels']) for doc, _, _ in documents]
        ids, labels = pack(documents_ids, next(model.parameters()).device, tokenizer.pad_token_id)
        final_position = max(len(doc['input_ids']) for doc, _, _ in documents)
        last_query = layout['prefix_end'] - 1
        check()
        baseline = full_prefix(model, ids)
        scores, eos = value_scores(baseline, labels, documents)
        reference = crossed_summary(scores, eos)
        active = baseline[:4, :final_position].clone()
        base_last = active[:, last_query].clone()
        del baseline
        controls = {}
        for name, module in sites.items():
            manipulations = {}
            for control in ('query', 'self', 'context', 'future'):
                check()
                def hook(_module, _args, out):
                    if control == 'future':
                        return future_perturbation(out, final_position)
                    return exchange(out, patch_spans(layout, control))
                handle = module.register_forward_hook(hook)
                try:
                    logits = full_prefix(model, ids)
                finally:
                    handle.remove()
                scores, eos = value_scores(logits, labels, documents)
                values = crossed_summary(scores, eos)
                values.update(m1_delta=values['m1'] - reference['m1'], m2_delta=values['m2'] - reference['m2'],
                              prefix_equal_baseline=torch.equal(logits[:4, :final_position], active),
                              last_logits=[difference(logits[row, last_query], base_last[row]) for row in range(4)])
                if name == 'embedding' and control == 'query':
                    donor = active[[2, 3, 0, 1], layout['begin']:]
                    transplanted = logits[:4, layout['begin']:final_position]
                    values['matches_donor'] = difference(transplanted, donor)
                    if values['matches_donor']['nrms'] > .03 or not any(not item['equal'] for item in values['last_logits']):
                        raise ValueError('Full query transplantation did not reproduce the controlled causal donor')
                if control != 'query' and not values['prefix_equal_baseline']:
                    raise ValueError(f'Negative causal control changed logits at {name}/{control}')
                manipulations[control] = values
                del logits
            controls[name] = manipulations
        reports.append({'group_id': pair[0].group_id, 'language': pair[0].language, 'layout': layout,
                        'reference': reference, 'interventions': controls})
    return {'rows': reports,
            'intervention_scope': 'Swaps outputs at one module site only, full forward over identical conditioned candidates. No recurrent-state transplant or necessity claim.'}


def parameter_update_norms(model, before):
    import torch

    old = dict(before.named_parameters())
    sums = defaultdict(float)
    for name, value in model.named_parameters():
        if name not in old or value.shape != old[name].shape:
            raise ValueError('Parameter-update comparison requires identical Core topology')
        delta = value.detach().float().cpu() - old[name].detach().float().cpu()
        sums[family(name, model)] += float(torch.dot(delta.flatten(), delta.flatten()))
    return {key: math.sqrt(value) for key, value in sums.items()}


def load_checkpoint(path, device):
    from training.m691_training import _m69_source

    if path == SOURCE:
        return _m69_source(device)
    from scripts.m693_overfit import load_candidate

    return load_candidate(path, device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=SOURCE)
    parser.add_argument('--before', type=Path)
    parser.add_argument('--freeze', type=Path, required=True)
    parser.add_argument('--mode', choices=('gradients', 'causal'), required=True)
    parser.add_argument('--groups', type=int, choices=(2, 4, 8, 16), default=4)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    output = args.output.absolute()
    if output.exists() or not output.is_relative_to(EXPERIMENTS) or output.resolve() != output:
        raise ValueError('Choose a new output in experiments/m6_9_3')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_training import _configure_cuda, _runtime
    from training.m69_grounding import suite_sha256
    from training.m693_data import build_cases
    from training.resources import ResourceMonitor

    config, freeze = load_freeze(args.freeze)
    runtime = _runtime()
    _configure_cuda(config['training']['seed'])
    before_cache = check_archived_cache(config)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cases = build_cases('train', 2, tokenizer)
    if suite_sha256(cases) != freeze['suites']['train_2']['sha256']:
        raise ValueError('Train fixture differs from the freeze')
    pairs = select_pairs(cases, args.groups)
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.start()
    start = time.monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    result = {'status': 'FAIL', 'mode': args.mode, 'source': ref(args.checkpoint), 'precision': runtime,
              'fla': fla_origin(), 'historical_m652_gate': 'FAIL', 'geometry': list(GEOMETRY),
              'optimizer_updates': 0, 'holdout_opened': False, 'autotune_before': before_cache,
              'freeze': ref(args.freeze), 'code': ref(Path(__file__))}

    def check():
        snapshot = monitor.snapshot()
        if (time.monotonic() - start > 420 or snapshot['memory_limit_exceeded']
                or snapshot['telemetry_status'] != 'nvml'):
            raise RuntimeError('Mechanism probe exceeded its finite resource limit')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        model, _ = load_checkpoint(args.checkpoint.absolute(), 'cuda:0')
        if model.bridge_reader is not None or any(parameter.dtype != torch.float32 for parameter in model.parameters()):
            raise ValueError('Mechanism probes require the FP32 Core with Bridge disabled')
        model.eval()
        if args.mode == 'gradients':
            result.update(alignment_probe(model, pairs, tokenizer, check, config['replay']['weights'],
                                          config['training']['seed']))
        else:
            result.update(causal_probe(model, pairs, tokenizer, check))
        result['observed_backends'] = model.execution_backends()
        result['kda_modes'] = [layer.mixer.layer.mode for kind, layer in zip(model.config.layer_types, model.layers, strict=True)
                               if kind == 'kda']
        if set(result['observed_backends']) != {'fla', 'pytorch_sdpa'} or set(result['kda_modes']) != {'chunk'}:
            raise ValueError('Mechanism probe encountered an unexpected execution backend')
        if args.before:
            before, _ = load_checkpoint(args.before.absolute(), 'cpu')
            result['updates_against'] = ref(args.before)
            result['parameter_delta_norm_by_category'] = parameter_update_norms(model, before)
        result['status'] = 'PASS'
    except BaseException as error:
        result['error'] = str(error)
        raise
    finally:
        result.update(resources=monitor.stop(), wall_s=time.monotonic() - start,
                      autotune_after=check_archived_cache(config))
        write_new(output, result)


if __name__ == '__main__':
    main()
