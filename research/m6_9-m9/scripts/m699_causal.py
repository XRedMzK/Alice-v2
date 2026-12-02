"""Bounded activation swaps through the intact BF16 chunk Core."""
from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import monotonic
import os

from scripts.m696_diagnose import case_from_row, token_spans
from scripts.m699_diagnose import CONFIG, GEOMETRY, boundary, fresh, render, SEEDS
from training.m52_generation import ByteLevelCodec
from training.m68_data import encode_document
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m69_grounding import _words


FAMILIES = ('ru-1bpe', 'en-novel-simple', 'hard-key')
POSITIONS = ('answer_boundary', 'queried_key_end', 'target_value_end', 'neighbor_value_end')


def core_sites(model):
    sites = {f'attnres/{i:02}': layer for i, layer in enumerate(model.depth_mixes)}
    for i, (kind, layer) in enumerate(zip(model.config.layer_types, model.layers, strict=True)):
        sites[f'{kind}/{i:02}'] = layer.mixer
        sites[f'ffn/{i:02}'] = layer.ffn
    return sites


def related(row):
    trial = row['interventions']['original']
    if trial['score']['full_answer_correct'] or trial['case']['position'] is None:
        return None
    answer = trial['case']['answer']
    expected = next(item for item in trial['candidates'] if item['value'] == answer)
    candidates = [item for item in trial['candidates'] if item['role'] == 'neighbor'
                  and item['response_ids'][0] != expected['response_ids'][0]]
    neighbor = max(candidates, key=lambda candidate: candidate['first_token_logp'], default=None)
    if neighbor is None or neighbor['first_token_logp'] <= expected['first_token_logp']:
        return None
    case = case_from_row(trial['case'])
    neighbor_key = next(key for key, value in case.facts if value == neighbor['value'])
    return case, neighbor_key, tuple(item['response_ids'][0] for item in (expected, neighbor))


def cohort(rows):
    strata = defaultdict(list)
    for row in rows:
        if row['family'] in FAMILIES and related(row) is not None:
            strata[row['family']].append(row)
    picked = []
    for kind in FAMILIES:
        def priority(row):
            reverse = row['interventions'].get('reverse')
            return (not (reverse and reverse['score']['full_answer_correct']), sha256(row['case_id'].encode()).digest())
        universe = sorted(strata[kind], key=priority)
        used = set()
        for row in universe:
            if row['interventions']['original']['case']['group_id'] in used:
                continue
            picked.append(row)
            used.add(row['interventions']['original']['case']['group_id'])
            if len(used) == 2:
                break
    return picked


def anchor_positions(case, neighbor_key, tokenizer, codec, doc):
    prefix = doc['input_ids'][:doc['prompt_tokens']].tolist()
    value_spans = boundary(case, doc, tokenizer, codec)
    spans = token_spans(codec, prefix)
    char = doc['prompt'].rindex(case.query_key)
    end = len(doc['prompt'][:char + len(case.query_key)].encode())
    target = next(item for item in value_spans if item['key'] == case.query_key)
    rival = next(item for item in value_spans if item['key'] == neighbor_key)

    def anchor(end):
        return next(item['index'] for item in spans if item['byte_start'] < end <= item['byte_end'])

    return dict(zip(POSITIONS, (len(prefix) - 1, anchor(end), anchor(target['byte_span'][1]),
                                anchor(rival['byte_span'][1])), strict=True))


def donors(row, rows, tokenizer, codec):
    original, neighbor, ids = related(row)
    swap = {original.query_key: dict(original.facts)[neighbor], neighbor: original.answer}
    reversed_context = render(original, 'reverse', facts=original.facts[::-1])
    peer = min((case_from_row(other['interventions']['original']['case']) for other in rows
                if other['interventions']['original']['case']['language'] == original.language
                and other['interventions']['original']['case']['group_id'] != original.group_id
                and other['interventions']['original']['case']['position'] is not None
                and len(other['interventions']['original']['case']['facts']) == len(original.facts)),
               key=lambda case: sha256(f'{original.group_id}\0{case.group_id}'.encode()).digest())
    peer_rival = next(key for key, _ in peer.facts if key != peer.query_key)
    prompts = {'original': (original, neighbor), 'reordered': (reversed_context, neighbor),
               'query_swap': (render(original, 'switch_query', query=neighbor), original.query_key),
               'value_swap': (render(original, 'exchange_values', facts=tuple((key, swap.get(key, value))
                                                                               for key, value in original.facts)), neighbor),
               'unrelated': (peer, peer_rival)}
    material = {}
    for label, (case, competitor) in prompts.items():
        doc = encode_document(tokenizer, case.messages)
        anchors = anchor_positions(case, competitor, tokenizer, codec, doc)
        if label == 'query_swap':
            anchors['target_value_end'], anchors['neighbor_value_end'] = anchors['neighbor_value_end'], anchors['target_value_end']
        material[label] = {'case_id': case.case_id, 'prompt': case.prompt, 'answer': case.answer,
                          'prompt_ids': doc['input_ids'][:doc['prompt_tokens']].tolist(), 'anchors': anchors}
    return {'case_id': original.case_id, 'family': row['family'], 'tokens': ids, 'prompts': material}


@contextmanager
def hooks(modules, function):
    handles = [layer.register_forward_hook(function(name)) for name, layer in modules.items()]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def forward(model, tokenizer, items, tokens):
    import torch
    from training.m68_inference import full_prefix

    batch = torch.full(GEOMETRY, tokenizer.pad_token_id, dtype=torch.long, device='cuda')
    for index, item in enumerate(items):
        ids = item['prompt_ids']
        if len(ids) > GEOMETRY[1]:
            raise ValueError('Mechanistic counterfactual exceeded qualified geometry')
        batch[index, :len(ids)] = torch.as_tensor(ids, device='cuda')
    output = full_prefix(model, batch, dispatch='chunk', precision='bf16')
    logits = output[list(range(len(items))), [len(item['prompt_ids']) - 1 for item in items]].float()
    values = logits.gather(1, torch.as_tensor(tokens, device='cuda'))
    return (values[:, 0] - values[:, 1]).tolist()


def capture(model, tokenizer, examples, modules, name):
    saved = {}
    items = [entry['prompts'][name] for entry in examples]
    def record(site):
        def take(_, __, output):
            positions = [[item['anchors'][anchor] for anchor in POSITIONS] for item in items]
            saved[site] = output[[[i] for i in range(len(items))], positions].clone()
            saved[site + '/random'] = output[list(range(len(items))),
                [2 + int(sha256(item['case_id'].encode()).hexdigest(), 16) % max(1, item['anchors']['target_value_end'] - 3)
                 for item in items]].clone()
        return take
    with hooks(modules, record):
        base = forward(model, tokenizer, items, [entry['tokens'] for entry in examples])
    return base, saved


def intervention(model, tokenizer, examples, sites, captured, check):
    import torch
    from torch.nn.functional import cosine_similarity

    modes = {'reorder-to-original': ('reordered', 'original', False),
             'query-to-original': ('query_swap', 'original', False),
             'value-to-original': ('value_swap', 'original', False),
             'irrelevant-donor': ('unrelated', 'original', False),
             'random-position': ('reordered', 'original', True),
             'clean-to-clean': ('reordered', 'reordered', False)}
    trials = defaultdict(dict)
    for site, layer in sites.items():
        position_set = ('answer_boundary',) if not site.startswith('attnres/') else POSITIONS
        for anchor in position_set:
            slot = POSITIONS.index(anchor)
            for label, (donor, receiver, random) in modes.items():
                # Negative controls are compared on the same anchor at all sites.
                if label in ('random-position', 'clean-to-clean', 'irrelevant-donor') and anchor != 'answer_boundary':
                    continue
                values = captured[donor][1][site + '/random'] if random else captured[donor][1][site][:, slot]
                items = [entry['prompts'][receiver] for entry in examples]
                indices = [item['anchors'][anchor] for item in items]
                def make(_):
                    def patch(module, args, output):
                        output = output.clone()
                        output[list(range(len(items))), indices] = values
                        return output
                    return patch
                check()
                with hooks({site: layer}, make):
                    scores = forward(model, tokenizer, items, [entry['tokens'] for entry in examples])
                for i, (example, margin) in enumerate(zip(examples, scores, strict=True)):
                    name = f'{site}/{anchor}'
                    trials[example['case_id']].setdefault(name, {})[label] = {
                        'first_token_margin': margin, 'delta_margin': margin - captured[receiver][0][i]}
        for name, index in ((name, i) for i, name in enumerate(POSITIONS)):
            original = captured['original'][1][site][:, index].float()
            switched = captured['query_swap'][1][site][:, index].float()
            shuffled = captured['value_swap'][1][site][:, index].float()
            vectors = captured['original'][1][site].float()
            distance = 1 - cosine_similarity(vectors[:, POSITIONS.index('target_value_end')],
                                             vectors[:, POSITIONS.index('neighbor_value_end')])
            measurements = torch.stack(((original - switched).norm(dim=-1), (original - shuffled).norm(dim=-1), distance), 1)
            for example, (dq, dv, separability) in zip(examples, measurements.tolist(), strict=True):
                trials[example['case_id']].setdefault(f'{site}/{name}', {})['descriptive_residual'] = {
                    'query_change_l2': dq, 'value_change_l2': dv, 'target_neighbor_cosine_distance': separability}
    return trials


def run(audit, output):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_training import _configure_cuda, _runtime
    from training.m698_protocol import checked_cache
    from training.m698_training import load_locked
    from training.resources import ResourceMonitor

    output = fresh(output)
    diagnostic = read(audit)
    if diagnostic['kind'] != 'alice.m699.readout-diagnosis.v1' or diagnostic['status'] != 'PASS':
        raise ValueError('Causal audit requires qualified direct diagnostic traces')
    config = read(CONFIG)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    cache = checked_cache(config)
    _configure_cuda(69902)
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.start()
    started = monotonic()
    output.mkdir(mode=0o700)
    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        def check():
            state = monitor.snapshot()
            if state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded'] or monotonic() - started > 700:
                raise RuntimeError('Causal audit exceeded its CUDA telemetry, memory or duration envelope')
        results = {}
        for seed in SEEDS:
            name = f'D1-{seed}'
            pin = diagnostic['by_endpoint'][name]['artifact']
            endpoint = read(checked_ref(pin))
            rows = endpoint['records']
            examples = [donors(row, rows, tokenizer, codec) for row in cohort(rows)]
            if not examples:
                raise ValueError(f'No trace with a true first-token neighbor preference at {name}')
            model, _ = load_locked(checked_ref(endpoint['checkpoint']))
            model.eval()
            modules = core_sites(model)
            captured = {label: capture(model, tokenizer, examples, modules, label) for label in examples[0]['prompts']}
            results_by_site = intervention(model, tokenizer, examples, modules, captured, check)
            controls, max_deltas = defaultdict(list), defaultdict(list)
            for i, example in enumerate(examples):
                example['donor_first_token_margins'] = {label: result[0][i] for label, result in captured.items()}
                example['sites'] = results_by_site[example['case_id']]
                for site, values in example['sites'].items():
                    for mode, metrics in values.items():
                        if mode != 'descriptive_residual':
                            max_deltas[f'{site.split("/")[0]}/{mode}'].append(abs(metrics['delta_margin']))
                            if mode == 'clean-to-clean':
                                controls[mode].append(metrics['delta_margin'])
            if any(delta != 0 for delta in controls['clean-to-clean']):
                raise ValueError(f'Identity activation patch changed margin at {name}')
            destination = output/f'{name}.json'
            write_new(destination, {'checkpoint': endpoint['checkpoint'], 'source': pin, 'rows': examples})
            results[name] = {'rows': len(examples), 'artifact': ref(destination),
                             'identity_controls': len(controls['clean-to-clean']),
                             'effect_size_nats': {key: {'median_absolute_delta': median(values),
                                                       'maximum_absolute_delta': max(values)}
                                                  for key, values in max_deltas.items()}}
            del captured, model
            torch.cuda.empty_cache()
            print(f'{name}: {len(examples)} mechanistic cases, {len(controls["clean-to-clean"])} exact controls', flush=True)
    finally:
        resources = monitor.stop()
    if checked_cache(config) != cache:
        raise ValueError('Fixed Triton cache changed in causal audit')
    write_new(output/'result.json', {'status': 'PASS', 'kind': 'alice.m699.activation-patch.v1',
        'diagnostic': ref(audit), 'code': ref(Path(__file__)), 'by_endpoint': results, 'runtime': _runtime(),
        'cache': cache, 'resources': resources, 'wall_s': monotonic()-started,
        'scope': 'Purposefully selected D1 neighbor preference errors with different first tokens. Signed score is '
                 'original correct minus the original neighbor logit, equal to their logp difference. This localizes '
                 'individual readout pathways conditionally, without a population causal claim.',
        'recurrence': 'Whole-prefix BF16 chunk recomputes each recipient. Site patches change AttnRes outputs or native '
                      'mixer/FFN outputs at report anchors. No KDA attention-head analogy and no transfer of incompatible '
                      'recurrent states or convolution histories. Any later KDA recomputes recurrence and causal convolution '
                      'from the modified prefix. Patches are restored immediately and do not alter model weights.'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    args = parser.parse_args()
    run(args.diagnostic, args.output)
