"""Bidirectional GQA7 activation patches and free generation on open context probes."""
from argparse import ArgumentParser
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from random import Random
from statistics import median
from time import monotonic
import os

from scripts.m696_diagnose import case_from_row, legacy_score, read_jsonl
from scripts.m699_causal import hooks
from scripts.m699_diagnose import CONFIG, GEOMETRY, LIMIT, SEEDS
from training.m51_engine import tensor_hash
from training.m52_generation import ByteLevelCodec
from training.m68_data import encode_document
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_data import BindingCase
from training.m691_protocol import checked_ref, read
from training.m69_grounding import _words


OLD = ROOT/'experiments/m6_9_9'
OUT = ROOT/'experiments/m6_9_10'
DESIGN_SEED = 6910_711
LANGUAGES = ('ru', 'en')
FORM = {
    'ru': (('Реестр дежурной смены.', 'У записи [{key}] отметка «{value}».',
            'Какая отметка у записи [{query}]? Укажи только её.'),
           ('В комнате для сверки журналов висел список отметок.',
            'Когда открыли карточку [{key}], там прочли «{value}».',
            'Затем понадобилась отметка из карточки [{query}]. Назови её без объяснения.')),
    'en': (('Shift desk register.', 'Record [{key}] shows the mark «{value}».',
            'Which mark is in record [{query}]? Give only the mark.'),
           ('A group checked several slips in the archive room.',
            'On opening slip [{key}], they read «{value}».',
            'They then needed the mark from slip [{query}]. Give the mark alone.')),
}
WORDS = {
    'ru': ('лодка термос табурет чердак челнок шпиль гранит янтарь флюгер флакон алюминий '
           'веретено ветошь рейка джут гобелен сурик настил затон карниз гнездо самовар карман '
           'седло витраж полынь морошка галька мята ворота полог ковш ящик прибой песок').split(),
    'en': ('attic basalt bobbin canopy cellar chisel cinder clover copper dovetail flint fresco '
           'garnet gourd gravel hopper indigo jute kettle lichen mortar nettle opal pebble prism '
           'quartz rafters rattan rivet slate spade sprig thimble tiller vellum wick yarrow').split(),
}


def fresh(path):
    result = Path(path).absolute()
    if result.resolve() != result or not result.is_relative_to(OUT) or result == OUT or result.exists():
        raise ValueError('Use a fresh local M6.9.10 mechanism directory')
    return result


def reference_ids(case, tokenizer, answer=None):
    selected = case if answer is None else replace(case, answer=answer)
    doc = encode_document(tokenizer, selected.messages)
    return doc['labels'][doc['prompt_tokens'] - 1:-1].tolist()


def historical(endpoint, tokenizer, seed):
    pin = read(checked_ref(endpoint['readout']))['grounding']['records']
    rows = read_jsonl(pin)
    strata = defaultdict(list)
    for row in rows:
        if row['view'] == '4_verified' and row['position'] is not None:
            case = case_from_row(row)
            target = row['reference_token_ids'][0]
            if any(key != case.query_key and reference_ids(case, tokenizer, value)[0] != target
                   for key, value in case.facts):
                strata[case.language, bool(row['score']['full_answer_correct'])].append((case, row))
    rng = Random(DESIGN_SEED + seed)
    selected, eligible = [], {}
    for language in LANGUAGES:
        for correct in (True, False):
            candidates = strata[language, correct].copy()
            rng.shuffle(candidates)
            eligible[f'{language}/{correct}'] = len(candidates)
            picked = 0
            for case, row in candidates:
                if case.group_id in {prior.group_id for prior, _ in selected}:
                    continue
                selected.append((case, row))
                picked += 1
                if picked == 4:
                    break
            if picked != 4:
                raise ValueError('Historical open-dev sampling stratum lacks four unique groups')
    return selected, pin, eligible


def independent(tokenizer, seed, lexicon):
    selected = []
    rng = Random(DESIGN_SEED + 2 * seed)
    for lang_index, language in enumerate(LANGUAGES):
        reserved = {_words(word) for bucket in lexicon['pools']['holdout'][language].values() for word in bucket}
        words = [word for word in WORDS[language] if _words(word) not in reserved]
        for index in range(8):
            count = 2 + index % 3
            style = index % 2
            heading, record, ask = FORM[language][style]
            stem = f'QX-{seed % 10000:04d}-{lang_index}{index:02d}'
            keys = tuple(f'{stem}-{suffix}' for suffix in rng.sample('ABCD', count))
            for _ in range(96):
                values = tuple(rng.sample(words, count))
                first_ids = [tokenizer.encode_user_text(word)[0] for word in values]
                if len(set(first_ids)) == count:
                    break
            else:
                raise ValueError('Independent diagnostic cannot allocate distinct first tokens')
            records = tuple(zip(keys, values, strict=True))
            context = '\n'.join((heading, *(record.format(key=key, value=value) for key, value in records)))
            index_in_records = rng.randrange(count)
            query = keys[index_in_records]
            group = f'6910-mechanism-{language}-{seed}-{index}'
            case = BindingCase(group+'-target', group, 'dev', language, 'retrieval', 'opaque_identifier',
                               query, records, None, context+'\n'+ask.format(query=query), values[index_in_records],
                               'base', 0, index_in_records, 0, context, None)
            selected.append((case, {'format': 'unseen_prose' if style else 'unseen_records'}))
    return selected


def reordered(case):
    heading, *records = case.context.splitlines()
    if len(records) != len(case.facts) or not case.prompt.startswith(case.context+'\n'):
        raise ValueError('Mechanistic record reorder requires a clear per-record line')
    context = '\n'.join((heading, *reversed(records)))
    return replace(case, case_id=case.case_id+'::reordered', context=context,
                   prompt=context+case.prompt[len(case.context):], facts=case.facts[::-1],
                   position=len(case.facts)-1-case.position)


def pack(case, tokenizer):
    doc = encode_document(tokenizer, case.messages)
    return doc['input_ids'][:doc['prompt_tokens']].tolist()


def peer_indices(cases, tokenizer, seed):
    rng = Random(DESIGN_SEED + 3 * seed)
    peers = []
    for i, case in enumerate(cases):
        same_language = [j for j, cand in enumerate(cases)
                         if cand.language == case.language and cand.group_id != case.group_id]
        distinct = [j for j in same_language if _words(cases[j].answer) != _words(case.answer)
                    and reference_ids(cases[j], tokenizer)[0] != reference_ids(case, tokenizer)[0]]
        peers.append(rng.choice(distinct or same_language))
    return peers


def forward(model, tokenizer, layer, ids, check, given=None):
    """Decode each full prefix again and patch only its fixed pre-answer position."""
    import torch
    from scripts.m691_evaluate import decode_batch
    from training.m68_inference import full_prefix

    device = next(model.parameters()).device
    rows = torch.arange(len(ids), device=device)
    positions = torch.tensor([len(prompt) - 1 for prompt in ids], device=device)
    capture = {}

    def hook(_):
        def apply(_module, _inputs, output):
            if given is None:
                if 'activations' not in capture:
                    capture['activations'] = output[rows, positions].clone()
                return None
            patched = output.clone()
            patched[rows, positions] = given
            return patched
        return apply

    def step(inputs):
        output = full_prefix(model, inputs, dispatch='chunk', precision='bf16')
        if 'logits' not in capture:
            capture['logits'] = output[rows, positions].float().clone()
        return output

    with hooks({'gqa/07': layer}, hook):
        capture['generated'] = decode_batch(step, ids, device=device, batch_size=GEOMETRY[0],
                                            length=GEOMETRY[1], limit=LIMIT, check=check)
    return capture


def run_cohort(model, tokenizer, codec, layer, selected, seed, check):
    cases = [case for case, _ in selected]
    recipients = {'original': cases, 'reordered': [reordered(case) for case in cases]}
    ids = {mode: [pack(case, tokenizer) for case in subset] for mode, subset in recipients.items()}
    scores = {mode: forward(model, tokenizer, layer, ids[mode], check) for mode in recipients}
    peers = peer_indices(cases, tokenizer, seed)
    modes = {
        'reordered_to_original': ('original', 'reordered', False),
        'original_to_reordered': ('reordered', 'original', False),
        'clean_to_clean_original': ('original', 'original', False),
        'clean_to_clean_reordered': ('reordered', 'reordered', False),
        'irrelevant_to_original': ('original', 'reordered', True),
        'irrelevant_to_reordered': ('reordered', 'original', True),
    }
    for name, (receiver, donor, irrelevant) in modes.items():
        activations = scores[donor]['activations']
        scores[name] = forward(model, tokenizer, layer, ids[receiver], check,
                               activations[peers] if irrelevant else activations)
    rows = []
    for i, (case, archive) in enumerate(selected):
        baseline = scores['original']['logits'][i]
        target_id = reference_ids(case, tokenizer)[0]
        options = [(value, reference_ids(case, tokenizer, value)[0]) for key, value in case.facts if key != case.query_key]
        rival, rival_id = max(((value, index) for value, index in options if index != target_id),
                              key=lambda item: float(baseline[item[1]]))
        observed = {}
        for mode, score in scores.items():
            receiver = modes[mode][0] if mode in modes else mode
            token_ids, stop = score['generated'][i]
            text = codec.literal_bytes(token_ids).decode('utf-8', errors='replace')
            logits = score['logits'][i]
            logp = logits.log_softmax(-1)
            control = scores[receiver]['logits'][i]
            observed[mode] = {'tokens': token_ids, 'stop_reason': stop, 'text': text,
                              'correct': legacy_score(recipients[receiver][i], text)['full_answer_correct'],
                              'exact_value_bytes': text == case.answer,
                              'target_first_token_logp': float(logp[target_id]),
                              'rival_first_token_logp': float(logp[rival_id]),
                              'margin': float(logits[target_id]-logits[rival_id]),
                              'max_abs_answer_boundary_logit_delta': float((logits-control).abs().max())}
        if 'token_ids' in archive and (archive['prompt_ids'] != ids['original'][i]
                                       or archive['token_ids'] != observed['original']['tokens']):
            raise ValueError(f'The archived free generation did not reproduce for {case.case_id}')
        for receiver in recipients:
            control = observed['clean_to_clean_'+receiver]
            independent = observed[receiver]
            if (control['max_abs_answer_boundary_logit_delta'] != 0 or control['tokens'] != independent['tokens']
                    or control['stop_reason'] != independent['stop_reason']):
                raise ValueError(f'Clean-to-clean identity failed for {case.case_id}/{receiver}')
        rows.append({'original': asdict(case), 'reordered': asdict(recipients['reordered'][i]),
                     'body': archive.get('format', 'archived_M699_open_dev'), 'rival': rival,
                     'scored_first_tokens': [target_id, rival_id], 'original_prompt_ids': ids['original'][i],
                     'reordered_prompt_ids': ids['reordered'][i], 'irrelevant_donor': cases[peers[i]].case_id,
                     'modes': observed})
    return rows


def summarize(rows):
    def metrics(cohort):
        comparisons = {'reordered_to_original': 'original', 'original_to_reordered': 'reordered',
                       'irrelevant_to_original': 'original', 'irrelevant_to_reordered': 'reordered'}
        comparisons.update({'clean_to_clean_original': 'original', 'clean_to_clean_reordered': 'reordered'})
        results = {}
        for mode, receiver in comparisons.items():
            pairs = [(row['modes'][mode], row['modes'][receiver]) for row in cohort]
            results[mode] = {
                'rows': len(pairs), 'median_margin_delta_nats': median(a['margin']-b['margin'] for a,b in pairs),
                'greedy_answer_changed': sum(a['tokens'] != b['tokens'] for a,b in pairs),
                'free_correct': sum(a['correct'] for a,b in pairs),
                'baseline_free_correct': sum(b['correct'] for a,b in pairs),
                'free_correct_gains': sum(a['correct'] and not b['correct'] for a,b in pairs),
                'free_correct_losses': sum(b['correct'] and not a['correct'] for a,b in pairs),
                'margin_sign_changes': sum((a['margin'] > 0) != (b['margin'] > 0) for a,b in pairs),
            }
        return results

    return {'all': metrics(rows), **{name: metrics(cohort) for flag, name in ((True, 'original_correct'), (False, 'original_error'))
                                     if (cohort := [row for row in rows if row['modes']['original']['correct'] == flag])}}


def main(path):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m691_training import _configure_cuda, _runtime
    from training.m698_protocol import checked_cache
    from training.m698_training import load_locked
    from training.resources import ResourceMonitor

    config = read(CONFIG)
    freeze = read(ROOT/'experiments/m6_9_8/freeze-v1.json')
    lexicon = read(checked_ref(freeze['tokenizer_lexicon']))
    selection_path = OLD/'selection-v1.json'
    endpoints = read(selection_path)['endpoints']
    history = read(OLD/'final-v1.json')
    if (history['criteria']['promotion'], history['held']['status']) != ('FAIL', 'CLOSED_DEV_GATE'):
        raise ValueError('Historical M6.9.9 result has changed')
    path = fresh(path)
    path.mkdir(mode=0o700)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    prepared = {}
    for seed in SEEDS:
        name = f'D1-{seed}'
        endpoint = endpoints[name]
        if history['checkpoints'][name]['endpoint'] != endpoint['checkpoint'] or endpoint['verification']['status'] != 'PASS':
            raise ValueError(f'Unverified source checkpoint for {name}')
        archived, pin, strata = historical(endpoint, tokenizer, seed)
        authored = independent(tokenizer, seed, lexicon)
        prepared[name] = (archived, authored, pin, strata)
    fixture = path/'frozen-cohorts.json'
    write_new(fixture, {'seed': DESIGN_SEED, 'source': ref(selection_path), 'by_seed': {
        name: {'historical_source': pin, 'eligible': strata, 'historical': [asdict(case) for case,_ in archived],
               'fresh': [{**asdict(case),'format': meta['format']} for case,meta in authored]}
        for name,(archived, authored, pin, strata) in prepared.items()}})
    cache = checked_cache(config)
    _configure_cuda(DESIGN_SEED)
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    started = monotonic()
    monitor.start()

    def check():
        sample = monitor.snapshot()
        if sample['telemetry_status'] != 'nvml' or sample['memory_limit_exceeded'] or monotonic()-started > 540:
            raise RuntimeError('Mechanistic CUDA audit exceeded its runtime envelope')

    combined = defaultdict(list)
    traces = {}
    try:
        for seed in SEEDS:
            name = f'D1-{seed}'
            endpoint = endpoints[name]
            model, _ = load_locked(checked_ref(endpoint['checkpoint']))
            model.eval().requires_grad_(False)
            before = tensor_hash(model)
            layer = model.layers[7].mixer
            if model.config.layer_types[7] != 'gqa':
                raise ValueError('Requested layer 7 is not GQA in this fixture')
            archived, authored, _, _ = prepared[name]
            groups = {'historical_open_dev': run_cohort(model, tokenizer, codec, layer, archived, seed, check),
                      'new_contexts': run_cohort(model, tokenizer, codec, layer, authored, seed+1, check)}
            if tensor_hash(model) != before:
                raise ValueError(f'Mechanistic comparison changed a checkpoint at {name}')
            destination = path/f'{name}.json'
            write_new(destination, {'checkpoint': endpoint['checkpoint'], 'parameter_sha256': before, 'cohorts': groups})
            traces[name] = {'artifact': ref(destination), 'by_cohort': {key: summarize(rows) for key,rows in groups.items()}}
            for cohort, rows in groups.items():
                combined[cohort].extend(rows)
            del layer, model
            torch.cuda.empty_cache()
            print(f'{name} completed two cohorts, 64 exact clean-to-clean generations', flush=True)
    finally:
        resources = monitor.stop()
    if checked_cache(config) != cache:
        raise ValueError('Qualified private Triton cache manifest changed')
    write_new(path/'result.json', {'kind': 'alice.m6910.gqa7-bidirectional.v1', 'status': 'PASS', 'fixture': ref(fixture),
        'runtime': _runtime(), 'cache': cache, 'resources': resources, 'wall_s': monotonic()-started,
        'archived_exact_free_reproductions': sum(len(rows) for rows in (combined['historical_open_dev'],)),
        'exact_identity_checks': 2*sum(map(len, combined.values())), 'traces': traces,
        'summary': {name: summarize(rows) for name,rows in combined.items()},
        'site': 'zero-indexed native GQA layer 7 mixer output at the fixed original pre-answer position',
        'scope': 'Seeded draws without replacement in archived correct/error and RU/EN strata. New contexts are sampled '
                 'independently of outcomes, with correct/error stratification after actual unpatched free decoding. '
                 'Unrelated donors are separate context groups in the matching language. Both swap directions recompute '
                 'the full prefix with qualified chunk dispatch at every free greedy step. No activation patch persists, '
                 'and no final or previously held fixture is read. Positive findings condition on these samples and site.'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    main(parser.parse_args().output)
