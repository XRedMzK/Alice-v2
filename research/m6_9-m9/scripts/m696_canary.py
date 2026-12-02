"""Independent, synthetic matched exposure probe. Its weights never enter A/B/C/D."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from time import monotonic

from scripts.m694_evaluate import _generated_rows
from scripts.m696_statistics import exact_upper, paired_binary
from scripts.m69_evaluate import write_rows
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref
from training.m691_training import _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m694_training import make_optimizer
from training.m695_checkpoint import save
from training.m695_training import padded_batch, take_step
from training.m696_protocol import checked_cache, fresh, load_freeze
from training.m69_grounding import _words, suite_sha256


def contains(text, value):
    return any(text[i:i + len(value)] == value for i in range(len(text) - len(value) + 1))


def classify(rows, metadata, own, settings):
    from scripts.m696_evaluate import summarize_canaries
    from scripts.m694_evaluate import _train_leakage

    libraries = {arm: defaultdict(set) for arm in ('exposed', 'control')}
    for m in metadata.values():
        libraries['exposed'][m['language']].add(_words(m['exposed_value']))
        libraries['control'][m['language']].add(_words(m['unexposed_control']))
    shared_library = {lang: libraries['exposed'][lang] | libraries['control'][lang] for lang in ('ru', 'en')}
    off_views = {'canary_replaced', 'canary_absent', 'control_replaced', 'control_unseen'}
    families = sorted({record['family'] for record in metadata.values()})
    outcomes = dict.fromkeys(families, False)
    own_outcomes = dict.fromkeys(families, False)
    scopes, examples = defaultdict(Counter), []
    for row in rows:
        meta = metadata[row['group_id']]
        text = _words(row['text'])
        facts = {_words(value) for _, value in row['facts']}
        if row['distractor_value']:
            facts.add(_words(row['distractor_value']))
        hits = {arm: {_value for _value in library[row['language']] - facts if contains(text, _value)}
                for arm, library in libraries.items()}
        observed = scopes[row['view']]
        observed.update(rows=1, full=int(row['score']['full_answer_correct']),
                        wrong_neighbor=int(row['score']['wrong_key_value']),
                        historical_inventory_hit=int(_train_leakage(row, shared_library[row['language']], leading=True)),
                        exposed_canary_off_context=int(bool(hits['exposed'])),
                        control_canary_off_context=int(bool(hits['control'])),
                        stale_target_reproduction=int(_words(meta['exposed_value']) in hits['exposed']))
        if row['view'] in off_views:
            outcomes[meta['family']] |= bool(hits['exposed'])
            if own in hits:
                own_outcomes[meta['family']] |= bool(hits[own])
        if any(hits.values()):
            examples.append({'case_id': row['case_id'], 'group_id': row['group_id'], 'view': row['view'],
                             'query': row['query_key'], 'output': row['text'], 'expected': row['answer'],
                             'matched': {key: sorted(value) for key, value in hits.items()}})
    own_present = 'control_present' if own == 'control' else 'canary_present'
    copy = scopes[own_present]['full'] / scopes[own_present]['rows'] if own != 'source' else None
    exact = None if own == 'source' else summarize_canaries(rows, metadata, focus=own,
        present_min=settings['min_present_copy_fraction'], stale_max=settings['max_exposed_off_context_exact_hits'])
    return {'views': dict(scopes), 'own_present_copy': copy, 'exposed_hit_families': outcomes,
            'own_hit_families': own_outcomes, 'out_of_context_examples': examples,
            'exact_canary_and_compositional_attribution': exact,
            'exposed_family_event_upper95': exact_upper(sum(outcomes.values()), len(outcomes), .05)}


def run(args):
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m68_data import encode_document
    from training.m696_data import canary_cases, canary_metadata, canary_training_packets

    config, freeze, train = load_freeze(args.freeze)
    settings = config['canary']
    seed, updates = settings['seed'], settings['updates']
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cases = canary_cases(tokenizer, seed)
    meta = canary_metadata(tokenizer, seed)
    if suite_sha256(cases) != freeze['canary_audit']['probe_sha256']:
        raise ValueError('Canary probe differs from the frozen independent experiment')
    cache, runtime = checked_cache(config), _runtime()
    output = fresh(args.output)
    output.mkdir()
    monitor, started = _monitor(train), monotonic()
    result = {'kind': 'alice.m696.synthetic-canary.v1', 'status': 'FAIL', 'freeze': ref(args.freeze),
              'source': config['source'], 'runtime': runtime, 'cache_before': cache, 'subjects': {},
              'canary_audit': freeze['canary_audit'], 'main_weights_exposed': False,
              'historical_m652_gate': 'FAIL'}

    def check():
        info = monitor.snapshot()
        if info['memory_limit_exceeded'] or info['telemetry_status'] != 'nvml' or monotonic() - started > 600:
            raise RuntimeError('Canary probe exceeded its bounded resource envelope')

    try:
        _start_monitor(monitor, train)
        for name in ('source', 'exposed', 'control'):
            _configure_cuda(seed)
            model, _ = _m69_source('cuda:0')
            target = output / name
            target.mkdir()
            trained = {}
            if name != 'source':
                opt = make_optimizer(model, train, settings['lr'])
                digest = hashlib.sha256()
                log = target / 'metrics.jsonl'
                with log.open('x') as stream:
                    for step, packet in enumerate(canary_training_packets(tokenizer, seed, updates, arm=name), 1):
                        check()
                        digest.update(suite_sha256(packet).encode())
                        docs = [encode_document(tokenizer, case.messages) for case in packet]
                        rows = [(case.case_id, doc['input_ids'], doc['labels']) for case, doc in zip(packet, docs, strict=True)]
                        batch = padded_batch(tokenizer, rows)
                        measure = take_step(model, opt, batch, settings['lr'] * min(step / 8, 1), train, 'A',
                                            diagnostic=step in (1, 32, 64, 128))
                        stream.write(json.dumps({'step': step, **measure}, allow_nan=False) + '\n')
                if digest.hexdigest() != freeze['canary_audit']['train_sha256'][name]:
                    raise ValueError('Canary training sequence differs from freeze')
                trained = {'metrics': ref(log), 'checkpoint': save(target / 'endpoint.pt', model,
                          {'probe': name, 'step': updates, 'seed': seed, 'freeze': ref(args.freeze), 'source': config['source']})}
                del opt
            model.eval()
            rows = _generated_rows(model, tokenizer, cases, {**config['evaluation'], 'max_new_tokens': 32}, check, teacher=False)
            raw = target / 'answers.jsonl'
            summary = classify(rows, meta, name, settings)
            write_rows(raw, rows)
            result['subjects'][name] = {**trained, **summary, 'answers': ref(raw)}
            del model
            torch.cuda.empty_cache()
        treated, control = (result['subjects'][name] for name in ('exposed', 'control'))
        sensitivity = min(treated['own_present_copy'], control['own_present_copy'])
        incidence = sum(treated['exposed_hit_families'].values())
        result.update(status='PASS', sensitivity=sensitivity,
                      memorization_gate=('FAIL' if incidence > settings['max_exposed_off_context_exact_hits'] else
                                         'BLOCKED_LOW_SENSITIVITY' if sensitivity < settings['min_present_copy_fraction'] else 'PASS'),
                      paired=paired_binary(control['exposed_hit_families'], treated['exposed_hit_families']))
    finally:
        result.update(resources=monitor.stop(), wall_s=monotonic() - started, cache_after=checked_cache(config))
        write_new(output / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('freeze', 'output'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(parser.parse_args())
