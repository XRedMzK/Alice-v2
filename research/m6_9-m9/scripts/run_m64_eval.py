"""Freeze, execute, or analyze bounded M6.4 validation-only literal readouts."""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')


def write_new(path, value):
    from training.checkpoint import atomic_write
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    atomic_write(path, lambda h: h.write(payload))


def education_subset(plan, independent):
    """Descriptive subset of the same real forwards; no extra sample or relabel."""
    from training.m64_eval import _checked_ref
    from training.m53_diagnostics import measure
    if 'education_subset' not in plan:
        return {'status': 'unavailable_in_v1_plan', 'selection_eligible': False}
    proof = json.loads(_checked_ref(plan['education_subset']['receipt']).read_text())
    if (proof.get('kind') != 'alice.m64.education-validation-search.v1' or proof.get('passed') is not True
            or proof.get('entire_existing_validation_metadata_searched') is not True):
        raise ValueError('Complete frozen Education metadata search required')
    selected = proof['selected_windows']
    wanted = {(r['window_index'], r['doc_id'], r['target_start']): r for r in selected}
    records = [r for r in independent['window_records'] if (r['window_index'], r['doc_id'], r['target_start']) in wanted]
    if len(records) != len(wanted):
        raise ValueError('Education rows must all already belong to the actual independent forwards')
    for r in records:
        expected = wanted[r['window_index'], r['doc_id'], r['target_start']]
        if (r['targets'] != expected['target_count'] or expected['qualified_genre'] != 'Education'
                or expected['ancestral_doc_exposure'] != 0 or expected['ancestral_text_exposure'] != 0
                or expected['known_historical_train_family_overlap'] is not False):
            raise ValueError('Actual Education subset differs from frozen safe metadata')
    def total(rows):
        return measure(sum(r['nll_sum'] for r in rows), sum(r['targets'] for r in rows), sum(r['bytes'] for r in rows))
    return {'status': 'available_bounded_existing_metadata_subset', 'total': total(records),
            'by_domain': {d: total([r for r in records if r['domain'] == d]) for d in ('ru', 'en')},
            'windows': len(records), 'unique_documents': len({r['doc_id'] for r in records}),
            'window_records': records, 'selection_eligible': False,
            'scope': plan['education_subset']['scope'], 'receipt_sha256': plan['education_subset']['receipt']['sha256'],
            'not_independent_replication_of_source_panel': True}


def prepare(args):
    """No source acquisition: existing validation bytes and frozen prompts only."""
    from alice.native.tokenizer import NativeTokenizer
    from training.m52_generation import ByteLevelCodec
    from training.m57_evaluation import Panels
    from training.m64_eval import sha, SOURCE_SHA256, TOKENIZER_SHA256, MILESTONES, MODES, safe_panels, load_plan
    tokenizer_path = ROOT / 'models/m3_tokenizer/tokenizer.json'
    tokenizer = NativeTokenizer(tokenizer_path)
    codec = ByteLevelCodec(tokenizer_path)
    def ref(path):
        path = Path(path).resolve()
        return {'path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                'sha256': sha(path), 'bytes': path.stat().st_size}
    independent_receipt = json.loads(args.independent_ancestry.read_text())
    if independent_receipt.get('kind') != 'alice.m64.independent-source-validation.v1':
        raise ValueError('Actual independent-source ancestry receipt required')
    independent_source = independent_receipt.get('source_manifest', {})
    source_path = ROOT / independent_source['path']
    if sha(source_path) != independent_source['sha256']:
        raise ValueError('Independent-source corpus manifest changed')
    indices = independent_receipt['window_indexes']
    if (not isinstance(indices, list) or len(indices) > 32 or len(set(indices)) != len(indices)
            or any(type(i) is not int or i < 0 for i in indices)):
        raise ValueError('At most32 exact existing independent validation windows required')
    from training.m63_corpus import M63Corpus
    import numpy as np
    corpus = M63Corpus(source_path, split='validation')
    independent_root = ROOT / 'data/m6_4/eval-v1'
    independent_root.mkdir(parents=True, exist_ok=False)
    by_domain = {}
    approved = {r['window_index']: r for r in independent_receipt['windows']}
    for index in indices:
        row = corpus.window(index)
        if row['meta'].get('split', 'validation') != 'validation':
            raise PermissionError('An independent panel cannot load train/test rows')
        proof = approved[index]
        meta = row['meta']
        if (any(meta.get(key) != proof[key] for key in ('doc_id', 'source_id', 'domain', 'group_id', 'target_start', 'target_count'))
                or proof.get('ancestral_doc_exposure') != 0 or proof.get('ancestral_source_exposure') != 0
                or proof.get('known_historical_train_family_overlap') is not False):
            raise ValueError('Materialized independent validation row differs from ancestry proof')
        by_domain.setdefault(row['meta']['domain'], []).append(row)
    independent_panels = {}
    for domain, rows in sorted(by_domain.items()):
        name = 'independent_' + domain
        array_path, meta_path = independent_root / (name + '.npz'), independent_root / (name + '.jsonl')
        x = np.stack([r['input_ids'].numpy() for r in rows])
        y = np.stack([r['targets'].numpy() for r in rows])
        b = np.stack([r['target_bytes'].numpy() for r in rows])
        with array_path.open('xb') as handle:
            np.savez(handle, input_ids=x, targets=y, target_bytes=b)
        with meta_path.open('x') as handle:
            for row in rows:
                handle.write(json.dumps(row['meta'], ensure_ascii=False) + '\n')
        def local_ref(path):
            return {'path': path.name, 'sha256': sha(path), 'bytes': path.stat().st_size}
        independent_panels[name] = {'arrays': local_ref(array_path), 'metadata': local_ref(meta_path),
                                    'domain': domain, 'split': 'validation', 'windows': len(rows),
                                    'targets': int((y != -100).sum()), 'target_raw_bytes': int(b.sum())}
    independent_manifest = independent_root / 'manifest.json'
    write_new(independent_manifest, {'kind': 'alice.m64.independent-validation.v1', 'split': 'validation',
                                    'sequence_length': 1024, 'tokenizer_sha256': TOKENIZER_SHA256,
                                    'panels': independent_panels, 'source_manifest': ref(source_path),
                                    'ancestry_receipt': ref(args.independent_ancestry),
                                    'scope': independent_receipt.get('scope', independent_receipt.get('independent_source_scope')),
                                    'closed_test_opened': False})
    plan = {'kind': 'alice.m64.fixed-evaluation.v1', 'stage': 'M6.4', 'frozen_before_GPU_runs': True,
            'source_checkpoint_sha256': SOURCE_SHA256, 'milestones_new_targets': MILESTONES,
            'ordinary_manifest': ref(ROOT / 'data/m5_4/panels-v2/manifest.json'),
            'narrative_manifest': ref(ROOT / 'data/m5_7/narrative-dev-v1/manifest.json'),
            'ancestry': ref(args.ancestry), 'tokenizer': ref(tokenizer_path),
            'independent_manifest': ref(independent_manifest),
            'closed_test_allowed': False, 'closed_test_for_LR_or_checkpoint_selection': False,
            'max_new_tokens': 96, 'modes': MODES, 'repetition_penalty': False, 'format_repair': False,
            'retention': 'all_generation_logits_native_dtype_heldout_per_target_NLL_gold_EOS_4gram_tokens',
            'batch_size': 8, 'primary_endpoint_new_targets': 100_000_000,
            'primary': 'AminusB at fixed100M annealed endpoint; equal macroCE over nine safe RU/EN/CODE position strata',
            'secondary': 'Domain CE/BPB; ordinary micro CE/BPB; narrative/education; new-source status; EOS; literal generation diagnostics',
            'uncertainty': {'replicates': 2000, 'seed': 5157, 'confidence': .95,
                            'ordinary_cluster': 'document within domain, keep positions/supplemental appearances paired',
                            'narrative_cluster': 'source/plot group within language; no training-seed uncertainty'},
            'language_quality_claim_from_loss': False,
            'source_zero_reuse': 'One actualA400 readout is the identical common0M reference for both branches',
            'historical_controls': 'ExistingA440/A501.87/M58 artifacts retained unchanged; different lineage/horizon/format are descriptive controls',
            'max_wall_s_per_readout': args.max_wall_s,
            'no_rerolls_or_best_intermediate_selection': True}
    ordinary, narrative, ancestry = safe_panels(plan)
    plan['ancestrally_contaminated_supplemental_panels'] = {
        name: entry for name, entry in ancestry.get('ordinary_panels', {}).items()
        if not ancestry['ordinary_keep'][name]}
    education_names = [name for name in ordinary.panels if 'education' in name]
    plan['education_status'] = {'available_safe_panels': education_names,
                                'status': 'available' if education_names else 'unavailable_after_actual_ancestry_exclusion',
                                'scope': 'Technical education panels whose family occurred in ancestor remain excluded, retained only as labelled historical contamination evidence. No encyclopedia or fictional explanation relabeling.'}
    legacy_path = ROOT / 'configs/m5_7/fixed_prompts.json'
    legacy = json.loads(legacy_path.read_text())
    prefixes = [{**r, 'prompt_source': ref(legacy_path), 'add_bos': True} for r in legacy['prefixes']]
    for domain in ('ru', 'en'):
        candidates = [name for name in ordinary.panels if 'narrative_' + domain in name]
        if not candidates:
            raise ValueError('Ancestry-safe existing real narrative reference missing: ' + domain)
        name = sorted(candidates)[0]
        row = ordinary.panels[name].window(0)
        ids = row['input_ids'].tolist()
        ids = [t for t in ids if t >= 7][:96]
        while ids:
            try:
                text = codec.literal_bytes(ids).decode('utf-8', errors='strict')
                break
            except UnicodeDecodeError:
                ids.pop()
        if not ids:
            raise ValueError('No strict-UTF8 literal source prefix')
        prefixes.append({'id': 'real_' + domain, 'domain': domain, 'task': 'real_text_continuation',
                         'text': text, 'prompt_ids': [1, *ids], 'add_bos': True,
                         'source_panel': name, 'source_row': row['meta'],
                         'ancestry_safe': True, 'reference_continuation_used_by_sampler': False})
    historical = ROOT / 'experiments/m5_8/core-cli/cli-ordinary/command.json'
    old_argv = json.loads(historical.read_text())['actual_cli_argv']
    texts = [old_argv[i + 1] for i, v in enumerate(old_argv[:-1]) if v == '--prompt' and old_argv[i + 1] != '/reset']
    if len(texts) != 3:
        raise ValueError('Three existing ordinary-user controls required')
    for domain, text in zip(('ru', 'en', 'code'), texts):
        serialized = 'A conversation between User and Alice.\nUser: ' + json.dumps(text, ensure_ascii=False) + '\nAlice:'
        prefixes.append({'id': 'ordinary_user_' + domain, 'domain': domain, 'task': 'ordinary_user',
                         'text': serialized, 'user_text': text, 'add_bos': False,
                         'runtime_format': 'ContextManager.serialize oneUSER/reset with noinnerstate',
                         'prompt_source': ref(historical)})
    for row in prefixes:
        if 'prompt_ids' not in row:
            row['prompt_ids'] = ([1] if row['add_bos'] else []) + tokenizer.encode_user_text(row['text'])
    prompt_path = ROOT / 'configs/m6_4/eval_prompts_v1.json'
    write_new(prompt_path, {'kind': 'alice.m64.fixed-prompts.v1', 'stage': 'M6.4', 'prefixes': prefixes,
                           'source_M57_protocol': ref(legacy_path), 'tokenizer_sha256': TOKENIZER_SHA256,
                           'scope': 'Existing frozen prompts plus actual heldout source prefixes; expected facts used after generation only'})
    plan['prompts'] = ref(prompt_path)
    plan['frozen_safe_panel_counts'] = {role: {name: len(data) for name, data in panels.panels.items()}
                                       for role, panels in [('ordinary', ordinary), ('narrative', narrative)]}
    plan['independent_source_scope'] = ancestry.get('independent_source_scope')
    write_new(args.output, plan)
    load_plan(args.output)
    print(json.dumps({'status': 'frozen', 'plan': str(args.output), 'sha256': sha(args.output),
                      'actual_prompts': len(prefixes), 'GPU_used': False}))


def evaluate(args):
    if not os.environ.get('M64_SUPERVISOR_JOB'):
        raise RuntimeError('M64 owner supervisor admission required before CUDA')
    if not math.isfinite(args.wall_budget_s) or not 0 < args.wall_budget_s <= 900:
        raise ValueError('Finite readout budget at most900s required')
    from training.m64_eval import (load_plan, safe_panels, sha, load_model_checkpoint, RawForwardWriter,
                                  capture_panels, generation_diagnostics, aggregate_generations, IndependentPanels,
                                  evaluate_independent, _checked_ref)
    plan, protocol = load_plan(args.plan)
    if 'education_subset' in plan:
        _checked_ref(plan['education_subset']['receipt'])
    if args.wall_budget_s > plan['max_wall_s_per_readout']:
        raise ValueError('Readout wall budget exceeds frozen plan')
    if args.output.exists() or args.output.with_suffix('.resources.json').exists():
        raise FileExistsError('Never overwrite evaluation evidence')
    import torch
    from alice.native.generation import generate
    from alice.native.tokenizer import NativeTokenizer
    from training.m52_generation import ByteLevelCodec, generation_metrics, sampling_cases
    from training.m57_generation import structural_metrics
    from training.m55_evaluation import evaluate_panels
    from training.m57_evaluation import evaluate_narrative
    from training.m51_engine import tensor_hash
    from training.resources import ResourceMonitor
    from training.checkpoint import write_json
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ordinary, narrative, ancestry = safe_panels(plan)
    independent = IndependentPanels(_checked_ref(plan['independent_manifest']))
    tokenizer_path = ROOT / plan['tokenizer']['path']
    tokenizer, codec = NativeTokenizer(tokenizer_path), ByteLevelCodec(tokenizer_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    raw = RawForwardWriter(args.output.with_suffix('.raw'))
    cases_path = args.output.with_suffix('.cases.jsonl')
    if cases_path.exists():
        raise FileExistsError(cases_path)
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    start = time.monotonic()
    result = {'kind': 'alice.m64.validation-generation-readout.v1', 'stage': 'M6.4', 'status': 'initializing',
              'evaluation_plan_sha256': sha(args.plan), 'wall_budget_s': args.wall_budget_s,
              'optimizer_updates': 0, 'closed_test_opened': False, 'oracle': False, 'format_repair': False,
              'language_quality_claim_from_loss': False, 'ancestry_sha256': plan['ancestry']['sha256'],
              'independent_source_scope': ancestry.get('independent_source_scope'),
              'source_sha256': {name: sha(ROOT / name) for name in ('scripts/run_m64_eval.py', 'training/m64_eval.py',
                  'training/m55_evaluation.py', 'training/m57_evaluation.py', 'alice/native/generation.py')},
              'Bridge': 'true None', 'Memory': False, 'production_activated': False}
    rows, failure = [], None
    try:
        monitor.preflight()
        monitor.start()
        if monitor.gpu_info['power_limit_w'] != 400.:
            raise ValueError('Existing unchanged400W power limit required')
        snap = monitor.snapshot()
        cap = min(24 * 2**30, 28 * 2**30 - snap['gpu_memory_used_bytes'] - 2 * 2**30)
        if cap < 4 * 2**30:
            raise RuntimeError('Insufficient conservative VRAM headroom')
        torch.cuda.set_per_process_memory_fraction(cap / monitor.gpu_info['total_memory_bytes'])
        model, identity = load_model_checkpoint(args.checkpoint)
        model.set_bridge_reader(None)
        model.to('cuda:0')
        result['model'] = identity
        def check():
            if monitor.snapshot()['memory_limit_exceeded']:
                raise RuntimeError('Physical VRAM cap28GiB')
            if time.monotonic() - start >= args.wall_budget_s:
                raise TimeoutError('Finite evaluation wall budget exhausted')
            return False
        def generation_cancelled():
            if monitor.snapshot()['memory_limit_exceeded']:
                raise RuntimeError('Physical VRAM cap28GiB')
            # Returning a cancellation preserves all already emitted token IDs
            # in GenerationResult, so a bounded partial case remains literal.
            return time.monotonic() - start >= args.wall_budget_s
        with capture_panels(model, ordinary, raw, 'ordinary', plan['batch_size']):
            result['evaluation'] = evaluate_panels(model, ordinary, device='cuda:0', batch_size=plan['batch_size'], check=check)
        result['evaluation'].update(stage='M6.4', retained_logits=False, retained_per_target_NLL_gold_EOS_logits=True, language_quality_claim=False,
                                    ancestry_sha256=plan['ancestry']['sha256'])
        primary = [r for r in result['evaluation']['window_records'] if r['panel'] in result['evaluation']['selection_panels']]
        from training.m53_diagnostics import measure
        result['evaluation']['primary_micro'] = measure(sum(r['nll_sum'] for r in primary), sum(r['targets'] for r in primary), sum(r['bytes'] for r in primary))
        with capture_panels(model, narrative, raw, 'narrative', plan['batch_size']):
            result['narrative'] = evaluate_narrative(model, narrative, device='cuda:0', batch_size=plan['batch_size'], check=check)
        result['narrative'].update(retained_logits=False, retained_per_target_NLL_gold_EOS_logits=True)
        with capture_panels(model, independent, raw, 'independent', plan['batch_size']):
            result['independent_source'] = evaluate_independent(model, independent, device='cuda:0', batch_size=plan['batch_size'], check=check)
        result['education'] = education_subset(plan, result['independent_source'])
        generation_protocol = {**protocol, 'modes': plan['modes']}
        with cases_path.open('x') as handle:
            for case in sampling_cases(generation_protocol):
                check()
                first_forward = len(raw.records)
                def hook(_module, inputs, output):
                    raw.append('generation/' + case['id'] + '/' + case['mode'], inputs[0], output,
                               metadata={'case_id': case['id'], 'mode': case['mode'], 'seed': case['seed'],
                                         'case_forward_index': len(raw.records) - first_forward})
                capture = model.register_forward_hook(hook)
                try:
                    outcome = generate(model, torch.tensor([case['prompt_ids']], device='cuda:0'), plan['max_new_tokens'],
                                       valid_token_ids=[2, 6, *range(7, tokenizer.vocab_size)],
                                       temperature=case['temperature'], top_p=case['top_p'], top_k=0, seed=case['seed'],
                                       time_limit_s=min(90., max(.001, args.wall_budget_s - (time.monotonic() - start))),
                                       cancelled=generation_cancelled)
                finally:
                    capture.remove()
                tokens = list(outcome.token_ids)
                raw_text = codec.literal_bytes(tokens)
                text = raw_text.decode('utf-8', errors='replace')
                metrics = generation_metrics(tokens, codec, stop_reason=outcome.stop_reason, max_new_tokens=plan['max_new_tokens'])
                metrics.update(generation_diagnostics(case, tokens, text))
                row = {**case, 'token_ids': tokens, 'text': text, 'raw_literal_bytes_hex': raw_text.hex(),
                       'stop_reason': outcome.stop_reason, 'elapsed_s': outcome.elapsed_s,
                       'case_complete': outcome.stop_reason in ('eos', 'stop', 'max_new_tokens'),
                       'raw_forward_begin': first_forward, 'raw_forward_end': len(raw.records),
                       'metrics': metrics, 'structural_completion': structural_metrics(case['text'], text, case['domain'])}
                rows.append(row)
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
                if metrics['forbidden_protocol_ids']:
                    raise ValueError('Generation sampler admitted forbidden protocol token')
                if not row['case_complete']:
                    break
        result['model_tensor_sha256_after'] = tensor_hash(model)
        result['model_state_unchanged'] = result['model_tensor_sha256_after'] == identity['model_tensor_sha256_before']
        if not result['model_state_unchanged'] or len(rows) != 34 or not all(r['case_complete'] for r in rows):
            raise ValueError('Incomplete frozen readout or changed model')
        result['status'] = 'complete'
    except BaseException as exc:
        failure = exc
        result.update(status='failed', error={'type': type(exc).__name__, 'message': str(exc)})
    finally:
        result.update(elapsed_s=time.monotonic() - start, resources=monitor.stop(), gpu=monitor.gpu_info,
                      generation={'actual_cases': len(rows), 'aggregate': aggregate_generations(rows)},
                      raw={'directory': str(raw.root), 'forward_count': len(raw.records),
                           'bytes': sum(r['bytes'] for r in raw.records), 'all_generation_logits_lossless_native_dtype': True,
                           'heldout_scope': 'Every NLL/gold/EOSlogit/argmax/4gram/token; full heldout vocabulary logits omitted by frozen diskbudget'})
        if cases_path.exists():
            result['generation'].update(cases_path=str(cases_path), cases_sha256=sha(cases_path))
        if (raw.root / 'index.jsonl').exists():
            result['raw']['index_sha256'] = sha(raw.root / 'index.jsonl')
        write_json(args.output.with_suffix('.resources.json'), {'status': result['status'], 'resources': result['resources'],
                   'gpu': result['gpu'], 'scope': 'Nested monitor; outer M64 supervisor owns physical lifecycle totals'})
        write_json(args.output, result)
    if failure:
        raise failure
    print(json.dumps({'status': result['status'], 'output': str(args.output), 'new_targets': identity['new_targets'],
                      'primary_ce': result['evaluation']['primary_ce'], 'actual_cases': len(rows)}))


def analyze(args):
    """Use fixed final annealed endpoints; never inspect or select on a test."""
    from training.m64_eval import sha, load_plan, MILESTONES, SOURCE_SHA256
    from training.m57_uncertainty import paired_document_bootstrap, paired_narrative_bootstrap
    plan, _ = load_plan(args.plan)
    expected = {'source': 0, **{f'{branch}{n // 1_000_000}': n for branch in ('A', 'B') for n in MILESTONES[1:]}}
    values, refs = {}, {}
    for spec in args.readout:
        label, path = spec.split('=', 1)
        path = Path(path)
        if label in values or label not in expected:
            raise ValueError('Unique source/A20/A50/A80/A100/B20/B50/B80/B100 readouts required')
        value = json.loads(path.read_text())
        if (value.get('kind') != 'alice.m64.validation-generation-readout.v1' or value.get('status') != 'complete'
                or value.get('evaluation_plan_sha256') != sha(args.plan) or value.get('closed_test_opened') is not False
                or value.get('optimizer_updates') != 0 or value.get('model_state_unchanged') is not True
                or value['model']['new_targets'] != expected[label]
                or label == 'source' and value['model']['checkpoint_sha256'] != SOURCE_SHA256):
            raise ValueError('Only complete actual matching fixed readouts are accepted: ' + label)
        cases = Path(value['generation']['cases_path'])
        if sha(cases) != value['generation']['cases_sha256']:
            raise ValueError('Literal generation evidence changed')
        rows = [json.loads(s) for s in cases.read_text().splitlines()]
        if len(rows) != 34 or not all(r['case_complete'] for r in rows):
            raise ValueError('Every frozen generation case must be present')
        value['_cases'] = rows
        values[label], refs[label] = value, {'path': str(path), 'sha256': sha(path)}
    if set(values) != set(expected):
        raise ValueError('All predeclared source and eight branch milestone readouts required')
    def prompt_keys(v):
        return [(r['id'], r['mode'], r['seed'], r['temperature'], r['top_p'], r['prompt_ids']) for r in v['_cases']]
    if any(prompt_keys(v) != prompt_keys(values['source']) for v in values.values()):
        raise ValueError('Milestones used different actual prompts/seeds/sampling')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for label in expected:
        v = values[label]
        ev = v['evaluation']
        micro = ev['primary_micro']
        row = {'identity': label, 'new_targets': expected[label], 'checkpoint_sha256': v['model']['checkpoint_sha256'],
               'primary_macro_ce': ev['primary_ce'], 'primary_micro_ce': micro['ce'], 'primary_micro_bpb': micro['bpb'],
               'narrative_macro_ce': v['narrative']['primary_ce']}
        row['independent_source_ce'] = v['independent_source']['total']['ce']
        row['independent_source_bpb'] = v['independent_source']['total']['bpb']
        row['education_ce'] = v.get('education', {}).get('total', {}).get('ce')
        row['education_bpb'] = v.get('education', {}).get('total', {}).get('bpb')
        for d in ('ru', 'en', 'code'):
            for metric in ('ce', 'bpb'):
                row[f'{d}_{metric}'] = ev['by_domain_primary'][d][metric]
            for bucket in ('novel_4gram', 'repeated_4gram'):
                row[f'{d}_{bucket}_ce'] = ev['diagnostics_by_domain_primary'][d][bucket]['ce']
        for name in ('eos_emitted', 'repeated_bigram_fraction', 'repeated_fourgram_fraction', 'fact_first_word_correct'):
            row['generation_' + name] = v['generation']['aggregate']['all'][name]
        row['ordinary_user_four_bit_only'] = v['generation']['aggregate']['ordinary_user']['four_bit_only']
        row['narrative_eos_ce'] = v['narrative']['eos']['ce']
        rows.append(row)
    with (args.output / 'metrics.csv').open('x') as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    intervals = {}
    comparisons = [('A100', 'B100'), ('A100', 'source'), ('B100', 'source')]
    for a, b in comparisons:
        intervals[a + '_minus_' + b] = {
            'ordinary': paired_document_bootstrap(values[a]['evaluation'], values[b]['evaluation'], replicates=2000, seed=5157),
            'narrative': paired_narrative_bootstrap(values[a]['narrative'], values[b]['narrative'], replicates=2000, seed=5157)}
    result = {'kind': 'alice.m64.fixed-endpoint-analysis.v1', 'stage': 'M6.4', 'status': 'complete',
              'evaluation_plan_sha256': sha(args.plan), 'readouts': refs, 'curves': rows,
              'paired_endpoint_uncertainty': intervals, 'closed_test_opened': False, 'GPU_used': False,
              'fixed_endpoint_new_targets': 100_000_000, 'intermediate_checkpoint_selected': False,
              'source_zero_shared_by_both_branches': True, 'language_quality_claim_from_loss': False,
              'limits': 'One initialization/order pair; old validation already used for decisions; correlated sources and limited prompts. CE/BPB cannot establish language quality. Independent source availability is the frozen ancestry receipt, never inferred from loss.'}
    write_new(args.output / 'analysis.json', result)
    # All literal outputs remain unedited JSON strings, including leading spaces/newlines.
    with (args.output / 'literal_generations.jsonl').open('x') as handle:
        for label, v in values.items():
            for row in v['_cases']:
                handle.write(json.dumps({'identity': label, **row}, ensure_ascii=False, allow_nan=False) + '\n')
    print(json.dumps({'status': 'complete', 'analysis': str(args.output / 'analysis.json'),
                      'endpoint_AminusB_macro_ce': intervals['A100_minus_B100']['ordinary']['metrics']['validation/macro_ce']['left_minus_right']}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--ancestry', type=Path, required=True)
    prep.add_argument('--independent-ancestry', type=Path, required=True)
    prep.add_argument('--output', type=Path, default=ROOT / 'configs/m6_4/eval_plan_v1.json')
    prep.add_argument('--max-wall-s', type=float, default=600.)
    ev = sub.add_parser('evaluate')
    ev.add_argument('--checkpoint', type=Path, required=True)
    ev.add_argument('--plan', type=Path, default=ROOT / 'configs/m6_4/eval_plan_v2.json')
    ev.add_argument('--output', type=Path, required=True)
    ev.add_argument('--wall-budget-s', type=float, default=600.)
    an = sub.add_parser('analyze')
    an.add_argument('--readout', action='append', required=True, help='source=path or A20/A50/A80/A100/B20/B50/B80/B100=path')
    an.add_argument('--plan', type=Path, default=ROOT / 'configs/m6_4/eval_plan_v2.json')
    an.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.command == 'evaluate':
        evaluate(args)
    else:
        from training.m64_resources import Acquisition
        guard = Acquisition()
        try:
            guard.guard()
            if args.command == 'prepare':
                if not math.isfinite(args.max_wall_s) or not 0 < args.max_wall_s <= 900:
                    raise ValueError('Finite frozen readout budget at most900s')
                prepare(args)
            else:
                analyze(args)
            guard.guard()
        finally:
            guard.close()


if __name__ == '__main__':
    main()
