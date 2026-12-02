"""Free generation and independent teacher scoring for M6.9.2."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.m691_evaluate import continuations, decode_batch
from scripts.m69_evaluate import BACKEND, write_rows
from training.m68_evaluation import language_readout, ref, write_new
from training.m691_metrics import _leading_binding, score_panel
from training.m691_protocol import cache_manifest, checked_ref, read
from training.m692_protocol import ROOT, fresh_path, load_freeze


def teacher_document(tokenizer, case, value):
    from training.m68_data import encode_document

    if not case.value or not case.answer.startswith(case.value):
        raise ValueError('Teacher scoring requires a verified answer value followed by formatting')
    suffix = case.answer[len(case.value):]
    doc = encode_document(tokenizer, [{'role': 'user', 'content': case.prompt},
                                      {'role': 'assistant', 'content': value + suffix}])
    value_ids = tokenizer.encode_user_text(value)
    offset = doc['prompt_tokens'] - 1
    if not value_ids or doc['labels'][offset:offset + len(value_ids)].tolist() != value_ids:
        raise ValueError('BPE value boundaries differ from full rendered answers')
    return doc, offset, len(value_ids)


def teacher_score(model, tokenizer, pairs, cfg, check):
    import torch
    from training.m68_inference import full_prefix

    requests = []
    for case in pairs:
        wrong, = (value for key, value in case.facts if key != case.query_key)
        for arm, value in (('correct', case.value), ('wrong', wrong)):
            requests.append((case.case_id, arm, *teacher_document(tokenizer, case, value)))
    batch, length = cfg['batch_size'], cfg['sequence_length']
    device = next(model.parameters()).device
    result = defaultdict(dict)
    for start in range(0, len(requests), batch):
        selected = requests[start:start + batch]
        ids = torch.zeros((batch, length), dtype=torch.long, device=device)
        for row, (_, _, doc, _, _) in enumerate(selected):
            size = len(doc['input_ids'])
            if size > length or int(doc['labels'][-1]) != tokenizer.eos_token_id:
                raise ValueError('Teacher document or terminal EOS violates frozen contract')
            ids[row, :size] = torch.as_tensor(doc['input_ids'], dtype=torch.long, device=device)
        check()
        logits = full_prefix(model, ids)
        for row, (case_id, arm, doc, offset, value_len) in enumerate(selected):
            positions = [*range(offset, offset + value_len), len(doc['labels']) - 1]
            targets = torch.as_tensor(doc['labels'][positions], dtype=torch.long, device=device)
            values = logits[row, positions].float().log_softmax(-1)
            logp = values.gather(-1, targets[:, None]).flatten()
            if not torch.isfinite(logp).all():
                raise FloatingPointError('Nonfinite teacher value score')
            result[case_id][arm] = {'value_tokens': value_len, 'total_logp': float(logp[:-1].sum()),
                                    'mean_logp': float(logp[:-1].mean()), 'eos_logp': float(logp[-1])}
        del logits
    return result


def _pair_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['group_id']].append(row)
    if not groups or any(len(members) != 2 for members in groups.values()):
        raise ValueError('Expected exactly two independent sequences per base fact block')
    all_rows = list(rows)
    count = len(groups)
    return {'groups': count, 'both_full': sum(all(r['score']['full_answer_correct'] for r in members)
                                              for members in groups.values()),
            'correct_change': sum(all(_leading_binding(row) for row in members) for members in groups.values()),
            'wrong_neighbor': sum(r['score']['wrong_key_value'] for r in all_rows), 'answers': len(all_rows),
            'eos': sum(r['stop_reason'] == 'eos' for r in all_rows)}


def grounding(model, tokenizer, codec, cases, cfg, check, directory, split):
    import numpy as np
    import torch
    from training.m68_data import encode_document
    from training.m68_inference import full_prefix
    from training.m69_grounding import _token_error, score_answer, suite_sha256

    batch, length, limit = (cfg[k] for k in ('batch_size', 'sequence_length', 'max_new_tokens'))
    device = next(model.parameters()).device
    base = [case for case in cases if case.view == 'base']
    teachers = teacher_score(model, tokenizer, base, cfg, check)
    rows, prefix_logits = [], defaultdict(list)
    for start in range(0, len(cases), batch):
        selected = cases[start:start + batch]
        docs = [encode_document(tokenizer, case.messages) for case in selected]
        prompts = [doc['input_ids'][:doc['prompt_tokens']].tolist() for doc in docs]
        captured = False

        def forward(ids):
            nonlocal captured
            out = full_prefix(model, ids)
            if not captured:
                for i, case in enumerate(selected):
                    if case.view == 'base':
                        prefix_logits[case.group_id].append(out[i, len(prompts[i]) - 1].float().cpu().numpy())
                captured = True
            return out

        outputs = decode_batch(forward, prompts, device=device, batch_size=batch, length=length, limit=limit, check=check)
        for case, doc, prompt, (tokens, stop) in zip(selected, docs, prompts, outputs, strict=True):
            literal = codec.literal_bytes(tokens)
            text = literal.decode('utf-8', errors='replace')
            truth = doc['labels'][doc['prompt_tokens'] - 1:].tolist()
            offset, error = _token_error(tokens, truth, tokenizer.eos_token_id)
            score = score_answer(case, text)
            match = score['first_matched_value']
            if match and match['source'] == 'distractor':
                match['key'] = case.archive_key
            rows.append({**asdict(case), 'prompt_ids': prompt, 'token_ids': tokens, 'stop_reason': stop,
                         'text': text, 'literal_bytes_hex': literal.hex(), 'score': score,
                         'first_token_error': offset if error else None, 'first_token_error_kind': error,
                         'reference_token_ids': truth, 'teacher': teachers.get(case.case_id)})
    differences = {}
    for group, (first, second) in prefix_logits.items():
        delta = second - first
        differences[group] = {'nrms': float(np.linalg.norm(delta) / max(float(np.linalg.norm(first)), 1e-8)),
                              'max_abs': float(np.abs(delta).max()), 'same_argmax': bool(first.argmax() == second.argmax())}
    base_rows = [row for row in rows if row['view'] == 'base']
    paired = _pair_summary(base_rows)
    values = list(teachers.values())
    summary = {f'{label}_{metric}': float(np.mean([value[label][metric] for value in values]))
               for label in ('correct', 'wrong') for metric in ('mean_logp', 'total_logp', 'eos_logp')}
    summary.update(mean_margin=summary['correct_mean_logp'] - summary['wrong_mean_logp'],
                   total_margin=summary['correct_total_logp'] - summary['wrong_total_logp'],
                   positive_margins=sum(v['correct']['mean_logp'] > v['wrong']['mean_logp'] for v in values),
                   answers=len(values))
    path = directory / f'{split}.jsonl'
    write_rows(path, rows)
    result = {'suite_sha256': suite_sha256(cases), 'records': ref(path), 'base_pairs': paired, 'teacher': summary,
              'query_logits': {'mean_nrms': float(np.mean([x['nrms'] for x in differences.values()])),
                               'max_nrms': max(x['nrms'] for x in differences.values()), 'groups': differences}}
    if split != 'seen':
        result.update(score_panel(rows, replicates=cfg['bootstrap_replicates'], seed=cfg['bootstrap_seed']))
    return result


def evaluate(args):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m52_generation import ByteLevelCodec
    from training.m69_grounding import suite_sha256
    from training.m69_training import load_pilot
    from training.m692_data import build_evaluation_cases, build_seen_cases
    from training.m692_training import load_candidate
    from training.resources import ResourceMonitor

    frozen = load_freeze(args.freeze)
    cfg = read(checked_ref(frozen['config']))
    ident = ref(args.checkpoint) if args.checkpoint else frozen['sources']['m69']
    if 'holdout' in args.panel:
        lock = read(args.final_lock) if args.final_lock else {}
        if (lock.get('kind') != 'alice.m692.final-endpoints.v1' or lock.get('freeze') != ref(args.freeze)
                or ident not in lock.get('checkpoints', {}).values()):
            raise ValueError('Holdout requires a preselected and sealed endpoint')
    tokenizer = NativeTokenizer(checked_ref(frozen['sources']['tokenizer']))
    cache_dir = Path(os.environ['TRITON_CACHE_DIR']).absolute()
    current = cache_manifest(cache_dir)['records']
    if not cache_dir.is_relative_to(ROOT / '.scratch') or any(current.get(key) != entry for key, entry in frozen['eval_autotune']['records'].items()):
        raise ValueError('Evaluation must use an intact working copy of the archived Triton cache')
    directory = fresh_path(args.output)
    directory.mkdir(parents=True)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.start()
    started = time.monotonic()
    panels = {}
    result = {'status': 'FAIL', 'freeze': ref(args.freeze), 'checkpoint': ident, 'panels': panels,
              'runtime': {**BACKEND, 'torch_tf32': False, 'cache': str(cache_dir)},
              'final_lock': ref(args.final_lock) if args.final_lock else None}

    def check():
        state = monitor.snapshot()
        if time.monotonic() - started > cfg['evaluation']['wall_budget_s'] or state['memory_limit_exceeded'] or state['telemetry_status'] != 'nvml':
            raise RuntimeError('Evaluation exceeded its resource bound')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        loader = load_pilot if args.checkpoint is None else load_candidate
        model, _ = loader(checked_ref(ident), 'cuda:0')
        model.eval()
        codec = ByteLevelCodec(tokenizer.path)
        for split in args.panel:
            if split in ('dev', 'holdout'):
                cases = build_evaluation_cases(split, tokenizer)
                if suite_sha256(cases) != frozen[f'{split}_sha256']:
                    raise ValueError(f'Frozen {split} cases differ')
                panel = grounding(model, tokenizer, codec, cases, cfg['evaluation'], check, directory, split)
            elif split == 'seen':
                plan_path = args.seen_plan or (args.checkpoint.parent / 'plan.json' if args.checkpoint else None)
                if plan_path is None:
                    raise ValueError('Seen evaluation requires the actual consumed training groups')
                plan = read(plan_path)
                if plan['freeze'] != ref(args.freeze):
                    raise ValueError('Seen group plan differs from the frozen run')
                cases = build_seen_cases(tokenizer, seed=cfg['training']['data_seed'], group_ids=plan['seen_groups'])
                panel = grounding(model, tokenizer, codec, cases, cfg['evaluation'], check, directory, split)
            elif split == 'language':
                lang = language_readout(model, directory, **BACKEND, check=check)
                panel = {k: lang[k] for k in ('macro_ce', 'by_domain', 'narrative_ce')}
                panel['records'] = ref(directory / 'language.json')
                panel['independent_ce'] = {key: value['ce'] for key, value in lang['independent']['by_panel'].items()}
            else:
                panel = continuations(model, directory, codec, check)
            panels[split] = panel
            print(f'{split} complete at {time.monotonic() - started:.1f}s', flush=True)
        result['status'] = 'PASS'
    finally:
        result.update(resources=monitor.stop(), wall_s=time.monotonic() - started)
        write_new(directory / 'result.json', result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--panel', action='append', required=True, choices=('dev', 'holdout', 'seen', 'language', 'continuation'))
    parser.add_argument('--seen-plan', type=Path)
    parser.add_argument('--final-lock', type=Path)
    args = parser.parse_args()
    if len(args.panel) != len(set(args.panel)):
        parser.error('Choose each panel at most once')
    evaluate(args)
