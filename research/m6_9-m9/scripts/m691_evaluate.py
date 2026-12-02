"""Evaluate the frozen M6.9.1 source, control and balanced model endpoints."""

import argparse
from dataclasses import asdict
import os
from pathlib import Path
from statistics import fmean
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.m69_evaluate import BACKEND, generate, require_complete, write_rows
from training.m68_evaluation import HISTORICAL_PLAN, _fourgrams, language_readout, ref, write_new
from training.m691_protocol import ROOT, cache_manifest, checked_ref, fresh_path, load_freeze, read


def decode_batch(forward, prompts, *, device, batch_size, length, limit, check):
    """Greedy at each row's last real position in a causal right-padded batch."""
    import torch

    if not 0 < len(prompts) <= batch_size or any(not p or len(p) + limit > length for p in prompts):
        raise ValueError('Prompt batch exceeds the frozen decoding geometry')
    inputs = torch.zeros((batch_size, length), device=device, dtype=torch.long)
    positions = [len(prompt) - 1 for prompt in prompts]
    for row, ids in enumerate(prompts):
        inputs[row, :len(ids)] = torch.as_tensor(ids, device=device)
    generated = [[] for _ in prompts]
    reasons = ['max_new_tokens'] * len(prompts)
    active = list(range(len(prompts)))
    for _ in range(limit):
        check()
        output = forward(inputs)
        active_positions = [positions[row] for row in active]
        logits = output[active, active_positions].float()
        del output
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('Nonfinite grounding logits')
        logits[:, [0, 1, 3, 4, 5]] = -torch.inf
        selections = logits.argmax(-1).tolist()
        continuing = []
        for row, token in zip(active, selections, strict=True):
            generated[row].append(token)
            if token in (2, 6):
                reasons[row] = 'eos' if token == 2 else 'stop'
            else:
                positions[row] += 1
                inputs[row, positions[row]] = token
                continuing.append(row)
        active = continuing
        if not active:
            break
    return list(zip(generated, reasons, strict=True))


def grounding(model, tokenizer, codec, cases, cfg, check, directory, split):
    from training.m68_data import encode_document
    from training.m68_inference import full_prefix
    from training.m69_grounding import _token_error, score_answer, suite_sha256
    from training.m691_metrics import score_panel

    def forward(ids):
        return full_prefix(model, ids, dispatch='chunk', precision='bf16')

    size, length, limit = (cfg[key] for key in ('batch_size', 'sequence_length', 'max_new_tokens'))
    rows = []
    for start in range(0, len(cases), size):
        batch = cases[start:start + size]
        docs = [encode_document(tokenizer, case.messages) for case in batch]
        prompts = [d['input_ids'][:d['prompt_tokens']].tolist() for d in docs]
        generated = decode_batch(forward, prompts, device=next(model.parameters()).device,
                                 batch_size=size, length=length, limit=limit, check=check)
        for case, doc, prompt, (tokens, stop) in zip(batch, docs, prompts, generated, strict=True):
            literal = codec.literal_bytes(tokens)
            value = literal.decode('utf-8', errors='replace')
            expected = doc['labels'][doc['prompt_tokens'] - 1:].tolist()
            offset, mismatch = _token_error(tokens, expected, tokenizer.eos_token_id)
            score = score_answer(case, value)
            matched = score['first_matched_value']
            if matched and matched['source'] == 'distractor':
                matched['key'] = case.archive_key
            rows.append({**asdict(case), 'prompt_ids': prompt, 'text': value,
                         'token_ids': tokens, 'literal_bytes_hex': literal.hex(), 'stop_reason': stop,
                         'score': score, 'reference_token_ids': expected,
                         'first_token_error': offset if mismatch else None, 'first_token_error_kind': mismatch,
                         'metrics': _fourgrams(tokens)})
    path = directory / f'{split}.jsonl'
    write_rows(path, rows)
    summary = score_panel(rows, replicates=cfg['bootstrap_replicates'], seed=cfg['bootstrap_seed'])
    return {**summary, 'suite_sha256': suite_sha256(cases), 'records': ref(path)}


def continuations(model, directory, codec, check):
    from training.m52_generation import sampling_cases
    from training.m64_eval import generation_diagnostics, load_plan

    plan, old = load_plan(HISTORICAL_PLAN)
    tasks = ('narrative', 'real_text_continuation')
    rows = []
    for case in sampling_cases({**old, 'modes': plan['modes']}):
        if case['task'] not in tasks:
            continue
        raw = generate(model, codec, case['prompt_ids'], case, check, max_new_tokens=96)
        require_complete(raw)
        metrics = {**raw['metrics'], **generation_diagnostics(case, raw['token_ids'], raw['text'])}
        rows.append({**case, **raw, 'metrics': metrics})
    path = directory / 'continuation.jsonl'
    write_rows(path, rows)
    result = {'records': ref(path), 'protocol': ref(HISTORICAL_PLAN)}
    for task in tasks:
        sample = [row for row in rows if row['task'] == task]
        stats = {}
        for ngram in ('bigram', 'fourgram'):
            metric = f'repeated_{ngram}_fraction'
            values = [r['metrics'][metric] for r in sample if r['metrics'][metric] is not None]
            stats[f'mean_{metric}'] = fmean(values) if values else None
            stats[f'{ngram}_defined_cases'] = len(values)
        result[task] = {'cases': len(sample), 'EOS': sum(r['stop_reason'] == 'eos' for r in sample),
                        'repetition_defined_cases': stats['fourgram_defined_cases'], **stats}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', required=True, type=Path)
    parser.add_argument('--training', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.m51_engine import tensor_hash
    from training.m52_generation import ByteLevelCodec
    from training.m69_grounding import suite_sha256
    from training.m69_training import load_pilot
    from training.m691_data import build_evaluation_cases
    from training.m691_training import load_candidate
    from training.resources import ResourceMonitor

    freeze = load_freeze(args.freeze)
    config = read(checked_ref(freeze['config']))
    cfg = config['evaluation']
    train_dir = args.training.absolute()
    train_receipt = train_dir / 'result.json'
    train_run = read(train_receipt)
    if (train_run['status'] != 'PASS'
            or read(checked_ref(train_run['plan']))['freeze'] != ref(args.freeze)):
        raise ValueError('The two endpoints must come from the frozen A/B run')
    tokenizer = NativeTokenizer(checked_ref(freeze['sources']['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    suites = {'development': build_evaluation_cases('dev', tokenizer),
              'holdout': build_evaluation_cases('holdout', tokenizer)}
    if (suite_sha256(suites['development']) != freeze['dev_sha256']
            or suite_sha256(suites['holdout']) != freeze['holdout_sha256']):
        raise ValueError('Frozen evaluation data differ')
    cache_dir = Path(os.environ['TRITON_CACHE_DIR']).absolute()
    if not cache_dir.is_relative_to(ROOT / '.scratch') or cache_manifest(cache_dir) != freeze['archived_autotune']:
        raise ValueError('Evaluation requires a fresh archived-cache copy')

    directory = fresh_path(args.output)
    directory.mkdir(parents=True)
    paths = {'source': checked_ref(freeze['sources']['m69']),
             'control': train_dir / 'A/candidate.pt', 'balanced': train_dir / 'B/candidate.pt'}
    pins = {name: ref(path) for name, path in paths.items()}
    write_new(directory / 'evaluation-pins.json', {'freeze': ref(args.freeze), 'checkpoints': pins,
                                                    'holdout_sha256': freeze['holdout_sha256']})
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.start()
    started = time.monotonic()
    subjects = {}
    result = {'kind': 'alice.m691.evaluation.v1', 'status': 'FAIL', 'freeze': ref(args.freeze),
              'training': ref(train_receipt), 'runtime': {**BACKEND, 'torch_tf32': False, 'Memory': False, 'Bridge': False,
                                                         'cache': str(cache_dir), 'torch': str(torch.__version__),
                                                         'torch_cuda': torch.version.cuda},
              'optimizer_updates': 0, 'subjects': subjects}

    def check():
        stats = monitor.snapshot()
        if time.monotonic() - started > cfg['wall_budget_s'] or stats['memory_limit_exceeded'] or stats['telemetry_status'] != 'nvml':
            raise RuntimeError('Evaluation exceeded its time, memory, or telemetry limit')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        for name, path in paths.items():
            target = directory / name
            target.mkdir()
            loader = load_pilot if name == 'source' else load_candidate
            model, info = loader(path, 'cuda:0')
            if info['checkpoint'] != pins[name]:
                raise ValueError('Evaluated endpoint differs from the local pinned reference')
            model.eval()
            before = tensor_hash(model)
            panels = {}
            for split, cases in suites.items():
                panels[split] = grounding(model, tokenizer, codec, cases, cfg, check, target, split)
                write_new(target / f'{split}-summary.json', panels[split])
                print(f'{name} {split} complete at {time.monotonic() - started:.1f}s', flush=True)
            language = language_readout(model, target, **BACKEND, check=check)
            panels['language'] = {key: language[key] for key in ('macro_ce', 'by_domain', 'narrative_ce')}
            panels['language'].update(independent_ce={key: value['ce'] for key, value in language['independent']['by_panel'].items()},
                                      records=ref(target / 'language.json'))
            panels['continuation'] = continuations(model, target, codec, check)
            if before != tensor_hash(model):
                raise RuntimeError('Evaluation changed model tensors')
            subjects[name] = {'checkpoint': pins[name], 'panels': panels}
            write_new(target / 'result.json', subjects[name])
            del model
            torch.cuda.empty_cache()
        result['status'] = 'PASS'
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        result.update(resources=monitor.stop(), wall_s=time.monotonic() - started, cache_after=cache_manifest(cache_dir))
        write_new(directory / 'result.json', result)


if __name__ == '__main__':
    main()
