"""Run the frozen M6.8 panels and M6.9 readouts with a single CUDA backend."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.m68_evaluate import load_candidate
from scripts.m68_final_test import MANIFEST, PROTOCOL, PROTOCOL_SHA
from training.m68_evaluation import (
    HISTORICAL_PLAN, _fourgrams, behavior_summary, generate_record,
    language_readout, objective_score, ref, sha, write_new,
)

EXPERIMENTS = ROOT / 'experiments/m6_9'
HISTORICAL_RESULT = ROOT / 'docs/evidence/m6_8/final-test-candidate-v1'
BACKEND = {'backend': 'chunk', 'precision': 'bf16'}
PANELS = ('m68-final', 'language', 'continuation', 'development')


def write_rows(path, rows):
    with path.open('x') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()


def generate(model, codec, prompt_ids, settings, check, *, max_new_tokens, time_limit_s=90):
    from training.m52_generation import generation_metrics

    sample = generate_record(
        model, prompt_ids, **BACKEND, check=check,
        max_new_tokens=max_new_tokens, time_limit_s=time_limit_s,
        **{key: settings[key] for key in ('temperature', 'top_p', 'seed')},
    )
    literal = codec.literal_bytes(sample['token_ids'])
    return {
        **sample, 'prompt_ids': prompt_ids, 'text': literal.decode('utf-8', errors='replace'),
        'raw_literal_bytes_hex': literal.hex(),
        'metrics': generation_metrics(sample['token_ids'], codec, stop_reason=sample['stop_reason'],
                                      max_new_tokens=max_new_tokens),
    }


def require_complete(row):
    if row['stop_reason'] not in ('eos', 'stop', 'max_new_tokens'):
        raise TimeoutError('An evaluation sample timed out. The partial evidence was retained.')


def m68_final(model, directory, tokenizer, codec, check, *, baseline):
    if sha(PROTOCOL) != PROTOCOL_SHA:
        raise ValueError('Frozen M6.8 final protocol changed')
    protocol = json.loads(PROTOCOL.read_text())
    if tokenizer.artifact_hash != protocol['tokenizer']['sha256']:
        raise ValueError('Frozen M6.8 tokenizer changed')
    rows = []
    path = directory / 'm68-final.jsonl'
    with path.open('x') as stream:
        for case in protocol['cases']:
            prompt_ids = [1] + tokenizer.encode_user_text(case['prompt'])
            for settings in protocol['modes']:
                raw = generate(model, codec, prompt_ids, settings, check,
                               max_new_tokens=protocol['max_new_tokens'],
                               time_limit_s=protocol['max_wall_s_per_case'])
                row = {**case, **settings, **raw, 'objective': objective_score(case, raw['text'])}
                row['metrics'].update(_fourgrams(raw['token_ids']))
                rows.append(row)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
                require_complete(row)

    groups = {}
    for row in rows:
        if row['category'] == 'context_fact':
            groups.setdefault((row['pair'], row['mode']), []).append(row)
    if len(rows) != 64 or len(groups) != 24 or any(len(pair) != 2 for pair in groups.values()):
        raise ValueError('Unexpected M6.8 final readout denominator')
    summary = behavior_summary(rows)
    summary.update(
        counters={
            'pair_modes': len(groups),
            'both_exact': sum(all(r['objective']['exact_correct'] for r in pair) for pair in groups.values()),
            'both_first_word': sum(all(r['objective']['context_first_word_correct'] for r in pair)
                                   for pair in groups.values()),
        }, records=ref(path), protocol=ref(PROTOCOL),
    )
    if baseline:
        old_path = HISTORICAL_RESULT / 'generations.jsonl'
        fields = ('id', 'mode', 'prompt_ids', 'token_ids', 'stop_reason', 'objective')
        old = [json.loads(line) for line in old_path.read_text().splitlines()]
        outcomes = [{field: row[field] for field in fields} for row in rows]
        expected = [{field: row[field] for field in fields} for row in old]
        summary['reproduction'] = {
            'matches': sum(current == previous for current, previous in zip(outcomes, expected)),
            'denominator': len(rows), 'equal': outcomes == expected, 'original': ref(old_path),
        }
    return summary


def continuation(model, directory, codec, check):
    from training.m52_generation import sampling_cases
    from training.m57_generation import structural_metrics
    from training.m64_eval import aggregate_generations, generation_diagnostics, load_plan

    plan, old = load_plan(HISTORICAL_PLAN)
    rows = []
    path = directory / 'continuation.jsonl'
    with path.open('x') as stream:
        for case in sampling_cases({**old, 'modes': plan['modes']}):
            raw = generate(model, codec, case['prompt_ids'], case, check, max_new_tokens=96)
            row = {**case, **raw, 'prompt_text': case['text']}
            row['case_complete'] = raw['stop_reason'] in ('eos', 'stop', 'max_new_tokens')
            row['metrics'].update(generation_diagnostics(case, row['token_ids'], row['text']))
            row['structural_completion'] = structural_metrics(case['text'], row['text'], case['domain'])
            rows.append(row)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
            require_complete(row)
    return {**aggregate_generations(rows), 'records': ref(path)}


def ground(model, directory, tokenizer, split, check):
    from training.m69_grounding import build_cases, evaluate_grounding

    cases = build_cases('dev' if split == 'development' else split)
    result = evaluate_grounding(model, tokenizer, cases, **BACKEND, check=check)
    path = directory / f'{split}.jsonl'
    write_rows(path, result['records'])
    return {**result['summary'], 'suite_sha256': result['suite_sha256'], 'records': ref(path)}


def evaluate(model, directory, tokenizer, panels, check, *, baseline):
    from training.m51_engine import tensor_hash
    from training.m52_generation import ByteLevelCodec

    model.eval()
    before = tensor_hash(model)
    codec = ByteLevelCodec(tokenizer.path)
    values = {}
    for panel in panels:
        start = time.monotonic()
        if panel == 'm68-final':
            result = m68_final(model, directory, tokenizer, codec, check, baseline=baseline)
        elif panel == 'language':
            language = language_readout(model, directory, **BACKEND, check=check)
            result = {key: language[key] for key in ('macro_ce', 'by_domain', 'narrative_ce')}
            result['independent_ce'] = {
                key: value['ce'] for key, value in language['independent']['by_panel'].items()
            }
            result['records'] = ref(directory / 'language.json')
        elif panel == 'continuation':
            result = continuation(model, directory, codec, check)
        else:
            result = ground(model, directory, tokenizer, panel, check)
        result['wall_s'] = time.monotonic() - start
        write_new(directory / f'{panel}-summary.json', result)
        values[panel] = result
        print(f'{panel} complete in {result["wall_s"]:.1f}s', flush=True)
    if tensor_hash(model) != before:
        raise RuntimeError('Evaluation changed model tensors')
    return values


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    from alice.native.tokenizer import NativeTokenizer
    from training.resources import ResourceMonitor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, help='Frozen M6.9 pilot checkpoint')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--panel', choices=PANELS, action='append')
    parser.add_argument('--paired-holdout', action='store_true')
    args = parser.parse_args()
    if args.paired_holdout and (args.checkpoint is None or args.panel is not None):
        parser.error('--paired-holdout requires --checkpoint and evaluates the frozen pair')
    directory = args.output.absolute()
    if directory.resolve() != directory or not directory.is_relative_to(EXPERIMENTS):
        parser.error('Choose a new output directory below experiments/m6_9')
    manifest = json.loads(MANIFEST.read_text())
    original = ROOT / manifest['checkpoint']['path']
    if ref(original) != manifest['checkpoint']:
        raise ValueError('Frozen M6.8 checkpoint changed')
    tokenizer = NativeTokenizer(ROOT / manifest['tokenizer']['path'])
    if tokenizer.artifact_hash != manifest['tokenizer']['sha256']:
        raise ValueError('Frozen tokenizer changed')

    directory.mkdir(parents=True, exist_ok=False)
    holdout_freeze = None
    if args.paired_holdout:
        # Record both weight identities and the evaluator/dataset before materializing holdout cases.
        import training.m69_grounding as grounding
        holdout_freeze = {
            'baseline': manifest['checkpoint'], 'pilot': ref(args.checkpoint),
            'evaluation': ref(Path(__file__)), 'dataset': ref(Path(grounding.__file__)),
            'tokenizer': manifest['tokenizer'], **BACKEND,
        }
        write_new(directory / 'holdout-freeze.json', holdout_freeze)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.preflight()
    monitor.start()
    start = time.monotonic()
    result = {'status': 'FAIL', **BACKEND, 'optimizer_updates': 0, 'Bridge': False, 'Memory': False}

    def check():
        if time.monotonic() - start > 1200:
            raise TimeoutError('Evaluation exceeded its 20-minute wall budget')
        snapshot = monitor.snapshot()
        if snapshot['memory_limit_exceeded'] or snapshot['telemetry_status'] != 'nvml':
            raise RuntimeError('Evaluation requires NVML telemetry and must stay within 28 GiB')

    try:
        check()
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        panels = ('holdout',) if args.paired_holdout else args.panel or PANELS
        subjects = (original, args.checkpoint) if args.paired_holdout else (args.checkpoint or original,)
        for checkpoint in subjects:
            baseline = checkpoint == original
            target = directory / ('baseline' if baseline else 'pilot')
            target.mkdir()
            if baseline:
                model, info = load_candidate(checkpoint, 'cuda:0')
            else:
                from training.m69_training import load_pilot
                model, info = load_pilot(checkpoint, 'cuda:0')
                if holdout_freeze and info['checkpoint'] != holdout_freeze['pilot']:
                    raise ValueError('Frozen pilot checkpoint changed')
            values = evaluate(model, target, tokenizer, panels, check, baseline=baseline)
            result[target.name] = {'checkpoint': info, 'panels': values}
            del model
            torch.cuda.empty_cache()
        result['status'] = 'PASS'
    except Exception as error:
        result['error'] = str(error)
        raise
    finally:
        result.update(wall_s=time.monotonic() - start, resources=monitor.stop())
        write_new(directory / 'result.json', result)


if __name__ == '__main__':
    main()
