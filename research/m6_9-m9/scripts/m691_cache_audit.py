"""Compare archived and cold Triton tuning on the unchanged M6.9 checkpoint."""

import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.m691_protocol import CONFIG, ROOT, cache_manifest, checked_ref, fla_origin, fresh_path, read
from training.m68_evaluation import ref, write_new


def run(origin, output):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    config = read(CONFIG)
    runtime = config['runtime']
    fla = fla_origin()
    if fla['commit'] != runtime['fla_commit']:
        raise ValueError('Installed FLA differs from the experiment')
    cache_dir = Path(os.environ['TRITON_CACHE_DIR']).absolute()
    if not cache_dir.is_dir() or not cache_dir.is_relative_to(ROOT / '.scratch'):
        raise ValueError('Use a separate scratch Triton cache')
    before = cache_manifest(cache_dir)
    if origin == 'archived':
        if before != cache_manifest(ROOT / runtime['eval_cache_archive']):
            raise ValueError('Start with an exact copy of the archived tuning cache')
    elif any(cache_dir.iterdir()):
        raise ValueError('Cold cache directory must be empty before importing FLA')

    import numpy as np
    import torch

    from alice.native.tokenizer import NativeTokenizer
    from scripts.m69_evaluate import m68_final
    from training.m52_generation import ByteLevelCodec
    from training.m68_inference import full_prefix
    from training.m69_training import load_pilot
    from training.resources import ResourceMonitor

    source = checked_ref(config['sources']['m69'])
    tokenizer = NativeTokenizer(checked_ref(config['sources']['tokenizer']))
    output.mkdir(parents=True, exist_ok=False)
    write_new(output / 'cache-before.json', before)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    monitor = ResourceMonitor('cuda:0', max_vram_gib=28, min_free_vram_gib=4)
    monitor.start()
    started = time.monotonic()
    result = {'status': 'FAIL', 'origin': origin, 'checkpoint': config['sources']['m69'],
              'config': ref(CONFIG), 'cache_dir': str(cache_dir), 'cache_before': ref(output / 'cache-before.json'),
              'dispatch': 'chunk', 'precision': 'bf16', 'torch_tf32': False, 'fla': fla,
              'torch': str(torch.__version__), 'cuda': torch.version.cuda, 'optimizer_updates': 0}

    def check():
        snap = monitor.snapshot()
        if time.monotonic() - started > 720 or snap['memory_limit_exceeded'] or snap['telemetry_status'] != 'nvml':
            raise RuntimeError('Triton audit exceeded its time, memory, or telemetry limit')

    try:
        torch.cuda.set_per_process_memory_fraction(24 * 1024**3 / monitor.gpu_info['total_memory_bytes'])
        model, info = load_pilot(source, 'cuda:0')
        if info['model_tensor_sha256'] != config['m69_model_tensor_sha256']:
            raise ValueError('M6.9 source tensor digest differs')
        model.eval()
        result['generations'] = m68_final(model, output, tokenizer, ByteLevelCodec(tokenizer.path), check, baseline=False)
        probe = config['cache_probe']
        generator = torch.Generator(device='cuda').manual_seed(probe['seed'])
        inputs = torch.randint(7, 32768, (1, max(probe['lengths'])), device='cuda', generator=generator)
        arrays = {'ids': inputs.cpu().numpy()}
        for length in probe['lengths']:
            check()
            arrays[str(length)] = full_prefix(model, inputs[:, :length], logits_to_keep=1).float().cpu().numpy()
            if not np.isfinite(arrays[str(length)]).all():
                raise FloatingPointError('Nonfinite logits in Triton cache probe')
        with (output / 'logits.npz').open('xb') as stream:
            np.savez_compressed(stream, **arrays)
        result.update(status='PASS', logits=ref(output / 'logits.npz'))
    except Exception as exc:
        result['error'] = str(exc)
        raise
    finally:
        write_new(output / 'cache-after.json', cache_manifest(cache_dir))
        result.update(resources=monitor.stop(), wall_s=time.monotonic() - started,
                      cache_after=ref(output / 'cache-after.json'))
        write_new(output / 'result.json', result)


def compare(archive, cold, output):
    import numpy as np

    old, new = (read(path / 'result.json') for path in (archive, cold))
    fields = ('checkpoint', 'config', 'dispatch', 'precision', 'torch_tf32', 'fla', 'torch', 'cuda')
    if ((old['origin'], new['origin']) != ('archived', 'cold') or old['status'] != 'PASS'
            or new['status'] != 'PASS' or any(old[k] != new[k] for k in fields)):
        raise ValueError('Triton cache comparison requires both complete matched runs')

    a, b = (read(checked_ref(run['cache_after']))['records'] for run in (old, new))
    winners = [{'file': k, 'archived': a[k]['winner'], 'cold': b[k]['winner']}
               for k in sorted(a.keys() & b.keys()) if a[k]['winner'] != b[k]['winner']]

    def rows(path):
        import json
        return [json.loads(line) for line in Path(path).read_text().splitlines()]

    historical = ROOT / 'experiments/m6_9/pilot-eval-v1/pilot/m68-final.jsonl'
    original_rows, old_rows, new_rows = (rows(p) for p in (
        historical, checked_ref(old['generations']['records']), checked_ref(new['generations']['records'])))
    differences = []
    matches_original = 0
    for original, x, y in zip(original_rows, old_rows, new_rows, strict=True):
        if any(not (original[k] == x[k] == y[k]) for k in ('id', 'mode', 'seed', 'prompt_ids')):
            raise ValueError('Triton cache probes contain different inputs')
        matches_original += x['token_ids'] == original['token_ids'] and x['stop_reason'] == original['stop_reason']
        if x['token_ids'] != y['token_ids'] or x['stop_reason'] != y['stop_reason']:
            differences.append({'id': x['id'], 'mode': x['mode'], 'archived': x['text'], 'cold': y['text']})
    numerics = {}
    with np.load(checked_ref(old['logits']), allow_pickle=False) as x, np.load(checked_ref(new['logits']), allow_pickle=False) as y:
        if x.files != y.files or not np.array_equal(x['ids'], y['ids']):
            raise ValueError('Triton cache probes contain different numerical inputs')
        for key in x.files[1:]:
            a64, b64 = x[key].astype('float64'), y[key].astype('float64')
            delta = b64 - a64
            numerics[key] = {'nrms': float(np.linalg.norm(delta) / max(np.linalg.norm(a64), 1e-8)),
                             'max_abs': float(np.abs(delta).max()), 'equal': np.array_equal(a64, b64),
                             'archived_argmax': int(a64.argmax()), 'cold_argmax': int(b64.argmax())}
    write_new(output, {'status': 'PASS', 'archived': ref(archive / 'result.json'), 'cold': ref(cold / 'result.json'),
                       'reproduced_m69_archived_generations': matches_original, 'generations': len(old_rows),
                       'different_generations': differences, 'numerics': numerics,
                       'common_autotune_keys': len(a.keys() & b.keys()), 'different_winners': winners,
                       'archived_metrics': old['generations']['all'], 'cold_metrics': new['generations']['all']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--origin', choices=('archived', 'cold'))
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('ARCHIVED', 'COLD'))
    args = parser.parse_args()
    if bool(args.origin) == bool(args.compare):
        parser.error('Choose --origin or --compare')
    if args.compare:
        compare(*args.compare, fresh_path(args.output))
    else:
        run(args.origin, fresh_path(args.output))
