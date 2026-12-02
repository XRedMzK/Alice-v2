"""Profile isolated M6.9.6 objective phases on frozen training packets.

The measurements supplement the training receipts. No optimizer is constructed,
no weights are updated, and neither development nor holdout panels are loaded.
"""

import argparse
from collections import defaultdict
import math
import os
from pathlib import Path
from time import monotonic

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, digest, read
from training.m691_training import GEOMETRY, _configure_cuda, _m69_source, _monitor, _runtime, _start_monitor
from training.m694_training import packets, replay_rows
from training.m695_training import batch_sha, cross_entropy, grounding_batch, kl_loss, kl_support, language_batch
from training.m696_protocol import checked_cache, fresh, load_freeze, replay_pairs
from training.m69_training import _loss_by_source


STEPS = (1, 128, 256, 512, 513, 640, 768, 1024)
REPEATS = 8
WALL_LIMIT_S = 180


def prepare(config, frozen, recipe, historical, tokenizer):
    from training.m694_data import TrainingStream

    seed = config['training']['seeds'][0]
    stream = TrainingStream(tokenizer, seed=seed, evaluation_seed=config['training']['stream_evaluation_seed'])
    natural, natural_audit = replay_pairs(config, seed)
    if digest(natural_audit) != digest(frozen['replay'][str(seed)]):
        raise ValueError('Natural replay schedule differs from the experiment freeze')
    history = replay_rows(historical, seed, config['tokenizer'])
    for step in range(1, STEPS[-1] + 1):
        pair = stream.packet(step - 1)
        if step not in STEPS:
            continue
        ground = grounding_batch(tokenizer, pair[1])
        language = language_batch(tokenizer, natural[step - 1])
        batches, layouts = packets(tokenizer, pair, history[step - 1])
        joint = batches[1]
        if any(batch[0].shape != GEOMETRY or batch[1].shape != GEOMETRY for batch in (ground, language, joint)):
            raise ValueError('Objective profiler requires the qualified fixed geometry')
        if any(not (a[:14] == b[:14]).all() for a, b in zip(ground, joint, strict=True)):
            raise ValueError('Historical replay changed the shared grounding packet')
        support = kl_support(language[1], recipe['kl_positions_per_row'])
        layout = layouts[1]
        manifest = {'step': step, 'grounding_groups': layout['groups'], 'hashes': {
                        'grounding': batch_sha(ground), 'diverse_and_kl': batch_sha(language),
                        'historical_joint': batch_sha(joint)},
                    'target_positions': {'A_grounding': int((ground[1] != -100).sum()),
                        'B_clm': int((language[1][:4] != -100).sum()),
                        'B_assistant': int((language[1][4:8] != -100).sum()),
                        'C_teacher_teacher_forced_support': int(support.sum()), 'C_student_kl': int(support.sum()),
                        'D_grounding': layout['targets']['grounding'],
                        'D_clm': layout['targets']['language_replay'], 'D_assistant': layout['targets']['assistant_replay']}}
        yield manifest, (ground, language, joint, support)


def run(args):
    import torch
    import torch.nn.functional as F
    from alice.native.tokenizer import NativeTokenizer
    from training.m51_engine import tensor_hash
    from training.m68_inference import full_prefix

    config, frozen, recipe = load_freeze(args.freeze)
    historical_ref = ref(ROOT / 'configs/m6_9_4/experiment_v1.json')
    historical = read(checked_ref(historical_ref))['training']
    seed = config['training']['seeds'][0]
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    cache, runtime = checked_cache(config), _runtime()
    output = fresh(args.output)
    profiled = list(prepare(config, frozen, recipe, historical, tokenizer))
    _configure_cuda(seed)
    monitor, start = _monitor(recipe), monotonic()
    result = {'kind': 'alice.m696.objective-profile.v1', 'status': 'FAIL', 'freeze': ref(args.freeze),
              'implementation': ref(Path(__file__)), 'source': config['source'], 'runtime': runtime,
              'historical_training_recipe': historical_ref, 'seed': seed, 'geometry': list(GEOMETRY),
              'sampling_steps': list(STEPS), 'repeats_per_packet': REPEATS, 'warmups_per_window': 1,
              'optimizer_updates': 0, 'scoring_panels_opened': 0, 'cache_before': cache,
              'packets': [manifest for manifest, _ in profiled], 'phases': {},
              'method': 'B16×256 exact training batch, source weights, BF16 chunk, FP32 losses. CUDA event and physical '
                        'GPU NVML power integral over phase-specific synchronized windows. Energy includes card idle draw. '
                        'Gradient buffers are already live for B and C. C includes the frozen teacher resident in memory. '
                        'Optimizer state, optimizer updates and gradient diagnostic/clipping work are excluded. B CLM and '
                        'assistant share one forward/backward. D has one joint grounding and replay forward/backward. '
                        'Shared work is measured jointly and no phase cost is estimated by subtracting branches. '
                        'Each measurement starts with a warmed allocator after one phase-matched warmup.'}

    def guard(state):
        if (state['telemetry_status'] != 'nvml' or state['memory_limit_exceeded']
                or monotonic() - start > WALL_LIMIT_S):
            raise RuntimeError('The short objective profile exceeded its time, memory or telemetry bounds')

    def measure(work):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        work()  # Untimed warmup using the same packet and exact phase implementation.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        baseline = {'cuda_live_allocated_bytes': torch.cuda.memory_allocated(),
                    'cuda_live_reserved_bytes': torch.cuda.memory_reserved()}
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        before = monitor.snapshot()
        guard(before)
        begin.record()
        for _ in range(REPEATS):
            work()
        end.record()
        end.synchronize()
        after = monitor.snapshot()
        guard(after)
        coverage = after['gpu_power_coverage_s'] - before['gpu_power_coverage_s']
        samples = after['gpu_power_samples'] - before['gpu_power_samples']
        energy, initial_energy = (snapshot['gpu_energy_wh'] for snapshot in (after, before))
        if samples < 2 or coverage <= 0 or energy is None or initial_energy is None or energy <= initial_energy:
            raise RuntimeError('Insufficient NVML energy sampling over an objective window')
        return {**baseline, 'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved(), 'cuda_s': begin.elapsed_time(end) * .001,
                'wall_s': after['wall_time_s'] - before['wall_time_s'], 'gpu_energy_wh': energy - initial_energy,
                'power_coverage_s': coverage, 'power_samples': samples + 1, 'repeats': REPEATS}

    try:
        _start_monitor(monitor, recipe)
        model, _ = _m69_source('cuda:0')
        model.train()
        before_model = tensor_hash(model)

        def logits(ids):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return model(ids)

        def backward(loss):
            scalar = float(loss.detach())
            if not math.isfinite(scalar):
                raise FloatingPointError('Objective profile encountered a nonfinite loss')
            loss.backward()

        weights = recipe['diverse_weights']
        temperature = recipe['kl_temperature']
        phases = defaultdict(list)
        for manifest, (ground, language, joint, _) in profiled:
            (g_ids, g_y), (n_ids, n_y), (d_ids, d_y) = (tuple(torch.as_tensor(x, device='cuda:0') for x in batch)
                                                          for batch in (ground, language, joint))

            def grounding():
                model.zero_grad(set_to_none=True)
                predictions = logits(g_ids)
                loss = cross_entropy(predictions, g_y)
                backward(recipe['grounding_weight'] * loss)

            def diverse():
                natural_logits = logits(n_ids)
                clm = cross_entropy(natural_logits[:4], n_y[:4])
                assistant = cross_entropy(natural_logits[4:8], n_y[4:8])
                backward(weights['clm'] * clm + weights['assistant'] * assistant)

            def historical_joint():
                model.zero_grad(set_to_none=True)
                predictions = logits(d_ids)
                losses = _loss_by_source(predictions, d_y)
                backward(sum(historical['loss_weights'][key] * value for key, value in losses.items()))

            for name, work in (('A_grounding', grounding), ('B_clm_and_assistant', diverse),
                               ('D_grounding_and_historical_replay', historical_joint)):
                if name == 'B_clm_and_assistant':
                    grounding()
                phases[name].append({'packet_step': manifest['step'], **measure(work)})

        teacher, _ = _m69_source('cuda:0')
        teacher.eval().requires_grad_(False)
        before_teacher = tensor_hash(teacher)
        for manifest, (ground, language, _, mask) in profiled:
            (g_ids, g_y), (n_ids, _) = (tuple(torch.as_tensor(x, device='cuda:0') for x in batch)
                                         for batch in (ground, language))
            support = torch.as_tensor(mask, device='cuda:0')
            grounding()

            def teacher_forward():
                with torch.no_grad():
                    reference = full_prefix(teacher, n_ids)
                    return F.log_softmax(reference[support].float() / temperature, dim=-1)

            phases['C_teacher'].append({'packet_step': manifest['step'], **measure(teacher_forward)})
            teacher_log_probs = teacher_forward()

            def student_kl():
                predictions = logits(n_ids)
                loss = kl_loss(predictions, teacher_log_probs, support, temperature)
                backward(config['training']['kl_weight'] * loss)

            phases['C_student_kl'].append({'packet_step': manifest['step'], **measure(student_kl)})
            del teacher_log_probs

        unchanged = {'student': tensor_hash(model) == before_model, 'teacher': tensor_hash(teacher) == before_teacher}
        if not all(unchanged.values()):
            raise RuntimeError('Objective profile changed model weights')
        for name, windows in phases.items():
            repetitions = sum(item['repeats'] for item in windows)
            result['phases'][name] = {'windows': windows, 'measured_repetitions': repetitions,
                **{f'mean_{key}_per_repetition': sum(item[key] for item in windows) / repetitions
                   for key in ('cuda_s', 'wall_s', 'gpu_energy_wh')},
                **{key: max(item[key] for item in windows)
                   for key in ('cuda_peak_allocated_bytes', 'cuda_peak_reserved_bytes')}}
        result.update(status='PASS', tensor_digests_unchanged=unchanged)
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        result.update(wall_s=monotonic() - start, resources=monitor.stop())
        try:
            result['cache_after'] = checked_cache(config)
        except BaseException as error:
            result.update(status='FAIL', cache_error=f'{type(error).__name__}: {error}')
            raise
        finally:
            write_new(output, result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--freeze', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    run(parser.parse_args())
