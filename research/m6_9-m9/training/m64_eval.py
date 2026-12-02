"""Frozen M6.4 validation and literal generation; no test selection or repairs.

The M5.5 loss definitions and M5.7 short-document evaluator are reused unchanged.
Forward hooks retain all generation output tensors losslessly. Heldout records
retain every target NLL, gold/EOS logit, argmax and exact local 4gram membership.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE_SHA256 = '605b6c0ff555f6dca414247818132ac79a927a6cc19fbd98ef062bb772a4c473'
TOKENIZER_SHA256 = 'e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc'
MILESTONES = [0, 20_000_000, 50_000_000, 80_000_000, 100_000_000]
MODES = [{'mode': 'greedy', 'temperature': 0.0, 'top_p': 1.0, 'seeds': [5157]},
         {'mode': 'top_p', 'temperature': 0.8, 'top_p': 0.9, 'seeds': [5257]}]


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def _checked_ref(ref):
    path = Path(ref['path'])
    if not path.is_absolute():
        path = ROOT / path
    if sha(path) != ref['sha256']:
        raise ValueError('Frozen M64 evaluation reference changed: ' + str(path))
    return path


def load_plan(path):
    path = Path(path)
    p = json.loads(path.read_text())
    if (p.get('kind') != 'alice.m64.fixed-evaluation.v1'
            or p.get('frozen_before_GPU_runs') is not True
            or p.get('closed_test_allowed') is not False
            or p.get('milestones_new_targets') != MILESTONES
            or p.get('source_checkpoint_sha256') != SOURCE_SHA256
            or p.get('max_new_tokens') != 96 or p.get('modes') != MODES
            or p.get('repetition_penalty') is not False or p.get('format_repair') is not False
            or p.get('retention') != 'all_generation_logits_native_dtype_heldout_per_target_NLL_gold_EOS_4gram_tokens'):
        raise ValueError('Frozen validation-only M64 plan required')
    for name in ('ordinary_manifest', 'narrative_manifest', 'independent_manifest', 'ancestry', 'prompts', 'tokenizer'):
        _checked_ref(p[name])
    if p['tokenizer']['sha256'] != TOKENIZER_SHA256:
        raise ValueError('Production tokenizer identity differs')
    protocol = json.loads(_checked_ref(p['prompts']).read_text())
    prefixes = protocol.get('prefixes', [])
    if (protocol.get('kind') != 'alice.m64.fixed-prompts.v1' or len(prefixes) != 17
            or len({r['id'] for r in prefixes}) != 17
            or not all(isinstance(r.get('text'), str) and r['text'] for r in prefixes)
            or sum(r.get('task') == 'real_text_continuation' for r in prefixes) != 2
            or sum(r.get('task') == 'ordinary_user' for r in prefixes) != 3
            or sum(r.get('task') == 'context_fact' for r in prefixes) != 4):
        raise ValueError('Seventeen frozen real/fact/ordinary/narrative prompts required')
    return p, protocol


class _PanelView:
    def __init__(self, data, indices):
        if (not isinstance(indices, list) or not indices
                or any(type(i) is not int or not 0 <= i < len(data) for i in indices)
                or indices != sorted(set(indices))):
            raise ValueError('Nonempty unique ordered safe panel indices required')
        self.data, self.indices = data, indices
        self.rows = [data.rows[i] for i in indices]
        self.info = {**data.info, 'windows': len(indices), 'M64_safe_indices': indices,
                     'original_windows': len(data),
                     'actual_safe_targets': sum(int((data.y[i] != -100).sum()) for i in indices)}

    def __len__(self):
        return len(self.indices)

    def window(self, index):
        return self.data.window(self.indices[index])


def safe_panels(plan):
    """Load validation arrays only, then apply ancestry exclusions before scoring."""
    from training.m57_evaluation import Panels, NarrativePanels
    ordinary = Panels(_checked_ref(plan['ordinary_manifest']))
    narrative = NarrativePanels(_checked_ref(plan['narrative_manifest']))
    ancestry = json.loads(_checked_ref(plan['ancestry']).read_text())
    if (ancestry.get('kind') != 'alice.m64.eval-ancestry.v1'
            or ancestry.get('source_checkpoint_sha256') != SOURCE_SHA256
            or ancestry.get('ordinary_manifest_sha256') != ordinary.manifest_sha256
            or ancestry.get('narrative_manifest_sha256') != narrative.manifest_sha256):
        raise ValueError('Actual A400 ancestry exclusion receipt required')
    for panels, key in ((ordinary, 'ordinary_keep'), (narrative, 'narrative_keep')):
        keep = ancestry[key]
        if set(keep) != set(panels.panels):
            raise ValueError('Ancestry receipt must account for every validation panel')
        # Empty supplemental panels may be omitted; primary strata must survive.
        primary = ({f'id_{d}_{p}' for d in ('ru', 'en', 'code') for p in ('start', 'middle', 'end')}
                   if key == 'ordinary_keep' else {'narrative_ru', 'narrative_en'})
        if any(not keep[name] for name in primary):
            raise ValueError('Ancestry audit emptied a frozen primary panel; refreeze before GPU')
        panels.panels = {name: _PanelView(data, keep[name]) for name, data in panels.panels.items() if keep[name]}
    return ordinary, narrative, ancestry


class IndependentPanels:
    def __init__(self, path):
        from training.m52_panels import PanelDataset
        path = Path(path)
        self.root, self.manifest_path = path.parent.resolve(), path
        self.manifest_sha256 = sha(path)
        m = json.loads(path.read_text())
        if (m.get('kind') != 'alice.m64.independent-validation.v1' or m.get('split') != 'validation'
                or m.get('tokenizer_sha256') != TOKENIZER_SHA256
                or any(r.get('split') != 'validation' for r in m.get('panels', {}).values())):
            raise PermissionError('Existing ancestry-audited validation rows only')
        _checked_ref(m['ancestry_receipt'])
        self.panels = {name: PanelDataset(self.root, name, entry, m, self.manifest_sha256)
                       for name, entry in m['panels'].items()}
        self.split = 'validation'
        self.info = m.get('scope')


def evaluate_independent(model, panels, *, device, batch_size=8, check=None):
    import torch
    from torch.nn import functional as F
    from training.m55_evaluation import local_buckets
    from training.m53_diagnostics import measure
    records = []
    device = torch.device(device)
    previous = model.training
    model.eval()
    try:
        with torch.no_grad():
            for name, data in panels.panels.items():
                for start in range(0, len(data), batch_size):
                    if check:
                        check()
                    rows = [data.window(i) for i in range(start, min(start + batch_size, len(data)))]
                    x = torch.stack([r['input_ids'] for r in rows]).to(device)
                    y = torch.stack([r['targets'] for r in rows]).to(device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                        logits = model(x)
                        nll = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1),
                                              reduction='none', ignore_index=-100).reshape(y.shape)
                    losses, predictions = nll.double().cpu().numpy(), logits.argmax(-1).cpu().numpy()
                    for i, row in enumerate(rows):
                        yy = row['targets'].numpy()
                        eos = yy == 2
                        buckets = local_buckets(row['input_ids'].numpy(), yy, row['target_bytes'].numpy(), losses[i])
                        records.append({'panel': name, **row['meta'], **buckets['valid'], 'diagnostics': buckets,
                                        'eos_targets': int(eos.sum()), 'eos_nll_sum': float(losses[i][eos].sum()),
                                        'eos_argmax_correct': int((predictions[i][eos] == 2).sum())})
                    del x, y, logits, nll
    finally:
        model.train(previous)
    def totals(rr):
        return measure(sum(r['nll_sum'] for r in rr), sum(r['targets'] for r in rr), sum(r['bytes'] for r in rr))
    return {'kind': 'alice.m64.independent-source-readout.v1', 'split': 'validation', 'closed_test_opened': False,
            'total': totals(records), 'windows': len(records),
            'by_domain': {d: totals([r for r in records if r['domain'] == d]) for d in ('ru', 'en', 'code')},
            'by_panel': {p: totals([r for r in records if r['panel'] == p]) for p in panels.panels},
            'window_records': records, 'scope': panels.info, 'panel_manifest_sha256': panels.manifest_sha256,
            'selection_eligible': False, 'language_quality_claim': False}


def evaluate_training_validation(model, panel_manifest, *, device, batch_size=8, check=None):
    """Inline engine metric; M64 plan supplies the same ancestry-safe fixed rows."""
    from training.m55_evaluation import evaluate_panels
    if isinstance(panel_manifest, (str, Path)) and json.loads(Path(panel_manifest).read_text()).get('kind') == 'alice.m64.fixed-evaluation.v1':
        plan, _ = load_plan(panel_manifest)
        panels, _, _ = safe_panels(plan)
    else:
        from training.m57_evaluation import Panels
        panels = Panels(panel_manifest)
    value = evaluate_panels(model, panels, device=device, batch_size=batch_size, check=check)
    value.update(stage='M6.4', closed_test_opened=False, optimizer_updates=0,
                 language_quality_claim=False, evaluation_source_sha256=sha(__file__))
    return value


class RawForwardWriter:
    """Immutable per-forward arrays, with native BF16 represented as uint16 bits."""
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.records = []

    def append(self, label, inputs, output, *, targets=None, target_bytes=None, metadata=None):
        import torch
        if not isinstance(output, torch.Tensor) or output.ndim != 3:
            raise ValueError('A complete [B,T,V] output tensor is required')
        cpu = output.detach().contiguous().cpu()
        dtype = str(cpu.dtype)
        if cpu.dtype == torch.bfloat16:
            logits = cpu.view(torch.uint16).numpy()
        elif cpu.dtype in (torch.float16, torch.float32, torch.float64):
            logits = cpu.numpy()
        else:
            raise ValueError('Unexpected logits dtype')
        arrays = {'input_ids': inputs.detach().cpu().numpy(), 'logits': logits,
                  'logits_torch_dtype': np.array(dtype)}
        if targets is not None:
            arrays['targets'] = np.asarray(targets)
            arrays['target_bytes'] = np.asarray(target_bytes)
        name = f'forward-{len(self.records):06d}.npz'
        target = self.root / name
        temporary = target.with_suffix('.tmp')
        with temporary.open('xb') as handle:
            # ZIP_STORED: no lossy cast, compression reordering, or discarded vocabulary.
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        row = {'path': name, 'sha256': sha(target), 'bytes': target.stat().st_size,
               'label': label, 'shape': list(output.shape), 'torch_dtype': dtype,
               'representation': 'native_bfloat16_uint16_bits' if dtype == 'torch.bfloat16' else 'native_numpy',
               'metadata': metadata}
        self.records.append(row)
        with (self.root / 'index.jsonl').open('a') as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        return row

    def append_targets(self, label, inputs, output, rows):
        import torch
        from torch.nn import functional as F
        from training.m53_diagnostics import causal_completion_sets
        targets = np.stack([r['targets'].numpy() for r in rows])
        byte_weights = np.stack([r['target_bytes'].numpy() for r in rows])
        y = torch.as_tensor(targets, device=output.device)
        with torch.no_grad():
            logits = output.detach().float()
            nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                  reduction='none', ignore_index=-100).reshape(y.shape)
            safe_y = y.masked_fill(y == -100, 0)
            gold_logits = logits.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
            eos_logits = logits[..., 2]
            predictions = logits.argmax(-1)
        xx = inputs.detach().cpu().numpy()
        repeated = []
        for x, target in zip(xx, targets):
            candidates = causal_completion_sets(x)
            repeated.append([bool(t != -100 and int(t) in candidates[i]) for i, t in enumerate(target)])
        name = f'targets-{len(self.records):06d}.npz'
        target = self.root / name
        temporary = target.with_suffix('.tmp')
        arrays = {'input_ids': xx, 'targets': targets, 'target_bytes': byte_weights,
                  'nll': nll.double().cpu().numpy(), 'gold_logits': gold_logits.cpu().numpy(),
                  'eos_logits': eos_logits.cpu().numpy(), 'argmax': predictions.cpu().numpy(),
                  'repeated_4gram': np.asarray(repeated, dtype=np.bool_),
                  'forward_logits_torch_dtype': np.array(str(output.dtype))}
        with temporary.open('xb') as handle:
            np.savez(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
        row = {'path': name, 'sha256': sha(target), 'bytes': target.stat().st_size,
               'label': label, 'shape': list(output.shape), 'torch_dtype': str(output.dtype),
               'representation': 'all_per_target_NLL_gold_EOS_logits_argmax_4gram_and_tokens',
               'full_vocabulary_logits_retained': False, 'metadata': [r['meta'] for r in rows]}
        self.records.append(row)
        with (self.root / 'index.jsonl').open('a') as handle:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
        return row


@contextmanager
def capture_panels(model, panels, writer, label, batch_size=8):
    expected = []
    for name, data in panels.panels.items():
        for start in range(0, len(data), batch_size):
            expected.append((name, [data.window(i) for i in range(start, min(start + batch_size, len(data)))]))
    cursor = 0

    def hook(_module, args, output):
        nonlocal cursor
        if cursor >= len(expected):
            raise ValueError('Unexpected evaluation forward')
        name, rows = expected[cursor]
        x = np.stack([r['input_ids'].numpy() for r in rows])
        if not np.array_equal(args[0].detach().cpu().numpy(), x):
            raise ValueError('Raw-logit row order differs from frozen panels')
        writer.append_targets(label + '/' + name, args[0], output, rows)
        cursor += 1

    handle = model.register_forward_hook(hook)
    try:
        yield
        if cursor != len(expected):
            raise ValueError('Not all frozen panel forwards were captured')
    finally:
        handle.remove()


def generation_diagnostics(case, tokens, text):
    from training.m57_generation import grounded_context_metric
    literal = [t for t in tokens if t >= 7]
    grams = [tuple(literal[i:i + 4]) for i in range(max(0, len(literal) - 3))]
    repeated = len(grams) - len(set(grams))
    return {**grounded_context_metric(case, text), 'fourgram_positions': len(grams),
            'repeated_fourgram_positions': repeated, 'novel_fourgram_positions': len(set(grams)),
            'repeated_fourgram_fraction': repeated / len(grams) if grams else None,
            'four_bit_only': bool(re.fullmatch(r'\s*[01](?:\s+[01]){3}\s*', text)),
            'bit_only_nonempty': bool(re.fullmatch(r'\s*[01](?:\s+[01])*\s*', text)),
            'scope': 'Within each literal generated suffix; no cross-case ngrams or semantic inference'}


def aggregate_generations(rows):
    def summarize(values):
        def mean(key):
            numbers = [r['metrics'][key] for r in values if r['metrics'].get(key) is not None]
            return sum(numbers) / len(numbers) if numbers else None
        return {'cases': len(values), 'complete_cases': sum(r['case_complete'] for r in values),
                'generated_tokens': sum(len(r['token_ids']) for r in values),
                **{name: mean(name) for name in ('eos_emitted', 'early_eos', 'distinct_1', 'distinct_2',
                    'repeated_bigram_fraction', 'repeated_fourgram_fraction', 'four_bit_only', 'bit_only_nonempty')},
                'terminal_punctuation_cases': sum(r['structural_completion']['terminal_text_punctuation'] for r in values),
                'fact_applicable': sum(r['metrics']['context_fact_applicable'] for r in values),
                'fact_first_word_correct': sum(r['metrics']['context_fact_first_word_correct'] is True for r in values)}
    return {'all': summarize(rows), 'by_mode': {m['mode']: summarize([r for r in rows if r['mode'] == m['mode']]) for m in MODES},
            'ordinary_user': summarize([r for r in rows if r['task'] == 'ordinary_user']),
            'real_text_continuation': summarize([r for r in rows if r['task'] == 'real_text_continuation']),
            'scope': 'Literal samples only; CE, EOS, punctuation and repetition do not establish language quality'}


def load_model_checkpoint(path, *, tokenizer_sha256=TOKENIZER_SHA256):
    """Trusted full A400 or M64 state, model-only GPU transfer, no Adam changes."""
    import torch
    from training.m51_engine import tensor_hash
    from training.m52_models import build_model, model_manifest
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_uid != os.getuid() or not stat.S_ISREG(path.stat().st_mode):
        raise ValueError('Owned local regular checkpoint required')
    digest = sha(path)
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    kind = state.get('checkpoint_kind')
    if kind not in ('m55.resume_full.v1', 'm64.resume_full.v1') or any(k not in state for k in ('optimizer', 'scheduler', 'rng', 'data_state')):
        raise ValueError('Full A400/M64 model/Adam/RNG checkpoint required')
    c = state['config']
    targets = state['counts']['targets']
    if (c['variant'] != 'A' or c['tokenizer_sha256'] != tokenizer_sha256
            or sha(c['tokenizer_path']) != tokenizer_sha256
            or kind == 'm55.resume_full.v1' and (targets != 400_000_000 or digest != SOURCE_SHA256)
            or kind == 'm64.resume_full.v1' and targets - 400_000_000 not in MILESTONES):
        raise ValueError('Frozen A400/M64 milestone identity differs')
    for name, expected in state['source_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('Pinned numerical source differs: ' + name)
    if c['source_sha256'] != state['source_sha256']:
        raise ValueError('Checkpoint/config source maps differ')
    weights = state['model']
    if not torch.equal(weights['embed_tokens.weight'], weights['lm_head.weight']):
        raise ValueError('Tied aliases differ')
    if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in weights.values() if torch.is_floating_point(v)):
        raise ValueError('Finite FP32 model weights required')
    with torch.device('meta'):
        model = build_model('A', c['model_config'])
    model.load_state_dict(weights, strict=True, assign=True)
    model.lm_head.weight = model.embed_tokens.weight
    manifest = model_manifest(model, 'A')
    saved = state['model_manifest']
    if (manifest['parameters']['total'] != 137_942_672 or manifest['architecture_sha256'] != saved['architecture_sha256']
            or manifest['tensors'] != saved['tensors']):
        raise ValueError('Native model architecture/shape/parameter count differs')
    model_digest = tensor_hash(model)
    if model_digest != state['model_tensor_sha256'] or sha(path) != digest:
        raise ValueError('Model tensor/checkpoint file changed while loading')
    model.eval()
    return model, {'checkpoint': str(path.resolve()), 'checkpoint_sha256': digest, 'checkpoint_kind': kind,
                   'targets': targets, 'new_targets': targets - 400_000_000, 'step': state['step'],
                   'architecture_sha256': manifest['architecture_sha256'], 'parameters': manifest['parameters']['total'],
                   'model_tensor_sha256_before': model_digest, 'optimizer_state_moved_to_GPU': False,
                   'production_activated': False, 'Bridge': False, 'Memory': False}
