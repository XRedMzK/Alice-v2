"""M55 validation/closed readouts with causal local-prefix diagnostics.

Gold affects metric membership only after the model forward. No logits, gold
answer, or completion oracle is fed back to the model or free generation.
"""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from training.m50_corpus import TOKENIZER, TOKENIZER_SHA256
from training.m52_panels import PanelDataset
from training.m53_diagnostics import causal_completion_sets, measure
from training.m54_evaluation import ValidationPanels

ROOT = Path(__file__).resolve().parents[1]
PANEL_KIND = 'alice.m54.independent-panels.v1'
DECISION_KIND = 'alice.m55.post-validation-decision.v1'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def authorize_closed(decision_path, decision_sha256, checkpoint, panel_sha256):
    """Validate the complete post-selection receipt before opening test arrays."""
    if not decision_path or not decision_sha256 or not checkpoint:
        raise PermissionError('Closed evaluation needs a pinned post-validation decision and checkpoint')
    decision_path = Path(decision_path)
    if sha(decision_path) != decision_sha256:
        raise PermissionError('Closed decision bytes differ from the authorized SHA')
    value = json.loads(decision_path.read_text())
    if (value.get('kind') != DECISION_KIND or value.get('frozen_before_closed_test') is not True
            or value.get('selection_used_closed_test') is not False
            or value.get('panel_manifest_sha256') != panel_sha256):
        raise PermissionError('Closed scores cannot precede a frozen validation-only decision')
    checkpoints = value.get('closed_authorized_checkpoints', [])
    if not 1 <= len(checkpoints) <= 3 or len({str(Path(row['path']).resolve()) for row in checkpoints}) != len(checkpoints):
        raise PermissionError('Closed decision permits at most three distinct baseline/best/endpoint checkpoints')
    checkpoint = Path(checkpoint).resolve()
    authorized = [row for row in checkpoints
                  if Path(row['path']).resolve() == checkpoint]
    if len(authorized) != 1 or sha(checkpoint) != authorized[0]['sha256']:
        raise PermissionError('Checkpoint is outside the frozen closed readout decision')
    return {'decision_path': str(decision_path.resolve()), 'decision_sha256': decision_sha256,
            'checkpoint_sha256': authorized[0]['sha256'], 'targets': authorized[0]['targets']}


class Panels:
    def __init__(self, path, *, split='validation', decision_path=None,
                 decision_sha256=None, checkpoint=None):
        if split == 'validation':
            obj = ValidationPanels(path)
            self.__dict__.update(obj.__dict__)
            self.closed_authorization = None
            return
        if split != 'test':
            raise ValueError('Only validation or explicitly authorized test panels')
        path = Path(path)
        self.manifest_path = path/'manifest.json' if path.is_dir() else path
        self.root = self.manifest_path.parent.resolve()
        self.manifest_sha256 = sha(self.manifest_path)
        self.closed_authorization = authorize_closed(decision_path, decision_sha256, checkpoint,
                                                      self.manifest_sha256)
        self.manifest = json.loads(self.manifest_path.read_text())
        m = self.manifest
        if (m.get('kind') != PANEL_KIND or m.get('sequence_length') != 1024
                or m.get('tokenizer_sha256') != TOKENIZER_SHA256 or sha(TOKENIZER) != TOKENIZER_SHA256
                or m.get('qualification', {}).get('status') != 'passed'):
            raise ValueError('Frozen qualified production-tokenizer panels required')
        if ref := m.get('corpus_manifest_ref'):
            corpus = (self.root/ref['path']).resolve()
            if sha(corpus) != ref['sha256'] or json.loads(corpus.read_text()).get('qualification', {}).get('status') != 'passed':
                raise ValueError('Frozen qualified corpus reference differs')
        self.panels = {}
        for name, entry in m['panels'].items():
            if entry['split'] != 'test':
                continue
            data = PanelDataset(self.root, name, entry, m, self.manifest_sha256)
            valid = data.y != -100
            aligned = valid[:, :-1] & (data.x[:, 1:] != 0)
            if (np.any((data.x < 0) | (data.x >= 32768))
                    or np.any(valid & ~((data.y == 2) | ((data.y >= 7) & (data.y < 32768))))
                    or np.any(data.b < 0) or np.any(data.b[~valid] != 0)
                    or np.any(data.b[data.y == 2] != 0)
                    or np.any(data.y[:, :-1][aligned] != data.x[:, 1:][aligned])):
                raise ValueError('Closed token/byte/causal alignment differs')
            self.panels[name] = data
        self.split = 'test'
        self.info = {'split': 'test', 'closed_test_opened': True,
                     'selection_panels': [], 'manifest_sha256': self.manifest_sha256}


def local_buckets(x, y, byte_weights, nll):
    """NLL already exists; prefix candidates do not accept a gold argument."""
    x, y = np.asarray(x), np.asarray(y)
    byte_weights, nll = np.asarray(byte_weights), np.asarray(nll, dtype=np.float64)
    if (x.ndim != 1 or x.shape != y.shape or y.shape != nll.shape
            or byte_weights.shape != y.shape or not np.isfinite(nll).all()
            or np.any(byte_weights < 0) or np.any(byte_weights[y == -100] != 0)):
        raise ValueError('Diagnostic window/NLL/byte arrays differ')
    candidates = causal_completion_sets(x)
    valid = y != -100
    repeated = np.fromiter((bool(valid[i] and int(y[i]) in candidates[i])
                            for i in range(len(y))), dtype=bool)
    return {name: measure(nll[mask].sum(), mask.sum(), byte_weights[mask].sum())
            for name, mask in {'valid': valid, 'repeated_4gram': repeated,
                               'novel_4gram': valid & ~repeated}.items()}


def _sum_measures(rows):
    return measure(sum(r['nll_sum'] for r in rows), sum(r['targets'] for r in rows),
                   sum(r['bytes'] for r in rows))


def evaluate_panels(model, panels, *, device, batch_size=8, check=None):
    device = torch.device(device)
    previous = model.training
    model.eval()
    results, records = {}, []
    try:
        with torch.no_grad():
            for name, data in panels.panels.items():
                panel_rows = []
                for start in range(0, len(data), batch_size):
                    if check:
                        check()
                    rows = [data.window(i) for i in range(start, min(start+batch_size, len(data)))]
                    x = torch.stack([r['input_ids'] for r in rows]).to(device)
                    y = torch.stack([r['targets'] for r in rows]).to(device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                        logits = model(x)
                        losses = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                                 y.reshape(-1), reduction='none', ignore_index=-100).reshape(y.shape)
                    # No bucket labels or gold-dependent candidate lookup before this forward.
                    nll = losses.double().cpu().numpy()
                    for i, row in enumerate(rows):
                        buckets = local_buckets(row['input_ids'].numpy(), row['targets'].numpy(),
                                                row['target_bytes'].numpy(), nll[i])
                        total = buckets['valid']
                        meta = row['meta']
                        record = {'panel': name, 'doc_id': meta['doc_id'],
                                  'group_id': meta.get('group_id', meta['doc_id']),
                                  'domain': meta['domain'], 'position': meta.get('panel_position', meta.get('position')),
                                  'input_start': meta.get('input_start'), 'target_start': meta.get('target_start'),
                                  **total, 'diagnostics': buckets}
                        records.append(record)
                        panel_rows.append(record)
                    del logits, losses, x, y, nll
                total = _sum_measures(panel_rows)
                if not math.isfinite(total['ce']):
                    raise FloatingPointError('Nonfinite held-out CE')
                results[name] = {'total': {**total, 'windows': len(data)}, 'info': data.info}
    finally:
        model.train(previous)
    prefix = 'id' if panels.split == 'validation' else 'test'
    domain_names = ({d: [f'train_gap_{d}'] for d in ('ru', 'en', 'code')}
                    if panels.split == 'train_gap' else
                    {d: [f'{prefix}_{d}_{p}' for p in ('start', 'middle', 'end')] for d in ('ru', 'en', 'code')})
    primary_names = [name for names in domain_names.values() for name in names]
    if any(name not in results for name in primary_names):
        raise ValueError('Missing predeclared primary domain/position panels')
    macro = sum(results[name]['total']['ce'] for name in primary_names)/len(primary_names)
    by_domain = {domain: _sum_measures([results[name]['total'] for name in domain_names[domain]])
                 for domain in ('ru', 'en', 'code')}
    descriptive = {name: entry for name, entry in results.items()
                   if 'narrative_' in name or 'education_technical_' in name}
    diagnostics = {name: {bucket: _sum_measures([r['diagnostics'][bucket] for r in records if r['panel'] == name])
                          for bucket in ('valid', 'repeated_4gram', 'novel_4gram')}
                   for name in results}
    domain_diagnostics = {d: {bucket: _sum_measures([diagnostics[name][bucket]
                                                    for name in domain_names[d]])
                              for bucket in ('valid', 'repeated_4gram', 'novel_4gram')}
                          for d in ('ru', 'en', 'code')}
    return {'kind': 'alice.m55.train-gap-readout.v1' if panels.split == 'train_gap' else 'alice.m55.heldout-readout.v1', 'stage': 'M5.5', 'split': panels.split,
            'primary_ce': macro if panels.split == 'validation' else None,
            'descriptive_primary_macro_ce': macro,
            'selection_panels': primary_names if panels.split == 'validation' else [],
            'primary_scope': ('Equal macro over three fixed train domain panels, not validation selection' if panels.split == 'train_gap' else 'Equal macro over nine predeclared domain-position strata; narrative/education descriptive and separate'),
            'by_domain_primary': by_domain, 'narrative_education': descriptive,
            'panels': results, 'diagnostics_by_panel': diagnostics,
            'diagnostics_by_domain_primary': domain_diagnostics, 'window_records': records,
            'panel_manifest_sha256': panels.manifest_sha256,
            'closed_test_opened': panels.split == 'test', 'closed_authorization': panels.closed_authorization,
            'optimizer_updates': 0, 'retained_logits': False,
            'classifier_scope': 'Local actual input-prefix completion sets; gold membership only after forward NLL. No oracle/query or generation changes. Novel-for-prefix is not proof of never-seen training knowledge.',
            'sampling_scope': 'Same-source/author/project windows are correlated. Supplemental panels may reuse primary documents; denominators are explicit and not independent replications.',
            'evaluation_source_sha256': sha(__file__)}


def compact_result(value):
    """Bounded checkpoint summary; full records belong to immutable eval JSON."""
    return {key: val for key, val in value.items() if key != 'window_records'}


def evaluate_training_validation(model, panel_manifest, *, device, batch_size=8, check=None):
    return evaluate_panels(model, Panels(panel_manifest), device=device, batch_size=batch_size, check=check)


class TrainGapPanels:
    """Fixed actual next10M train windows, never a held-out selection score."""
    def __init__(self, path, *, expected_corpus_sha256):
        path = Path(path)
        self.manifest_path = path/'manifest.json' if path.is_dir() else path
        self.root = self.manifest_path.parent.resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        self.manifest_sha256 = sha(self.manifest_path)
        m = self.manifest
        names = [f'train_gap_{d}' for d in ('ru', 'en', 'code')]
        if (m.get('kind') != 'alice.m55.fixed-train-gap-panels.v1'
                or m.get('sequence_length') != 1024 or m.get('tokenizer_sha256') != TOKENIZER_SHA256
                or m.get('corpus_manifest_sha256') != expected_corpus_sha256
                or set(m.get('selection_panels', [])) != set(names)
                or set(m.get('panels', {})) != set(names)
                or m.get('source_counts_start') != 100000000
                or m.get('supervised_before_cumulative_targets') != 110000000):
            raise ValueError('Fixed actual next10M train-gap identity differs')
        self.panels = {}
        for name, entry in m['panels'].items():
            if entry['split'] != 'train':
                raise PermissionError('A held-out/closed panel cannot become train-gap material')
            data = PanelDataset(self.root, name, entry, m, self.manifest_sha256)
            valid = data.y != -100
            if (not valid.all() or np.any((data.x < 0) | (data.x >= 32768))
                    or np.any(~((data.y == 2) | ((data.y >= 7) & (data.y < 32768))))
                    or np.any(data.b < 0) or np.any(data.b[data.y == 2] != 0)
                    or np.any(data.y[:, :-1] != data.x[:, 1:])):
                raise ValueError('Train-gap windows must be full-supervised causal token/byte rows')
            self.panels[name] = data
        self.split = 'train_gap'
        self.closed_authorization = None
        self.info = {'split': 'train_gap', 'selection_panels': [], 'closed_test_opened': False}


def evaluate_train_gap(model, path, validation, *, cumulative_targets, expected_corpus_sha256,
                       device, batch_size=8, check=None):
    panels = TrainGapPanels(path, expected_corpus_sha256=expected_corpus_sha256)
    value = evaluate_panels(model, panels, device=device, batch_size=batch_size, check=check)
    value['target_window_exposure'] = ('all_supervised_by110M' if cumulative_targets >= 110000000
                                       else 'future_train_at_A100M' if cumulative_targets == 100000000
                                       else 'mixed_seen_status_before110M')
    value['validation_minus_train_macro_CE'] = (validation['primary_ce']-value['descriptive_primary_macro_ce']
                                               if validation['primary_ce'] is not None else None)
    value['gap_scope'] = 'Fixed48 train windows (16/domain, one position design) versus144 validation primary windows (16docs/domain, threepositions). Domain-macro CE difference is descriptive; documents/positions/distributions differ. At A100M these are future supervised windows, not trained accuracy.'
    return value
