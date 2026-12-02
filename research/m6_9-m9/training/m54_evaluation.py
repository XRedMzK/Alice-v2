"""Read-only M5.4 validation; closed panels never enter readiness training."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np

from training.m50_corpus import TOKENIZER, TOKENIZER_SHA256
from training.m52_panels import PanelDataset
from training.m52_evaluation import evaluate_panels

KIND = 'alice.m54.independent-panels.v1'


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


class ValidationPanels:
    def __init__(self, path, *, split='validation'):
        if split != 'validation':
            raise PermissionError('M5.4 readiness evaluation cannot open closed test')
        path = Path(path)
        self.manifest_path = path/'manifest.json' if path.is_dir() else path
        self.root = self.manifest_path.parent.resolve()
        self.manifest = json.loads(self.manifest_path.read_text())
        self.manifest_sha256 = sha(self.manifest_path)
        m = self.manifest
        if (m.get('kind') != KIND or m.get('sequence_length') != 1024
                or m.get('tokenizer_sha256') != TOKENIZER_SHA256
                or sha(TOKENIZER) != TOKENIZER_SHA256
                or m.get('qualification', {}).get('status') != 'passed'):
            raise ValueError('Qualified M54 panels and pinned production tokenizer required')
        if ref := m.get('corpus_manifest_ref'):
            source = (self.root/ref['path']).resolve()
            if sha(source) != ref['sha256']:
                raise ValueError('Qualified corpus reference changed')
            if json.loads(source.read_text()).get('qualification', {}).get('status') != 'passed':
                raise ValueError('Unqualified corpus cannot supply validation')
        selected = m.get('selection_panels', [])
        entries = m.get('panels', {})
        if (not selected or len(selected) != len(set(selected))
                or any(n not in entries or entries[n]['split'] != 'validation' for n in selected)):
            raise ValueError('Predeclared selection panels must all be validation')
        self.panels = {}
        for name, entry in entries.items():
            if entry['split'] != 'validation':
                continue  # Do not even open closed arrays or their text/metadata.
            data = PanelDataset(self.root, name, entry, m, self.manifest_sha256)
            x, y, b = data.x, data.y, data.b
            valid = y != -100
            if (np.any((x < 0) | (x >= 32768))
                    or np.any(valid & ~((y == 2) | ((y >= 7) & (y < 32768))))
                    or np.any(b < 0) or np.any(b[~valid] != 0)
                    or np.any(b[y == 2] != 0)):
                raise ValueError('Invalid validation token/byte masks')
            aligned = valid[:, :-1] & (x[:, 1:] != 0)
            if np.any(y[:, :-1][aligned] != x[:, 1:][aligned]):
                raise ValueError('Validation targets are not causal next-token labels')
            self.panels[name] = data
        self.split = 'validation'
        self.info = {'split': self.split, 'manifest_sha256': self.manifest_sha256,
                     'closed_test_opened': False, 'selection_panels': selected}


def evaluate_training_validation(model, panel_manifest, *, device, batch_size=8, check=None):
    panels = ValidationPanels(panel_manifest)
    value = evaluate_panels(model, panels, device=device, batch_size=batch_size,
                            selection_panels=panels.manifest['selection_panels'], check=check)
    return {**value, 'stage': 'M5.4', 'closed_test_opened': False,
            'optimizer_updates': 0, 'evaluation_source_sha256': sha(__file__)}
