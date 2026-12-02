"""Read-only M6.0 view excluding legacy train/heldout project conflicts.

Historical M5.4 bytes and document-local windows are never rewritten. Each role
has its own retained-window selection in original order. Heldout access remains
gated; jurisdiction-qualified public-domain admission requires its pinned proof.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from training.m50_corpus import TOKENIZER_SHA256
from training.m54_corpus import M54Corpus


ROOT = Path(__file__).resolve().parents[1]
KIND = 'alice.m60.baseline-view.v1'
BASELINE = 'data/m5_4/corpus-v2-qualified/manifest.json'
BASELINE_SHA = '100dc606b60c3be47a3cbc528e2e24575053e6ded1e91704d99bbf119f4e9be1'
DOMAINS = ('ru', 'en', 'code')


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def leaf_window(segment, index):
    if hasattr(segment, 'segments'):
        if getattr(segment, 'split', 'train') != 'train':
            return leaf_window(segment.segments[1], index)
        origin, local, count = map(int, segment.windows[index])
        leaf, row = leaf_window(segment.segments[origin], local)
        if int(row[2]) != count:
            raise ValueError('Nested historical target count differs')
        return leaf, row
    return segment, segment.windows[index]


class M60BaselineView:
    def __init__(self, manifest_path, split='train', *, allow_closed_test=False):
        self.manifest_path = Path(manifest_path).resolve()
        if self.manifest_path.is_dir():
            self.manifest_path /= 'manifest.json'
        self.root = self.manifest_path.parent
        self.manifest_sha256 = sha(self.manifest_path)
        self.manifest = m = json.loads(self.manifest_path.read_text())
        if (m['kind'] != KIND or m['tokenizer_sha256'] != TOKENIZER_SHA256
                or not m['qualification']['passed'] or m['source_manifest'] != {'path': BASELINE, 'sha256': BASELINE_SHA}):
            raise ValueError('Strict baseline identity/qualification differs')
        if set(m.get('selections', {})) != {'train', 'validation', 'test'}:
            raise ValueError('Strict baseline requires qualified selections for every role')
        if m.get('exclude_pd_unqualified') is False:
            ref = m.get('jurisdiction_qualification')
            if not isinstance(ref, dict) or not ref.get('path') or not ref.get('sha256'):
                raise ValueError('Public-domain baseline requires pinned jurisdiction qualification')
            path = (ROOT / ref['path']).resolve()
            if not path.is_relative_to(ROOT / 'docs/evidence/m6_0') or sha(path) != ref['sha256']:
                raise ValueError('Jurisdiction qualification path/hash differs')
            proof = json.loads(path.read_text())
            if not proof.get('passed') or proof.get('country_code') != 'US' or proof.get('owner_confirmed') is not True:
                raise ValueError('Applicable U.S. qualification is not confirmed')
        if split not in ('train', 'validation', 'test') or split == 'test' and not allow_closed_test:
            raise PermissionError('Unknown or closed baseline split')
        if sha(ROOT / BASELINE) != BASELINE_SHA:
            raise ValueError('Original M5.4 baseline changed')
        self.source = M54Corpus(ROOT / BASELINE, split=split, allow_closed_test=allow_closed_test)
        self.sequence_length, self.split = 1024, split
        self.selection = None
        if split in m['selections']:
            ref = m['selections'][split]
            path = (self.root / ref['path']).resolve()
            if not path.is_relative_to(self.root) or path != (self.root / ref['path']).absolute() or sha(path) != ref['sha256']:
                raise ValueError('Strict baseline selection path/hash differs')
            if path.stat().st_size != ref['count'] * 24 or ref['columns'] != ['source_M54_window_index', 'target_count', 'domain_id']:
                raise ValueError('Unknown strict baseline selection layout')
            self.selection = (np.memmap(path, mode='r', dtype='<i8', shape=(ref['count'], 3))
                              if ref['count'] else np.empty((0, 3), dtype='<i8'))
            if len(self.selection) and (np.any(self.selection[:, 0] < 0)
                    or np.any(self.selection[:, 0] >= len(self.source))
                    or np.any(np.diff(self.selection[:, 0]) <= 0)
                    or np.any(self.selection[:, 1] < 1) or np.any(self.selection[:, 1] > 1024)
                    or np.any(self.selection[:, 2] < 0) or np.any(self.selection[:, 2] > 2)):
                raise ValueError('Baseline windows repeated, invalid or out of bounds')
            expected = m['retained_train_targets'] if split == 'train' else m['split_statistics'][split]['retained_targets']
            if int(self.selection[:, 1].sum()) != expected:
                raise ValueError('Strict baseline target count differs')
            self.info = {'total_actual_targets': expected,
                         'selected_supervised_targets_by_domain': (m['retained_train_targets_by_domain'] if split == 'train'
                            else m['split_statistics'][split]['retained_targets_by_domain']),
                         'finite_nonrepeating': True, 'document_local': True,
                         'strict_legacy_project_exclusions_applied': True}

    def __len__(self):
        return len(self.source) if self.selection is None else len(self.selection)

    def window(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError('Window outside finite baseline view')
        source_index = index if self.selection is None else int(self.selection[index, 0])
        row = self.source.window(source_index)
        if self.selection is not None and row['meta']['target_count'] != int(self.selection[index, 1]):
            raise ValueError('Selected historical target count changed')
        row['meta']['m60_baseline_source_window'] = source_index
        row['meta']['window_index'] = index
        return row

    def window_metadata(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError('Window outside finite baseline view')
        if self.selection is not None:
            return DOMAINS[int(self.selection[index, 2])], int(self.selection[index, 1])
        leaf, row = leaf_window(self.source, index)
        return leaf._doc(int(row[0]))['domain'], int(row[2])

    def iter_window_metadata(self):
        if self.split != 'train':
            raise PermissionError('Scheduling metadata is train-only')
        for index in range(len(self)):
            domain, count = self.window_metadata(index)
            yield {'window_index': index, 'domain': domain, 'target_count': count}
