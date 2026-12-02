"""Causal-prefix diagnostic labels; never feed gold/buckets into the model.

The candidate completion SET depends only on input_ids[:position+1]. Gold is
looked up in that set only after forward NLL has been computed. The model never
receives a repetition oracle. Context is local to one actual document window.
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

FREQUENCY_EDGES = (0, 10, 100, 1000, 10000)
FREQUENCY_LABELS = ('unseen', '1-10', '11-100', '101-1000', '1001-10000', '>10000')


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def causal_completion_sets(input_ids):
    """One immutable candidate set per logit position, without any target arg."""
    ids = [int(value) for value in input_ids]
    if any(value < 0 for value in ids):
        raise ValueError('Input IDs must be nonnegative')
    history = defaultdict(set)
    result = []
    for position, value in enumerate(ids):
        if value < 7:
            history.clear()
        if position >= 3:
            prior_four = ids[position-3:position+1]
            if all(token >= 7 for token in prior_four):
                history[tuple(prior_four[:3])].add(value)
        triple = ids[position-2:position+1] if position >= 2 else []
        candidates = history.get(tuple(triple), ()) if len(triple) == 3 and min(triple) >= 7 else ()
        result.append(frozenset(candidates))
    return tuple(result)


def postprediction_categories(input_ids, targets, frequencies):
    """Apply gold membership for metrics AFTER causal candidates are fixed."""
    x = np.asarray(input_ids, dtype=np.int64)
    y = np.asarray(targets, dtype=np.int64)
    frequencies = np.asarray(frequencies)
    if x.ndim != 1 or y.shape != x.shape or frequencies.shape != (32768,):
        raise ValueError('Expected one input/target window and BPE32768 frequency vector')
    if np.any((y != -100) & ((y < 0) | (y >= len(frequencies)))):
        raise ValueError('Target outside production vocabulary')
    candidates = causal_completion_sets(x)
    valid = y != -100
    repeat = np.fromiter((bool(valid[i] and int(y[i]) in candidates[i]) for i in range(len(y))), dtype=bool)
    novel = valid & ~repeat
    bins = np.full(len(y), -1, dtype=np.int8)
    bins[valid] = np.searchsorted(FREQUENCY_EDGES, frequencies[y[valid]], side='left')
    # Protocol targets are partitioned as novel, but reported separately too.
    return {'valid': valid, 'repeated_4gram': repeat, 'novel_4gram': novel,
            'frequency_bin': bins, 'literal': valid & (y >= 7), 'eos': valid & (y == 2)}


def measure(nll, count, byte_count):
    ce = nll / count if count else None
    return {'nll_sum': float(nll), 'targets': int(count), 'bytes': int(byte_count),
            'ce': ce, 'perplexity': math.exp(ce) if ce is not None and ce < 700 else None,
            'bpb': nll / math.log(2) / byte_count if byte_count else None}


def window_buckets(input_ids, targets, byte_weights, position_nll, frequencies):
    """No model forward here: NLL is already available before gold labeling."""
    y = np.asarray(targets, dtype=np.int64)
    weights = np.asarray(byte_weights, dtype=np.int64)
    values = np.asarray(position_nll, dtype=np.float64)
    if values.shape != y.shape or weights.shape != y.shape or not np.isfinite(values).all():
        raise ValueError('NLL/byte positions differ or are nonfinite')
    if np.any(weights < 0) or np.any(weights[y == -100] != 0):
        raise ValueError('Invalid target byte weights')
    categories = postprediction_categories(input_ids, y, frequencies)
    masks = {key: categories[key] for key in ('valid', 'repeated_4gram', 'novel_4gram', 'literal', 'eos')}
    masks.update({f'frequency:{name}': categories['frequency_bin'] == index
                  for index, name in enumerate(FREQUENCY_LABELS)})
    return {name: measure(values[mask].sum(), mask.sum(), weights[mask].sum()) for name, mask in masks.items()}


def load_frequency_reference(reference_path):
    path = Path(reference_path).resolve()
    reference = json.loads(path.read_text())
    if (reference.get('kind') != 'alice.m53.seen30m-frequency.v1'
            or reference.get('targets') != 30000000 or reference.get('closed_data_used') is not False):
        raise ValueError('Frequency reference must be the actual common30M train prefix')
    entry = reference['counts']
    counts_path = Path(entry['path'])
    if not counts_path.is_absolute():
        counts_path = path.parent/counts_path
    if counts_path.stat().st_size != entry['bytes'] or sha(counts_path) != entry['sha256']:
        raise ValueError('Frequency count artifact differs')
    counts = np.load(counts_path, allow_pickle=False)
    if counts.shape != (32768,) or counts.dtype != np.dtype('<u8') or int(counts.sum()) != 30000000:
        raise ValueError('Frequency shape/dtype/total differs')
    return counts, {**reference, 'reference_sha256': sha(path)}


def aggregate_diagnostic_records(records, selection_panels):
    """Keep domain/panel and weighted bucket CE; no IID token confidence claim."""
    aggregates = {}
    for category in ('panel', 'domain'):
        result = defaultdict(lambda: defaultdict(lambda: [0., 0, 0]))
        for row in records:
            for name, value in row['diagnostics'].items():
                total = result[row[category]][name]
                total[0] += value['nll_sum']; total[1] += value['targets']; total[2] += value['bytes']
        aggregates[category] = {group: {name: measure(*v) for name, v in values.items()}
                                for group, values in result.items()}
    primary = {}
    for bucket in ('valid', 'repeated_4gram', 'novel_4gram'):
        available = [aggregates['panel'][panel][bucket]['ce'] for panel in selection_panels]
        primary[bucket] = sum(available)/len(available) if available and all(x is not None for x in available) else None
    return {'by_panel': aggregates['panel'], 'by_domain': aggregates['domain'],
            'primary_bucket_macro_ce': primary,
            'scope': 'Equal domain-position panel macro when every bucket is nonempty; bucket CE within each panel is target-weighted. Null means an empty stratum, never zero loss.'}
