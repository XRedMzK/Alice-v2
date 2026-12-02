"""Frozen shared supervised multiset with balanced and blocked M5.6 orders.

Only the order changes. Examples are train-only M5.4 windows; lineage exposure
at the A400M source is explicit and is not a claim about all historical runs.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIND = 'alice.m56.shared-multiset-corpus.v1'
CORPUS_SHA = '100dc606b60c3be47a3cbc528e2e24575053e6ded1e91704d99bbf119f4e9be1'
TOKENIZER_SHA = 'e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc'
DOMAINS = ('ru', 'en', 'code')
SHARES = {'ru': .33, 'en': .33, 'code': .34}
TARGETS = 40_000_000
MILESTONES = (10_000_000, 20_000_000, 30_000_000, TARGETS)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def array_hashes(row):
    result = {}
    for key in ('input_ids', 'targets', 'target_bytes'):
        value = row[key]
        if hasattr(value, 'numpy'):
            value = value.numpy()
        result[key] = hashlib.sha256(np.asarray(value, dtype='<i8').tobytes()).hexdigest()
    return result


def original_exposure(begin, count, source_targets=400_000_000):
    """0/1 ancestral presentation, or None for a source-boundary crossing."""
    if min(begin, count, source_targets) < 0 or count == 0:
        raise ValueError('Invalid source interval')
    if begin >= source_targets:
        return 0
    if begin + count <= source_targets:
        return 1
    return None


def nonoverlap(examples):
    by_doc = defaultdict(list)
    for item in examples:
        begin = item['target_start']; end = begin + item['selected_target_count']
        if begin < 1 or end <= begin:
            raise ValueError('Invalid supervised document coordinates')
        by_doc[item['doc_id']].append((begin, end))
    for spans in by_doc.values():
        spans.sort()
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError('Selected supervised document positions overlap')
    return True


def build_orders(examples, shares=SHARES):
    """Stable within-domain queues; only global interleaving differs."""
    tails = [i for i, item in enumerate(examples) if item['selected_target_count'] != 1024]
    if len(tails) != 1 or examples[tails[0]]['domain'] != 'code':
        raise ValueError('One common CODE partial tail is required')
    tail = tails[0]
    queues = {d: [i for i, item in enumerate(examples)
                  if item['domain'] == d and i != tail] for d in DOMAINS}
    if any(not queue for queue in queues.values()):
        raise ValueError('All three domain queues are required')
    used = Counter(); assigned = Counter(); balanced = []; total = 0
    while len(balanced) < len(examples)-1:
        available = [d for d in DOMAINS if used[d] < len(queues[d])]
        domain = max(available, key=lambda d: (shares[d]*(total+1024)-assigned[d], -DOMAINS.index(d)))
        index = queues[domain][used[domain]]
        balanced.append(index); used[domain] += 1; assigned[domain] += 1024; total += 1024
    blocked = [i for d in DOMAINS for i in queues[d]]
    return {'balanced': balanced+[tail], 'blocked': blocked+[tail]}


def composition(examples, order, interval=10_000_000):
    if type(interval) is not int or interval < 1:
        raise ValueError('Positive bin interval required')
    result = []; total = 0; current = Counter(); start = 0
    for index in order:
        item = examples[int(index)]; remaining = item['selected_target_count']
        while remaining:
            take = min(remaining, interval-(total-start))
            current[item['domain']] += take; total += take; remaining -= take
            if total-start == interval:
                result.append({'start_targets': start, 'end_targets': total,
                               'targets': total-start, 'domain_targets': dict(current)})
                start = total; current = Counter()
    if total > start:
        result.append({'start_targets': start, 'end_targets': total,
                       'targets': total-start, 'domain_targets': dict(current)})
    for item in result:
        item['domain_fractions'] = {d: item['domain_targets'].get(d, 0)/item['targets'] for d in DOMAINS}
    return result


def geometry(examples, order, milestones=MILESTONES, batch_size=8):
    sizes = [sum(examples[int(i)]['selected_target_count'] for i in order[n:n+batch_size])
             for n in range(0, len(order), batch_size)]
    index = offset = total = updates = 0; endpoints = []; counts = []
    for endpoint in milestones:
        if endpoint <= total or endpoint > sum(sizes):
            raise ValueError('Invalid finite geometry milestone')
        while total < endpoint:
            if index >= len(sizes):
                raise ValueError('Geometry exceeded finite multiset')
            n = min(endpoint-total, sizes[index]-offset)
            if n <= 0:
                raise ValueError('Empty training update')
            counts.append(n); total += n; offset += n; updates += 1
            if offset == sizes[index]:
                index += 1; offset = 0
        endpoints.append({'phase_targets': total, 'updates': updates,
                          'batch_index': index, 'target_offset': offset})
    return {'updates': updates, 'milestones': endpoints, 'final_batch_index': index,
            'final_target_offset': offset, 'update_target_counts_sha256': object_sha(counts)}


def validate_orders(examples, orders, *, exact_production=True):
    if not examples or len({r['example_id'] for r in examples}) != len(examples):
        raise ValueError('Example identities must be unique')
    nonoverlap(examples)
    if set(orders) != {'balanced', 'blocked'}:
        raise ValueError('Exactly two fixed orders required')
    expected = list(range(len(examples)))
    for order in orders.values():
        if sorted(map(int, order)) != expected:
            raise ValueError('Order is not the complete common permutation')
    if orders['balanced'][-1] != orders['blocked'][-1]:
        raise ValueError('Partial tail must be shared')
    for d in DOMAINS:
        a = [int(i) for i in orders['balanced'] if examples[int(i)]['domain'] == d]
        b = [int(i) for i in orders['blocked'] if examples[int(i)]['domain'] == d]
        if a != b:
            raise ValueError('Within-domain example order differs')
    total = sum(r['selected_target_count'] for r in examples)
    if exact_production:
        if total != TARGETS or len(examples) != 39063:
            raise ValueError('Production shared multiset must have exactly40M labels')
        if Counter(r['selected_target_count'] for r in examples) != {1024: 39062, 512: 1}:
            raise ValueError('Full1024/common512 shape contract differs')
        bins = {key: composition(examples, value) for key, value in orders.items()}
        if any(abs(row['domain_fractions'][d]-SHARES[d]) > .02
               for row in bins['balanced'] for d in DOMAINS):
            raise ValueError('Balanced10M quota exceeds2percentagepoints')
        if bins['blocked'][-1]['domain_fractions']['code'] != 1.:
            raise ValueError('Blocked control must end with CODE')
        geom = {key: geometry(examples, value) for key, value in orders.items()}
        if geom['balanced'] != geom['blocked']:
            raise ValueError('Order changes update counts/target-count schedule')
        return {'same_multiset': True, 'same_within_domain_order': True,
                'same_update_target_counts': True, 'nonoverlapping_supervised_positions': True,
                'composition': bins, 'geometry': geom['balanced']}
    return {'same_multiset': True, 'same_within_domain_order': True,
            'nonoverlapping_supervised_positions': True}


class M56Corpus:
    def __init__(self, root=ROOT/'data/m5_6/cohort-v1', *, order='balanced',
                 sequence_length=1024, seed=5150):
        import torch
        from training.m54_corpus import M54Corpus
        root = Path(root)
        self.manifest_path = root/'manifest.json' if root.is_dir() else root
        self.root = self.manifest_path.parent.resolve()
        self.manifest = m = json.loads(self.manifest_path.read_text())
        self.manifest_sha256 = sha(self.manifest_path)
        if (m.get('kind') != KIND or order not in ('balanced', 'blocked')
                or sequence_length != 1024 or seed != 5150
                or m['tokenizer_sha256'] != TOKENIZER_SHA
                or m['source_corpus_manifest']['sha256'] != CORPUS_SHA
                or m['source_targets'] != 400_000_000 or m['total_train_targets'] != TARGETS
                or m['admitted_categories'] != ['verified']):
            raise ValueError('Frozen production M56 identity differs')
        def checked(ref):
            path = (self.root/ref['path']).resolve()
            if (not path.is_relative_to(self.root) or path.is_symlink()
                    or path.stat().st_size != ref['bytes'] or sha(path) != ref['sha256']):
                raise ValueError('Frozen M56 data reference differs')
            return path
        self.examples = [json.loads(line) for line in checked(m['examples']).read_text().splitlines()]
        orders = {key: np.memmap(checked(ref), mode='r', dtype='<i8', shape=(len(self.examples),))
                  for key, ref in m['orders'].items()}
        proof = validate_orders(self.examples, orders)
        if proof != m['order_proof']:
            raise ValueError('Prepared/runtime order proof differs')
        self.order = order; self.order_indices = orders[order]; self.order_sha256 = m['orders'][order]['sha256']
        self.sequence_length = 1024; self.seed = 5150; self.split = 'train'
        self.tokenizer_sha256 = TOKENIZER_SHA; self.corpus_source_sha256 = sha(Path(__file__))
        source = ROOT/m['source_corpus_manifest']['path']
        if sha(source) != CORPUS_SHA:
            raise ValueError('Protected source M54 corpus differs')
        self.source = M54Corpus(source, split='train', sequence_length=1024, seed=5150)
        self.tokenizer = self.source.tokenizer
        self.target_counts = np.asarray([self.examples[int(i)]['selected_target_count'] for i in self.order_indices], dtype=np.int64)
        self.ends = np.cumsum(self.target_counts)
        self.info = {'split': 'train', 'windows': len(self.examples), 'sequence_length': 1024,
                     'seed': 5150, 'manifest_sha256': self.manifest_sha256, 'order': order,
                     'order_sha256': self.order_sha256, 'tokenizer_sha256': TOKENIZER_SHA,
                     'total_actual_targets': TARGETS, 'finite_nonrepeating_within_branch': True,
                     'source_lineage_new_targets': m['candidate_new_targets'],
                     'source_lineage_replayed_targets': m['candidate_replayed_targets']}

    def __len__(self):
        return len(self.examples)

    def window(self, index):
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError('Frozen M56 order exhausted')
        item = self.examples[int(self.order_indices[index])]
        row = self.source.window(item['source_window_index'])
        n = item['selected_target_count']
        if (row['meta']['doc_id'] != item['doc_id'] or row['meta']['domain'] != item['domain']
                or row['meta']['target_start'] != item['target_start']
                or row['meta']['target_count'] != item['source_target_count']):
            raise ValueError('Source example identity differs')
        row['targets'][n:] = -100; row['target_bytes'][n:] = 0
        if array_hashes(row) != item['tensor_sha256']:
            raise ValueError('Source example input/target/bytes differ')
        meta = copy.deepcopy(row['meta'])
        meta.update(window_index=index, source_window_index=item['source_window_index'],
                    source_example_id=item['example_id'], selected_example_id=item['example_id'],
                    original_exposure_at_A400=item['original_exposure_at_A400'],
                    repeat_count_after_branch=item['repeat_count_after_branch'],
                    repeat_count_within_branch=0, target_count=n,
                    source_target_count=item['source_target_count'],
                    raw_target_bytes=int(row['target_bytes'].sum()),
                    order=self.order, order_sha256=self.order_sha256,
                    phase_target_start=int(self.ends[index])-n, phase_target_end=int(self.ends[index]))
        return {**row, 'meta': meta}

    def target_count_in_batch(self, batch_index, microbatch_size):
        if type(batch_index) is not int or batch_index < 0 or type(microbatch_size) is not int or microbatch_size < 1:
            raise ValueError('Invalid M56 batch')
        start = batch_index*microbatch_size
        if start >= len(self):
            raise StopIteration('Finite M56 labels exhausted; no cycling')
        return int(self.target_counts[start:min(start+microbatch_size, len(self))].sum())

    def batch(self, batch_index, microbatch_size):
        import torch
        self.target_count_in_batch(batch_index, microbatch_size)
        rows = []
        for index in range(batch_index*microbatch_size, (batch_index+1)*microbatch_size):
            if index < len(self):
                rows.append(self.window(index))
            else:
                rows.append({'input_ids': torch.zeros(1024, dtype=torch.long),
                             'targets': torch.full((1024,), -100, dtype=torch.long),
                             'target_bytes': torch.zeros(1024, dtype=torch.long),
                             'meta': {'doc_id': None, 'domain': None, 'target_count': 0,
                                      'true_length': 0, 'raw_target_bytes': 0, 'padding_row': True}})
        x, y, b = (torch.stack([r[k] for r in rows]) for k in ('input_ids', 'targets', 'target_bytes'))
        return {'input_ids': x, 'targets': y, 'target_bytes': b,
                'meta': {'rows': [r['meta'] for r in rows], 'batch_index': batch_index,
                         'supervised_tokens': int(y.ne(-100).sum()), 'processed_positions': x.numel(),
                         'actual_input_tokens': int(x.ne(0).sum()), 'target_raw_bytes': int(b.sum()),
                         'manifest_sha256': self.manifest_sha256, 'order': self.order,
                         'order_sha256': self.order_sha256, 'seed': 5150,
                         'finite_nonrepeating_within_branch': True}}
