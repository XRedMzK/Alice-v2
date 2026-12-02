"""M5.7 paired ordinary/mixed CLM rows with one independent document per row.

Only NEW versioned data is written by the preparation CLI. Runtime opens train
shards only and binds every tensor/metadata reference before yielding labels.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re
import unicodedata
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KIND = 'alice.m57.paired-mixture-corpus.v1'
POOL_KIND = 'alice.m57.short-document-pool.v1'
TOKENIZER_SHA = 'e83efd46a3b1d30f4c352373645eeceda2488ed944e16fa1a23b59d035ba07bc'
SOURCE_SHA = '100dc606b60c3be47a3cbc528e2e24575053e6ded1e91704d99bbf119f4e9be1'
BRANCHES = ('ordinary', 'mixed')
TEXT_KINDS = ('narrative', 'explanation', 'qa', 'dialogue')
DOMAINS = ('ru', 'en', 'code')
MILESTONES = (5_000_000, 10_000_000, 15_000_000, 20_000_000)


def sha(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def normalized(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', text).casefold()))


def text_features(text):
    words = normalized(text).split()
    return {hashlib.blake2b(' '.join(words[i:i+5]).encode(), digest_size=8).digest()
            for i in range(max(1, len(words)-4))}


class Deduplicator:
    """Exact plus bounded bottom64/8-band candidate retrieval, not semantic proof."""
    def __init__(self, threshold=.8):
        self.exact = set(); self.templates = set(); self.bands = defaultdict(list); self.features = []
        self.threshold = threshold

    def accept(self, text):
        key = hashlib.sha256(normalized(text).encode()).hexdigest()
        abstract = re.sub(r'\b[A-ZА-ЯЁ][a-zа-яё]+\b', 'NAME', text)
        abstract = re.sub(r'\b\d+\b', 'NUMBER', abstract)
        template = hashlib.sha256(normalized(abstract).encode()).hexdigest()
        features = text_features(text)
        sketch = sorted(features)[:64]
        bands = [b''.join(sketch[i:i+8]) for i in range(0, len(sketch), 8)]
        if key in self.exact:
            return False, 'exact_duplicate'
        if template in self.templates:
            return False, 'name_number_template_duplicate'
        candidates = sorted({j for band in bands for j in self.bands[band]})[:64]
        for j in candidates:
            other = self.features[j]
            if len(features & other) / len(features | other) >= self.threshold:
                return False, 'near_duplicate'
        index = len(self.features); self.exact.add(key); self.templates.add(template); self.features.append(features)
        for band in bands:
            self.bands[band].append(index)
        return True, None


def lexical_rejection(text, domain, *, min_words=24, max_words=220):
    """Conservative surface filter; it does not certify story-level coherence."""
    if domain not in ('ru', 'en') or not isinstance(text, str):
        return 'language_or_text'
    words = re.findall(r'[^\W\d_]+', text, re.UNICODE)
    if not min_words <= len(words) <= max_words:
        return 'word_count'
    if not re.search(r'[.!?…][\s\"\'»”’)]*$', text):
        return 'unfinished_sentence'
    if any(c in text for c in ('<', '>', '{', '}', '|', '\x00')) or '```' in text:
        return 'markup_or_code'
    if re.search(r'https?://|www\.|\S+@\S+|<\|', text):
        return 'url_email_or_special'
    if sum(map(len, words)) / len(words) > (7.2 if domain == 'ru' else 6.4):
        return 'complex_word_length'
    if sum(c.isdigit() for c in text) / max(1, len(text)) > .025:
        return 'numeric_dense'
    five = [tuple(w.casefold() for w in words[i:i+5]) for i in range(len(words)-4)]
    if len(set(five)) / max(1, len(five)) < .85:
        return 'repetitive'
    letters = [c for c in text if c.isalpha()]
    ratio = sum(('а' <= c.casefold() <= 'я') or c.casefold() == 'ё' for c in letters) / max(1, len(letters))
    if (domain == 'ru' and ratio < .85) or (domain == 'en' and ratio > .05):
        return 'language_script'
    return None


def check_independence(documents, forbidden_ids=()):
    """No exact document or plot/topic/source-task/group may cross roles."""
    seen = {}; identities = set(); blocked = set(forbidden_ids)
    for row in documents:
        if row['doc_id'] in identities:
            raise ValueError('Duplicate document identity')
        identities.add(row['doc_id'])
        if row['split'] not in ('train', 'dev', 'test'):
            raise ValueError('Unknown data role')
        for field in ('group_id', 'plot_id', 'topic_id', 'source_task_id'):
            value = row.get(field)
            if not isinstance(value, str) or not value or value in blocked:
                raise ValueError('Missing or forbidden independent group')
            key = (field, value)
            if key in seen and seen[key] != row['split']:
                raise ValueError('Group crosses train/dev/test: '+field)
            seen[key] = row['split']
    return True


def validate_synthetic(row, *, forbidden_ids=()):
    if row.get('domain') not in ('ru', 'en') or row.get('kind') not in TEXT_KINDS:
        raise ValueError('Unknown synthetic language or text kind')
    check_independence([row], forbidden_ids)
    text = row.get('text'); reason = lexical_rejection(text, row['domain'])
    if reason:
        raise ValueError('Synthetic surface quality: '+reason)
    p = row.get('provenance', {}); v = row.get('verification', {})
    for key in ('model_id', 'model_revision', 'prompt', 'prompt_sha256', 'response_sha256'):
        if not isinstance(p.get(key), str) or not p[key]:
            raise ValueError('Missing synthetic provenance: '+key)
    if hashlib.sha256(p['prompt'].encode()).hexdigest() != p['prompt_sha256']:
        raise ValueError('Synthetic prompt SHA differs')
    raw = row.get('raw_response_text', text)
    if hashlib.sha256(raw.encode()).hexdigest() != p['response_sha256']:
        raise ValueError('Synthetic raw response SHA differs')
    if not isinstance(p.get('model_files_sha256'), dict) or not p['model_files_sha256']:
        raise ValueError('Synthetic source model file digests required')
    hashes = [p['prompt_sha256'], p['response_sha256'], *p['model_files_sha256'].values()]
    hashes += [v.get('review_provenance_sha256'), v.get('rights_review_sha256')]
    if any(not isinstance(h, str) or not re.fullmatch('[0-9a-f]{64}', h) for h in hashes):
        raise ValueError('Invalid synthetic SHA fields')
    if type(p.get('seed')) is not int or not isinstance(p.get('parameters'), dict) or not isinstance(p.get('created_unix'), (int, float)):
        raise ValueError('Synthetic generation parameters required')
    for key in ('passed', 'characters_consistent', 'events_consistent', 'answers_grounded', 'no_external_factual_claims'):
        if v.get(key) is not True:
            raise ValueError('Unverified synthetic requirement: '+key)
    for key in ('reviewer_id', 'method'):
        if not isinstance(v.get(key), str) or not v[key]:
            raise ValueError('Independent verification identity required')
    if p['model_id'] in v['reviewer_id'] or 'same_weights' in v['method']:
        raise ValueError('Donor self-review does not meet independent admission gate')
    return True


def make_clm_row(ids, byte_counts, sequence_length=1024):
    """BOS/content/EOS -> shifted CLM; EOS has zero literal-byte denominator."""
    ids = np.asarray(ids, dtype=np.int64); byte_counts = np.asarray(byte_counts, dtype=np.int64)
    if len(ids) < 3 or len(ids) != len(byte_counts) or ids[0] != 1 or ids[-1] != 2:
        raise ValueError('One complete BOS/content/EOS document required')
    if np.any(ids[1:-1] < 7) or np.any(ids >= 32768) or np.any(byte_counts < 0) or byte_counts[0] or byte_counts[-1]:
        raise ValueError('Invalid literal special token or byte denominator')
    n = len(ids)-1
    if n > sequence_length:
        raise ValueError('Short document exceeds one isolated row')
    x = np.zeros(sequence_length, dtype=np.int64); y = np.full(sequence_length, -100, dtype=np.int64); b = np.zeros(sequence_length, dtype=np.int64)
    x[:n] = ids[:-1]; y[:n] = ids[1:]; b[:n] = byte_counts[1:]
    if y[n-1] != 2 or np.count_nonzero(y == 2) != 1:
        raise ValueError('CLM EOS alignment differs')
    return {'input_ids': x, 'targets': y, 'target_bytes': b}


def array_hashes(row):
    return {key: hashlib.sha256(np.asarray(row[key], dtype='<i8').tobytes()).hexdigest()
            for key in ('input_ids', 'targets', 'target_bytes')}


def geometry(counts, milestones=MILESTONES, microbatch=8):
    sizes = [sum(counts[i:i+microbatch]) for i in range(0, len(counts), microbatch)]
    total = batch = offset = updates = 0; update_counts = []; pins = []
    for end in milestones:
        if end <= total or end > sum(counts):
            raise ValueError('Invalid paired stream milestone')
        while total < end:
            if batch >= len(sizes):
                raise ValueError('Finite paired stream exhausted')
            take = min(end-total, sizes[batch]-offset)
            if take < 1:
                raise ValueError('Empty supervised update')
            total += take; offset += take; updates += 1; update_counts.append(take)
            if offset == sizes[batch]:
                batch += 1; offset = 0
        pins.append({'phase_targets': total, 'updates': updates, 'batch_index': batch, 'target_offset': offset})
    return {'updates': updates, 'update_target_counts_sha256': object_sha(update_counts),
            'milestones': pins, 'final_batch_index': batch, 'final_target_offset': offset}


def validate_pairs(examples, *, production=True):
    if not examples or len({r['example_id'] for r in examples}) != len(examples):
        raise ValueError('Unique paired example identities required')
    totals = Counter(); domains = Counter(); shared = replaced = 0
    for row in examples:
        n = row['target_count']
        if type(n) is not int or not 1 <= n <= 1024 or row['domain'] not in DOMAINS:
            raise ValueError('Invalid paired row geometry')
        for branch in BRANCHES:
            item = row[branch]
            if item['target_count'] != n or item['domain'] != row['domain'] or item['split'] != 'train':
                raise ValueError('A/B target count, domain or train role differs')
            exposure = item.get('original_exposure_at_A440')
            if exposure is None:
                if item.get('original_exposure_at_A440_exact') is not False or item['storage'] != 'short' or item['category'] != 'verified':
                    raise ValueError('Unknown ancestry permitted only for explicitly retokenized real excerpts')
            elif type(exposure) is not int or exposure < 0 or item.get('original_exposure_at_A440_exact') is not True:
                raise ValueError('Exact source-position ancestry required')
            if item.get('category') not in ('verified', 'synthetic_verified'):
                raise ValueError('Unapproved source category')
            totals[branch] += n
        if row['shared']:
            if row['ordinary'] != row['mixed']:
                raise ValueError('Declared common row differs between branches')
            shared += n
        else:
            if row['mixed']['storage'] != 'short' or row['domain'] == 'code':
                raise ValueError('Replacement must be RU/EN short text')
            replaced += n
        domains[row['domain']] += n
    if production:
        if dict(totals) != {'ordinary': 20_000_000, 'mixed': 20_000_000} or shared != 16_000_000 or replaced != 4_000_000:
            raise ValueError('Frozen20M/80%common/20%replacement budget differs')
        if dict(domains) != {'ru': 6_600_000, 'en': 6_600_000, 'code': 6_800_000}:
            raise ValueError('Frozen33/33/34 domain budget differs')
    return {'same_per_row_targets': True, 'same_domains': True, 'same_processed_shapes': True,
            'targets_per_branch': dict(totals), 'shared_targets': shared,
            'replacement_targets': replaced, 'domain_targets': dict(domains)}


class M57Corpus:
    def __init__(self, root=ROOT/'data/m5_7/paired-v1', *, branch='ordinary', sequence_length=1024, seed=5150):
        import torch
        from training.m54_corpus import M54Corpus
        root = Path(root); self.manifest_path = root/'manifest.json' if root.is_dir() else root
        self.root = self.manifest_path.parent.resolve(); self.manifest = m = json.loads(self.manifest_path.read_text())
        self.manifest_sha256 = sha(self.manifest_path)
        if m.get('kind') != KIND or branch not in BRANCHES or sequence_length != 1024 or seed != 5150 or m['tokenizer_sha256'] != TOKENIZER_SHA or m['source_corpus_manifest']['sha256'] != SOURCE_SHA or m.get('qualification', {}).get('status') != 'passed':
            raise ValueError('Frozen M57 paired corpus identity differs')
        def checked(ref):
            p = (self.root/ref['path']).resolve()
            if not p.is_relative_to(ROOT/'data/m5_7') or p.is_symlink() or p.stat().st_size != ref['bytes'] or sha(p) != ref['sha256']:
                raise ValueError('M57 data reference differs')
            return p
        self.examples = [json.loads(line) for line in checked(m['examples']).read_text().splitlines()]
        proof = validate_pairs(self.examples)
        if proof != m['pair_proof']:
            raise ValueError('Paired proof differs')
        self.short_docs = [json.loads(line) for line in checked(m['short_train']['documents']).read_text().splitlines()]
        self.short_tokens = np.memmap(checked(m['short_train']['tokens']), mode='r', dtype='<u2')
        self.short_bytes = np.memmap(checked(m['short_train']['byte_counts']), mode='r', dtype='<u2')
        source = ROOT/m['source_corpus_manifest']['path']
        if sha(source) != SOURCE_SHA:
            raise ValueError('Protected source M54 manifest differs')
        self.source = M54Corpus(source, split='train', sequence_length=1024, seed=5150)
        self.tokenizer = self.source.tokenizer; self.tokenizer_sha256 = TOKENIZER_SHA
        self.order = branch; self.order_sha256 = m['branches'][branch]['order_sha256']
        if self.order_sha256 != object_sha([row[branch] for row in self.examples]):
            raise ValueError('Frozen branch row/order identity differs')
        self.sequence_length = sequence_length; self.seed = seed; self.split = 'train'
        self.corpus_source_sha256 = sha(Path(__file__)); self.target_counts = np.array([r['target_count'] for r in self.examples], dtype=np.int64)
        self.ends = np.cumsum(self.target_counts)
        self.info = {'split': 'train', 'windows': len(self), 'sequence_length': 1024, 'seed': seed,
                     'manifest_sha256': self.manifest_sha256, 'order': branch, 'order_sha256': self.order_sha256,
                     'tokenizer_sha256': TOKENIZER_SHA, 'total_actual_targets': int(self.target_counts.sum()),
                     'source_lineage_new_targets': m['branches'][branch]['source_lineage_new_targets'],
                     'source_lineage_replayed_targets': m['branches'][branch]['source_lineage_replayed_targets'],
                     'finite_bounded_presentations': True, 'source_targets': 440_000_000}

    def __len__(self):
        return len(self.examples)

    def window(self, index):
        import torch
        if type(index) is not int or not 0 <= index < len(self):
            raise IndexError('Finite M57 paired row index exhausted')
        pair = self.examples[index]; item = pair[self.order]; n = pair['target_count']
        if item['storage'] == 'm54':
            row = self.source.window(item['source_window_index'])
            if row['meta']['doc_id'] != item['doc_id'] or row['meta']['target_start'] != item['target_start']:
                raise ValueError('Ordinary source row identity differs')
            for key, fill in (('input_ids', 0), ('targets', -100), ('target_bytes', 0)):
                row[key][n:] = fill
        elif item['storage'] == 'short':
            doc = self.short_docs[item['short_doc_index']]
            if doc['doc_id'] != item['doc_id'] or doc['split'] != 'train':
                raise ValueError('Short train document identity differs')
            begin = doc['token_offset']; end = begin+doc['sequence_tokens']
            arrays = make_clm_row(self.short_tokens[begin:end], self.short_bytes[begin:end])
            # A final target cut can suppress EOS; it must never invent one.
            for key, fill in (('input_ids', 0), ('targets', -100), ('target_bytes', 0)):
                arrays[key][n:] = fill
            row = {k: torch.tensor(v, dtype=torch.long) for k, v in arrays.items()}
            row['meta'] = {}
        else:
            raise ValueError('Unknown M57 row storage')
        if array_hashes(row) != item['tensor_sha256']:
            raise ValueError('Frozen M57 actual tensors differ')
        meta = copy.deepcopy(item)
        meta.update(window_index=index, source_example_id=pair['example_id'], selected_example_id=pair['example_id'],
                    target_count=n, true_length=n, raw_target_bytes=int(row['target_bytes'].sum()),
                    order=self.order, order_sha256=self.order_sha256, shared=pair['shared'],
                    replacement_slot=not pair['shared'], is_narrative=self.order=='mixed' and not pair['shared'],
                    phase_target_start=int(self.ends[index])-n, phase_target_end=int(self.ends[index]),
                    repeat_count_within_branch=item['repeat_count_within_branch'])
        return {**row, 'meta': meta}

    def target_count_in_batch(self, batch_index, microbatch_size):
        if type(batch_index) is not int or batch_index < 0 or type(microbatch_size) is not int or microbatch_size < 1:
            raise ValueError('Invalid finite M57 cursor')
        start = batch_index*microbatch_size
        if start >= len(self):
            raise StopIteration('Finite M57 targets exhausted; no automatic epochs')
        return int(self.target_counts[start:start+microbatch_size].sum())

    def batch(self, batch_index, microbatch_size):
        import torch
        self.target_count_in_batch(batch_index, microbatch_size); rows = []
        for i in range(batch_index*microbatch_size, (batch_index+1)*microbatch_size):
            if i < len(self):
                rows.append(self.window(i))
            else:
                rows.append({'input_ids': torch.zeros(1024,dtype=torch.long), 'targets': torch.full((1024,),-100,dtype=torch.long), 'target_bytes': torch.zeros(1024,dtype=torch.long), 'meta': {'doc_id': None, 'domain': None, 'target_count': 0, 'true_length': 0, 'padding_row': True}})
        x,y,b = (torch.stack([r[k] for r in rows]) for k in ('input_ids','targets','target_bytes'))
        return {'input_ids': x,'targets': y,'target_bytes': b,'meta': {'rows': [r['meta'] for r in rows], 'batch_index': batch_index, 'supervised_tokens': int(y.ne(-100).sum()), 'processed_positions': x.numel(), 'actual_input_tokens': int(x.ne(0).sum()), 'target_raw_bytes': int(b.sum()), 'manifest_sha256': self.manifest_sha256, 'order': self.order, 'order_sha256': self.order_sha256, 'seed': self.seed, 'finite_bounded_presentations': True}}
