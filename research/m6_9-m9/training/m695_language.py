"""Independent language panels and bounded document-local retention replay."""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata

from training.m68_evaluation import HISTORICAL_PLAN, ROOT, ref, write_new
from training.m691_protocol import checked_ref, read

FIXTURE = ROOT / 'configs/m6_9_5/language_cases_v1.json'
REPLAY_ROOT = ROOT / 'experiments/m6_9_5/replay-catalog-v1'
OLD_REPLAY = ROOT / 'data/m6_8/replay-v1/manifest.json'
SFT_ADMISSION = ROOT / 'configs/m6_8/sft_admission_v3.json'
M661_SELECTION = ROOT / 'configs/m6_6_1/training_data_v1.json'
ARCHIVED_DIALOGUES = tuple(ROOT / 'configs/m6_8' / name for name in ('behavior_protocol_v1.json', 'final_test_protocol_v1.json'))
DOMAINS = ('ru_ordinary', 'en_ordinary', 'code', 'ru_narrative', 'en_narrative')
CLM_PER_STEP = SFT_PER_STEP = 4
MAX_UPDATES = 512


@dataclass(frozen=True)
class LanguageCase:
    case_id: str
    source: str
    domain: str
    category: str
    text: str


@dataclass(frozen=True)
class DialogueCase:
    case_id: str
    source: str
    language: str
    category: str
    messages: tuple
    expected: str | None
    require: tuple
    forbid: tuple


@dataclass(frozen=True)
class ReplayPlan:
    packets: tuple
    audit: dict


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def _fixture():
    value = read(FIXTURE)
    if value['kind'] != 'alice.m695.independent-language.v1' or set(value['splits']) != {'dev', 'test'}:
        raise ValueError('Expected the independent M6.9.5 language fixture')
    return value['splits']


def build_language_cases(tokenizer, split):
    cases = []
    for category, rows in _fixture()[split]['language'].items():
        if category not in DOMAINS:
            raise ValueError(f'Unknown independent language category: {category}')
        domain, _, genre = category.partition('_')
        for index, (source, text) in enumerate(rows):
            tokens = tokenizer.encode_user_text(text)
            if not 28 <= len(tokens) <= 254 or any(token < 7 for token in tokens):
                raise ValueError('Independent CE document exceeds or degenerates the qualified geometry')
            cases.append(LanguageCase(f'695-language-{split}-{category}-{index:02d}', source, domain, genre or domain, text))
    if {row.domain for row in cases} != {'ru', 'en', 'code'} or len(cases) < 20:
        raise ValueError('Independent CE panels must cover all domains')
    return tuple(cases)


def build_dialogue_cases(split):
    cases = []
    for index, row in enumerate(_fixture()[split]['dialogue']):
        expected, required, forbidden = (row.get(k) for k in ('expected', 'require', 'forbid'))
        messages = tuple({'role': 'user' if i % 2 == 0 else 'assistant', 'content': message}
                         for i, message in enumerate(row['turns']))
        if len(messages) % 2 != 1 or not (expected or required):
            raise ValueError('Dialogue tasks require a held-out final user turn and an objective check')
        cases.append(DialogueCase(f'695-dialogue-{split}-{index:02d}', row['source'], row['language'], row['category'],
                                  messages, expected, tuple(required or ()), tuple(forbidden or ())))
    return tuple(cases)


def _normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def score_dialogue(case, text):
    output = _normalize(text)
    generated_role = bool(re.search(r'(^|\n)\s*(?:пользователь|user|алиса|assistant)\s*:', text, re.I))
    missing = [pattern for pattern in case.require if not re.search(pattern, output)]
    forbidden = [pattern for pattern in case.forbid if re.search(pattern, output)]
    exact = None if case.expected is None else output.rstrip('.!?') == _normalize(case.expected).rstrip('.!?')
    return {'passed': bool(output and not generated_role and not missing and not forbidden and exact is not False),
            'exact': exact, 'missing_requirements': missing, 'matched_forbidden': forbidden, 'generated_role': generated_role}


def language_freeze(tokenizer):
    panels = {}
    identities = {}
    for split in ('dev', 'test'):
        language = build_language_cases(tokenizer, split)
        dialogue = build_dialogue_cases(split)
        sources = {case.source for case in (*language, *dialogue)}
        texts = [_normalize(case.text) for case in language]
        prompts = [digest([_normalize(message['content']) for message in case.messages]) for case in dialogue]
        if len(texts) != len(set(texts)) or len(prompts) != len(set(prompts)):
            raise ValueError('Repeated independent language document or dialogue')
        identities[split] = (sources, set(texts), set(prompts))
        panels[split] = {'language_sha256': digest([asdict(case) for case in language]),
                         'dialogue_sha256': digest([asdict(case) for case in dialogue]),
                         'language_documents': len(language), 'dialogue_cases': len(dialogue), 'sources': sorted(sources),
                         'language_by_domain': dict(Counter(case.domain for case in language)),
                         'language_by_category': dict(Counter(f'{case.domain}/{case.category}' for case in language))}
    if any(dev & test for dev, test in zip(identities['dev'], identities['test'], strict=True)):
        raise ValueError('Independent language splits share a document, source group or dialogue')
    old_records = [*_sft().records, *_sft('dev').records]
    old_prompts = {digest([_normalize(message['content']) for message in record['messages'][:-1]]) for record in old_records}
    old_prompt_bodies = {_normalize(message['content']) for record in old_records for message in record['messages']}
    old_families = {record['source_family'] for record in old_records}
    for path in ARCHIVED_DIALOGUES:
        for row in read(path)['cases']:
            old_prompts.add(digest([_normalize(message['content']) for message in row['messages']]))
            old_prompt_bodies.update(_normalize(message['content']) for message in row['messages'])
    for sources, texts, prompts in identities.values():
        if prompts & old_prompts or sources & old_families or texts & old_prompt_bodies:
            raise ValueError('A new independent language item intersects an archived training or evaluation item')
    return {'fixture': ref(FIXTURE), 'authorship': _fixture()['dev']['authorship'], 'splits': panels,
            'dev_test_overlaps': {'sources': 0, 'documents': 0, 'prompts': 0},
            'new_panel_old_sft_behavior_overlaps': {'prompts': 0, 'docs': 0, 'source_families': 0}}


@lru_cache(maxsize=2)
def _sft(split='train'):
    from training.m68_data import SFTCorpus

    admission = read(SFT_ADMISSION)
    if admission['kind'] != 'alice.m68.qualified-SFT-admission.v3' or not admission['passed']:
        raise ValueError('Replay requires the independent SFT v3 admission receipt')
    return SFTCorpus(checked_ref(admission['corpus_manifest']).parent, split=split)


def replay_source_refs():
    old = read(OLD_REPLAY)
    admission = read(SFT_ADMISSION)
    path = REPLAY_ROOT / 'manifest.json'
    catalog = read(path)
    plan = read(HISTORICAL_PLAN)
    return (ref(FIXTURE), ref(path), catalog['rows'], catalog['payload'], ref(M661_SELECTION),
            old['source_profile'], old['source_corpus'], ref(OLD_REPLAY), old['metadata'],
            ref(SFT_ADMISSION), admission['corpus_manifest'], ref(HISTORICAL_PLAN),
            *(ref(path) for path in ARCHIVED_DIALOGUES),
            *(plan[key] for key in ('ordinary_manifest', 'narrative_manifest', 'independent_manifest', 'ancestry')))


@lru_cache(maxsize=1)
def _historical_heldout_ids():
    from training.m64_eval import IndependentPanels, _checked_ref, load_plan, safe_panels

    plan, _ = load_plan(HISTORICAL_PLAN)
    ordinary, narrative, _ = safe_panels(plan)
    independent = IndependentPanels(_checked_ref(plan['independent_manifest']))
    return {row['doc_id'] for pack in (ordinary, narrative, independent) for panel in pack.panels.values() for row in panel.rows}


def materialize_clm(path=REPLAY_ROOT, *, per_category=512):
    """Build an immutable pool of disjoint train documents outside the old replay pool."""
    import numpy as np
    from training.m661_data_selection import open_training_data

    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    old = read(OLD_REPLAY)
    with checked_ref(old['metadata']).open(encoding='utf-8') as stream:
        legacy = {row['doc_key'] for row in map(json.loads, stream)}
    corpus = open_training_data('B')
    if corpus.split != 'train' or corpus.tokenizer_sha256 != old['tokenizer']['sha256']:
        raise ValueError('Replay source is outside the frozen train-only profile')
    seen, content = set(legacy), set()
    counts, families = Counter(), defaultdict(Counter)
    rows, inputs, labels = [], [], []
    for index in range(min(180_000, len(corpus))):
        meta = corpus.source.window_metadata(int(corpus.order[index]))
        domain = meta['domain']
        category = 'code' if domain == 'code' else domain + ('_narrative' if meta['genre'] in ('Narrative', 'Literature') else '_ordinary')
        doc = meta['doc_key']
        if counts[category] >= per_category or doc in seen or meta['target_count'] < 128:
            continue
        record = corpus.window(index)
        x = record['input_ids'][:256].numpy().astype('<u2', copy=True)
        y = record['targets'][:256].numpy().astype('<i4', copy=True)
        active = y != -100
        if active.sum() < 96:
            continue
        sha = hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest()
        if sha in content:
            continue
        content.add(sha)
        seen.add(doc)
        row = {'id': 'm695-clm-' + doc, 'profile_index': index, 'doc_key': doc, 'doc_id': meta['doc_id'],
               'domain': domain, 'category': category, 'source_family': meta['family'], 'content_sha256': sha,
               'target_tokens': int(active.sum())}
        rows.append(row)
        inputs.append(x)
        labels.append(y)
        counts[category] += 1
        families[category][meta['family']] += 1
        if all(counts[key] == per_category for key in DOMAINS):
            break
    if set(counts) != set(DOMAINS) or any(n != per_category for n in counts.values()):
        raise ValueError(f'Insufficient independent CLM documents: {dict(counts)}')
    path.mkdir(parents=True)
    np.savez(path / 'rows.npz', inputs=np.stack(inputs), labels=np.stack(labels))
    with (path / 'documents.jsonl').open('x', encoding='utf-8') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    value = {'kind': 'alice.m695.disjoint-clm-catalog.v1', 'split': 'train', 'tokenizer': old['tokenizer'],
             'profile': old['source_profile'], 'corpus': old['source_corpus'], 'sources': ref(M661_SELECTION),
             'excluded_historical_document_count': len(legacy), 'scanned_through': index + 1,
             'documents': len(rows), 'rows': ref(path / 'documents.jsonl'), 'payload': ref(path / 'rows.npz'),
             'categories': dict(counts), 'source_families': {k: dict(v) for k, v in families.items()}}
    write_new(path / 'manifest.json', value)
    return value


@lru_cache(maxsize=1)
def _clm():
    import numpy as np

    m = read(REPLAY_ROOT / 'manifest.json')
    for key in ('profile', 'corpus', 'sources'):
        checked_ref(m[key])
    if m['kind'] != 'alice.m695.disjoint-clm-catalog.v1' or m['split'] != 'train':
        raise ValueError('Invalid CLM replay catalog')
    with checked_ref(m['rows']).open(encoding='utf-8') as stream:
        rows = tuple(map(json.loads, stream))
    legacy = read(OLD_REPLAY)
    with checked_ref(legacy['metadata']).open(encoding='utf-8') as stream:
        old_replay = {old['doc_id'] for old in map(json.loads, stream)}
    docs = {row['doc_id'] for row in rows}
    if len(docs) != len(rows) or docs & (old_replay | _historical_heldout_ids()):
        raise ValueError('Repeated CLM document or overlap with historical replay/evaluation IDs')
    with np.load(checked_ref(m['payload']), allow_pickle=False) as payload:
        x, y = payload['inputs'], payload['labels']
    if x.shape != (m['documents'], 256) or x.shape != y.shape or len(rows) != len(x):
        raise ValueError('CLM replay catalog geometry changed')
    return m, rows, x, y


def _fair_order(groups, rng):
    """Shuffle within strata and distribute each stratum across the whole run."""
    positions = []
    for key, items in sorted(groups.items()):
        queue = rng.sample(items, len(items))
        positions.extend(((i + rng.random()) / len(queue), key, value) for i, value in enumerate(queue))
    return [value for _, _, value in sorted(positions)]


def _assistant_order(rows, rng):
    strata = defaultdict(list)
    for index, row in enumerate(rows):
        if row['split'] != 'train':
            raise ValueError('Replay encountered an assistant document outside train')
        if row['positions'] <= 256:
            strata[row['language'], row['category']].append(index)
    selected = {}
    for lang in ('ru', 'en'):
        for (language, category), indices in strata.items():
            if language == lang and category != 'context':
                quota = min(len(indices), 256) if category == 'math' else len(indices)
                selected[lang, category] = rng.sample(indices, quota)
        missing = 2 * MAX_UPDATES - sum(len(indices) for (language, _), indices in selected.items() if language == lang)
        selected[lang, 'context'] = rng.sample(strata[lang, 'context'], missing)
    ordered = [_fair_order({key: values for key, values in selected.items() if key[0] == lang}, rng) for lang in ('ru', 'en')]
    return [index for pair in zip(*ordered, strict=True) for index in pair]


def build_replay_plan(tokenizer_ref, seed, updates, sequence_length=256):
    if type(updates) is not int or not 0 < updates <= MAX_UPDATES or sequence_length != 256:
        raise ValueError('Replay plan is bounded to 512 B16×T256 updates')
    manifest, clm, x, y = _clm()
    sft, sft_dev = _sft(), _sft('dev')
    if manifest['tokenizer'] != tokenizer_ref or any(sft.manifest['tokenizer'][k] != tokenizer_ref[k] for k in ('path', 'sha256')):
        raise ValueError('Replay tokenizer changed')
    for field in ('id', 'source_family', 'messages_sha256'):
        if {r[field] for r in sft.records} & {r[field] for r in sft_dev.records}:
            raise ValueError(f'Assistant replay intersects archived dev on {field}')
    rng = random.Random(seed)
    groups = {key: [i for i, row in enumerate(clm) if row['category'] == key] for key in DOMAINS}
    for rows in groups.values():
        rng.shuffle(rows)
    clm_order = [i for step in zip(*(groups[key] for key in DOMAINS), strict=True) for i in step]
    ci = clm_order[:CLM_PER_STEP * updates]
    si = _assistant_order(sft.records, rng)[:SFT_PER_STEP * updates]
    clm_rows = [(clm[i]['id'], x[i], y[i]) for i in ci]
    assistant = [sft.get_document(i) for i in si]
    sft_rows = [(row['record_id'], row['input_ids'], row['labels']) for row in assistant]
    packets = tuple((tuple(clm_rows[i:i+CLM_PER_STEP]), tuple(sft_rows[i:i+SFT_PER_STEP]))
                    for i in range(0, CLM_PER_STEP * updates, CLM_PER_STEP))
    def stats(indices, records, data, *, message_digest):
        rows = [records[i] for i in indices]
        exposure = Counter(row[0] for row in data)
        if max(exposure.values()) != 1 or len({row[message_digest] for row in rows}) != len(rows):
            raise ValueError('A replay document or exact text appears multiple times')
        return {'unique_documents': len(exposure), 'presentations': len(rows), 'max_presentations': max(exposure.values()),
                'targets': sum(int((row[2] != -100).sum()) for row in data),
                'categories': dict(Counter(row['category'] for row in rows)),
                'domains': dict(Counter(row.get('domain', row.get('language')) for row in rows)),
                'families': dict(Counter(row['source_family'] for row in rows)),
                'order_sha256': digest([row[0] for row in data])}

    return ReplayPlan(packets, {'seed': seed, 'updates': updates, 'rows_per_step': {'clm': CLM_PER_STEP, 'sft': SFT_PER_STEP},
                                'overlaps': {'clm_archive_heldout_ids': 0, 'clm_historical_replay_document_ids': 0,
                                             'assistant_archived_dev_documents': 0, 'assistant_archived_dev_families': 0},
                                'clm': stats(ci, clm, clm_rows, message_digest='content_sha256'),
                                'assistant': stats(si, sft.records, sft_rows, message_digest='messages_sha256')})


def replay_packets(tokenizer_ref, seed, updates, sequence_length=256):
    return build_replay_plan(tokenizer_ref, seed, updates, sequence_length).packets


if __name__ == '__main__':
    result = materialize_clm()
    print(json.dumps({key: result[key] for key in ('documents', 'scanned_through', 'categories')}, ensure_ascii=False))
