"""Split-disjoint lexical transfer panels with independently paired contexts."""

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import product
import random

from training.m68_data import encode_document
from training.m68_evaluation import ROOT
from training.m691_data import BindingCase, NAMES
from training.m691_protocol import checked_ref, read
from training.m696_data import _near
from training.m697_data import TRAINING_SEEDS, _KEY_PAIRS
from training.m698_data import corpus_inventory
from training.m698_lexicon import LANGUAGES, WIDTHS, lexical_identity, lexical_inventory
from training.m69_grounding import _DIRECT_RULE, _MISSING, _MISSING_RULE, _words, suite_sha256


_SUFFIX = {
    'dev': {
        'ru': ('Ольхов', 'Брагин', 'Токарев', 'Дубинин', 'Савельев', 'Осокин', 'Метельский', 'Снегирёв'),
        'en': ('Abbot', 'Briggs', 'Dale', 'Kirk', 'Nolan', 'Pike', 'Sharpe', 'Watts'),
    },
    'holdout': {
        'ru': ('Баширов', 'Долин', 'Кондратьев', 'Лукин', 'Малинин', 'Платов', 'Рябинин', 'Сорокин'),
        'en': ('Burke', 'Dawson', 'Ellis', 'Faber', 'Keane', 'Marsh', 'Rowan', 'Upton'),
    },
}
_FORMS = {
    'dev': {
        'ru': ('Поиск по отметкам.', 'Для [{key}] записано «{value}».', 'Что записано для [{key}]?'),
        'en': ('Marked entries for lookup.', 'The entry for [{key}] reads “{value}”.', 'What is recorded for [{key}]?'),
    },
    'holdout': {
        'ru': ('Значения в сверочном листе.', '[{key}]: «{value}».', 'Какое значение указано напротив [{key}]?'),
        'en': ('Values on the check sheet.', '[{key}]: “{value}”.', 'Which value is written next to [{key}]?'),
    },
}
_AUX = {
    'dev': {
        'ru': ('круглый кронштейн', 'шерстяная косынка', 'длинная скоба', 'водяная мельница', 'дорожная накидка'),
        'en': ('wicker basket lining', 'pale velvet ribbon', 'paper bound diary', 'imitation leather sleeve', 'square brass hook'),
    },
    'holdout': {
        'ru': ('ребристая рукоятка', 'чулочная спица', 'ручная трещотка', 'подкладочный материал', 'выемка ободка'),
        'en': ('folded linen sampler', 'carved walnut rail', 'blue glazed jug', 'punched card holder', 'enameled copper latch'),
    },
}
_MODIFIERS = {
    'ru': ('мой', 'наш', 'белый', 'новый', 'красный', 'гладкий', 'узкий', 'пустой', 'большой', 'тёмный'),
    'en': ('jet', 'rose', 'raw', 'pale', 'fresh', 'lean', 'rough', 'bare', 'curved', 'thin'),
}
_SPLIT_SEED = {'dev': 698_133, 'holdout': 698_211}
_BLOCK = 256
_HISTORICAL = ROOT / 'experiments/m6_9_7'


def _rank(scope, value):
    return hashlib.sha256(f'{scope}\0{value}'.encode()).digest()


def _pairs(items, scope):
    unique = {lexical_identity(value): value for value in items}
    values = [unique[identity] for identity in sorted(unique, key=lambda x: _rank(scope, x))]
    return tuple(zip(values[::2], values[1::2]))


def _context(cases):
    return {(case.language, tuple(sorted((key, value) for key, value in case.facts))) for case in cases}


@lru_cache(maxsize=4)
def _train_scope(tokenizer, seeds):
    frequencies = corpus_inventory(tokenizer, seeds)
    identities = {'keys': set(), 'bindings': set()}
    for seed in seeds:
        run = read(_HISTORICAL/f'D-{seed}-v1/result.json')
        inventory = read(checked_ref(run['inventories']['1024']))
        identities['keys'].update((lang, _words(key)) for lang, keys in inventory['keys'].items() for key in keys)
        identities['bindings'].update((lang, _words(key), _words(value))
                                      for lang, bindings in inventory['bindings'].items()
                                      for key, value in bindings)
    per_language = {}
    for lang in LANGUAGES:
        seeds_by_arm = {arm: tuple(frequencies[arm][seed]['inputs'][lang] for seed in seeds)
                        for arm in ('D0', 'D1')}
        seen = set().union(*(set(counts) for collection in seeds_by_arm.values() for counts in collection))
        union = {arm: set().union(*collection) for arm, collection in seeds_by_arm.items()}
        common = set.intersection(*(set(counts) for collection in seeds_by_arm.values() for counts in collection))
        per_language[lang] = {'seen': seen, 'both_arms': union['D0'] & union['D1'], 'all_arm_seeds': common}
    return frequencies, identities, per_language


@lru_cache(maxsize=4)
def _families(split, tokenizer, seeds):
    exposure, train, scopes = _train_scope(tokenizer, seeds)
    reservation = lexical_inventory(tokenizer)['pools'][split]
    result = {}
    for language in LANGUAGES:
        seen = scopes[language]['seen']
        literals = [value for items in reservation[language].values() for value in items]
        composite = defaultdict(list)
        for modifier, value in product(_MODIFIERS[language], literals):
            phrase = f'{modifier} {value}'
            if lexical_identity(phrase) not in seen:
                width = len(tokenizer.encode_user_text(phrase))
                if width in WIDTHS:
                    composite[width].append(phrase)
        familiar = defaultdict(list)
        for value in sorted(scopes[language]['both_arms']):
            if ' ' not in value and len(value) >= 2 and value.isalpha():
                width = len(tokenizer.encode_user_text(value))
                if width in WIDTHS:
                    familiar[width].append(value)
        for width in WIDTHS:
            simple = tuple(reservation[language][width])
            scope = f'698/{split}/{language}/{width}'
            if len(simple) < 2 or any(lexical_identity(value) in seen for value in simple):
                raise ValueError(f'Lexical reservation is insufficient or previously exposed: {scope}')
            known = familiar[width]
            if len(known) < 2:
                # Some tokenizer widths have no jointly familiar simple pair. Expand
                # that cell with transfer groups and report its missing control.
                known = ()
            common = [value for value in known if value in scopes[language]['all_arm_seeds']]
            if len(common) >= 2:
                known = common
            result[language, width] = {
                'novel_simple': _pairs(simple, scope+'/simple'),
                'novel_composite': _pairs(composite[width], scope+'/composite'),
                'familiar_simple': _pairs(known, scope+'/familiar'),
            }
    return result, exposure, train


def _identifier(slot, digit):
    # Factor multiplication with odd constant bijects on six hex digits.
    return f'Q-{(0xBAC031 * slot + 0x451DAB) % (1 << 24):06X}{digit:X}'


def _keys(split, language, index, opaque, similar, rng):
    if opaque:
        slot = (1_000 if split == 'dev' else 100_000) + index * 7
        digit = rng.randrange(16)
        keys = (_identifier(slot, digit), _identifier(slot if similar else slot + 1, (digit + 1) % 16),
                _identifier(slot + 2, rng.randrange(16)), _identifier(slot + 3, rng.randrange(16)))
        return keys, _identifier(slot + 4, rng.randrange(16))
    stem = rng.choice(_SUFFIX[split][language])
    left, right = rng.choice(_KEY_PAIRS[language])
    if not similar:
        right = rng.choice([name for name in NAMES[language] if name != left and not _near(left, name)
                            and name[:2] != left[:2]])
    more = rng.sample([name for name in NAMES[language] if name not in {left, right}], 3)
    values = tuple(f'{name} {stem}' for name in (left, right, *more))
    return values[:-1], values[-1]


def _case(split, group, language, opaque, facts, query, slot, view):
    head, record, question = _FORMS[split][language]
    context = '\n'.join((head, *(record.format(key=key, value=value) for key, value in facts)))
    prompt = '\n'.join((context, question.format(key=query), _DIRECT_RULE[language], _MISSING_RULE[language]))
    position = next((index for index, (key, _) in enumerate(facts) if key == query), None)
    answer = _MISSING[language] if position is None else facts[position][1]
    category = {'base': 'retrieval' if slot == 0 else 'key_swap',
                '3_verified': 'distractor', '4_verified': 'distractor'}.get(view, view)
    return BindingCase(f'{group}-{view}-{slot}', group, split, language, category,
                       'opaque_identifier' if opaque else 'shared_name', query, tuple(facts), None,
                       prompt, answer, view, slot, position, slot, context, None)


def _factual_plan(split, tokenizer, seeds, groups):
    cells, exposures, train = _families(split, tokenizer, seeds)
    observed, metadata = [], {}
    used = set(train['bindings'])
    choice_counts = defaultdict(int)
    for block in range(groups // _BLOCK):
        for cell_index, (language, width) in enumerate(product(LANGUAGES, WIDTHS)):
            available = cells[language, width]
            for pair_slot in range(16):
                kind = ('familiar_simple' if pair_slot >= 12 and available['familiar_simple'] else
                        'novel_composite' if pair_slot in (10, 11) and available['novel_composite'] else 'novel_simple')
                candidates = available[kind]
                choice = choice_counts[language, width, kind]
                pair = candidates[choice % len(candidates)]
                choice_counts[language, width, kind] += 1
                novel, comp = kind.startswith('novel'), kind.endswith('composite')
                identities = tuple(lexical_identity(value) for value in pair)
                lexical_block = f'{language}.{width}.{kind}.{choice % len(candidates):03d}'
                exposure = {
                    f'{arm}-{seed}': {field: [exposures[arm][seed][field][language].get(item, 0)
                                              for item in identities] for field in ('inputs', 'targets')}
                    for arm in ('D0', 'D1') for seed in seeds
                }
                for similar in (False, True):
                    index = block * _BLOCK + cell_index * 32 + pair_slot * 2 + int(similar)
                    rng = random.Random(_SPLIT_SEED[split] + 10_019 * index)
                    opaque = bool((block + pair_slot) % 2)
                    count = 2 + (index + cell_index) % 3
                    subset = ('combined' if similar else 'hard_value') if novel and not comp else (
                        'hard_key' if similar else 'control')
                    auxiliary = rng.sample([value for value in _AUX[split][language]
                                            if lexical_identity(value) not in identities], 2)
                    values = (*pair, *auxiliary)
                    for _ in range(64):
                        keys, missing = _keys(split, language, index, opaque, similar, rng)
                        facts = tuple(zip(keys, values, strict=True))
                        fingerprint = {(language, _words(key), _words(value)) for key, value in facts}
                        if (_near(*keys[:2]) == similar and not used.intersection(fingerprint)
                                and not any((language, _words(key)) in train['keys'] for key in (*keys, missing))):
                            used.update(fingerprint)
                            break
                    else:
                        raise ValueError(f'Could not form independent bindings in {split}/{language}/{index}')
                    group = f'698-{split}-{language}-{index:04d}'
                    permutations = {}
                    for records in (2, 3, 4):
                        order = list(range(records))
                        rng.shuffle(order)
                        permutations[records] = tuple(facts[slot] for slot in order)
                    views = (2, 3, 4) if split == 'holdout' else tuple(sorted(
                        {count, 4} if subset != 'control' else {count}))
                    observed.extend(_case(split, group, language, opaque, permutations[records], keys[slot], slot,
                                          'base' if records == 2 else f'{records}_verified')
                                    for records in views for slot in (0, 1))
                    observed.append(_case(split, group, language, opaque, permutations[count], missing, 0, 'absent'))
                    metadata[group] = {
                        'language': language, 'key_kind': 'opaque_identifier' if opaque else 'shared_name',
                        'key_novel': True, 'value_novel': novel, 'similar_keys': similar, 'composite_values': comp,
                        'diagnostic_subset': subset, 'value_width': width, 'target_value_widths': [width, width],
                        'bpe_bin': 'one' if width == 1 else 'multi', 'canonical_records': count,
                        'lexical_block': lexical_block, 'lexical_types': list(identities),
                        'lexical_sampling_stratum': f'{language}/{width}/{kind}', 'value_exposure': exposure,
                        'type_condition': kind, 'values': list(pair),
                    }
    return tuple(observed), metadata


@lru_cache(maxsize=8)
def _cached(split, tokenizer, seeds, groups):
    cases, metadata = _factual_plan(split, tokenizer, seeds, groups)
    if len(metadata) != groups or len({case.case_id for case in cases}) != len(cases):
        raise ValueError('Duplicate case or wrong independent-context count')
    normalized = {}
    max_prompt = 0
    for group, item in metadata.items():
        for type_ in item['lexical_types']:
            key = (item['language'], type_)
            if normalized.setdefault(key, item['lexical_block']) != item['lexical_block']:
                raise ValueError(f'A lexical type crosses resampling blocks: {key}')
        if item['value_novel'] and any(any(counts) for fields in item['value_exposure'].values()
                                      for counts in fields.values()):
            raise ValueError(f'Transfer type unexpectedly overlaps training: {group}')
    for case in cases:
        doc = encode_document(tokenizer, case.messages)
        width = sum(doc['labels'] != -100) - 1
        max_prompt = max(max_prompt, doc['prompt_tokens'])
        if case.view != 'absent' and width != metadata[case.group_id]['value_width']:
            raise ValueError(f'Reference BPE width changed inside the actual prompt at {case.case_id}')
    if max_prompt + 16 > 256:
        raise ValueError('Panel exceeds the qualified fixed generation geometry')
    return cases, metadata


def build_panel(split, tokenizer, seeds=TRAINING_SEEDS, groups=None):
    if groups is None:
        groups = 512
    if split not in _SPLIT_SEED or not 512 <= groups <= 1024 or groups % _BLOCK:
        raise ValueError('Use 512, 768 or 1024 complete balanced evaluation cohorts')
    return _cached(split, tokenizer, tuple(seeds), groups)


def panel_statistics(cases, metadata):
    cells = defaultdict(lambda: {'groups': 0, 'lexical_types': set(), 'lexical_blocks': set()})
    positions = Counter()
    for item in metadata.values():
        row = cells[item['lexical_sampling_stratum']]
        row['groups'] += 1
        row['lexical_types'].update(item['lexical_types'])
        row['lexical_blocks'].add(item['lexical_block'])
    for case in cases:
        if case.position is not None:
            positions[f'{case.language}/{case.view}/{case.position}'] += 1
    return {
        'groups': len(metadata), 'rows': len(cases), 'sha256': suite_sha256(cases),
        'cells': {key: {'groups': cell['groups'], 'lexical_types': len(cell['lexical_types']),
                        'lexical_blocks': len(cell['lexical_blocks'])} for key, cell in sorted(cells.items())},
        'canonical_records': dict(Counter(row['canonical_records'] for row in metadata.values())),
        'critical': dict(Counter(row['diagnostic_subset'] for row in metadata.values())),
        'positions': dict(sorted(positions.items())),
        'coverage_scope': ('Whole normalized target lexical types and their verified BPE width. One-token composites '
                           'are structurally impossible. Familiar controls use types seen in both current grounding '
                           'arms where a pair exists. Transfer absence is synthetic grounding only.'),
    }


def audit_split_isolation(tokenizer, seeds=TRAINING_SEEDS, dev_groups=512, held_groups=1024):
    dev, dmeta = build_panel('dev', tokenizer, seeds, dev_groups)
    held, hmeta = build_panel('holdout', tokenizer, seeds, held_groups)
    keys = lambda cases: {_words(case.query_key) for case in cases} | {
        _words(key) for case in cases for key, _ in case.facts}
    values = lambda meta: {(row['language'], value) for row in meta.values()
                           if row['value_novel'] for value in row['lexical_types']}
    binding = lambda cases: {(case.language, _words(key), _words(value))
                             for case in cases for key, value in case.facts}
    overlap = {'groups': len(set(dmeta) & set(hmeta)), 'keys': len(keys(dev) & keys(held)),
               'bindings': len(binding(dev) & binding(held)), 'contexts': len(_context(dev) & _context(held)),
               'prompts': len({case.prompt for case in dev} & {case.prompt for case in held}),
               'novel_target_types': len(values(dmeta) & values(hmeta))}
    if any(overlap.values()):
        raise ValueError(f'Development and holdout overlap: {overlap}')
    return {'dev': panel_statistics(dev, dmeta), 'holdout_maximum': panel_statistics(held, hmeta),
            'dev_holdout_overlap': overlap}
