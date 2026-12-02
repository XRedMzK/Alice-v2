"""Matched key-binding contrasts for the private M6.9.1 experiment."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, product
import random

from training.m68_data import encode_document
from training.m69_grounding import (
    GroundingCase, _ARCHIVE, _ARCHIVE_TEXT, _DIRECT_RULE, _EXPANDED_END, _EXPANDED_RULE,
    _HEADINGS, _MISSING, _MISSING_RULE, _QUESTIONS, _STYLES, build_cases,
    suite_sha256, _VALUES as M69_VALUES,
)

VERSION = 'alice.m691.key-binding.v1'
GROUPS_PER_LANGUAGE = {'dev': 8, 'holdout': 32}
LANGUAGES = ('ru', 'en')
MAX_NEW_TOKENS = 24
SEEDS = {'train': 691_061, 'dev': 691_101, 'holdout': 691_271}
NAMES = {
    'ru': tuple(('Ада Анна Ася Алла Белла Вера Валя Вика Галя Дина Ева Жанна Зоя Инга Ира '
                 'Кира Лада Лена Лиза Лина Лия Мила Нина Ника Оля Рая Рита Саша Соня Таня '
                 'Уля Яна Антон Борис Вадим Глеб Данил Денис Егор Иван Игорь Илья Кирилл '
                 'Лев Макар Марк Назар Олег Павел Пётр Роман Руслан Семён Фёдор Юрий Яков').split()),
    'en': tuple(('Ada Adele Alice Amy Bella Beth Cara Cora Dana Dora Edith Ellen Elsa Emma Eva '
                 'Faith Flora Gail Hana Hazel Ida Iris Jane Julia Kate Lara Lucy Luna Maya Mona '
                 'Nora Rose Ruth Vera Zoe Alan Alex Ben Carl Cody Dale Dan Evan Finn George '
                 'Hugo Isaac Jack Jon Leo Liam Mark Neil Noah Owen Paul Ralph Seth').split()),
}
NOUNS = {
    'ru': ('фонарь', 'камень', 'парус', 'барабан', 'мост', 'стул', 'чайник', 'шкаф',
           'герб', 'значок', 'сосуд', 'колокол', 'кубок', 'щит', 'кристалл', 'медальон'),
    'en': ('lantern', 'stone', 'sail', 'drum', 'bridge', 'chair', 'kettle', 'cabinet',
           'crest', 'badge', 'vessel', 'bell', 'chalice', 'shield', 'crystal', 'pendant'),
}
MODIFIERS = {
    'ru': ('серый', 'синий', 'жёлтый', 'тихий', 'белый', 'зелёный', 'северный', 'малый',
           'дальний', 'старый', 'стеклянный', 'медный', 'красный', 'чёрный'),
    'en': ('gray', 'blue', 'yellow', 'quiet', 'white', 'green', 'northern', 'small',
           'distant', 'old', 'glass', 'copper', 'red', 'black'),
}
DECOYS = {'ru': ('янтарный орнамент', 'лазурный узор'),
          'en': ('striped pennant', 'painted pebble')}
UNBALANCED_VIEWS = ('value_swap', 'reordered', 'expanded')


@dataclass(frozen=True)
class BindingCase(GroundingCase):
    view: str
    key_slot: int
    position: int | None
    focal_slot: int
    context: str
    archive_key: str | None


@dataclass(frozen=True)
class _Block:
    split: str
    language: str
    index: int
    style: int
    question: int
    keys: tuple[str, str]
    values: tuple[str, str]
    decoy: str
    mutation: str | None

    @property
    def key_kind(self):
        return 'opaque_identifier' if self.index % 2 else 'shared_name'

    @property
    def facts(self):
        records = tuple(zip(self.keys, self.values, strict=True))
        return records[::-1] if (self.index // 2) % 2 else records

    @property
    def group_id(self):
        return f'691-{self.split}-{self.language}-{self.index:04d}'


def _case(block, category, view, facts, key_slot, *, archive_slot=None, expanded=False, focal_slot=0):
    language = block.language
    query = block.keys[key_slot]
    lines = [_HEADINGS[language]]
    lines.extend(_STYLES[language][block.style].format(key=key, value=value) for key, value in facts)
    archive_key = None if archive_slot is None else block.keys[archive_slot]
    decoy = None if archive_key is None else block.decoy
    if archive_key is not None:
        lines.insert(0, _ARCHIVE_TEXT[language].format(key=archive_key, value=decoy))
    context = '\n'.join(lines)
    lines.extend((_QUESTIONS[language][block.question].format(key=query),
                  _EXPANDED_RULE[language] if expanded else _DIRECT_RULE[language],
                  _MISSING_RULE[language]))
    position = next((i for i, (key, _) in enumerate(facts) if key == query), None)
    answer = _MISSING[language] if position is None else facts[position][1]
    if expanded and position is not None:
        answer += _EXPANDED_END[language]
    return BindingCase(
        f'{block.group_id}-{category}-{key_slot}', block.group_id, block.split, language,
        category, block.key_kind, query, facts, decoy, '\n'.join(lines), answer,
        view, key_slot, position, focal_slot, context, archive_key,
    )


def _swapped(block):
    values = dict(zip(block.keys, block.values[::-1], strict=True))
    return tuple((key, values[key]) for key, _ in block.facts)


def _training_rows(block, arm):
    # The old mixture queries slot 0 for each view except the explicit
    # base-context alternate query. Preserve refusal and archive contexts.
    # Mirrored position blocks (same floor(index/4)) flip the same two views.
    keep = UNBALANCED_VIEWS[(block.index // 4) % len(UNBALANCED_VIEWS)]
    slots = {view: int(arm == 'B' and view != keep) for view in UNBALANCED_VIEWS}
    facts = block.facts
    return (
        _case(block, 'retrieval', 'base', facts, 0),
        _case(block, 'value_swap', 'value_swap', _swapped(block), slots['value_swap']),
        _case(block, 'reordered', 'reordered', facts[::-1], slots['reordered']),
        _case(block, 'distractor', 'distractor', facts, 0, archive_slot=0),
        _case(block, 'absent', 'absent', ((block.keys[1], block.values[1]),), 0),
        _case(block, 'expanded', 'expanded', facts, slots['expanded'], expanded=True),
        _case(block, 'key_swap', 'base', facts, 1),
    )


def _evaluation_rows(block):
    pivot = (block.index // 4) % 2
    facts = block.facts
    mutation = tuple((key, value if key == block.keys[pivot] else block.mutation) for key, value in facts)
    absent = tuple((key, value) for key, value in facts if key != block.keys[pivot])
    return (
        _case(block, 'retrieval', 'base', facts, 0, focal_slot=pivot),
        _case(block, 'key_swap', 'base', facts, 1, focal_slot=pivot),
        *(_case(block, view, view, records, slot, archive_slot=archive, expanded=expanded, focal_slot=pivot)
          for view, records, archive, expanded in (
              ('value_swap', _swapped(block), None, False),
              ('reordered', facts[::-1], None, False),
              ('distractor', facts, pivot, False),
              ('expanded', facts, None, True),
          ) for slot in (0, 1)),
        _case(block, 'neighbor_mutation', 'neighbor_mutation', mutation, pivot, focal_slot=pivot),
        _case(block, 'absent', 'absent', absent, pivot, focal_slot=pivot),
    )


def _value_pools(tokenizer, language):
    # Response segmentation is the frozen M6.8 ABI. Equal lengths are
    # required before sampling blocks, never by modifying labels after.
    groups = defaultdict(list)
    old_values = set(M69_VALUES[language]) | {value for archive in _ARCHIVE[language].values() for value in archive}
    phrases = (' '.join(words) for words in product(MODIFIERS[language], NOUNS[language]))
    for value in (*NOUNS[language], *phrases):
        if value in old_values:
            continue
        lengths = tuple(len(tokenizer.encode_user_text(value + suffix))
                        for suffix in ('', _EXPANDED_END[language]))
        groups[lengths].append(value)
    return tuple(tuple(group) for group in groups.values() if len(group) > 1)


def _choose_values(rng, pools, reserved):
    pairs = [pair for pool in pools for pair in combinations((v for v in pool if v not in reserved), 2)
             if not set(pair[0].split()) & set(pair[1].split())]
    if not pairs:
        raise ValueError('No admissible tokenizer-matched values remain')
    values = rng.choice(pairs)
    return values[::-1] if rng.randrange(2) else values


def _choose_keys(rng, tokenizer, language, question, *, opaque, reserved):
    template = _QUESTIONS[language][question]
    buckets = defaultdict(list)
    if opaque:
        for _ in range(1000):
            key = f'Y-{rng.randrange(1 << 24):06X}'
            if key in reserved:
                continue
            bucket = buckets[len(tokenizer.encode_user_text(template.format(key=key)))]
            if bucket and key != bucket[0]:
                return bucket[0], key
            bucket[:] = [key]
        raise ValueError('No admissible tokenizer-matched identifiers remain')
    for key in NAMES[language]:
        if key not in reserved:
            buckets[len(tokenizer.encode_user_text(template.format(key=key)))].append(key)
    pairs = [pair for bucket in buckets.values() for pair in combinations(bucket, 2)]
    if not pairs:
        raise ValueError('No admissible tokenizer-matched names remain')
    keys = rng.choice(pairs)
    return keys[::-1] if rng.randrange(2) else keys


def _binding_set(cases):
    verified = {(case.language, key, value) for case in cases for key, value in case.facts}
    archived = {(case.language, getattr(case, 'archive_key', case.query_key), case.distractor_value)
                for case in cases if case.distractor_value is not None}
    return verified | archived


def _opaque_set(cases):
    return {key for case in cases if case.key_kind == 'opaque_identifier'
            for key in (case.query_key, *(key for key, _ in case.facts))}


def _evaluation_blocks(tokenizer):
    blocks = {'holdout': [], 'dev': []}
    held_keys, held_values = set(), {language: set() for language in LANGUAGES}
    pools = {language: _value_pools(tokenizer, language) for language in LANGUAGES}
    for split, count in reversed(tuple(GROUPS_PER_LANGUAGE.items())):
        rng = random.Random(SEEDS[split])
        for index, language in product(range(count), LANGUAGES):
            style = (index // 4 + (language == 'en')) % 4
            question = (index // 8 + index % 2) % 4
            keys = _choose_keys(rng, tokenizer, language, question, opaque=bool(index % 2), reserved=held_keys)
            values = _choose_values(rng, pools[language], held_values[language])
            words = set(' '.join(values).split())
            mutations = [value for pool in pools[language] for value in pool
                         if value not in held_values[language] and not words & set(value.split())]
            mutation = rng.choice(mutations)
            decoy = DECOYS[language][index % 2]
            blocks[split].append(_Block(split, language, index, style, question, keys, values, decoy, mutation))
            held_keys.update(keys)
            held_values[language].update((*values, mutation))
    return blocks


def build_evaluation_cases(split, tokenizer):
    """Each paired contrast evaluates the same model-free, immutable block."""
    if split not in GROUPS_PER_LANGUAGE:
        raise ValueError('Choose the dev or holdout split')
    return tuple(case for block in _evaluation_blocks(tokenizer)[split] for case in _evaluation_rows(block))


def build_training_cases(arm, tokenizer, groups_per_language=128):
    """Return RU/EN interleaved groups with identical context views in A and B."""
    if arm not in ('A', 'B') or type(groups_per_language) is not int or not 1 <= groups_per_language <= 128:
        raise ValueError('Choose arm A or B and 1–128 groups per language')
    held_out = _evaluation_blocks(tokenizer)
    evaluation = tuple(case for blocks in held_out.values() for block in blocks for case in _evaluation_rows(block))
    historical = tuple(case for split in ('train', 'dev', 'holdout') for case in build_cases(split))
    forbidden = _binding_set((*evaluation, *historical))
    opaque = _opaque_set((*evaluation, *historical))
    pools = {language: _value_pools(tokenizer, language) for language in LANGUAGES}
    rng = random.Random(SEEDS['train'])
    used_blocks = set()
    rows = []
    for index, language in product(range(groups_per_language), LANGUAGES):
        for _ in range(300):
            style = (index // 4 + (language == 'en')) % 4
            question = (index // 8 + index % 2) % 4
            keys = _choose_keys(rng, tokenizer, language, question, opaque=bool(index % 2), reserved=opaque)
            values = _choose_values(rng, pools[language], ())
            decoy = rng.choice(DECOYS[language])
            block = _Block('train', language, index, style, question, keys, values, decoy, None)
            key = (language, frozenset(keys), frozenset(values))
            assigned = {(language, name, value) for name in keys for value in values}
            if key not in used_blocks and not assigned & forbidden and (language, keys[0], decoy) not in forbidden:
                break
        else:
            raise ValueError('No admissible disjoint training block found')
        used_blocks.add(key)
        if index % 2:
            opaque.update(keys)
        rows.extend(_training_rows(block, arm))
    return tuple(rows)


def _counts(cases):
    data = {}
    for language, kind in product(LANGUAGES, ('shared_name', 'opaque_identifier')):
        present = [case for case in cases if case.language == language and case.key_kind == kind
                   and case.position is not None]
        data[f'{language}/{kind}'] = {'query_slots': [sum(case.key_slot == i for case in present) for i in (0, 1)],
                                    'positions': [sum(case.position == i for case in present) for i in (0, 1)]}
    return data


def audit_splits(tokenizer, groups_per_language=128):
    """Record data-only checks used to freeze the experiment before model execution."""
    a, b = (build_training_cases(arm, tokenizer, groups_per_language) for arm in ('A', 'B'))
    dev, holdout = (build_evaluation_cases(split, tokenizer) for split in ('dev', 'holdout'))
    old = tuple(case for split in ('train', 'dev', 'holdout') for case in build_cases(split))
    datasets = {'A': a, 'B': b, 'dev': dev, 'holdout': holdout, 'm69_all_splits': old}
    prompts = {name: {case.prompt for case in rows} for name, rows in datasets.items()}
    bindings = {name: _binding_set(rows) for name, rows in datasets.items()}
    opaque = {name: _opaque_set(rows) for name, rows in datasets.items()}
    for left, right in combinations(datasets, 2):
        if (left, right) != ('A', 'B') and (prompts[left] & prompts[right] or bindings[left] & bindings[right]
                                            or opaque[left] & opaque[right]):
            raise ValueError(f'Cross-dataset leakage: {left}, {right}')
    encoded = {name: [encode_document(tokenizer, case.messages) for case in rows]
               for name, rows in datasets.items() if name != 'm69_all_splits'}
    changed = 0
    for left, right, source, candidate in zip(a, b, encoded['A'], encoded['B'], strict=True):
        if ((left.group_id, left.category, left.context) != (right.group_id, right.category, right.context)
                or source['response_tokens'] != candidate['response_tokens']
                or source['prompt_tokens'] != candidate['prompt_tokens']):
            raise ValueError('A and B lost their context or token-count match')
        changed += left.query_key != right.query_key
    if changed != 2 * groups_per_language * len(LANGUAGES):
        raise ValueError('A and B must differ in exactly two queries per group')
    for name, cases in datasets.items():
        if name == 'm69_all_splits':
            continue
        if max(max(len(doc['input_ids']), doc['prompt_tokens'] + MAX_NEW_TOKENS) for doc in encoded[name]) > 256:
            raise ValueError('Frozen data exceeds the qualified sequence limit')
        if len(prompts[name]) != len(cases):
            raise ValueError(f'Duplicate prompts in {name}')
    old_ratio = Counter('secondary' if case.category == 'key_swap' else 'primary' for case in old if case.split == 'train')
    return {
        'version': VERSION, 'cross_dataset_prompt_overlap': 0,
        'cross_dataset_binding_overlap_including_archives': 0, 'cross_dataset_opaque_identifier_overlap': 0,
        'train_arm_overlap_intentional': True,
        'historical_m69_train_query_slots_including_absence': dict(old_ratio),
        'matched_prompt_and_supervised_token_counts_per_row': True,
        'changed_question_rows': changed,
        'splits': {name: {
            'cases': len(rows), 'groups': len({case.group_id for case in rows}),
            'sha256': suite_sha256(rows), 'present_role_and_position_counts': _counts(rows),
            'supervised_targets': sum(doc['supervised_targets'] for doc in encoded[name]),
            'max_prompt_tokens': max(doc['prompt_tokens'] for doc in encoded[name]),
            'max_input_tokens': max(len(doc['input_ids']) for doc in encoded[name]),
        } for name, rows in datasets.items() if name != 'm69_all_splits'},
    }
