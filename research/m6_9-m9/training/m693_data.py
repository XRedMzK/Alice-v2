"""Minimal bilingual associative recall groups for the M6.9.3 gate."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
import random
from string import ascii_uppercase

from training.m691_data import BindingCase, _binding_set, _opaque_set
from training.m69_grounding import (
    _ARCHIVE_TEXT, _DIRECT_RULE, _EXPANDED_END, _EXPANDED_RULE, _HEADINGS,
    _MISSING, _MISSING_RULE, build_cases as m69_cases, suite_sha256,
)

VERSION = 'alice.m693.associative-recall.v1'
GROUPS_PER_LANGUAGE = {'train': 8, 'holdout': 32}
LANGUAGES = ('ru', 'en')
MAX_NEW_TOKENS = 24
QUESTIONS = {'ru': 'Значение для [{key}]?', 'en': 'Value for [{key}]?'}
SEED = 693051

WORDS = {
    'ru': tuple(('дом сад кот пёс лес луг поле море озеро окно двери мост стол стул шкаф диван пол потолок крыша '
                 'мука сахар соль сыр чай кофе хлеб сок вода рыба мясо мышь сова филин ворон сокол голубь аист лебедь '
                 'чайка гусь утка курица цапля орёл тигр лев волк лиса заяц бобр олень барсук енот белка кит дельфин '
                 'краб жук паук муха пчела оса шмель комар мотылёк бабочка крот тюлень песок глина мел гранит алмаз '
                 'рубин топаз агат яшма кремень гора долина склон овраг сопка астероид комета звезда планета солнце '
                 'луна уран марс венера роса снег вьюга ветер туман гроза дождь град лёд огонь пламя искра крем золото '
                 'серебро цинк никель олово железо медь алюминий бронза сталь платина бериллий натрий фтор радон '
                 'кислород водород кобальт неон флаг шар ключ замок шарф шлем сапог маска шляпа кепка пояс ремень '
                 'куртка рубашка ткань шёлк хлопок шерсть бархат лён войлок кружка ваза ложка вилка нож доска кисть '
                 'ручка карандаш бумага книга письмо журнал бланк блокнот портфель рюкзак сумка барабан труба рояль '
                 'орган флейта арфа скрипка мелодия нота хор текст ромб квадрат круг овал форма линия точка вектор '
                 'матрица число фонарь камень парус чайник орден значок сосуд колокол кубок щит кристалл медальон '
                 'фонтан памятник город тропа река берег ручей мята укроп шалфей щавель базилик груша слива апельсин '
                 'персик банан редис фасоль горох арбуз дыня морковь капуста лимон').split()),
    'en': tuple(('house yard cat dog forest meadow field sea lake window door bridge table chair cabinet sofa floor '
                 'ceiling roof flour sugar salt cheese tea coffee bread juice water fish meat mouse owl eagle raven '
                 'falcon pigeon stork swan gull goose duck hen heron tiger lion wolf fox hare beaver deer badger '
                 'raccoon squirrel whale dolphin crab beetle spider fly bee wasp midge moth butterfly mole seal sand '
                 'clay chalk granite diamond ruby topaz agate jasper flint mountain valley slope canyon hill asteroid '
                 'comet star planet sun moon Uranus Mars Venus dew snow storm wind fog thunder rain hail ice fire '
                 'flame spark cream gold silver zinc nickel tin iron copper aluminum bronze steel platinum sodium '
                 'fluorine radon oxygen hydrogen cobalt neon flag ball key lock scarf helm boot mask hat cap belt '
                 'strap jacket shirt cloth silk cotton wool velvet linen felt mug vase spoon fork knife board brush '
                 'pen pencil paper book letter journal form notebook briefcase backpack bag drum pipe piano organ '
                 'flute harp violin melody note choir text rhombus square circle oval shape line point vector matrix '
                 'number lamp stone sail kettle medal badge vessel bell cup shield crystal pendant fountain monument '
                 'town path river beach creek mint dill sage sorrel basil pear plum orange peach banana radish bean '
                 'pea watermelon melon carrot cabbage lemon').split()),
}


@dataclass(frozen=True)
class Block:
    split: str
    language: str
    index: int
    keys: tuple[str, ...]
    values: tuple[str, ...]
    archive: str
    mutation: str

    @property
    def group_id(self):
        return f'693-{self.split}-{self.language}-{self.index:04d}'

    @property
    def facts(self):
        rows = tuple(zip(self.keys[:2], self.values[:2], strict=True))
        return rows[::-1] if self.index % 2 else rows


def _buckets(tokenizer, language, values):
    result = defaultdict(list)
    for value in values:
        ids = tuple(tokenizer.encode_user_text(value))
        if len(ids) < 1 or any(i < 7 for i in ids):
            continue
        if ' ' in value:
            raise ValueError('Recall symbols must be single words')
        if value.isupper():
            prompt = QUESTIONS[language].format(key=value)
            shape = len(ids), len(tokenizer.encode_user_text(prompt))
        else:
            suffix = tokenizer.encode_user_text(value + _EXPANDED_END[language])
            if tuple(suffix[:len(ids)]) != ids:
                continue
            shape = len(ids), len(suffix)
        result[shape].append((value, ids))
    return result


def _matched(rng, buckets, n, used):
    for shape, bucket in sorted(buckets.items()):
        available = [item for item in bucket if item[0] not in used]
        rng.shuffle(available)
        picked, shared = [], set()
        for name, ids in available:
            if shared.isdisjoint(ids):
                picked.append(name)
                shared.update(ids)
                if len(picked) == n:
                    used.update(picked)
                    return tuple(picked)
    raise RuntimeError('Exhausted distinct equal-length recall symbols')


@lru_cache(maxsize=4)
def _blocks(tokenizer):
    rng = random.Random(SEED)
    states = {split: [] for split in GROUPS_PER_LANGUAGE}
    used_keys = set()
    codes = [''.join(parts) for parts in product(ascii_uppercase, repeat=2)]
    for language in LANGUAGES:
        key_buckets = _buckets(tokenizer, language, codes)
        value_buckets = _buckets(tokenizer, language, WORDS[language])
        used_values = set()
        seed_blocks = {split: [] for split in GROUPS_PER_LANGUAGE}
        for split, count in GROUPS_PER_LANGUAGE.items():
            for index in range(count):
                keys = _matched(rng, key_buckets, 5, used_keys)
                values = _matched(rng, value_buckets, 2, used_values)
                seed_blocks[split].append((index, keys, values))
        auxiliary = sorted(set(WORDS[language]) - used_values)
        rng.shuffle(auxiliary)
        for fold, (split, groups) in enumerate(seed_blocks.items()):
            pool = auxiliary[fold::2]
            for index, keys, values in groups:
                decoy, mutation, x, y = rng.sample(pool, 4)
                states[split].append(Block(split, language, index, keys, (*values, x, y), decoy, mutation))
    return {split: tuple(blocks) for split, blocks in states.items()}


def _case(block, category, view, facts, slot, *, expanded=False, archive_slot=None, missing=False):
    language = block.language
    query = block.keys[2 if missing else slot]
    lines = [_HEADINGS[language], *(f'[{key}] → {value}' for key, value in facts)]
    archive_key = block.keys[archive_slot] if archive_slot is not None else None
    if archive_key is not None:
        lines.insert(0, _ARCHIVE_TEXT[language].format(key=archive_key, value=block.archive))
    context = '\n'.join(lines)
    lines.extend((QUESTIONS[language].format(key=query),
                  (_EXPANDED_RULE if expanded else _DIRECT_RULE)[language], _MISSING_RULE[language]))
    position = next((i for i, (key, _) in enumerate(facts) if key == query), None)
    answer = _MISSING[language] if position is None else facts[position][1]
    if expanded and position is not None:
        answer += _EXPANDED_END[language]
    return BindingCase(
        f'{block.group_id}-{view}-{slot}', block.group_id, block.split, language,
        category, 'opaque_identifier', query, facts, block.archive if archive_key is not None else None,
        '\n'.join(lines), answer, view, slot, position, slot, context, archive_key,
    )


def _level_rows(block, level):
    facts = block.facts
    if level == 1:
        return tuple(_case(block, 'retrieval', 'single', (record,), slot)
                     for slot, record in enumerate(zip(block.keys[:2], block.values[:2], strict=True)))
    base = (_case(block, 'retrieval', 'base', facts, 0), _case(block, 'key_swap', 'base', facts, 1))
    if level == 2:
        return base
    focal = (block.index // 2) % 2
    target = block.keys[focal]
    swapped = tuple((key, block.values[1 - block.keys.index(key)]) for key, _ in facts)
    mutation = tuple((key, value if key == target else block.mutation) for key, value in facts)
    return (*base,
            *(_case(block, view, view, records, slot, expanded=view == 'expanded',
                    archive_slot=focal if view == 'distractor' else None)
              for view, records in (('value_swap', swapped), ('reordered', facts[::-1]),
                                    ('distractor', facts), ('expanded', facts)) for slot in (0, 1)),
            _case(block, 'neighbor_mutation', 'neighbor_mutation', mutation, focal),
            _case(block, 'absent', 'absent', facts, focal, missing=True))


def build_cases(split, level, tokenizer):
    if split not in GROUPS_PER_LANGUAGE or level not in (1, 2, 3):
        raise ValueError('Choose train or holdout and level 1, 2 or 3')
    return tuple(case for block in _blocks(tokenizer)[split] for case in _level_rows(block, level))


def build_extra_cases(split, tokenizer):
    """Level 3 separate perturbations with 3 and 4 active, verified records."""
    if split not in GROUPS_PER_LANGUAGE:
        raise ValueError('Choose train or holdout')
    result = []
    for block in _blocks(tokenizer)[split]:
        extras = tuple(zip(block.keys[3:], block.values[2:], strict=True))
        for n in (3, 4):
            combined = (*block.facts, *extras[:n-2])
            shift = block.index % n
            facts = combined[shift:] + combined[:shift]
            result.extend(_case(block, 'distractor', f'{n}_verified', facts, slot) for slot in (0, 1))
    return tuple(result)


def audit_splits(tokenizer):
    from training.m68_data import encode_document
    from training.m691_data import build_evaluation_cases as m691_evaluation, build_training_cases as m691_train
    from training.m692_data import build_evaluation_cases as m692_evaluation, build_training_cases as m692_train

    old = {**{f'm69/{s}': m69_cases(s) for s in ('train', 'dev', 'holdout')},
           **{f'm691/{s}': m691_evaluation(s, tokenizer) for s in ('dev', 'holdout')},
           **{f'm691/{a}': m691_train(a, tokenizer) for a in ('A', 'B')},
           **{f'm692/{s}': m692_evaluation(s, tokenizer) for s in ('dev', 'holdout')},
           'm692/train': m692_train(tokenizer)}
    unique = {}
    manifest = {}
    for split in GROUPS_PER_LANGUAGE:
        levels = {f'level_{level}': build_cases(split, level, tokenizer) for level in (1, 2, 3)}
        levels['level_3_extra'] = build_extra_cases(split, tokenizer)
        manifest[split] = {}
        unique[split] = tuple(case for cohort in levels.values() for case in cohort)
        for label, cases in levels.items():
            docs = [encode_document(tokenizer, case.messages) for case in cases]
            groups = len({case.group_id for case in cases})
            if len({case.prompt for case in cases}) != len(cases):
                raise ValueError(f'Duplicate prompts in {split}/{label}')
            max_prompt = max(doc['prompt_tokens'] for doc in docs)
            max_input = max(len(doc['input_ids']) for doc in docs)
            if max(max_prompt + MAX_NEW_TOKENS, max_input) > 256:
                raise ValueError('Recall suite exceeds the controlled sequence length')
            manifest[split][label] = {'groups': groups, 'cases': len(cases), 'sha256': suite_sha256(cases),
                                      'max_prompt_tokens': max_prompt, 'max_input_tokens': max_input}
    datasets = {**unique, **old}
    prompts = {name: {case.prompt for case in cases} for name, cases in datasets.items()}
    bindings = {name: _binding_set(cases) for name, cases in datasets.items()}
    opaque = {name: _opaque_set(cases) for name, cases in datasets.items()}
    for left, right in combinations(datasets, 2):
        if left not in unique and right not in unique:
            continue
        if prompts[left] & prompts[right] or bindings[left] & bindings[right] or opaque[left] & opaque[right]:
            raise ValueError(f'Data overlap between {left} and {right}')
    train_values = {(language, value) for language, _, value in bindings['train']}
    holdout_values = {(language, value) for language, _, value in bindings['holdout']}
    if train_values & holdout_values:
        raise ValueError('Literal value overlap between the new train and holdout')
    return {'kind': VERSION, 'seed': SEED, 'splits': manifest, 'prior_splits_audited': sorted(old),
            'cross_split_prompt_overlap': 0, 'cross_split_binding_overlap_including_archives': 0,
            'cross_split_opaque_identifier_overlap': 0, 'm693_train_holdout_literal_value_overlap': 0}
