"""Matched hard training packets and isolated bilingual binding panels."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import hashlib
from itertools import product
import random

from training.m68_data import encode_document
from training.m691_data import BindingCase, NAMES
from training.m693_data import WORDS
from training.m694_data import LANGUAGES, TrainingStream, _pools
from training.m695_grounding import Inventory
from training.m696_data import _canonical_bindings, _near, _reference
from training.m69_grounding import (
    _DIRECT_RULE, _EXPANDED_END, _EXPANDED_RULE, _HEADINGS, _MISSING, _MISSING_RULE,
    _QUESTIONS, _STYLES, _words, suite_sha256,
)


TRAINING_SEEDS = (69411, 69423, 69637)
TRAINING_STEPS = 1024
EVAL_GROUPS = {'dev': 256, 'holdout': 512}
EVAL_SEEDS = {'dev': 697107, 'holdout': 697211}
MAX_NEW_TOKENS = 16

_TRAIN_SHORT = {
    'ru': 'бор ключ код место метод нить нож нос пол ряд след ход время свет ночь день жизнь мир воздух цена край итог',
    'en': 'arc ash atom bay bend bolt beam bark clay cue dye disk dot drum dune fern fin foam fuel gem germ globe glow',
}
_NOVEL_SHORT = {
    'ru': ('тест курс матч марш знак ввод тип режим тон путь смысл лист вид дар тур ноль стоп старт связь план шаг вклад '
           'срок черта право состав устав сорт восток тема отдел отчёт зона хаос фаза спрос сбыт срез круг аккорд '
           'класс факт пост финал врач ствол номер кризис склад шаги покос рельс мостки сапсан скворец люпин полынь '
           'конёк щиток матрас полог холст чеснок маркер оттиск щепка гороховка телега прялка сено кедр ирис мрамор '
           'миндаль фасад бокал колба кран цех шов ус бак шалун пакля пемза хвоя пламя гнездо улей люк сорока '
           'акт вяз риф тег'),
    'en': ('grape slab ruby trough cider fern moss basil prism latch rail tap crate drum cymbal braid lace rope gear '
           'bark barklet rosin pine birch elm ash spruce stem bud sprig clove cedarberry plumcake quartz mintleaf '
           'squash quince date fig acorn tuft sagebrush yarn thread linenfold fuse plug weld clamp spool flask '
           'pitch chalkboard leaflet mural tint hue alloy graphite basalt marble slate gravel lens optic chord fret '
           'mango kiwi mangoes orchid tulip petal pollen fernleaf nettle branch sprucelet ridgeline meadowlark'),
}
_NOVEL_MODIFIERS = {
    'ru': ('меловой', 'грушевый', 'медовый', 'пудровый', 'медный', 'крахмальный', 'дымчатый', 'пепельный'),
    'en': ('matte', 'brassy', 'smoky', 'plaid', 'mottled', 'speckled', 'grainy', 'ochre'),
}
_KEY_PAIRS = {
    'ru': (('Лада', 'Лара'), ('Лида', 'Лина'), ('Нора', 'Нона'), ('Мария', 'Мари'),
           ('Тимур', 'Тимер'), ('Леон', 'Лион'), ('Дина', 'Дана'), ('Роза', 'Рона'),
           ('Неля', 'Неляя'), ('Мира', 'Мила'), ('Яна', 'Яра'), ('Соня', 'Сонья')),
    'en': (('Cara', 'Cora'), ('Lora', 'Lara'), ('Mina', 'Mira'), ('Jana', 'Jane'),
           ('Nell', 'Neil'), ('Rina', 'Rita'), ('Lana', 'Lane'), ('Enna', 'Enya'),
           ('Theo', 'Thea'), ('Liam', 'Lian'), ('Cory', 'Cody'), ('Nomi', 'Nomiq')),
}
_SURNAMES = {
    'ru': {
        'train': ('Светлов', 'Зорин', 'Седов', 'Лавров', 'Сомов', 'Белов', 'Рыжов', 'Руднев'),
        'dev': ('Ильин', 'Озеров', 'Титов', 'Крылов', 'Ершов', 'Ветров', 'Шишкин', 'Кедров'),
        'holdout': ('Рябов', 'Зимин', 'Буров', 'Круглов', 'Дымов', 'Дубров', 'Волин', 'Жаров'),
    },
    'en': {
        'train': ('Reed', 'Grant', 'Lewis', 'Miles', 'Dean', 'Quinn', 'Vale', 'Lane'),
        'dev': ('Park', 'Hill', 'Price', 'Brook', 'Frost', 'Cove', 'Holt', 'Page'),
        'holdout': ('Ross', 'Wood', 'Gray', 'Hale', 'Dunn', 'Cole', 'Stone', 'Clark'),
    },
}
_EVAL_FORMS = {
    'dev': {'ru': ('Справочный список.', '[{key}] соответствует «{value}».', 'Что соответствует ключу [{key}]?'),
            'en': ('Reference entries.', '[{key}] corresponds to “{value}”.', 'Which value corresponds to [{key}]?')},
    'holdout': {'ru': ('Таблица соответствий.', '[{key}] = «{value}»', 'Каково значение ключа [{key}] в таблице?'),
                'en': ('Lookup table.', '[{key}] = “{value}”', 'Look up the value of [{key}] in this table.')},
}
_COUNTERFACTUALS = ('value_swap', 'reordered', 'neighbor_mutation')


@lru_cache(maxsize=4)
def _catalog(tokenizer):
    train, held = {}, {}
    for language in LANGUAGES:
        source = dict.fromkeys((*WORDS[language], *_TRAIN_SHORT[language].split(),
                               *(value for options in _pools(tokenizer)[language].values()
                                 for value in options['train'])))
        fresh = dict.fromkeys((*_NOVEL_SHORT[language].split(), *(
            f'{prefix} {word}' for prefix, word in product(_NOVEL_MODIFIERS[language], _NOVEL_SHORT[language].split()))))
        train[language], held[language] = defaultdict(list), defaultdict(list)
        for items, result in ((source, train), (fresh, held)):
            for value in items:
                plain = tokenizer.encode_user_text(value)
                expanded = tokenizer.encode_user_text(value + _EXPANDED_END[language])
                if 1 <= len(plain) <= 8 and expanded[:len(plain)] == plain and len(expanded) == len(plain) + 5:
                    result[language][len(plain), ' ' in value].append(value)
        for width in range(1, 7):
            if len(train[language][width, False]) + len(train[language][width, True]) < 4:
                raise ValueError(f'Insufficient reference BPE width {language}/{width}')
    return train, held


def _identifier(slot, digit):
    # A bijection on five hex digits leaves the comparison digit under exact control.
    return f'Z-{(slot * 0x6BD39 + 0x315EB) % (1 << 20):05X}{digit:X}'


def _keys(language, split, index, opaque, similar, rng, count, seed_index=0):
    namespace = {'train': 300_000 + 30_000 * seed_index, 'dev': 600_000, 'holdout': 800_000}[split]
    repeat = (index // 12) % 96 if split == 'train' else index
    first, second = rng.sample(range(16), 2)
    base = namespace + 9 * repeat + 9 * 1500 * LANGUAGES.index(language)
    if opaque:
        left = _identifier(base, first if split != 'train' else repeat % 16)
        right = _identifier(base if similar else base + 1, second if split != 'train' else (repeat + 1) % 16)
        extras = tuple(_identifier(namespace + 15_000 + 2 * index + offset, rng.randrange(16)) for offset in range(3))
        missing = _identifier(namespace + 24_000 + index, int(similar))
        return (left, right, *extras[:count - 2]), missing
    names = _SURNAMES[language][split]
    surname = names[(index // (3 if split == 'train' else 2)) % len(names)]
    pair = _KEY_PAIRS[language][(repeat + seed_index) % len(_KEY_PAIRS[language])]
    if not similar:
        pair = (pair[0], next(name for name in NAMES[language] if name != pair[0] and not _near(pair[0], name)
                             and not name.startswith(pair[0][:2])))
    remaining = [name for name in NAMES[language] if name not in pair]
    more = rng.sample(remaining, count - 1)
    return tuple(f'{name} {surname}' for name in (*pair, *more[:-1])), f'{more[-1]} {surname}'


def _case(split, group, language, opaque, facts, query, slot, view, style, question, *, expanded=False):
    if split == 'train':
        heading, record, ask = _HEADINGS[language], _STYLES[language][style], _QUESTIONS[language][question]
    else:
        heading, record, ask = _EVAL_FORMS[split][language]
    context = '\n'.join((heading, *(record.format(key=key, value=value) for key, value in facts)))
    rule = (_EXPANDED_RULE if expanded else _DIRECT_RULE)[language]
    prompt = '\n'.join((context, ask.format(key=query), rule, _MISSING_RULE[language]))
    position = next((i for i, (key, _) in enumerate(facts) if key == query), None)
    answer = _MISSING[language] if position is None else facts[position][1]
    if expanded:
        answer += _EXPANDED_END[language]
    category = {'base': 'retrieval' if slot == 0 else 'key_swap', '3_verified': 'distractor',
                '4_verified': 'distractor'}.get(view, view)
    if expanded:
        category = 'expanded'
    return BindingCase(f'{group}-{view}-{slot}', group, split, language, category,
                       'opaque_identifier' if opaque else 'shared_name', query, tuple(facts), None,
                       prompt, answer, view, slot, position, slot, context, None)


@lru_cache(maxsize=4096)
def _budget_widths(weights, short, preferred, target, preferred_expansions):
    """Match labelled tokens, then prefer the original number of expanded responses."""
    widths_by_cost = {0: (0, ())}
    for weight, is_short, wanted in zip(weights, short, preferred, strict=True):
        next_costs = {}
        options = (1,) if is_short else range(2, 7)
        for subtotal, (deviation, widths) in widths_by_cost.items():
            for width in options:
                cost = subtotal + weight * width
                option = deviation + abs(width - wanted), (*widths, width)
                if cost not in next_costs or option < next_costs[cost]:
                    next_costs[cost] = option
        widths_by_cost = next_costs
    _, _, _, _, widths, expansions = min(
        (abs(base + 5 * expansion - target), abs(expansion - preferred_expansions), deviation,
         base, widths, expansion) for base, (deviation, widths) in widths_by_cost.items() for expansion in range(13))
    return widths, expansions


def _transformed(facts, keys, focal, view, replacement):
    if view == 'reordered':
        return facts[::-1]
    other = keys[(focal + 1) % len(keys)]
    if view == 'neighbor_mutation':
        return tuple((key, replacement if key == other else value) for key, value in facts)
    query = keys[focal]
    lookup = dict(facts)
    return tuple((key, {query: lookup[other], other: lookup[query]}.get(key, value)) for key, value in facts)


class HardGroundingStream:
    """Three fresh groups per step with the 2/3/4-record sizes represented every step."""

    def __init__(self, tokenizer, seed, *, focus=None):
        if focus not in (None, 'hard_key', 'hard_value'):
            raise ValueError('Unknown hard stream focus')
        self.tokenizer = tokenizer
        self.seed = seed
        self.seed_index = TRAINING_SEEDS.index(seed) if seed in TRAINING_SEEDS else seed % 3
        self.focus = focus
        self.rng = random.Random(seed + 697_027)
        self.train = _catalog(tokenizer)[0]
        self.train_values = {lang: set().union(*map(set, self.train[lang].values())) for lang in LANGUAGES}
        self.step = 0
        self.counts = Counter()
        self.one_shot_values = set()
        self.seen_keys = set()
        self.contexts = set()
        self.binding_ids = set()

    def _value(self, language, width, omit, *, composite=False):
        choices = (self.train[language][width, composite] or self.train[language][width, False]
                   or self.train[language][width, True])
        for _ in range(12):
            value = self.rng.choice(choices)
            if value not in omit:
                return value
        remaining = [value for flag in (False, True) for value in self.train[language][width, flag] if value not in omit]
        return self.rng.choice(remaining)

    def _synthetic(self, language, width, omit):
        alphabet = {'ru': 'бвгджзклмнпрстфхцчш', 'en': 'bcdfghjklmnpqrstvwxz'}[language]
        vowels = 'аоеу' if language == 'ru' else 'aeou'
        for _ in range(64):
            value = ''.join(self.rng.choice(chars) for chars in (alphabet, vowels, alphabet, vowels, alphabet, vowels))
            if value in self.one_shot_values or value in omit or value in self.train_values[language]:
                continue
            ids = self.tokenizer.encode_user_text(value)
            expanded = self.tokenizer.encode_user_text(value + _EXPANDED_END[language])
            if len(ids) == width and expanded[:len(ids)] == ids and len(expanded) == width + 5:
                return value
        return None

    def packet(self, step, *, target_tokens=None, target_expanded=None):
        if type(step) is not int or step != self.step:
            raise ValueError('Request successive zero-indexed Hard Grounding packets')
        groups = []
        for offset, count in enumerate((2, 3, 4)):
            index = step * 3 + offset
            language = LANGUAGES[index % 2]
            focal = (step + offset) % count
            view = _COUNTERFACTUALS[(step + offset) % 3]
            similar = self.focus == 'hard_key' or (self.focus != 'hard_value' and (step // 2 + offset) % 4 != 3)
            groups.append((count, index, language, focal, view, similar))
        short, weights = [], []
        for count, index, _, focal, view, _ in groups:
            short_slot = (step // 2 + index % 3) % count
            short.extend(slot == short_slot and self.focus != 'hard_key' for slot in range(count))
            referenced = (focal + 1) % count if view == 'value_swap' else focal
            weights.extend(1 + (slot == referenced) for slot in range(count))
        original = 81 if target_tokens is None else target_tokens
        requested_expansions = 2 if target_expanded is None else target_expanded
        absent_budget = sum(len(self.tokenizer.encode_user_text(_MISSING[lang])) + 1 for lang in LANGUAGES)
        preferred = tuple(1 if flag else self.rng.randrange(2, 7) for flag in short)
        widths, expansion_count = _budget_widths(tuple(weights), tuple(short), preferred, original - 12 - absent_budget,
                                                   requested_expansions)
        expanded_rows = set(self.rng.sample(range(12), expansion_count))
        answered, absent, cursor, row_number = [], {}, 0, 0
        for count, index, language, focal, view, similar in groups:
            opaque = (index // 2) % 2 == 1
            keys, missing = _keys(language, 'train', index, opaque, similar, self.rng, count, self.seed_index)
            order = list(range(count))
            self.rng.shuffle(order)
            style, question = self.rng.randrange(4), self.rng.randrange(4)
            group = f'697-train-{self.seed}-{language}-{index:06d}'
            group_widths = widths[cursor:cursor + count]
            cursor += count
            one_shot = None
            for _ in range(64):
                values = []
                for j, (key, width) in enumerate(zip(keys, group_widths, strict=True)):
                    if (j == 0 and index % 5 == 0 and width >= 3
                            and key in self.seen_keys and self.focus != 'hard_key'):
                        one_shot = self._synthetic(language, width, values)
                    value = one_shot if j == 0 and one_shot else self._value(language, width, values,
                                                                            composite=(index + j) % 3 == 0)
                    values.append(value)
                facts = tuple((keys[i], values[i]) for i in order)
                neighbor = (focal + 1) % count
                replacement = self._value(language, group_widths[neighbor], values)
                counterfactual = _transformed(facts, keys, focal, view, replacement)
                presented = _canonical_bindings((language, key, value) for key, value in (*facts, *counterfactual))
                if self.binding_ids.isdisjoint(presented):
                    self.binding_ids.update(presented)
                    break
                one_shot = None
            else:
                # Widen the key namespace when a reusable key has exhausted a short value bucket.
                keys = tuple(_identifier(980_000 + self.seed_index * 20_000 + index * 4 + i, (i + index) % 16)
                             for i in range(count))
                if similar:
                    keys = (keys[0], keys[0][:-1] + format((int(keys[0][-1], 16) + 1) % 16, 'X'), *keys[2:])
                opaque = True
                facts = tuple((keys[i], values[i]) for i in order)
                counterfactual = _transformed(facts, keys, focal, view, replacement)
                presented = _canonical_bindings((language, key, value) for key, value in (*facts, *counterfactual))
                if not self.binding_ids.isdisjoint(presented):
                    raise ValueError(f'Unable to isolate hard bindings at step {step}/{index}')
                self.binding_ids.update(presented)
                self.counts['fallback_key_groups'] += 1
            if one_shot:
                self.one_shot_values.add(one_shot)
            self.seen_keys.update(keys)
            self.contexts.update((language, tuple(sorted(context))) for context in (facts, counterfactual))
            for slot, key in enumerate(keys):
                answered.append(_case('train', group, language, opaque, facts, key, slot, 'base', style, question,
                                      expanded=row_number in expanded_rows))
                row_number += 1
                self.counts[f'base/{language}/{count}/{int(_near(*keys[:2]))}/{group_widths[slot]}'] += 1
                self.counts[f'position/{language}/{count}/{order.index(slot)}'] += 1
            answered.append(_case('train', group, language, opaque, counterfactual, keys[focal], focal, view, style,
                                  question, expanded=row_number in expanded_rows))
            row_number += 1
            absent.setdefault(language, _case('train', group, language, opaque, facts, missing, 0, 'absent', style, question))
        cases = (*answered, *absent.values())
        actual = sum(len(self.tokenizer.encode_user_text(case.answer)) + 1 for case in cases)
        self.counts.update({'requested_targets': original, 'supervised_targets': actual, 'groups': 3, 'expanded_rows': expansion_count,
                            'expanded_row_target': requested_expansions, 'budget_exact_steps': int(actual == original),
                            'abs_target_deviation': abs(actual - original)})
        self.step += 1
        return cases

    def coverage(self):
        return {'steps': self.step, **dict(self.counts), 'unique_concrete_bindings': len(self.binding_ids),
                'unique_contexts': len(self.contexts), 'unique_one_shot_values': len(self.one_shot_values)}


@lru_cache(maxsize=4)
def _training_reference(tokenizer, seeds):
    historical, originals, _, _, pins = _reference(tokenizer, seeds)
    from training.m696_data import build_cases as old_cases, build_extra_cases as old_extras

    archived = Inventory()
    for split in ('dev', 'holdout'):
        archived.update((*old_cases(split, tokenizer, seeds), *old_extras(split, tokenizer, seeds)))
    all_seen = defaultdict(set)
    by_stream = defaultdict(dict)
    hard, hard_pins = {}, {}
    for seed in seeds:
        original = TrainingStream(tokenizer, seed=seed)
        stream = HardGroundingStream(tokenizer, seed)
        inventory = hard[seed] = Inventory()
        original_counts, hard_counts = defaultdict(Counter), defaultdict(Counter)
        fingerprint = hashlib.sha256()
        for index in range(TRAINING_STEPS):
            old = original.packet(index)[1]
            budget = sum(len(tokenizer.encode_user_text(case.answer)) + 1 for case in old)
            new = stream.packet(index, target_tokens=budget, target_expanded=sum(case.view == 'expanded' for case in old))
            inventory.update(new)
            fingerprint.update(bytes.fromhex(suite_sha256(new)))
            for data, counts in ((old, original_counts), (new, hard_counts)):
                for case in data:
                    counts[case.language].update(value for _, value in case.facts)
        for lang in LANGUAGES:
            by_stream[f'original:{seed}'][lang] = original_counts[lang]
            by_stream[f'hard:{seed}'][lang] = hard_counts[lang]
            all_seen[lang].update(original_counts[lang])
            all_seen[lang].update(hard_counts[lang])
        hard_pins[seed] = {**stream.coverage(), 'train_sha256': fingerprint.hexdigest(), **inventory.counts()}
    return historical, archived, originals, hard, all_seen, by_stream, pins, hard_pins


def _pairs(values):
    return tuple(values) if len(values) >= 2 else ()


def _subset(similar, composite, novel):
    if novel and not composite:
        return 'combined' if similar else 'hard_value'
    return 'hard_key' if similar else 'control'


@lru_cache(maxsize=4)
def _evaluation(tokenizer, seeds):
    historical, archived, originals, hard, seen, frequencies, _, _ = _training_reference(tokenizer, seeds)
    inventories = (historical, archived, *originals.values(), *hard.values())
    reserved = _canonical_bindings(set().union(*(inventory.concrete_bindings for inventory in inventories)))
    prompts = set().union(*(inventory.prompts for inventory in inventories))
    contexts = set().union(*(inventory.contexts for inventory in inventories))
    opaque_ids = set().union(*(inventory.opaque_ids for inventory in inventories))
    training_keys = {(lang, key) for inventory in (*originals.values(), *hard.values())
                     for lang, key, _ in inventory.concrete_bindings}
    pool, held = _catalog(tokenizer)
    out = {}
    for split, size in EVAL_GROUPS.items():
        rng = random.Random(EVAL_SEEDS[split])
        available = {}
        for lang in LANGUAGES:
            safe = {_words(value) for value in seen[lang]}
            common = set.intersection(*(set(stream[lang]) for stream in frequencies.values()))
            for comp, novel in product((False, True), repeat=2):
                src = held[lang] if novel else pool[lang]
                bins = {}
                for (width, compound), values in src.items():
                    if comp != compound:
                        continue
                    values = [value for value in values if (_words(value) not in safe if novel else value in common)]
                    if novel:
                        fold = int(split == 'holdout')
                        values = [value for value in values if hashlib.sha256(value.encode()).digest()[0] % 2 == fold]
                    if _pairs(values):
                        bins[width] = tuple(values)
                if not bins:
                    raise ValueError(f'No truly {"novel" if novel else "familiar"} values for {split}/{lang}/{comp}')
                available[lang, comp, novel] = bins
        generated, meta = [], {}
        for index in range(size):
            lang = LANGUAGES[index % 2]
            similar, comp, novel, opaque = (bool(index // j % 2) for j in (2, 4, 8, 16))
            canonical_count = 2 + (index // 32 + index % 32) % 3
            diagnostic_subset = _subset(similar, comp, novel)
            critical = diagnostic_subset != 'control' or (lang == 'ru' and novel and not comp)
            bins = available[lang, comp, novel]
            possible = sorted(bins)
            width = possible[(index // 32 + (index // 16) % 2) % len(possible)]
            candidates = bins[width]
            aux_pool = [value for values in available[lang, not comp, True].values() for value in values]
            for attempt in range(512):
                # Shift evaluated opaque identities after a collision, without advancing either other split.
                slot = index + size * attempt if opaque else index + 2 * attempt
                keys, missing = _keys(lang, split, slot, opaque, similar, rng, 4)
                if (opaque and opaque_ids.intersection((*keys, missing))) or _near(*keys[:2]) != similar:
                    continue
                if any((lang, key) in training_keys for key in keys):
                    continue
                target = rng.sample(candidates, 2)
                extras = rng.sample([value for value in aux_pool if value not in target], 2)
                values = (*target, *extras)
                group = f'697-{split}-{lang}-{index:04d}'
                records = {}
                for count in (2, 3, 4):
                    order = list(range(count))
                    permutation = random.Random(EVAL_SEEDS[split] + 10_007 * index + count)
                    permutation.shuffle(order)
                    records[count] = tuple((keys[i], values[i]) for i in order)
                if split == 'holdout':
                    views = (2, 3, 4)
                elif canonical_count != 4 and critical:
                    views = (canonical_count, 4)
                else:
                    views = (canonical_count,)
                rows = [
                    _case(split, group, lang, opaque, records[count], keys[query], query,
                          'base' if count == 2 else f'{count}_verified', 0, 0)
                    for count in views for query in (0, 1)
                ]
                rows.append(_case(split, group, lang, opaque, records[canonical_count], missing, 0, 'absent', 0, 0))
                bindings = _canonical_bindings((lang, key, value) for key, value in records[4])
                identities = {(lang, tuple(sorted(row.facts))) for row in rows}
                if reserved & bindings or prompts.intersection(row.prompt for row in rows) or contexts & identities:
                    continue
                reserved.update(bindings)
                prompts.update(row.prompt for row in rows)
                contexts.update(identities)
                if opaque:
                    opaque_ids.update((*keys, missing))
                generated.extend(rows)
                meta[group] = {'language': lang, 'key_kind': 'opaque_identifier' if opaque else 'shared_name',
                               'key_novel': True, 'value_novel': novel, 'similar_keys': similar, 'composite_values': comp,
                               'condition': 'novel_key_value' if novel else 'novel_key',
                               'diagnostic_subset': diagnostic_subset, 'value_width': width,
                               'target_value_widths': (width, width), 'bpe_bin': 'one' if width == 1 else 'multi',
                               'canonical_records': canonical_count, 'facts': records[canonical_count],
                               'value_frequencies': {name: tuple(by_lang[lang][value] for value in target)
                                                     for name, by_lang in frequencies.items()}}
                break
            else:
                raise ValueError(f'Could not isolate evaluation facts for {split}/{index}/{width}')
        out[split] = tuple(generated), meta
    return out


def build_panel(split, tokenizer, seeds=TRAINING_SEEDS):
    return _evaluation(tokenizer, tuple(seeds))[split]


def build_cases(split, tokenizer, seeds=TRAINING_SEEDS):
    return tuple(case for case in build_panel(split, tokenizer, seeds)[0] if case.view in ('base', 'absent'))


def build_extra_cases(split, tokenizer, seeds=TRAINING_SEEDS):
    return tuple(case for case in build_panel(split, tokenizer, seeds)[0] if case.view not in ('base', 'absent'))


def evaluation_metadata(split, tokenizer, seeds=TRAINING_SEEDS):
    return build_panel(split, tokenizer, seeds)[1]


def audit(tokenizer, seeds=TRAINING_SEEDS):
    seeds = tuple(seeds)
    historical, archive, originals, hard, _, _, original_pins, hard_pins = _training_reference(tokenizer, seeds)
    summary, inventory = {}, {}
    for split, size in EVAL_GROUPS.items():
        cases, metadata = build_panel(split, tokenizer, seeds)
        inventory[split] = data = Inventory()
        data.update(cases)
        comparisons = {'historical': historical, 'm696_panels': archive,
                       **{f'original_{seed}': value for seed, value in originals.items()},
                       **{f'hard_{seed}': value for seed, value in hard.items()}}
        overlap = {}
        for name, other in comparisons.items():
            overlap[name] = {**data.overlap(other), 'canonical_bindings': len(
                _canonical_bindings(data.concrete_bindings) & _canonical_bindings(other.concrete_bindings))}
        lengths = [encode_document(tokenizer, case.messages)['prompt_tokens'] for case in cases]
        strata = Counter('/'.join(str(item[key]) for key in (
            'language', 'similar_keys', 'composite_values', 'value_novel', 'key_kind')) for item in metadata.values())
        if len(set(strata.values())) != 1 or max(lengths) + MAX_NEW_TOKENS > 256:
            raise ValueError(f'Unexpected balance or tokenizer geometry in {split}')
        if len(metadata) != size or any(value for counts in overlap.values() for value in counts.values()):
            raise ValueError(f'Leakage or incomplete groups in {split}')
        widths = Counter(f'{item["language"]}/{item["value_novel"]}/{item["composite_values"]}/{item["value_width"]}'
                         for item in metadata.values())
        summary[split] = {'groups': size, 'rows': len(cases), 'sha256': suite_sha256(cases), 'subgroups': dict(strata),
                          'max_prompt_tokens': max(lengths), 'overlap': overlap, 'bpe_width_counts': dict(widths),
                          'canonical_count': dict(Counter(item['canonical_records'] for item in metadata.values())),
                          'diagnostic_subsets': dict(Counter(item['diagnostic_subset'] for item in metadata.values())),
                          'views': dict(Counter(case.view for case in cases))}
    cross = inventory['dev'].overlap(inventory['holdout'])
    cross['canonical_bindings'] = len(_canonical_bindings(inventory['dev'].concrete_bindings)
                                      & _canonical_bindings(inventory['holdout'].concrete_bindings))
    if any(cross.values()):
        raise ValueError('Evaluation folds overlap')
    return {**summary, 'dev_holdout_overlap': cross, 'original_streams': original_pins, 'hard_streams': hard_pins,
            'clarification': 'Novel means absent from both 1024-update synthetic grounding streams for every seed. '
                             'Familiar target values occur in both streams in every seed. Measured BPE width '
                             'is balanced within eligible strata because composite and familiar cannot span all bins.'}
