"""Deterministic matched pools for the M6.9.4 diversity experiment."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import product
import random

from training.m691_data import BindingCase, MODIFIERS, NAMES, _binding_set, _opaque_set
from training.m693_data import WORDS
from training.m69_grounding import (
    _ARCHIVE_TEXT, _DIRECT_RULE, _EXPANDED_END, _EXPANDED_RULE, _HEADINGS,
    _MISSING, _MISSING_RULE, _QUESTIONS, _STYLES, suite_sha256,
)

DEFAULT_EVAL_SEED = 694051
DEFAULT_TRAIN_SEED = 69411
FIXED_GROUPS = 256
GROUPS_PER_STEP = 3
EVAL_GROUPS = {'dev': 64, 'holdout': 128}
MAX_NEW_TOKENS = 24
LANGUAGES = ('ru', 'en')
CONDITIONS = ('novel_key', 'novel_value', 'novel_binding', 'familiar_rebinding')
VARIANTS = ('value_swap', 'reordered', 'neighbor_mutation', 'distractor', 'expanded')
EXTRA_MODIFIERS = {
    'ru': ('яркий', 'сухой', 'узкий', 'золотой', 'лёгкий', 'равнинный', 'летний', 'лесной', 'утренний',
           'главный', 'нижний', 'глухой', 'круглый', 'редкий', 'тонкий', 'длинный', 'морской', 'ручной'),
    'en': ('bright', 'dry', 'narrow', 'golden', 'light', 'flat', 'summer', 'forest', 'morning', 'main',
           'lower', 'silent', 'round', 'rare', 'thin', 'long', 'marine', 'wooden'),
}


@dataclass(frozen=True)
class Shape:
    language: str
    opaque: bool
    records: int
    width: tuple[int, int]
    order: tuple[int, ...]
    style: int
    question: int
    focal: int


@dataclass(frozen=True)
class Block:
    split: str
    group_id: str
    shape: Shape
    keys: tuple[str, ...]
    values: tuple[str, ...]
    absent: tuple[str, str]
    decoy: str
    mutation: str
    condition: str = 'train'

    @property
    def facts(self):
        return tuple((self.keys[index], self.values[index]) for index in self.shape.order)

    @property
    def language(self):
        return self.shape.language

    @property
    def key_kind(self):
        return 'opaque_identifier' if self.shape.opaque else 'shared_name'


def _identifier(slot, seed):
    # Odd multiplier is bijective over the 24-bit space. Nonoverlapping source
    # slots make train/dev/holdout identifiers disjoint without a visible split.
    return f'Z-{(0x95A2F7 * slot + (seed * 0x165C71)) % (1 << 24):06X}'


def _value_fold(value):
    return hashlib.sha256(value.encode()).digest()[0] % 16


@lru_cache(maxsize=4)
def _pools(tokenizer):
    pools = {}
    for language in LANGUAGES:
        vocabulary = dict.fromkeys((*WORDS[language], *(' '.join(words) for words in product(
            (*MODIFIERS[language], *EXTRA_MODIFIERS[language]), WORDS[language]))))
        widths = defaultdict(list)
        for value in vocabulary:
            ids = tokenizer.encode_user_text(value)
            expanded = tokenizer.encode_user_text(value + _EXPANDED_END[language])
            if ids and expanded[:len(ids)] == ids and 1 <= len(ids) <= 6:
                widths[len(ids), len(expanded)].append(value)
        # Use one shared suffix-compatible signature at each value length.
        signatures = sorted(max((key for key in widths if key[0] == n), key=lambda key: len(widths[key]))
                            for n in range(1, 7) if any(key[0] == n for key in widths))
        pools[language] = {}
        for width in signatures:
            full = tuple(widths[width])
            train = tuple(value for value in full if _value_fold(value) >= 2)
            dev = tuple(value for value in full if _value_fold(value) == 0)
            holdout = tuple(value for value in full if _value_fold(value) == 1)
            if min(len(train), len(dev), len(holdout)) >= 6:
                pools[language][width] = {'train': train, 'dev': dev, 'holdout': holdout}
        if len(pools[language]) < 3:
            raise ValueError(f'Insufficient response widths for {language}')
    return pools


def _distinct_words(first, second):
    return not set(first.casefold().split()) & set(second.casefold().split())


def _value_pair(rng, pool):
    for _ in range(64):
        first, second = rng.sample(pool, 2)
        if _distinct_words(first, second):
            return first, second
    raise ValueError('Unable to choose distinguishable values')


@lru_cache(maxsize=16)
def _familiar_values(tokenizer, language):
    pools = _pools(tokenizer)[language]
    rng = random.Random(1194 + LANGUAGES.index(language))
    output = {}
    for width, choices in pools.items():
        candidates = list(choices['train'])
        result = []
        for _ in range(4):
            pair = _value_pair(rng, candidates)
            result.append(pair)
            for value in pair:
                candidates.remove(value)
        output[width] = tuple(result)
    return output


def _render(block, facts, category, view, slot, *, archive=False, expanded=False, missing=None):
    language = block.language
    query = block.keys[slot] if missing is None else block.absent[missing]
    records = [_HEADINGS[language], *(_STYLES[language][block.shape.style].format(key=k, value=v) for k, v in facts)]
    archive_key = block.keys[block.shape.focal] if archive else None
    if archive:
        records.insert(0, _ARCHIVE_TEXT[language].format(key=archive_key, value=block.decoy))
    context = '\n'.join(records)
    records.extend((_QUESTIONS[language][block.shape.question].format(key=query),
                    (_EXPANDED_RULE if expanded else _DIRECT_RULE)[language], _MISSING_RULE[language]))
    position = next((i for i, (key, _) in enumerate(facts) if key == query), None)
    answer = _MISSING[language] if position is None else facts[position][1]
    if expanded and position is not None:
        answer += _EXPANDED_END[language]
    return BindingCase(f'{block.group_id}-{view}-{slot}', block.group_id, block.split, language, category,
                       block.key_kind, query, facts, block.decoy if archive else None, '\n'.join(records),
                       answer, view, slot, position, block.shape.focal, context, archive_key)


def _base_rows(block):
    return tuple(_render(block, block.facts, category, 'base', slot)
                 for slot, category in enumerate(('retrieval', 'key_swap')))


def _swapped(block):
    replacements = dict(zip(block.keys[:2], block.values[:2][::-1], strict=True))
    return tuple((key, replacements.get(key, value)) for key, value in block.facts)


def _mutated(block, slot, *, evaluation=False):
    target = block.keys[slot]
    # Two-record evaluation mutates exactly the other queried key. Larger
    # training contexts mutate a third key for both independently asked targets.
    if evaluation:
        change = block.keys[1 - slot]
        assert change != target
    else:
        change = block.keys[2] if len(block.keys) > 2 else block.keys[1 - block.shape.focal]
    return tuple((key, block.mutation if key == change else value) for key, value in block.facts)


def _view_rows(block, view, *, evaluation=False):
    slots = (block.shape.focal,) if view == 'neighbor_mutation' and evaluation else (0, 1)
    facts = {'value_swap': _swapped(block), 'reordered': block.facts[::-1]}.get(view, block.facts)
    return tuple(_render(block, _mutated(block, slot, evaluation=evaluation) if view == 'neighbor_mutation' else facts,
                         view, view, slot, archive=view == 'distractor', expanded=view == 'expanded') for slot in slots)


def _evaluation_rows(block):
    return (*_base_rows(block), *(_ for view in VARIANTS for _ in _view_rows(block, view, evaluation=True)),
            _render(block, block.facts, 'absent', 'absent', block.shape.focal, missing=0))


def _possible_bindings(block, *, evaluation=False):
    records = {*block.facts, *_swapped(block), (block.keys[block.shape.focal], block.decoy)}
    for slot in (0, 1):
        records.update(_mutated(block, slot, evaluation=evaluation))
    return {(block.language, key, value) for key, value in records}


def _identity(block):
    return block.language, tuple(sorted(block.facts))


@lru_cache(maxsize=8)
def _evaluation_blocks(tokenizer, seed):
    accumulated_bindings, groups = set(), set()
    result = {}
    for split_i, (split, count) in enumerate(EVAL_GROUPS.items()):
        rng = random.Random(seed + 293 * split_i)
        blocks = []
        for index in range(count):
            language = LANGUAGES[index % 2]
            local = index // 2
            opaque = local % 2 == 1
            condition = 'novel_key' if opaque else CONDITIONS[(local // 2) % len(CONDITIONS)]
            widths = tuple(_pools(tokenizer)[language])
            width = widths[(local // 8 + local % 2) % len(widths)]
            available = _pools(tokenizer)[language][width]
            common_values = tuple(value for pair in _familiar_values(tokenizer, language)[width] for value in pair)
            known_key = not opaque and condition != 'novel_key'
            key_source = NAMES[language][:20] if known_key else NAMES[language][42:]
            id_base = 8192 + split_i * 4096 + index * 8
            ids = tuple(_identifier(id_base + i, seed) for i in range(8))
            shape = Shape(language, opaque, 2, width, (0, 1) if (local // 2) % 2 == 0 else (1, 0),
                          rng.randrange(4), rng.randrange(4), (local // 4) % 2)
            for _ in range(2048):
                keys = ids[:2] if opaque else tuple(rng.sample(key_source, 2))
                value_source = available[split] if condition == 'novel_value' else common_values
                values = _value_pair(rng, value_source)
                aux = _aux_values(rng, available[split], values, 4)
                missing = ids[2:4] if opaque else tuple(rng.sample([n for n in NAMES[language][42:] if n not in keys], 2))
                block = Block(split, f'694-{split}-{language}-{index:04d}', shape, keys, values, missing,
                              aux[0], aux[1], condition)
                bindings = _evaluation_bindings(block, ids[4:6], aux[2:])
                if _identity(block) not in groups and not accumulated_bindings & bindings:
                    groups.add(_identity(block))
                    accumulated_bindings.update(bindings)
                    blocks.append((block, ids[4:6], aux[2:]))
                    break
            else:
                raise ValueError(f'Unable to isolate {split} evaluation binding {index}')
        result[split] = tuple(blocks)
    return result


def _aux_values(rng, pool, values, count):
    available = [v for v in pool if v not in values]
    return tuple(rng.sample(available, count))


def _extra_keys(block, ids):
    if block.shape.opaque:
        return ids
    return tuple(key for key in NAMES[block.language][42:] if key not in (*block.keys, *block.absent))[:2]


def _evaluation_bindings(block, ids, values):
    return _possible_bindings(block, evaluation=True) | {(block.language, key, value)
                                       for key, value in zip(_extra_keys(block, ids), values, strict=True)}


def build_cases(split, tokenizer, seed=DEFAULT_EVAL_SEED):
    return tuple(case for block, _, _ in _evaluation_blocks(tokenizer, seed)[split] for case in _evaluation_rows(block))


def build_extra_cases(split, tokenizer, seed=DEFAULT_EVAL_SEED):
    cases = []
    for block, ids, values in _evaluation_blocks(tokenizer, seed)[split]:
        extra = tuple(zip(_extra_keys(block, ids), values, strict=True))
        for count in (3, 4):
            facts = (*block.facts, *extra[:count - 2])
            rotate = block.shape.focal % count
            facts = facts[rotate:] + facts[:rotate]
            cases.extend(_render(block, facts, 'distractor', f'{count}_verified', slot) for slot in (0, 1))
    return tuple(cases)


def evaluation_metadata(split, tokenizer, seed=DEFAULT_EVAL_SEED):
    return {block.group_id: {'condition': block.condition, 'language': block.language, 'key_kind': block.key_kind,
                             'key_novel': block.condition == 'novel_key', 'value_novel': block.condition == 'novel_value',
                             'facts': block.facts, 'value_width': block.shape.width[0]}
            for block, _, _ in _evaluation_blocks(tokenizer, seed)[split]}


def _shape(tokenizer, index, rng):
    language = LANGUAGES[index % 2]
    opaque = index % 4 >= 2
    count = 2 + index % GROUPS_PER_STEP
    widths = tuple(_pools(tokenizer)[language])
    occurrence = index // 4
    width = widths[occurrence % len(widths)]
    cycle = index // 12
    first_position = (cycle + index % 4) % count
    offset = 1 + (cycle // count) % (count - 1)
    second_position = (first_position + offset) % count
    order = [None] * count
    order[first_position], order[second_position] = 0, 1
    remainder = iter(range(2, count))
    order = tuple(next(remainder) if index is None else index for index in order)
    return Shape(language, opaque, count, width, order, rng.randrange(4), rng.randrange(4), (index // 4) % 2)


def _train_block(tokenizer, split, index, shape, rng, evaluation_seed, occupied):
    language = shape.language
    group_id = f'694-{split}-{language}-{index:06d}'
    pool = _pools(tokenizer)[language][shape.width]['train']
    occurrence = index // 4
    width_count = len(_pools(tokenizer)[language])
    forced_values = None
    if shape.opaque and occurrence < 4 * width_count:
        forced_values = _familiar_values(tokenizer, language)[shape.width][occurrence // width_count]
    anchored_names = None
    if not shape.opaque and occurrence < 10:
        anchored_names = NAMES[language][2 * occurrence:2 * occurrence + 2]
    # Let the same opaque identity occur in unrelated contexts while isolating
    # its source slot from testing IDs before formatting.
    key_pool = (tuple(_identifier((LANGUAGES.index(language) << 10) + i, evaluation_seed) for i in range(256))
                if shape.opaque else NAMES[language][:42])
    for _ in range(2048):
        if anchored_names is None:
            keys = tuple(rng.sample(key_pool, shape.records))
        else:
            others = [key for key in key_pool if key not in anchored_names]
            keys = (*anchored_names, *rng.sample(others, shape.records - 2))
        pair = forced_values if forced_values else _value_pair(rng, pool)
        if rng.randrange(2):
            pair = pair[::-1]
        others = _aux_values(rng, pool, pair, shape.records)
        values = (*pair, *others[:-2])
        missing = tuple(rng.sample([key for key in key_pool if key not in keys], 2))
        block = Block(split, group_id, shape, keys, values, missing, others[-2], others[-1])
        concrete = _possible_bindings(block)
        if occupied.isdisjoint(concrete):
            occupied.update(concrete)
            return block
    raise ValueError(f'Unable to sample a new complete binding for {group_id}')


def _packet_rows(blocks, step):
    rows = []
    for slot, block in enumerate(blocks):
        rows.extend(_base_rows(block))
        rows.extend(_view_rows(block, VARIANTS[(slot + 3 * step) % len(VARIANTS)]))
    block = blocks[step % GROUPS_PER_STEP]
    rows.extend(_render(block, block.facts, 'absent', 'absent', slot, missing=slot) for slot in (0, 1))
    return tuple(rows)


class TrainingStream:
    """Produce one fixed and one fresh packet at each sequential optimizer step."""

    def __init__(self, tokenizer, seed=DEFAULT_TRAIN_SEED, evaluation_seed=DEFAULT_EVAL_SEED):
        self.tokenizer = tokenizer
        self.evaluation_seed = evaluation_seed
        self.step = 0
        self.fixed_exposures = Counter()
        self.fresh_exposures = Counter()
        self.fixed_shape_counts = Counter()
        self.fresh_shape_counts = Counter()
        self.target_counts = [0, 0]
        self.fresh_rng = random.Random(seed + 100_694)
        fixed_rng = random.Random(seed)
        frozen = _evaluation_blocks(tokenizer, evaluation_seed)
        evaluation_bindings = set().union(*(_evaluation_bindings(block, keys, values)
                                           for blocks in frozen.values() for block, keys, values in blocks))
        self._fixed_occupied = set(evaluation_bindings)
        self._fresh_occupied = set(evaluation_bindings)
        self.fixed = tuple(_train_block(tokenizer, 'fixed', i, _shape(tokenizer, i, fixed_rng), fixed_rng,
                                        evaluation_seed, self._fixed_occupied) for i in range(FIXED_GROUPS))
        self._evaluation_binding_count = len(evaluation_bindings)
        self.fixed_ids = {block.group_id for block in self.fixed}

    def packet(self, step):
        if type(step) is not int or step != self.step:
            raise ValueError('Request successive 0-indexed training packets')
        start = step * GROUPS_PER_STEP
        fixed_blocks = tuple(self.fixed[(start + offset) % FIXED_GROUPS] for offset in range(GROUPS_PER_STEP))
        fresh_blocks = tuple(_train_block(self.tokenizer, 'stream', start + i, block.shape, self.fresh_rng,
                                          self.evaluation_seed, self._fresh_occupied)
                             for i, block in enumerate(fixed_blocks))
        packets = _packet_rows(fixed_blocks, step), _packet_rows(fresh_blocks, step)
        widths = [tuple(len(self.tokenizer.encode_user_text(row.answer)) + 1 for row in packet) for packet in packets]
        if widths[0] != widths[1] or len(widths[0]) != 14:
            raise ValueError(f'Grounding target budget differs between arms at step {step}')
        self.step += 1
        self.fixed_exposures.update(block.group_id for block in fixed_blocks)
        self.fresh_exposures.update(block.group_id for block in fresh_blocks)
        self.fixed_shape_counts.update((len(block.keys), block.language, block.key_kind) for block in fixed_blocks)
        self.fresh_shape_counts.update((len(block.keys), block.language, block.key_kind) for block in fresh_blocks)
        for arm, budget in enumerate(widths):
            self.target_counts[arm] += sum(budget)
        return packets

    def coverage(self):
        return {
            'steps': self.step,
            'fixed_catalog_groups': len(self.fixed),
            'A': {'groups': len(self.fixed_exposures), 'presentations': sum(self.fixed_exposures.values()),
                  'presentation_histogram': dict(Counter(self.fixed_exposures.values())),
                  'supervised_targets': self.target_counts[0],
                  'reserved_concrete_bindings_in_catalog': len(self._fixed_occupied) - self._evaluation_binding_count,
                  'shapes': {f'{n}/{lang}/{kind}': count for (n, lang, kind), count in self.fixed_shape_counts.items()}},
            'B': {'groups': len(self.fresh_exposures), 'presentations': sum(self.fresh_exposures.values()),
                  'presentation_histogram': dict(Counter(self.fresh_exposures.values())),
                  'supervised_targets': self.target_counts[1],
                  'reserved_concrete_bindings_in_stream': len(self._fresh_occupied) - self._evaluation_binding_count,
                  'shapes': {f'{n}/{lang}/{kind}': count for (n, lang, kind), count in self.fresh_shape_counts.items()}},
        }


def audit_splits(tokenizer, seed=DEFAULT_TRAIN_SEED, evaluation_seed=DEFAULT_EVAL_SEED, steps=256):
    from training.m68_data import encode_document

    training = TrainingStream(tokenizer, seed, evaluation_seed)
    corpora = {split: (*build_cases(split, tokenizer, evaluation_seed), *build_extra_cases(split, tokenizer, evaluation_seed))
               for split in EVAL_GROUPS}
    held_bindings = {split: _binding_set(rows) for split, rows in corpora.items()}
    held_identifiers = {split: _opaque_set(rows) for split, rows in corpora.items()}
    held_groups = {split: {row.group_id for row in rows} for split, rows in corpora.items()}
    held_prompts = {split: {row.prompt for row in rows} for split, rows in corpora.items()}
    if held_bindings['dev'] & held_bindings['holdout'] or held_identifiers['dev'] & held_identifiers['holdout']:
        raise ValueError('Evaluation splits share concrete bindings or identifiers')
    if held_groups['dev'] & held_groups['holdout'] or held_prompts['dev'] & held_prompts['holdout']:
        raise ValueError('Evaluation splits share groups or prompts')
    held_bindings = set.union(*held_bindings.values())
    held_identifiers = set.union(*held_identifiers.values())
    held_groups = set.union(*held_groups.values())
    held_prompts = set.union(*held_prompts.values())
    hashed = [hashlib.sha256(), hashlib.sha256()]
    positions = [Counter(), Counter()]
    nonpadding = [0, 0]
    target_values = [defaultdict(set), defaultdict(set)]
    target_keys = [defaultdict(set), defaultdict(set)]
    concrete_mappings = [set(), set()]
    max_inputs = [0, 0]
    for step in range(steps):
        for arm, packet in enumerate(training.packet(step)):
            if (_binding_set(packet) & held_bindings or _opaque_set(packet) & held_identifiers
                    or any(row.group_id in held_groups or row.prompt in held_prompts for row in packet)):
                raise ValueError(f'Train {arm} overlaps held units at step {step}')
            hashed[arm].update(suite_sha256(packet).encode())
            concrete_mappings[arm].update(_binding_set(packet))
            for case in packet:
                doc = encode_document(tokenizer, case.messages)
                n = len(doc['input_ids'])
                nonpadding[arm] += n
                max_inputs[arm] = max(max_inputs[arm], n)
                if case.value is not None:
                    target_values[arm][case.language].add(case.value)
                    target_keys[arm][case.language].add(case.query_key)
                if case.view == 'base':
                    positions[arm][f'{len(case.facts)}/{case.position}'] += 1
    if steps >= 32:
        for arm in range(2):
            for split in EVAL_GROUPS:
                for spec in evaluation_metadata(split, tokenizer, evaluation_seed).values():
                    language = spec['language']
                    for key, value in spec['facts']:
                        if (key not in target_keys[arm][language]) != spec['key_novel']:
                            raise ValueError(f'Misclassified {split} key novelty {key} for arm {arm}')
                        if (value not in target_values[arm][language]) != spec['value_novel']:
                            raise ValueError(f'Misclassified {split} value novelty {value} for arm {arm}')
    for split, rows in corpora.items():
        if max(encode_document(tokenizer, row.messages)['prompt_tokens'] + MAX_NEW_TOKENS for row in rows) > 256:
            raise ValueError(f'Maximum decode length exceeds geometry for {split}')
    if max(max_inputs) > 256:
        raise ValueError('Maximum training input exceeds geometry')
    return {**training.coverage(), 'seed': seed, 'evaluation_seed': evaluation_seed,
            'stream_sha256': {name: hashed[i].hexdigest() for i, name in enumerate(('A', 'B'))},
            'train_observed_concrete_bindings': dict(zip(('A', 'B'), map(len, concrete_mappings), strict=True)),
            'train_nonpadding_input_tokens': dict(zip(('A', 'B'), nonpadding, strict=True)),
            'train_max_input_tokens': dict(zip(('A', 'B'), max_inputs, strict=True)),
            'base_position_counts': dict(zip(('A', 'B'), map(dict, positions), strict=True)),
            'eval': {split: {'groups': EVAL_GROUPS[split],
                             'base_suite_sha256': suite_sha256(build_cases(split, tokenizer, evaluation_seed)),
                             'extra_suite_sha256': suite_sha256(build_extra_cases(split, tokenizer, evaluation_seed)),
                             'conditions': dict(Counter(item['condition'] for item in
                                                        evaluation_metadata(split, tokenizer, evaluation_seed).values()))}
                     for split in EVAL_GROUPS},
            'dev_holdout_overlap': {'groups': 0, 'prompts': 0, 'concrete_bindings': 0, 'opaque_ids': 0},
            'training_evaluation_overlap': {'groups': 0, 'prompts': 0, 'concrete_bindings': 0, 'opaque_ids': 0}}
