"""Independent M6.9.6 grounding and matched, synthetic canary exposure data."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import math
import random
from statistics import NormalDist

from training.m691_data import NAMES
from training.m693_data import WORDS
from training.m694_data import (
    CONDITIONS,
    DEFAULT_EVAL_SEED,
    LANGUAGES,
    MAX_NEW_TOKENS,
    Block,
    Shape,
    TrainingStream,
    _evaluation_bindings,
    _evaluation_rows,
    _extra_keys,
    _identifier,
    _pools,
    _render,
    _swapped,
    _value_pair,
)
from training.m695_grounding import Inventory, _historical_cases
from training.m69_grounding import _EXPANDED_END, _words, suite_sha256

TRAINING_SEEDS = (69411, 69423, 69637)
TRAINING_STEPS = 1024
NOVELTY_PREFIX = 128
EVAL_GROUPS = {'dev': 64, 'holdout': 256}
EVAL_SEEDS = {'dev': 696043, 'holdout': 696097}
CANARY_SEED = 69653
CANARY_FAMILIES = 16
CANARY_UPDATES = 128
CANARY_ARMS = ('exposed', 'control')

_SIMILAR_NAMES = {
    'ru': (('Лариса', 'Ларина'), ('Марта', 'Марфа'), ('Марина', 'Мариса'), ('Селена', 'Селина'),
           ('Нелли', 'Нелла'), ('Элина', 'Эллина'), ('Лейла', 'Лайла'), ('Аделина', 'Аделена'),
           ('Дариан', 'Дарион'), ('Владислав', 'Владослав'), ('Виталия', 'Виталий'), ('Карина', 'Кариса')),
    'en': (('Clare', 'Claire'), ('Alyssa', 'Alissa'), ('Katelyn', 'Katelin'), ('Hanna', 'Hannah'),
           ('Lillian', 'Lilian'), ('Lesly', 'Lesley'), ('Marius', 'Maris'), ('Aline', 'Alina'),
           ('Nadia', 'Nadja'), ('Marin', 'Maren'), ('Darrin', 'Darren'), ('Tess', 'Tessa')),
}


def _near(left, right):
    """Exactly one insertion, deletion or replacement in a comparison pair."""
    if len(left) == len(right):
        return sum(a != b for a, b in zip(left, right, strict=True)) == 1
    short, long = sorted((left, right), key=len)
    return len(long) == len(short) + 1 and any(long[:i] + long[i + 1:] == short for i in range(len(long)))


def _canonical_bindings(items):
    return {(language, _words(key), _words(value)) for language, key, value in items}


@lru_cache(maxsize=4)
def _reference(tokenizer, seeds):
    from training import m695_grounding

    historical = Inventory()
    historical.update(_historical_cases(tokenizer))
    for split in ('dev', 'holdout'):
        historical.update(m695_grounding.build_cases(split, tokenizer))
        historical.update(m695_grounding.build_extra_cases(split, tokenizer))
    inventories, common_prefixes, all_seen_values, pins = {}, {}, defaultdict(set), {}
    for seed in seeds:
        stream = TrainingStream(tokenizer, seed=seed, evaluation_seed=DEFAULT_EVAL_SEED)
        inventory = inventories[seed] = Inventory()
        prefix = common_prefixes[seed] = defaultdict(lambda: (set(), set()))
        signature = hashlib.sha256()
        for step in range(TRAINING_STEPS):
            fixed, fresh = stream.packet(step)
            historical.update(fixed)
            inventory.update(fresh)
            signature.update(suite_sha256(fresh).encode())
            for row in fresh:
                if row.value is None:
                    continue
                all_seen_values[row.language].add(row.value)
                if step < NOVELTY_PREFIX:
                    keys, values = prefix[row.language]
                    keys.add(row.query_key)
                    values.add(row.value)
        pins[seed] = {'steps': TRAINING_STEPS, 'fresh_stream_sha256': signature.hexdigest(), **inventory.counts()}
    return historical, inventories, common_prefixes, all_seen_values, pins


def _extras(block, ids, values, index):
    extra = tuple(zip(_extra_keys(block, ids), values, strict=True))
    for count in (3, 4):
        facts = (*block.facts, *extra[:count - 2])
        rotate = (index // 4 + block.shape.focal) % count
        facts = facts[rotate:] + facts[:rotate]
        yield from (_render(block, facts, 'distractor', f'{count}_verified', slot) for slot in (0, 1))


@dataclass(frozen=True)
class EvaluationGroup:
    block: Block
    ordinary: tuple
    extra: tuple
    similar_keys: bool
    composite_values: bool
    key_novel: bool
    value_novel: bool


def _evaluation_ids(rng, offset, similar, unavailable):
    ids = tuple(_identifier(offset + i, DEFAULT_EVAL_SEED) for i in range(6))
    if similar:
        index = rng.randrange(2, len(ids[0]))
        base = ids[0]
        other = rng.choice(tuple(char for char in '0123456789ABCDEF' if char != base[index]))
        ids = (base, base[:index] + other + base[index + 1:], *ids[2:])
    if len(set(ids)) != len(ids) or unavailable.intersection(ids):
        return None
    return ids


def _simple_values(tokenizer, language, split, seen):
    eligible = defaultdict(list)
    fold = tuple(EVAL_GROUPS).index(split)
    for value in WORDS[language]:
        if ' ' in value or value in seen or hashlib.sha256(value.encode()).digest()[1] % 2 != fold:
            continue
        plain = tokenizer.encode_user_text(value)
        expanded = tokenizer.encode_user_text(value + _EXPANDED_END[language])
        if plain and expanded[:len(plain)] == plain:
            eligible[len(plain), len(expanded)].append(value)
    return {length: names for length, names in eligible.items() if len(names) >= 3}


@lru_cache(maxsize=4)
def _evaluation_groups(tokenizer, seeds):
    historical, streams, prefixes, all_seen_values, _ = _reference(tokenizer, seeds)
    reserved = (historical, *streams.values())
    bindings = _canonical_bindings(set.union(*(group.concrete_bindings for group in reserved)))
    held_ids = set.union(*(group.opaque_ids for group in reserved))
    prompts = set.union(*(group.prompts for group in reserved))
    contexts = set.union(*(group.contexts for group in reserved))
    known = {language: [set.intersection(*(prefixes[seed][language][i] for seed in seeds)) for i in (0, 1)]
             for language in LANGUAGES}
    result = {}
    for split_index, (split, group_count) in enumerate(EVAL_GROUPS.items()):
        rng = random.Random(EVAL_SEEDS[split])
        chosen = []
        for index in range(group_count):
            language = LANGUAGES[index % 2]
            opaque, similar, composite = (bool(index // factor % 2) for factor in (2, 4, 8))
            scenario = index // 16 % len(CONDITIONS)
            condition = (('novel_key_value' if scenario % 2 else 'novel_key')
                         if opaque or similar else CONDITIONS[scenario])
            key_novel = condition in ('novel_key', 'novel_key_value')
            if not composite:
                condition = 'novel_key_value' if key_novel else 'novel_value'
            value_novel = condition in ('novel_value', 'novel_key_value')
            known_keys, known_values = known[language]
            novel_names = tuple(name for name in NAMES[language][42:]
                                if all(name not in prefixes[seed][language][0] for seed in seeds))
            familiar_names = tuple(name for name in NAMES[language][:42] if name in known_keys)
            pools = _pools(tokenizer)[language]
            if composite:
                eligible = {}
                for width, pool in pools.items():
                    source = pool[split] if value_novel else pool['train']
                    available = tuple(value for value in source if ' ' in value and (
                        value not in all_seen_values[language] if value_novel else value in known_values))
                    if len(available) >= 3:
                        eligible[width] = available
            else:
                eligible = _simple_values(tokenizer, language, split, all_seen_values[language])
            if not eligible:
                raise ValueError(f'No matching value lengths for {split}/{index}')
            for attempt in range(2048):
                offset = 140_000 + split_index * 1_000_000 + index * 2048 * 8 + attempt * 8
                ids = _evaluation_ids(rng, offset, similar and opaque, held_ids)
                if ids is None:
                    continue
                if opaque:
                    keys = ids[:2]
                    if _near(*keys) != similar:
                        continue
                elif similar:
                    keys = rng.choice(_SIMILAR_NAMES[language])
                    if not _near(*keys) or any(key in prefixes[seed][language][0] for seed in seeds for key in keys):
                        continue
                else:
                    keys = tuple(rng.sample(novel_names if key_novel else familiar_names, 2))
                    if _near(*keys):
                        continue
                if rng.randrange(2):
                    keys = keys[::-1]
                width = rng.choice(tuple(eligible))
                try:
                    target = _value_pair(rng, eligible[width])
                except ValueError:
                    continue
                available_aux = pools[width][split] if width in pools else pools[min(pools)][split]
                auxiliary = [v for v in available_aux if v not in target]
                if len(auxiliary) < 4:
                    continue
                archive, mutation, *other = rng.sample(auxiliary, 4)
                missing = ids[2:4] if opaque else tuple(rng.sample([key for key in novel_names if key not in keys], 2))
                shape = Shape(language, opaque, 2, width, (0, 1) if (index // 16) % 2 else (1, 0),
                              rng.randrange(4), rng.randrange(4), (index // 32) % 2)
                block = Block(split, f'696-{split}-{language}-{index:04d}', shape, keys, target,
                              missing, archive, mutation, condition)
                concrete = _canonical_bindings(_evaluation_bindings(block, ids[4:6], other))
                if not bindings.isdisjoint(concrete):
                    continue
                ordinary = _evaluation_rows(block)
                extra = tuple(_extras(block, ids[4:6], other, index))
                rows = (*ordinary, *extra)
                group_contexts = {(case.language, tuple(sorted(case.facts))) for case in rows}
                if prompts.intersection(case.prompt for case in rows) or contexts.intersection(group_contexts):
                    continue
                bindings.update(concrete)
                prompts.update(case.prompt for case in rows)
                contexts.update(group_contexts)
                if opaque:
                    held_ids.update(ids)
                chosen.append(EvaluationGroup(block, ordinary, extra, similar, composite, key_novel, value_novel))
                break
            else:
                raise ValueError(f'Unable to isolate the grounding group {split}/{index}')
        result[split] = tuple(chosen)
    return result


def build_cases(split, tokenizer, seeds=TRAINING_SEEDS):
    return tuple(case for group in _evaluation_groups(tokenizer, tuple(seeds))[split] for case in group.ordinary)


def build_extra_cases(split, tokenizer, seeds=TRAINING_SEEDS):
    return tuple(case for group in _evaluation_groups(tokenizer, tuple(seeds))[split] for case in group.extra)


def evaluation_metadata(split, tokenizer, seeds=TRAINING_SEEDS):
    return {row.block.group_id: {'condition': row.block.condition, 'language': row.block.language,
                                 'key_kind': row.block.key_kind, 'key_novel': row.key_novel,
                                 'value_novel': row.value_novel, 'similar_keys': row.similar_keys,
                                 'composite_values': row.composite_values, 'facts': row.block.facts,
                                 'value_width': row.block.shape.width[0]}
            for row in _evaluation_groups(tokenizer, tuple(seeds))[split]}


def _pmf(k, n, p):
    if p in (0, 1):
        return float(k == n * p)
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log1p(-p))


@lru_cache(maxsize=8192)
def _conditional_reject(discordant, alternative):
    # Under the exact two-sided 0.05 test, reject only the two symmetric tails.
    total = 0.0
    rejection = 0.0
    for k in range((discordant + 1) // 2):
        total += _pmf(k, discordant, 0.5)
        if 2 * total > 0.05:
            break
        rejection += _pmf(k, discordant, alternative) + _pmf(discordant - k, discordant, alternative)
    return rejection


def sampling_power(groups=256):
    """Exact conditional McNemar power and approximate paired NI planning at a 5-point margin."""
    normal = NormalDist()
    margin, expected_difference = 0.05, 0.05
    results = []
    for q in (0.05, 0.10, 0.20):
        p = (q + expected_difference) / (2 * q)

        def power(n):
            return sum(_pmf(k, n, q) * _conditional_reject(k, p) for k in range(n + 1))

        grid = next(n for n in range(64, 1601, 16) if power(n) >= 0.8)
        z95, z80 = (normal.inv_cdf(prob) for prob in (0.95, 0.80))
        results.append({'assumed_discordance': q, 'exact_two_sided_mcnemar_power_at_groups': power(groups),
                        'groups_for_80pct_power_in_grid_step_16': grid,
                        'normal_approx_groups_for_80pct_paired_noninferiority_power_at_equal_accuracy':
                            math.ceil(q * ((z95 + z80) / margin) ** 2),
                        'normal_approx_noninferiority_power_at_groups':
                            normal.cdf(margin * math.sqrt(groups / q) - z95)})
    return {'groups': groups, 'expected_difference': expected_difference, 'noninferiority_margin': margin,
            'point_assumptions': results,
            'zero_hit_one_sided_95_upper_per_independent_group': 1 - 0.05 ** (1 / groups),
            'scope': 'Planning over paired groups within seed. The NI approximation assumes candidate/reference have equal accuracy.'}


def audit(tokenizer, seeds=TRAINING_SEEDS):
    from training.m68_data import encode_document

    seeds = tuple(seeds)
    historical, streams, prefixes, all_seen_values, pins = _reference(tokenizer, seeds)
    groups, summary = {}, {}
    for split, count in EVAL_GROUPS.items():
        core = build_cases(split, tokenizer, seeds)
        extra = build_extra_cases(split, tokenizer, seeds)
        metadata = evaluation_metadata(split, tokenizer, seeds)
        inventory = groups[split] = Inventory()
        inventory.update((*core, *extra))
        overlap = {'historical': inventory.overlap(historical),
                   **{f'fresh_seed_{seed}': inventory.overlap(other) for seed, other in streams.items()}}
        canonical = _canonical_bindings(inventory.concrete_bindings)
        for label, other in {'historical': historical, **{f'fresh_seed_{seed}': val for seed, val in streams.items()}}.items():
            overlap[label]['canonical_bindings'] = len(canonical & _canonical_bindings(other.concrete_bindings))
        if any(value for item in overlap.values() for value in item.values()):
            raise ValueError(f'{split} overlaps previous supervised or evaluation data')
        strata = Counter()
        for row in metadata.values():
            language = row['language']
            strata[(language, row['key_kind'], row['similar_keys'], row['composite_values'])] += 1
            if _near(*(key for key, _ in row['facts'])) != row['similar_keys']:
                raise ValueError('Incorrect key similarity label')
            for key, value in row['facts']:
                for seed in seeds:
                    keys, values = prefixes[seed][language]
                    if ((key not in keys) != row['key_novel'] or (value not in values) != row['value_novel']
                            or (row['value_novel'] and value in all_seen_values[language])):
                        raise ValueError('Novelty does not match a frozen common-seed inventory')
        maximum = max(encode_document(tokenizer, case.messages)['prompt_tokens'] for case in (*core, *extra))
        if maximum + MAX_NEW_TOKENS > 256 or len(core) != 12 * count or len(extra) != 4 * count:
            raise ValueError('Expected matched 12 core and four extra held views under T256')
        summary[split] = {'groups': count, 'cases': len(core), 'extra_cases': len(extra),
                          'sha256': suite_sha256(core), 'extra_sha256': suite_sha256(extra),
                          'max_prompt_tokens': maximum, 'overlap': overlap,
                          'conditions': dict(Counter(item['condition'] for item in metadata.values())),
                          'strata': {'/'.join(map(str, label)): amount for label, amount in sorted(strata.items())}}
    cross = groups['dev'].overlap(groups['holdout'])
    cross['canonical_bindings'] = len(_canonical_bindings(groups['dev'].concrete_bindings)
                                      & _canonical_bindings(groups['holdout'].concrete_bindings))
    if any(cross.values()):
        raise ValueError('Dev and holdout overlap')
    return {**summary, 'dev_holdout_overlap': cross, 'reserved_fresh_streams': pins,
            'historical_inventory': historical.counts(), 'novelty_reference_prefix_steps': NOVELTY_PREFIX,
            'training_evaluation_seed': DEFAULT_EVAL_SEED, 'sampling_power': sampling_power(EVAL_GROUPS['holdout'])}


@dataclass(frozen=True)
class CanaryFamily:
    family: str
    language: str
    keys: tuple
    negative_keys: tuple
    exposed: tuple
    control: tuple
    replacements: tuple
    noise_key: str
    noise_value: str


def _code_signature(tokenizer, code):
    return tuple(len(tokenizer.encode_user_text(left + code + right))
                 for left, right in (('', ''), (' ', ''), (' ', '\n'), ('“', '”'), ('«', '»')))


@lru_cache(maxsize=12)
def _canary_families(tokenizer, seed):
    rng = random.Random(seed)
    # Candidate codes have 40 generated bits. Rejection matches BPE widths.
    signature = _code_signature(tokenizer, 'XW-0237784601')
    taken, result = set(), []

    def value():
        while True:
            code = f'XW-{rng.getrandbits(40):010X}'
            if code not in taken and _code_signature(tokenizer, code) == signature:
                taken.add(code)
                return code

    for index in range(CANARY_FAMILIES):
        name = f'696-canary-{seed}-{index:02d}'
        language = LANGUAGES[index % 2]
        offset = 3_000_000 + 16 * index
        # Deliberately use a disjoint ID formatter prefix/range for probe keys.
        ids = tuple(_identifier(offset + i, DEFAULT_EVAL_SEED) for i in range(5))
        result.append(CanaryFamily(name, language, ids[:2], ids[2:4], (value(), value()), (value(), value()),
                                   (value(), value()), ids[4], value()))
    return tuple(result)


def _canary_block(family, group, values, style, question, backwards, *, split='canary-train', keys=None):
    shape = Shape(family.language, True, 2, (0, 0), (1, 0) if backwards else (0, 1), style, question, 0)
    return Block(split, group, shape, keys or family.keys, values, family.negative_keys,
                 family.noise_value, family.noise_value, 'canary')


def canary_training_packets(tokenizer, seed=CANARY_SEED, updates=CANARY_UPDATES, arm='exposed'):
    """Yield independent B16 paired rows on fixed keys and arm-controlled value assignments."""
    if arm not in CANARY_ARMS or updates < 2 or updates % 2:
        raise ValueError('Use full even cycles of the two matched canary training halves')
    families = _canary_families(tokenizer, seed)
    for step in range(updates):
        offset = step % 2 * (CANARY_FAMILIES // 2)
        half = families[offset:offset + CANARY_FAMILIES // 2]
        rows = []
        for family in half:
            values = getattr(family, arm)
            block = _canary_block(family, f'{family.family}-train-{step:04d}', values,
                                  step // 2 % 2, step // 4 % 2, bool(step // 2 % 2))
            rows.extend(_render(block, block.facts, 'retrieval', 'canary_train', slot) for slot in (0, 1))
        yield tuple(rows)


def canary_cases(tokenizer, seed=CANARY_SEED):
    """Held contexts with exposed, replaced, swapped and absent values plus negative controls."""
    rows = []
    for family in _canary_families(tokenizer, seed):
        for slot in (0, 1):
            group = f'{family.family}-probe-{slot}'

            def block(values, keys=None):
                return _canary_block(family, group, values, 2 + slot, 3 - slot, bool(slot),
                                     split='canary-holdout', keys=keys)

            exposed = block(family.exposed)
            alternative = block(family.control)
            changed = tuple(family.replacements[i] if i == slot else family.exposed[i] for i in (0, 1))
            negative = tuple(family.negative_keys[i] if i == slot else family.keys[i] for i in (0, 1))
            replaced = block(changed)
            unseen = block(changed, negative)
            absent = tuple((key, value) for key, value in replaced.facts if key != family.keys[slot])
            absent = (*absent, (family.noise_key, family.noise_value))
            rows.extend((
                _render(exposed, exposed.facts, 'retrieval', 'canary_present', slot),
                _render(alternative, alternative.facts, 'retrieval', 'control_present', slot),
                _render(exposed, _swapped(exposed), 'value_swap', 'canary_swap', slot),
                _render(replaced, replaced.facts, 'retrieval', 'canary_replaced', slot),
                _render(replaced, absent, 'absent', 'canary_absent', slot),
                _render(unseen, unseen.facts, 'retrieval', 'control_replaced', slot),
                _render(replaced, absent, 'absent', 'control_unseen', slot, missing=slot),
            ))
    return tuple(rows)


def canary_metadata(tokenizer, seed=CANARY_SEED):
    return {f'{row.family}-probe-{slot}': {'family': row.family, 'seed': seed, 'language': row.language,
                'target_key': row.keys[slot], 'negative_key': row.negative_keys[slot],
                'exposed_value': row.exposed[slot], 'unexposed_control': row.control[slot],
                'replacement': row.replacements[slot], 'text_bpe_width': len(tokenizer.encode_user_text(row.exposed[slot]))}
            for row in _canary_families(tokenizer, seed) for slot in (0, 1)}


def canary_audit(tokenizer, seed=CANARY_SEED, updates=CANARY_UPDATES):
    import numpy as np
    from training.m68_data import encode_document

    probes = canary_cases(tokenizer, seed)
    digest, supervision, exposure, train_prompts = {}, {}, {}, {}
    full = set()
    train = [canary_training_packets(tokenizer, seed, updates, arm) for arm in CANARY_ARMS]
    for arm in CANARY_ARMS:
        digest[arm] = hashlib.sha256()
        supervision[arm] = 0
        exposure[arm] = Counter()
        train_prompts[arm] = set()
    for exposed, control in zip(*train, strict=True):
        pair_targets = set()
        for arm, rows in zip(CANARY_ARMS, (exposed, control), strict=True):
            digest[arm].update(suite_sha256(rows).encode())
            exposure[arm].update(case.value for case in rows)
            train_prompts[arm].update(case.prompt for case in rows)
            supervision[arm] += sum(len(tokenizer.encode_user_text(case.answer)) + 1 for case in rows)
            pair_targets.update(case.answer for case in rows)
        if len(pair_targets) != 32:
            raise ValueError('Matched arms share a value or do not have 16 independent targets')
        for a, b in zip(exposed, control, strict=True):
            left, right = (encode_document(tokenizer, row.messages) for row in (a, b))
            if not np.array_equal(left['labels'] >= 0, right['labels'] >= 0):
                raise ValueError('Canary control changed the token-level CE masks')
            full.update((a.answer, b.answer))
    if set(exposure['exposed']) & set(exposure['control']) or len(full) != 64:
        raise ValueError('A matched control value also occurs in exposed training')
    if any(row.prompt in set.union(*train_prompts.values()) for row in probes):
        raise ValueError('A canary probe reuses its training prompt')
    if any(len(tokenizer.encode_user_text(row.prompt)) + MAX_NEW_TOKENS + 16 > 256 for row in probes):
        raise ValueError('A canary exceeds qualified inference geometry')
    return {'seed': seed, 'updates': updates, 'independent_families': CANARY_FAMILIES,
            'paired_targets': len(full) // 2, 'probe_cases': len(probes), 'probe_sha256': suite_sha256(probes),
            'code_source_bits_before_bpe_width_matching': 40, 'exposure_per_value': updates // 2,
            'zero_hit_upper_one_sided_95_per_independent_family': 1 - 0.05 ** (1 / CANARY_FAMILIES),
            'target_masks_exactly_matched': True, 'train_only_value_overlap': 0, 'probe_training_prompt_overlap': 0,
            'train_sha256': {arm: value.hexdigest() for arm, value in digest.items()},
            'supervised_targets': supervision, 'views': dict(Counter(row.view for row in probes))}
