"""Model-independent grounding panels for the language-retention comparison."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import random

from training.m691_data import NAMES, _binding_set, _opaque_set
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
    _value_pair,
)
from training.m69_grounding import suite_sha256

EVAL_GROUPS = {'dev': 64, 'holdout': 128}
TRAINING_SEEDS = (69411, 69423)
TRAINING_STEPS = 1024
COMMON_PREFIX_STEPS = 128
EVALUATION_SEEDS = {'dev': 695045, 'holdout': 695093}


@dataclass
class Inventory:
    groups: set = field(default_factory=set)
    prompts: set = field(default_factory=set)
    concrete_bindings: set = field(default_factory=set)
    opaque_ids: set = field(default_factory=set)
    contexts: set = field(default_factory=set)

    def update(self, cases):
        self.groups.update(case.group_id for case in cases)
        self.prompts.update(case.prompt for case in cases)
        self.concrete_bindings.update(_binding_set(cases))
        self.opaque_ids.update(_opaque_set(cases))
        self.contexts.update((case.language, tuple(sorted(case.facts))) for case in cases)

    def overlap(self, other):
        return {name: len(items & getattr(other, name)) for name, items in vars(self).items()}

    def counts(self):
        return {name: len(items) for name, items in vars(self).items()}


def _historical_cases(tokenizer):
    from training import m691_data, m692_data, m693_data, m694_data, m69_grounding

    yield from (case for split in ('train', 'dev', 'holdout') for case in m69_grounding.build_cases(split))
    for split in ('dev', 'holdout'):
        yield from m691_data.build_evaluation_cases(split, tokenizer)
        yield from m692_data.build_evaluation_cases(split, tokenizer)
        yield from m694_data.build_cases(split, tokenizer)
        yield from m694_data.build_extra_cases(split, tokenizer)
    for arm in ('A', 'B'):
        yield from m691_data.build_training_cases(arm, tokenizer)
    yield from m692_data.build_training_cases(tokenizer)
    for split in ('train', 'holdout'):
        for level in (1, 2, 3):
            yield from m693_data.build_cases(split, level, tokenizer)
        yield from m693_data.build_extra_cases(split, tokenizer)


@lru_cache(maxsize=4)
def _reserved(tokenizer):
    historical = Inventory()
    historical.update(tuple(_historical_cases(tokenizer)))
    streams, training_pins = {}, {}
    prefix_targets, target_values = {}, defaultdict(set)
    for seed in TRAINING_SEEDS:
        stream = TrainingStream(tokenizer, seed=seed, evaluation_seed=DEFAULT_EVAL_SEED)
        streams[seed] = Inventory()
        prefix_targets[seed] = defaultdict(lambda: [set(), set()])
        digest = hashlib.sha256()
        for step in range(TRAINING_STEPS):
            fixed, fresh = stream.packet(step)
            streams[seed].update(fresh)
            historical.update(fixed)
            # Preserve the exact M6.9.4 digest convention on its unchanged stream.
            digest.update(suite_sha256(fresh).encode())
            targets = [case for case in fresh if case.value is not None]
            for case in targets:
                target_values[case.language].add(case.value)
                if step < COMMON_PREFIX_STEPS:
                    keys, values = prefix_targets[seed][case.language]
                    keys.add(case.query_key)
                    values.add(case.value)
        training_pins[seed] = {'steps': TRAINING_STEPS, 'fresh_stream_sha256': digest.hexdigest(),
                               **streams[seed].counts()}
    return historical, streams, prefix_targets, target_values, training_pins


@lru_cache(maxsize=4)
def _evaluation_blocks(tokenizer):
    historical, streams, prefix_targets, target_values, _ = _reserved(tokenizer)
    bindings = historical.concrete_bindings.union(*(entry.concrete_bindings for entry in streams.values()))
    opaque_ids = historical.opaque_ids.union(*(entry.opaque_ids for entry in streams.values()))
    prompts = historical.prompts.union(*(entry.prompts for entry in streams.values()))
    known = {language: [set.intersection(*(prefix_targets[seed][language][i] for seed in TRAINING_SEEDS))
                        for i in range(2)] for language in LANGUAGES}
    result = {}
    for split_index, (split, count) in enumerate(EVAL_GROUPS.items()):
        rng = random.Random(EVALUATION_SEEDS[split])
        blocks = []
        for index in range(count):
            language = LANGUAGES[index % 2]
            local = index // 2
            opaque = local % 2 == 1
            condition = 'novel_key' if opaque else CONDITIONS[(local // 2) % len(CONDITIONS)]
            pools = _pools(tokenizer)[language]
            widths = tuple(pools)
            width = widths[(local // 8 + local % 2) % len(widths)]
            known_keys, known_values = known[language]
            familiar = tuple(key for key in NAMES[language][:42] if key in known_keys)
            novel_names = NAMES[language][42:]
            values = (tuple(value for value in pools[width][split] if value not in target_values[language])
                      if condition == 'novel_value' else
                      tuple(value for value in pools[width]['train'] if value in known_values))
            shape = Shape(language, opaque, 2, width, (0, 1) if (local // 2) % 2 == 0 else (1, 0),
                          rng.randrange(4), rng.randrange(4), (local // 4) % 2)
            id_offset = 65536 + split_index * 4096 + index * 8
            # Keep the same apparent ID formats while reserving a new slot range.
            ids = tuple(_identifier(id_offset + offset, DEFAULT_EVAL_SEED) for offset in range(6))
            if opaque and opaque_ids.intersection(ids):
                raise ValueError('New grounding identifiers overlap a previous suite or stream')
            for _ in range(2048):
                keys = (ids[:2] if opaque else
                        tuple(rng.sample(novel_names if condition == 'novel_key' else familiar, 2)))
                base_values = _value_pair(rng, values)
                # Hold out auxiliary facts in the same vocabulary fold as the suite.
                available = [value for value in pools[width][split] if value not in base_values]
                archive, mutation, *extra_values = rng.sample(available, 4)
                extra_values = tuple(extra_values)
                missing = ids[2:4] if opaque else tuple(rng.sample([key for key in novel_names if key not in keys], 2))
                block = Block(split, f'695-{split}-{language}-{index:04d}', shape, keys, base_values, missing,
                              archive, mutation, condition)
                concrete = _evaluation_bindings(block, ids[4:6], extra_values)
                if not bindings.isdisjoint(concrete):
                    continue
                rows = (*_evaluation_rows(block), *_extras(block, ids[4:6], extra_values))
                if prompts.intersection(case.prompt for case in rows):
                    continue
                bindings.update(concrete)
                prompts.update(case.prompt for case in rows)
                if opaque:
                    opaque_ids.update(ids)
                blocks.append((block, ids[4:6], extra_values))
                break
            else:
                raise ValueError(f'Could not construct independent grounding group {split}/{index}')
        result[split] = tuple(blocks)
    return result


def _extras(block, ids, values):
    extra = tuple(zip(_extra_keys(block, ids), values, strict=True))
    for count in (3, 4):
        facts = (*block.facts, *extra[:count - 2])
        rotate = block.shape.focal % count
        facts = facts[rotate:] + facts[:rotate]
        yield from (_render(block, facts, 'distractor', f'{count}_verified', slot) for slot in (0, 1))


def build_cases(split, tokenizer):
    """Return 12 unchanged-format evaluation rows per independent group."""
    return tuple(case for block, _, _ in _evaluation_blocks(tokenizer)[split] for case in _evaluation_rows(block))


def build_extra_cases(split, tokenizer):
    """Return paired queries over separate three- and four-record contexts."""
    return tuple(case for block, ids, values in _evaluation_blocks(tokenizer)[split] for case in _extras(block, ids, values))


def evaluation_metadata(split, tokenizer):
    return {block.group_id: {'condition': block.condition, 'language': block.language, 'key_kind': block.key_kind,
                             'key_novel': block.condition == 'novel_key', 'value_novel': block.condition == 'novel_value',
                             'facts': block.facts, 'value_width': block.shape.width[0]}
            for block, _, _ in _evaluation_blocks(tokenizer)[split]}


def audit(tokenizer):
    """Describe exact split hashes, context geometry, and reserved intersections."""
    from training.m68_data import encode_document

    historical, streams, prefix_targets, target_values, pins = _reserved(tokenizer)
    inventories = {}
    summaries = {}
    for split, groups in EVAL_GROUPS.items():
        core, extra = build_cases(split, tokenizer), build_extra_cases(split, tokenizer)
        metadata = evaluation_metadata(split, tokenizer)
        items = (*core, *extra)
        inventory = Inventory()
        inventory.update(items)
        inventories[split] = inventory
        overlap = {'historical': inventory.overlap(historical),
                   **{f'fresh_seed_{seed}': inventory.overlap(reserved) for seed, reserved in streams.items()}}
        if any(number for counts in overlap.values() for number in counts.values()):
            raise ValueError(f'{split} overlaps historical or training examples')
        for entry in metadata.values():
            language = entry['language']
            for key, value in entry['facts']:
                for seed in TRAINING_SEEDS:
                    keys, values = prefix_targets[seed][language]
                    if ((key not in keys) != entry['key_novel']
                            or (value not in values) != entry['value_novel']
                            or (entry['value_novel'] and value in target_values[language])):
                        raise ValueError(f'{split} novelty differs from Fresh Stream inventory for seed {seed}')
        max_prompt = max(encode_document(tokenizer, case.messages)['prompt_tokens'] for case in items)
        if max_prompt + MAX_NEW_TOKENS > 256:
            raise ValueError(f'{split} exceeds qualified decode geometry')
        summaries[split] = {'groups': groups, 'cases': len(core), 'extra_cases': len(extra),
                            'sha256': suite_sha256(core), 'extra_sha256': suite_sha256(extra),
                            'max_prompt_tokens': max_prompt,
                            'conditions': dict(Counter(entry['condition'] for entry in metadata.values())),
                            'overlap': overlap}
    cross = inventories['dev'].overlap(inventories['holdout'])
    if any(cross.values()):
        raise ValueError('Grounding dev and holdout overlap')
    return {'dev': summaries['dev'], 'holdout': summaries['holdout'], 'dev_holdout_overlap': cross,
            'reserved_fresh_streams': pins, 'historical_inventory': historical.counts(),
            'training_evaluation_seed': DEFAULT_EVAL_SEED, 'novelty_reference_prefix_steps': COMMON_PREFIX_STEPS}
