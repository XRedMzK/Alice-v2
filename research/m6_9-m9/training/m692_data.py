"""Independent paired query-binding documents for M6.9.2."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
import random

from training.m68_data import encode_document
from training.m69_grounding import _EXPANDED_END, build_cases, suite_sha256
from training.m691_data import (
    BindingCase, LANGUAGES, MAX_NEW_TOKENS, _Block, _binding_set, _case, _choose_keys,
    _choose_values, _evaluation_rows, _opaque_set, _swapped,
    build_evaluation_cases as previous_evaluation_cases,
    build_training_cases as previous_training_cases,
)

VERSION = 'alice.m692.paired-query.v1'
TRAIN_SEED = 69211
SEEN_SEED = 69231
GROUPS_PER_LANGUAGE = {'dev': 8, 'holdout': 32}
EVALUATION_SEEDS = {'dev': 692101, 'holdout': 692223}
SEQUENCE_LENGTH = 256

_NOUNS = {
    'ru': ('шлем', 'диск', 'ковёр', 'флажок', 'якорь', 'блокнот', 'чехол', 'ремень',
           'шар', 'самолёт', 'ящик', 'свиток', 'гребень', 'жезл', 'кувшин', 'футляр'),
    'en': ('helmet', 'disc', 'rug', 'pennant', 'anchor', 'notebook', 'satchel', 'strap',
           'mirror', 'plane', 'crate', 'scroll', 'comb', 'rod', 'jug', 'case'),
}
_MODIFIERS = {
    'ru': ('пятнистый', 'полосатый', 'гладкий', 'круглый', 'лёгкий', 'матовый', 'тяжёлый',
           'серебряный', 'латунный', 'дубовый', 'золотистый', 'бирюзовый', 'рыжий', 'фиолетовый'),
    'en': ('spotted', 'striped', 'smooth', 'round', 'light', 'matte', 'heavy',
           'silver', 'brass', 'oak', 'golden', 'teal', 'rusty', 'violet'),
}
_TRAIN_ARCHIVES = {
    'ru': ('янтарная печать', 'бронзовая брошь', 'мраморная фишка'),
    'en': ('marble token', 'wax seal', 'bronze brooch'),
}
_AUXILIARY_VIEWS = tuple(combinations(('value_swap', 'reordered', 'distractor', 'expanded'), 2))


@dataclass(frozen=True)
class _PairBlock(_Block):
    @property
    def group_id(self):
        return f'692-{self.split}-{self.language}-{self.index:04d}'


@lru_cache(maxsize=4)
def _previous_cases(tokenizer):
    return {
        **{f'm69/{split}': build_cases(split) for split in ('train', 'dev', 'holdout')},
        **{f'm691/{arm}': previous_training_cases(arm, tokenizer) for arm in ('A', 'B')},
        **{f'm691/{split}': previous_evaluation_cases(split, tokenizer) for split in ('dev', 'holdout')},
    }


@lru_cache(maxsize=8)
def _value_pools(tokenizer, language):
    """Bucket by the direct and expanded BPE lengths without truncating targets."""
    pools = defaultdict(list)
    suffix = _EXPANDED_END[language]
    for modifier, noun in product(_MODIFIERS[language], _NOUNS[language]):
        value = f'{modifier} {noun}'
        direct = tokenizer.encode_user_text(value)
        expanded = tokenizer.encode_user_text(value + suffix)
        if direct and expanded[:len(direct)] == direct:
            pools[len(direct), len(expanded)].append(value)
    return tuple(tuple(pool) for pool in pools.values() if len(pool) > 1)


def _distinct_value(rng, pools, reserved, avoid):
    values = [value for pool in pools for value in pool
              if value not in reserved and set(value.split()).isdisjoint(avoid)]
    if not values:
        raise ValueError('Exhausted held-out value combinations')
    return rng.choice(values)


def _style_and_question(language, index):
    return (index // 4 + (language == 'en')) % 4, (index // 8 + index % 2) % 4


@lru_cache(maxsize=4)
def _evaluation_blocks(tokenizer):
    previous = _previous_cases(tokenizer)
    historical = tuple(case for cases in previous.values() for case in cases)
    old_bindings = _binding_set(historical)
    used_keys = _opaque_set(historical)
    used_values = {language: set() for language in LANGUAGES}
    blocks = {}
    for split, count in reversed(tuple(GROUPS_PER_LANGUAGE.items())):
        rng = random.Random(EVALUATION_SEEDS[split])
        split_blocks = []
        for index, language in product(range(count), LANGUAGES):
            pools = _value_pools(tokenizer, language)
            reserved = used_values[language]
            style, question = _style_and_question(language, index)
            for _ in range(300):
                keys = _choose_keys(rng, tokenizer, language, question,
                                    opaque=bool(index % 2), reserved=used_keys)
                values = _choose_values(rng, pools, reserved)
                words = set(' '.join(values).split())
                mutation = _distinct_value(rng, pools, reserved | set(values), words)
                archive = _distinct_value(rng, pools, reserved | set(values) | {mutation},
                                          words | set(mutation.split()))
                block = _PairBlock(split, language, index, style, question, keys, values, archive, mutation)
                new_bindings = _binding_set(_evaluation_rows(block))
                if not new_bindings & old_bindings:
                    break
            else:
                raise ValueError(f'Exhausted disjoint {split} blocks')
            used_keys.update(keys)
            reserved.update((*values, mutation, archive))
            split_blocks.append(block)
        blocks[split] = tuple(split_blocks)
    return blocks


def build_evaluation_cases(split, tokenizer):
    """Build immutable new dev or holdout cases compatible with M6.9.1 metrics."""
    if split not in GROUPS_PER_LANGUAGE:
        raise ValueError('Choose the dev or holdout split')
    return tuple(case for block in _evaluation_blocks(tokenizer)[split] for case in _evaluation_rows(block))


def _training_rows(block):
    facts = block.facts
    archive_slot = (block.index // 4) % 2
    view_args = {
        'value_swap': (_swapped(block), {}),
        'reordered': (facts[::-1], {}),
        'distractor': (facts, {'archive_slot': archive_slot}),
        'expanded': (facts, {'expanded': True}),
    }
    first, second = _AUXILIARY_VIEWS[(block.index // 4 + (block.language == 'en')) % len(_AUXILIARY_VIEWS)]
    return (
        _case(block, 'retrieval', 'base', facts, 0),
        _case(block, 'key_swap', 'base', facts, 1),
        *(_case(block, view, view, view_args[view][0], slot, **view_args[view][1])
          for view in (first, second) for slot in (0, 1)),
        _case(block, 'absent', 'absent', tuple(record for record in facts if record[0] != block.keys[archive_slot]),
              archive_slot, focal_slot=archive_slot),
    )


@lru_cache(maxsize=6)
def build_training_cases(tokenizer, groups_per_language=128, *, seed=TRAIN_SEED):
    """The flat pool is RU/EN interleaved, with three two-query views per group."""
    if type(groups_per_language) is not int or not 1 <= groups_per_language <= 128:
        raise ValueError('Choose 1–128 training groups per language')
    held = tuple(case for split in GROUPS_PER_LANGUAGE for case in build_evaluation_cases(split, tokenizer))
    previous = _previous_cases(tokenizer)
    frozen = (*held, *(case for cases in previous.values() for case in cases))
    forbidden = _binding_set(frozen)
    used_opaque = _opaque_set(frozen)
    held_values = {language: {value for lang, _, value in _binding_set(held) if lang == language}
                   for language in LANGUAGES}
    rng = random.Random(seed)
    used_blocks, rows = set(), []
    for index, language in product(range(groups_per_language), LANGUAGES):
        style, question = _style_and_question(language, index)
        for _ in range(300):
            keys = _choose_keys(rng, tokenizer, language, question,
                                opaque=bool(index % 2), reserved=used_opaque)
            values = _choose_values(rng, _value_pools(tokenizer, language), held_values[language])
            archive = rng.choice(_TRAIN_ARCHIVES[language])
            block = _PairBlock('train', language, index, style, question, keys, values, archive, None)
            identity = (language, frozenset(keys), frozenset(values))
            candidates = _training_rows(block)
            if identity not in used_blocks and not _binding_set(candidates) & forbidden:
                break
        else:
            raise ValueError('Exhausted disjoint training blocks')
        used_blocks.add(identity)
        if index % 2:
            used_opaque.update(keys)
        rows.extend(candidates)
    return tuple(rows)


def build_seen_cases(tokenizer, groups_per_language=128, *, seed=TRAIN_SEED, group_ids=None,
                     sample_seed=SEEN_SEED):
    """Stratify base pairs actually presented in an endpoint's training schedule."""
    eligible = set(group_ids) if group_ids is not None else None
    grouped = defaultdict(list)
    for case in build_training_cases(tokenizer, groups_per_language, seed=seed):
        if case.view == 'base' and (eligible is None or case.group_id in eligible):
            grouped[case.group_id].append(case)
    if not grouped or (eligible is not None and set(grouped) != eligible):
        raise ValueError('Seen groups must be real training blocks')
    strata = defaultdict(list)
    for group_id, rows in sorted(grouped.items()):
        assert len(rows) == 2
        strata[rows[0].language, rows[0].key_kind].append(group_id)
    rng = random.Random(sample_seed)
    selected = {group_id for groups in strata.values() for group_id in rng.sample(groups, min(16, len(groups)))}
    return tuple(case for group_id, rows in grouped.items() if group_id in selected for case in rows)


def _audit_cases(cases, tokenizer):
    prompts, pairs, totals = {}, defaultdict(list), Counter()
    for case in cases:
        if case.prompt in prompts:
            raise ValueError(f'Duplicate literal prompt: {case.case_id}')
        doc = encode_document(tokenizer, case.messages)
        count = doc['prompt_tokens']
        if max(len(doc['input_ids']), count + MAX_NEW_TOKENS) > SEQUENCE_LENGTH:
            raise ValueError(f'Prompt or target exceeds qualified geometry: {case.case_id}')
        if not (all(doc['labels'][:count - 1] == -100)
                and doc['labels'][-1] == tokenizer.eos_token_id
                and sum(doc['labels'] == tokenizer.eos_token_id) == 1):
            raise ValueError(f'Invalid assistant-only supervision: {case.case_id}')
        prompts[case.prompt] = doc['input_ids'][:count].tolist()
        totals['supervised_targets'] += doc['supervised_targets']
        totals['max_prompt_tokens'] = max(totals['max_prompt_tokens'], count)
        totals['max_input_tokens'] = max(totals['max_input_tokens'], len(doc['input_ids']))
        if case.value is not None:
            value_tokens = tokenizer.encode_user_text(case.value)
            suffix = case.answer.removeprefix(case.value)
            if tokenizer.encode_user_text(case.answer)[:len(value_tokens)] != value_tokens:
                raise ValueError(f'Gold value does not preserve BPE boundaries: {case.case_id}')
            other = next(value for key, value in case.facts if key != case.query_key)
            wrong = tokenizer.encode_user_text(other)
            completion = tokenizer.encode_user_text(other + suffix)
            if completion[:len(wrong)] != wrong or count + len(completion) > SEQUENCE_LENGTH:
                raise ValueError(f'Wrong completion violates the ranking contract: {case.case_id}')
            if case.view != 'neighbor_mutation':
                pairs[case.group_id, case.view].append(case)
    for (group, view), pair in pairs.items():
        if (len(pair) != 2 or pair[0].key_slot == pair[1].key_slot
                or pair[0].facts != pair[1].facts or pair[0].context != pair[1].context
                or pair[0].value == pair[1].value or prompts[pair[0].prompt] == prompts[pair[1].prompt]):
            raise ValueError(f'Broken two-query contrast: {group}/{view}')
    return {**totals, 'cases': len(cases), 'groups': len({case.group_id for case in cases}),
            'paired_views': len(pairs), 'sha256': suite_sha256(cases)}


def audit_splits(tokenizer, groups_per_language=128, *, seed=TRAIN_SEED):
    """Validate data-only identities, geometry and disjointness before training."""
    current = {'train': build_training_cases(tokenizer, groups_per_language, seed=seed),
               **{split: build_evaluation_cases(split, tokenizer) for split in GROUPS_PER_LANGUAGE}}
    previous = _previous_cases(tokenizer)
    all_splits = current | previous
    tables = {name: ({case.prompt for case in rows}, _binding_set(rows), _opaque_set(rows))
              for name, rows in all_splits.items()}
    for a, b in combinations(all_splits, 2):
        if (a in current or b in current) and any(x & y for x, y in zip(tables[a], tables[b], strict=True)):
            raise ValueError(f'Cross-split leakage between {a} and {b}')
    seen = build_seen_cases(tokenizer, groups_per_language, seed=seed)
    base = tuple(case for case in current['train'] if case.view == 'base')
    return {'version': VERSION, 'training_seed': seed, 'seen_sample_seed': SEEN_SEED,
            'splits': {name: _audit_cases(cases, tokenizer) for name, cases in current.items()},
            'seen_sha256': suite_sha256(seen), 'train_base_pool_sha256': suite_sha256(base),
            'seen_groups': len(seen) // 2, 'historical_cases': {name: len(cases) for name, cases in previous.items()},
            'cross_split_prompt_overlap': 0, 'cross_split_binding_overlap_including_archives': 0,
            'cross_split_opaque_identifier_overlap': 0}
