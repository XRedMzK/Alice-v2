"""Binding-focused D2 supervision on the sealed D1 value assignments."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import json

from training.m68_evaluation import ROOT, ref
from training.m691_data import NAMES
from training.m691_protocol import checked_ref, read
from training.m695_training import batch_sha, grounding_batch
from training.m696_data import _near
from training.m697_data import TRAINING_STEPS, _KEY_PAIRS
from training.m698_data import _bindings
from training.m698_training import paired_packets as d1_packets, rows
from training.m69_grounding import _HEADINGS, _MISSING, _words, suite_sha256


D1_SELECTION = ROOT/'experiments/m6_9_8/selection-v1.json'
# Same edit position within each cluster. Names remain the same kind as the matched D1 row.
_NAME_CLUSTERS = {
    'ru': (('Мира', 'Мила', 'Мика', 'Мина'), ('Лада', 'Лара', 'Лана', 'Лала'),
           ('Нора', 'Нона', 'Нола', 'Нова'), ('Лина', 'Лида', 'Лира', 'Лика'),
           ('Дана', 'Дина', 'Дона', 'Дена'), ('Валя', 'Вася', 'Ваня', 'Варя'),
           ('Яна', 'Яра', 'Яша', 'Яся'), ('Роза', 'Рона', 'Рома', 'Рода')),
    'en': (('Mina', 'Mira', 'Mika', 'Mila'), ('Cora', 'Cara', 'Cyra', 'Cera'),
           ('Nora', 'Nola', 'Nova', 'Nona'), ('Tara', 'Tera', 'Tora', 'Tyra'),
           ('Lina', 'Lira', 'Lila', 'Lisa'), ('Rina', 'Rita', 'Risa', 'Riva'),
           ('Lana', 'Lara', 'Lala', 'Lava'), ('Jana', 'Jane', 'Jani', 'Jano')),
}
_NAMES = {lang: tuple(dict.fromkeys((*NAMES[lang], *(name for pair in _KEY_PAIRS[lang] for name in pair),
                                    *(name for cluster in _NAME_CLUSTERS[lang] for name in cluster))))
          for lang in _NAME_CLUSTERS}
_CASE_COUNTS = (2, 3, 4)


def _identity(language, key, value):
    return language, _words(key), _words(value)


def _bindings_for(cases):
    return {_identity(case.language, key, value) for case in cases for key, value in case.facts}


def _spin(items, start):
    offset = start % len(items)
    return items[offset:] + items[:offset]


def _is_clique(keys):
    return all(_near(left, right) for left, right in combinations(keys, 2))


@lru_cache(maxsize=32768)
def _encoded_variants(tokenizer, key):
    # The rendered train question places the key immediately after '['.
    # Standalone equality is descriptive, since the actual record is separately encoded.
    return tuple(tokenizer.encode_user_text(f'[{key}]'))


def _answer_after(case, lookup):
    record, tail, suffix = _bindings(case)
    query = lookup[case.query_key]
    facts = tuple((lookup[key], value) for key, value in case.facts)
    context = '\n'.join((_HEADINGS[case.language], *(record.format(key=key, value=value) for key, value in facts)))
    marker = f'[{case.query_key}]'
    if tail.count(marker) != 1:
        raise ValueError(f'Expected the exact D1 question span in {case.case_id}')
    prompt = context + tail.replace(marker, f'[{query}]', 1)
    expected = _MISSING[case.language] if suffix is None else dict(facts)[query] + suffix
    if expected != case.answer:
        raise ValueError(f'D2 changed the historical supervised answer for {case.case_id}')
    return replace(case, facts=facts, query_key=query, context=context, prompt=prompt)


def _changed_pair(base, rows):
    variant = next(row for row in rows if row.view not in ('base', 'absent'))
    original = dict(base[0].facts)
    changed = tuple(key for key, value in variant.facts if value != original[key])
    if variant.view == 'reordered':
        if changed or variant.facts != base[0].facts[::-1]:
            raise ValueError('Reorder changed a binding')
        return variant, None
    if variant.view == 'value_swap':
        if len(changed) != 2 or variant.query_key not in changed:
            raise ValueError('Expected target/neighbor swap')
        return variant, next(key for key in changed if key != variant.query_key)
    if variant.view == 'neighbor_mutation':
        if len(changed) != 1 or variant.query_key in changed or variant.value != original[variant.query_key]:
            raise ValueError('Irrelevant mutation changed the intended value')
        return variant, changed[0]
    raise ValueError(f'Unknown D1 counterfactual {variant.view}')


class BindingFocusedStream:
    """Keep all D1 value occurrences, replace only selected keys and near-miss questions."""

    def __init__(self, tokenizer, seed, *, archive_bindings=()):
        self.tokenizer = tokenizer
        self.seed = seed
        self.step = 0
        self.counts = {'D1': Counter(), 'D2': Counter()}
        self.seen = {'D1': set(), 'D2': set()}
        self.vocab_seen = {'D1': set(), 'D2': set()}
        self.bindings = {'D1': set(), 'D2': set()}
        self.archive_bindings = frozenset(archive_bindings)

    def _available(self, language, keys, offered, source, values):
        for old, new in zip(keys, offered, strict=True):
            bindings = {_identity(language, new, value) for value in values[old]}
            if self.bindings['D2'] & bindings or (self.archive_bindings & bindings) - source:
                return False
        return True

    def _name_offers(self, keys, language, index):
        old_names, surnames = zip(*(key.rsplit(' ', 1) for key in keys), strict=True)
        if len(set(surnames)) != 1:
            raise ValueError('Expected D1 names with one shared surname')
        clusters = _spin(_NAME_CLUSTERS[language], index + self.seed)
        # Use the closest real spellings while retaining the D1 surname and any fitting key.
        in_group = set(old_names)
        clusters = sorted(clusters, key=lambda cluster: -len(in_group.intersection(cluster)))
        for cluster in clusters:
            spellings = _spin(cluster, index % len(cluster))
            offers = permutations(spellings, len(keys))
            ranked = sorted(offers, key=lambda offer: -sum(old == new for old, new in zip(old_names, offer, strict=True)))
            for offered in ranked:
                yield tuple(f'{name} {surname}' for name, surname in zip(offered, surnames, strict=True))

    def _opaque_offers(self, keys, index):
        for anchor in keys:
            stem = anchor[:-1]
            available = tuple(stem + digit for digit in _spin('0123456789ABCDEF', index + self.seed))
            retained = {key for key in keys if key[:-1] == stem}
            choices = [key for key in available if key not in retained]
            # All IDs differ in the same final hex place. Try multiple deterministic allocations
            # so frequent familiar keys can be reused without repeating old key/value bindings.
            for shift in range(len(choices)):
                fill = iter(_spin(choices, shift))
                yield tuple(key if key in retained else next(fill) for key in keys)

    def _key_map(self, base, rows, index):
        sample = base[0]
        keys = tuple(row.query_key for row in base)
        if set(keys) != {key for key, _ in sample.facts} or len(keys) not in _CASE_COUNTS:
            raise ValueError('D1 must offer all direct queries to the same context')
        # Keep one fourth of source groups per language and key kind. The D1 key-kind
        # bit is index // 2 modulo 2, so the control rotation operates on coarser blocks.
        focus = (index // 4) % 4 != self.seed % 4
        if not focus or _is_clique(keys):
            return dict(zip(keys, keys, strict=True)), focus
        source = _bindings_for(rows)
        values = defaultdict(set)
        for row in rows:
            for key, value in row.facts:
                values[key].add(value)
        offers = (self._opaque_offers(keys, index) if sample.key_kind == 'opaque_identifier'
                  else self._name_offers(keys, sample.language, index))
        for offered in offers:
            if self._available(sample.language, keys, offered, source, values):
                return dict(zip(keys, offered, strict=True)), focus
        # All archived bindings are protected from introduction in an earlier group.
        return dict(zip(keys, keys, strict=True)), focus

    def _missing(self, case, useful, index):
        keys = tuple(useful[key] for key, _ in case.facts)
        if (index // 4 + self.seed) % 8 == 0:
            if case.query_key not in keys:
                return case.query_key
        anchor = keys[(index // 4 + self.seed) % len(keys)]
        if case.key_kind == 'opaque_identifier':
            candidates = (anchor[:-1] + digit for digit in _spin('0123456789ABCDEF', index))
        else:
            name, surname = anchor.rsplit(' ', 1)
            alphabet = 'аеияо' if case.language == 'ru' else 'aeiyu'
            by_real_name = tuple(candidate for candidate in _NAMES[case.language] if _near(candidate, name))
            suffix_mutation = tuple(name[:-1] + letter for letter in alphabet)
            spellings = _spin(by_real_name or suffix_mutation, index) + suffix_mutation
            candidates = (f'{candidate} {surname}' for candidate in spellings)
        present = {_words(key) for key in keys}
        return next(candidate for candidate in candidates if _words(candidate) not in present and _near(candidate, anchor))

    def _measure(self, arm, base, rows, counterfactual, donor):
        lang = base[0].language
        kind = base[0].key_kind
        width = len(base)
        keys = tuple(key for key, _ in base[0].facts)
        counts = self.counts[arm]
        previous = self.seen[arm]
        old_values = self.vocab_seen[arm]
        prefix = f'{lang}/{width}'
        counts[f'groups/{prefix}'] += 1
        counts[f'key_kind/{lang}/{kind}'] += 1
        counts[f'cliques/{prefix}'] += _is_clique(keys)
        counts[f'direct_queries/{prefix}'] += width
        near_routes = [(left, right) for left, right in combinations(keys, 2) if _near(left, right)]
        counts[f'character_minimal_pairs/{prefix}'] += len(near_routes)
        counts[f'queries_with_near_neighbor/{prefix}'] += len({key for pair in near_routes for key in pair})
        key_ids = {key: _encoded_variants(self.tokenizer, key) for key in keys}
        counts[f'one_bpe_edit_pairs/{prefix}'] += sum(_near(key_ids[left], key_ids[right])
                                                     for left, right in combinations(keys, 2))
        for left, right in combinations(base, 2):
            if left.context != right.context:
                raise ValueError('Direct queries unexpectedly vary the context')
            if left.answer == right.answer:
                raise ValueError('Two independent keys have the same supervised answer')
            if (left.category == 'expanded') == (right.category == 'expanded') and _near(left.query_key, right.query_key):
                counts[f'query_only_minimal_pairs/{prefix}'] += 1
        for row in base:
            key = (lang, _words(row.query_key))
            val = (lang, _words(row.value))
            counts[f'direct_position/{prefix}/{row.position}'] += 1
            if key in previous:
                counts[f'familiar_rebinding_queries/{prefix}'] += 1
                counts[f'familiar_rebinding_to_first_seen_value/{prefix}'] += val not in old_values
        counts[f'counterfactual/{prefix}/{counterfactual.view}'] += 1
        if donor is not None:
            counts[f'near_counterfactual/{prefix}/{counterfactual.view}'] += _near(counterfactual.query_key, donor)
        for row in rows:
            if row.view == 'absent':
                nearby = [position for position, key in enumerate(keys) if _near(row.query_key, key)]
                counts[f'absent/{prefix}'] += 1
                counts[f'near_absent/{prefix}'] += bool(nearby)
                counts.update(f'near_absent_competitor_position/{prefix}/{position}' for position in nearby)
        previous.update((lang, _words(key)) for key in keys)
        old_values.update((lang, _words(value)) for row in rows for _, value in row.facts)
        observed = _bindings_for(rows)
        if self.bindings[arm] & observed:
            raise ValueError(f'{arm} repeated a concrete key/value assignment across groups')
        self.bindings[arm].update(observed)

    def remap(self, step, cases):
        if type(step) is not int or step != self.step or len(cases) != 14:
            raise ValueError('Request successive zero-indexed D1 packets of 14 rows')
        groups = defaultdict(list)
        for case in cases:
            if case.split != 'train' or not case.group_id.startswith(f'697-train-{self.seed}-'):
                raise ValueError('Expected paired sealed D1 training cases')
            groups[case.group_id].append(case)
        if len(groups) != 3:
            raise ValueError('Expected three D1 groups per packet')
        updated = {}
        for group, group_rows in groups.items():
            index = int(group.rsplit('-', 1)[1])
            base = [row for row in group_rows if row.view == 'base']
            keys, focus = self._key_map(base, group_rows, index)
            draft = []
            for row in group_rows:
                lookup = {**keys, row.query_key: self._missing(row, keys, index)} if row.view == 'absent' else keys
                new = _answer_after(row, lookup)
                if row.position != (None if row.view == 'absent' else next(i for i, item in enumerate(new.facts)
                                                                           if item[0] == new.query_key)):
                    raise ValueError('D2 changed the queried record position')
                draft.append(new)
                updated[row.case_id] = new
            new_base = [row for row in draft if row.view == 'base']
            self._measure('D1', base, group_rows, *_changed_pair(base, group_rows))
            self._measure('D2', new_base, draft, *_changed_pair(new_base, draft))
            self.counts['D2']['targeted_groups'] += focus
            self.counts['D2']['changed_contexts'] += base[0].context != new_base[0].context
            self.counts['D2']['changed_absent_queries'] += sum(old.view == 'absent' and old.query_key != new.query_key
                                                               for old, new in zip(group_rows, draft, strict=True))
        self.step += 1
        return tuple(updated[row.case_id] for row in cases)

    def coverage(self):
        return {arm: {**dict(sorted(self.counts[arm].items())), 'unique_context_keys': len(self.seen[arm]),
                      'unique_bindings': len(self.bindings[arm])} for arm in ('D1', 'D2')}


def _protected_bindings(pin):
    if pin is None:
        return ()
    data = read(checked_ref(pin))
    return {_identity(language, key, value)
            for language, entries in data['bindings'].items() for key, value in entries}


def paired_packets(legacy_config, tokenizer, seed, d0_schedule_pin, d1_schedule_pin, *, d1_inventory=None):
    """Verify D1 historical byte-level packets and derive a matched D2 batch."""
    if d1_inventory is None:
        d1_inventory = read(D1_SELECTION)['endpoints'][f'D1-{seed}']['inventory']
    trial = BindingFocusedStream(tokenizer, seed, archive_bindings=_protected_bindings(d1_inventory))
    for approved, (source, before, old_batch) in zip(rows(d1_schedule_pin),
            d1_packets(legacy_config, tokenizer, seed, d0_schedule_pin), strict=True):
        if source != approved:
            raise ValueError(f'D1 packet differs from frozen M6.9.8 step {source["step"]}')
        step = source['step']
        after = trial.remap(step - 1, before)
        new_batch = grounding_batch(tokenizer, after)
        old_input_lengths = (old_batch[0] != tokenizer.pad_token_id).sum(axis=1)
        new_input_lengths = (new_batch[0] != tokenizer.pad_token_id).sum(axis=1)
        for left, right in zip(old_batch[1], new_batch[1], strict=True):
            if left[left != -100].tolist() != right[right != -100].tolist():
                raise ValueError(f'D2 changed supervised BPE tokens at step {step}')
        record = {'step': step, 'groups': source['groups'], 'd1_suite_sha256': source['d1_suite_sha256'],
                  'd1_batch_sha256': source['d1_batch_sha256'], 'd2_suite_sha256': suite_sha256(after),
                  'd2_batch_sha256': batch_sha(new_batch), 'targets': source['targets'],
                  'expanded_rows': source['expanded_rows'], 'changed_rows': sum(a != b for a, b in zip(before, after)),
                  'd1_grounding_input_tokens': int(old_input_lengths.sum()),
                  'd2_grounding_input_tokens': int(new_input_lengths.sum()),
                  'prompt_token_length_deltas': list(map(int, new_input_lengths - old_input_lengths))}
        if step == TRAINING_STEPS:
            record['coverage'] = trial.coverage()
        yield record, after, new_batch


def _audit_coverage(coverage):
    baseline, trial = (coverage[arm] for arm in ('D1', 'D2'))
    matched = ('groups/', 'key_kind/', 'direct_queries/', 'direct_position/', 'counterfactual/', 'absent/',
               'unique_bindings')
    for key in baseline.keys() | trial.keys():
        if key.startswith(matched) and baseline.get(key) != trial.get(key):
            raise ValueError(f'D2 changed a fixed training stratum: {key}')
    strengthened = ('query_only_minimal_pairs', 'near_absent', 'near_counterfactual', 'familiar_rebinding_queries')
    for language in ('ru', 'en'):
        for metric in strengthened:
            prefix = f'{metric}/{language}/'
            counts = tuple(sum(count for key, count in arm.items() if key.startswith(prefix))
                           for arm in (baseline, trial))
            if counts[1] <= counts[0]:
                raise ValueError(f'D2 failed to strengthen {language} {metric}: {counts}')


def write_schedule(path, packets, expected_targets=82658, inventory_path=None):
    """Persist the actual staged D2 packet hashes and optional split-audit inventory."""
    from training.m68_evaluation import write_new
    from training.m694_training import Inventory

    path = Path(path)
    inventory, lengths, total = Inventory(), Counter(), Counter()
    coverage = None
    with path.open('x', encoding='utf-8') as stream:
        for record, cases, _ in packets:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n')
            lengths.update(record['prompt_token_length_deltas'])
            total.update({name: record[name] for name in ('targets', 'expanded_rows', 'changed_rows',
                                                         'd1_grounding_input_tokens', 'd2_grounding_input_tokens')})
            total.update(steps=1)
            inventory.update(cases, record)
            if 'coverage' in record:
                coverage = record['coverage']
    if total['steps'] != TRAINING_STEPS or total['targets'] != expected_targets or not coverage:
        raise ValueError('D2 failed its complete matched training budget')
    _audit_coverage(coverage)
    result = {'records': ref(path), **total, 'prompt_length_delta_histogram': dict(sorted(lengths.items())),
              'max_abs_prompt_length_delta': max(map(abs, lengths)), 'coverage': coverage}
    if inventory_path is not None:
        write_new(inventory_path, inventory.as_dict())
        result['inventory'] = ref(inventory_path)
    return result
