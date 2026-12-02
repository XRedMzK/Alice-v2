"""New binding contexts, paired probes, and a closed M6.9.8 extension recipe."""

from collections import Counter, defaultdict
from dataclasses import replace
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
from training.m698_lexicon import LANGUAGES, RESERVED_TEXT, WIDTHS, _frequency, _source, lexical_identity
from training.m698_panels import _pairs, panel_statistics
from training.m69_grounding import _DIRECT_RULE, _MISSING, _MISSING_RULE, _words


M698 = ROOT / 'experiments/m6_9_8'
DEV_GROUPS = 512
EXTENSION_OPTIONS = (1024, 1280, 1536, 1792, 2048, 2304, 2560)
COUNTERFACTUALS = ('value_swap', 'reordered', 'neighbor_mutation')
_SUFFIXES = {
    'ru': ('Байдин', 'Корнеев', 'Ланской', 'Мирский', 'Нечаев', 'Орехов', 'Усов', 'Шаров'),
    'en': ('Brennan', 'Cobb', 'Easton', 'Hayes', 'Ingram', 'Perry', 'Roach', 'Stanton'),
}
_FORMS = {
    'ru': ('Картотека меток.', '[{key}] — «{value}».', 'Какое значение у метки [{key}]?'),
    'en': ('Label card index.', '[{key}] — “{value}”.', 'What is the value for label [{key}]?'),
}
_AUXILIARY = {
    'ru': ('складчатое лекало', 'гладкая муфта', 'дубовая распорка', 'лист ватмана', 'льняная окантовка'),
    'en': ('striped canvas patch', 'woven mat border', 'polished wire loop', 'frosted window insert', 'corded silk tassel'),
}
_MODIFIERS = {
    'ru': ('то', 'не', 'на', 'по', 'из', 'до', 'за', 'тот', 'её', 'эти', 'белый', 'новый', 'тёмный', 'серый',
           'малый', 'мягкий', 'узкий'),
    'en': ('hot', 'odd', 'dry', 'new', 'light', 'thick', 'dull', 'cold', 'soft', 'sharp'),
}


def _rank(scope, value):
    return hashlib.sha256(f'699/{scope}\0{value}'.encode()).digest()


@lru_cache(maxsize=1)
def _references(seeds):
    freeze = read(M698/'freeze-v1.json')
    result = read(M698/'final-v1.json')
    selection = read(checked_ref(result['selection']))
    if (selection['freeze'] != result['freeze'] or checked_ref(result['freeze']) != M698/'freeze-v1.json'
            or result['held']['status'] != 'CLOSED_DEV_GATE'):
        raise ValueError('Expected the preserved M6.9.8 sources and unopened held panel')
    lexicon = read(checked_ref(freeze['tokenizer_lexicon']))
    corpora = read(checked_ref(freeze['grounding_corpora']))
    open_dev = read(checked_ref(freeze['suites']['dev']['cases_file']))
    forbidden = {language: set() for language in LANGUAGES}
    for case in open_dev['cases']:
        forbidden[case['language']].update(lexical_identity(value) for _, value in case['facts'])
    for split in ('dev', 'holdout'):
        for language in LANGUAGES:
            forbidden[language].update(lexical_identity(value)
                                       for values in lexicon['pools'][split][language].values() for value in values)
    keys = {language: [] for language in LANGUAGES}
    all_bindings, all_keys = set(), set()
    for arm, seed in product(('D0', 'D1'), seeds):
        item = read(checked_ref(selection['endpoints'][f'{arm}-{seed}']['inventory']))
        for language in LANGUAGES:
            keys[language].append(set(item['keys'][language]))
            all_keys.update((language, _words(key)) for key in item['keys'][language])
            all_bindings.update((language, _words(key), _words(value)) for key, value in item['bindings'][language])
    return lexicon, corpora, open_dev, forbidden, keys, all_bindings, all_keys


def _exposures(corpora, language, seeds):
    by_arm_seed = {(arm, seed): corpora[arm][str(seed)] for arm, seed in product(('D0', 'D1'), seeds)}
    in_arm = {arm: set.union(*(set(by_arm_seed[arm, seed]['inputs'][language]) for seed in seeds))
              for arm in ('D0', 'D1')}
    seen = {word for row in by_arm_seed.values() for field in ('inputs', 'targets') for word in row[field][language]}
    common = set.intersection(*(set(row['inputs'][language]) for row in by_arm_seed.values()))
    return by_arm_seed, seen, in_arm['D0'] & in_arm['D1'], common


def _fresh_literals(tokenizer, counts, excluded):
    types = {}
    identities = Counter()
    for literal, count in counts.items():
        identity = lexical_identity(literal)
        identities[identity] += count
        if identity in excluded or not (literal.islower() or literal.istitle()):
            continue
        width = len(tokenizer.encode_user_text(literal))
        rank = (width, not literal.islower(), -count, literal)
        if width in WIDTHS and rank < types.get(identity, (99,)):
            types[identity] = rank
    grouped = defaultdict(list)
    for identity, row in sorted(types.items(), key=lambda item: (item[1][0], -identities[item[0]],
                                                                  _rank('fresh-lexeme', item[0]))):
        grouped[row[0]].append(row[-1])
    return grouped, identities


def _near_pairs(keys):
    buckets = defaultdict(dict)
    for key in sorted(keys):
        if key.startswith('Z-'):
            continue
        # A deletion signature produces substitutions, insertions and deletions without a quadratic scan.
        buckets[key][key] = None
        for index in range(len(key)):
            buckets[key[:index] + key[index+1:]][key] = None
    return tuple(sorted({(left, right) for bucket in buckets.values() for left in bucket for right in bucket
                         if left < right and _near(left, right)}))


@lru_cache(maxsize=2)
def _design(tokenizer, seeds):
    _, corpora, old_panel, forbidden, exact_keys, trained_bindings, all_keys = _references(seeds)
    observed = _frequency(_source(tokenizer))
    cells, exposure_by_language, held_notes, known = {}, {}, {}, {}
    for language in LANGUAGES:
        by_run, seen, familiar, common = _exposures(corpora, language, seeds)
        known[language] = _near_pairs(set.intersection(*exact_keys[language]))
        if not known[language]:
            raise ValueError(f'No exact train key pairs remain for rebinding: {language}')
        exposure_by_language[language] = by_run
        fresh, frequency = _fresh_literals(tokenizer, observed[language], forbidden[language] | seen | RESERVED_TEXT[language])
        modifiers = _MODIFIERS[language]
        held_notes[language] = {}
        for width in WIDTHS:
            scope = f'{language}/{width}'
            simple = fresh[width][:48]
            constituents = {literal for shorter in range(1, width) for literal in fresh[shorter][:100]}
            constituents.update(value for value in familiar
                                if value.isalpha() and len(tokenizer.encode_user_text(' ' + value)) < width)
            composites = [f'{marker} {literal}' for literal in constituents for marker in modifiers
                          if len(tokenizer.encode_user_text(f'{marker} {literal}')) == width
                          and lexical_identity(f'{marker} {literal}') not in seen | forbidden[language]]
            composites = sorted(set(composites), key=lambda word: _rank(scope+'/phrase', word))[:48]
            names = [word for word in familiar if word.isalpha() and len(tokenizer.encode_user_text(word)) == width]
            names.sort(key=lambda word: (word not in common, _rank(scope+'/familiar', word)))
            if len(simple) < 2 or (width > 1 and len(composites) < 2):
                raise ValueError(f'Fresh lexical allocation cannot populate {scope}')
            cells[language, width] = {
                'novel_simple': _pairs(simple, scope+'/simple'),
                'novel_composite': _pairs(composites, scope+'/composite'),
                'familiar_simple': _pairs(names[:48], scope+'/familiar'),
            }
            held_notes[language][width] = {'available_fresh_simple_types': len(fresh[width]),
                                           'selected_fresh_simple_types': len(simple),
                                           'selected_corpus_singletons': sum(frequency[lexical_identity(x)] == 1 for x in simple),
                                           'selected_composite_types': len(composites),
                                           'familiar_types_available': len(names)}
    open_bindings = {(case['language'], _words(key), _words(value)) for case in old_panel['cases']
                     for key, value in case['facts']}
    old_keys = {(case['language'], _words(key)) for case in old_panel['cases']
                for key in (case['query_key'], *(key for key, _ in case['facts']))}
    return cells, exposure_by_language, held_notes, known, trained_bindings | open_bindings, all_keys, old_keys, old_panel


def _hex(index, offset):
    return f'R-{(0x437B89 * index + 0x0F1D29) % (1 << 24):06X}{offset:X}'


def _new_keys(language, index, opaque, similar, rng):
    if opaque:
        return (_hex(8*index, 1), _hex(8*index if similar else 8*index+1, 2),
                _hex(8*index+2, 1), _hex(8*index+3, 1))
    suffix = rng.choice(_SUFFIXES[language])
    left, right = rng.choice(_KEY_PAIRS[language])
    if not similar:
        right = rng.choice([name for name in NAMES[language] if left != name and not _near(left, name)])
    extra = rng.sample([name for name in NAMES[language] if name not in (left, right)], 2)
    return tuple(f'{name} {suffix}' for name in (left, right, *extra))


def _missing_key(left, keys, near_absent, index, old_keys, language):
    # Preserve key type and namespace in both missing controls.
    if left.startswith('R-'):
        options = tuple(left[:-1] + f'{i:X}' for i in range(16)) if near_absent else (_hex(8*index+4, 1),)
    elif near_absent:
        name, surname = left.split(' ', 1)
        alphabet = 'яёюфщэ' if language == 'ru' else 'xyzwqn'
        options = tuple(f'{name}{letter} {surname}' for letter in alphabet)
    else:
        suffix = 'Щеглов' if language == 'ru' else 'Brockwell'
        options = (f'{left.split()[0]} {suffix}',)
    return next(key for key in options if key not in keys and (language, _words(key)) not in old_keys)


def _case(group, language, opaque, facts, query, slot, view, form=None):
    heading, record, ask = form or _FORMS[language]
    context = '\n'.join((heading, *(record.format(key=key, value=value) for key, value in facts)))
    prompt = '\n'.join((context, ask.format(key=query), _DIRECT_RULE[language], _MISSING_RULE[language]))
    position = next((index for index, (key, _) in enumerate(facts) if key == query), None)
    answer = _MISSING[language] if position is None else facts[position][1]
    category = {'base': 'retrieval' if slot == 0 else 'key_swap',
                '3_verified': 'distractor', '4_verified': 'distractor'}.get(view, view)
    return BindingCase(f'{group}-{view}-{slot}', group, 'dev', language, category,
                       'opaque_identifier' if opaque else 'shared_name', query, tuple(facts), None,
                       prompt, answer, view, slot, position, slot, context, None)


def _counterfactuals(group, language, opaque, keys, four, neighbor_replacement):
    answer_values = dict(four)
    left, right = keys[:2]
    swap = tuple((key, answer_values[right] if key == left else answer_values[left] if key == right else value)
                 for key, value in four)
    mutate = tuple((key, neighbor_replacement if key == right else value) for key, value in four)
    changes = (swap, tuple(reversed(four)), mutate)
    return tuple(_case(group, language, opaque, changed, left, 0, view)
                 for view, changed in zip(COUNTERFACTUALS, changes, strict=True))


@lru_cache(maxsize=4)
def _build_dev(tokenizer, seeds):
    cells, exposures, allocation, known, seen_bindings, train_keys, old_keys, old = _design(tokenizer, seeds)
    old_contexts = {(row['language'], tuple(sorted(tuple(fact) for fact in row['facts']))) for row in old['cases']}
    old_prompts = {row['prompt'] for row in old['cases']}
    cases, metadata = [], {}
    used = set(seen_bindings)
    for cell, (language, width) in enumerate(product(LANGUAGES, WIDTHS)):
        pools = cells[language, width]
        choices = Counter()
        for slot in range(32):
            family = ('familiar_simple' if slot >= 24 and pools['familiar_simple'] else
                      'novel_composite' if 16 <= slot < 24 and pools['novel_composite'] else 'novel_simple')
            pool = pools[family]
            pair_index = choices[family] % len(pool)
            choices[family] += 1
            pair = pool[pair_index]
            identities = tuple(lexical_identity(value) for value in pair)
            is_novel = family.startswith('novel')
            composite = family.endswith('composite')
            for similar in (False, True):
                index = cell * 64 + slot * 2 + similar
                group = f'699-dev-{language}-{index:04d}'
                rng = random.Random(699_257 + index * 17_231)
                rebinding = similar and is_novel and slot % 4 == 0
                opaque = not rebinding and slot % 2 == 1
                near_absent = (slot + similar) % 2 == 0
                kind = ('combined' if similar else 'hard_value') if family == 'novel_simple' else (
                    'hard_key' if similar else 'control')
                aux = rng.sample(_AUXILIARY[language], 3)
                count = 2 + (index + cell) % 3
                for _ in range(96):
                    keys = _new_keys(language, index, opaque, similar, rng)
                    if rebinding:
                        keys = (*rng.choice(known[language]), *keys[2:])
                    facts = tuple(zip(keys, (*pair, *aux[:2]), strict=True))
                    bindings = {(language, _words(key), _words(value)) for key, value in facts}
                    train_footprint = [(language, _words(key)) in train_keys for key in keys]
                    if (len(set(keys)) == 4 and _near(*keys[:2]) == similar and not used.intersection(bindings)
                            and not any((language, _words(key)) in old_keys for key in keys)
                            and train_footprint == [rebinding, rebinding, False, False]):
                        used.update(bindings)
                        break
                else:
                    raise ValueError(f'Could not form isolated binding {group}')
                missing = _missing_key(keys[0], keys, near_absent, index, old_keys | train_keys, language)
                reverse_order = [facts[i] for i in rng.sample(range(4), 4)]
                for n_records in sorted({count, 4}):
                    visible = tuple(fact for fact in reverse_order if fact in facts[:n_records])
                    view = 'base' if n_records == 2 else f'{n_records}_verified'
                    cases.extend(_case(group, language, opaque, visible, keys[i], i, view) for i in (0, 1))
                canonical = tuple(fact for fact in reverse_order if fact in facts[:count])
                cases.append(_case(group, language, opaque, canonical, missing, 0, 'absent'))
                interventions = slot % 8 == 0
                if interventions:
                    cases.extend(_counterfactuals(group, language, opaque, keys, tuple(reverse_order), aux[2]))
                metadata[group] = {'language': language, 'key_kind': 'opaque_identifier' if opaque else 'shared_name',
                    'key_novel': not rebinding, 'value_novel': is_novel, 'similar_keys': similar,
                    'composite_values': composite, 'diagnostic_subset': kind, 'value_width': width,
                    'target_value_widths': [width, width], 'bpe_bin': 'one' if width == 1 else 'multi',
                    'canonical_records': count, 'lexical_block': f'699/{language}/{width}/{family}/{pair_index}',
                    'lexical_types': list(identities), 'lexical_sampling_stratum': f'{language}/{width}/{family}',
                    'type_condition': family, 'values': list(pair), 'familiar_rebinding': rebinding,
                    'near_absent': near_absent, 'counterfactuals': list(COUNTERFACTUALS) if interventions else [],
                    'value_exposure': {f'{arm}-{seed}': {field: [row[field][language].get(value, 0) for value in identities]
                                                        for field in ('inputs', 'targets')}
                                       for (arm, seed), row in exposures[language].items()}}
    for case in cases:
        context = (case.language, tuple(sorted(case.facts)))
        if context in old_contexts or case.prompt in old_prompts:
            raise ValueError(f'Open M6.9.8 development overlap at {case.case_id}')
    memo = {'allocation': allocation, 'prior_dev_context_overlap': 0, 'prior_dev_prompt_overlap': 0,
            'prior_dev_binding_overlap': 0, 'prior_dev_key_overlap': 0,
            'holdout_isolation': ('Reserved standalone values excluded using the historical sealed lexical inventory. '
                                  'Held name suffixes, key namespaces, and prompt forms are disjoint by construction. '
                                  'The historical holdout inputs were neither read nor reconstructed.'),
            'familiar_rebinding_scope': ('Both queried keys were present in all historical D0/D1 inventories. '
                                         'Their assigned values are new to historical synthetic grounding. '
                                         'All other factual keys are synthetic-training-disjoint.')}
    return tuple(cases), metadata, memo


def build_panel(split, tokenizer, seeds=TRAINING_SEEDS, groups=None):
    if split != 'dev' or groups not in (None, DEV_GROUPS):
        raise ValueError('Use the committed 512-group development cohort or a verified held lock')
    cases, metadata, _ = _build_dev(tokenizer, tuple(seeds))
    return cases, metadata


def isolation_audit(tokenizer, seeds=TRAINING_SEEDS):
    cases, metadata, memo = _build_dev(tokenizer, tuple(seeds))
    views = Counter((item['language'], item['canonical_records']) for item in metadata.values())
    return {**memo, 'statistics': panel_statistics(cases, metadata),
            'language_by_canonical_records': {f'{lang}/{records}': total for (lang, records), total in sorted(views.items())},
            'familiar_rebinding_groups': sum(item['familiar_rebinding'] for item in metadata.values()),
            'near_absent_groups': sum(item['near_absent'] for item in metadata.values()),
            'counterfactual_groups': sum(bool(item['counterfactuals']) for item in metadata.values())}


def validate_geometry(cases, metadata, tokenizer):
    type_blocks = {}
    for item in metadata.values():
        for value in item['lexical_types']:
            key = item['language'], value
            if type_blocks.setdefault(key, item['lexical_block']) != item['lexical_block']:
                raise ValueError(f'Cross-block evaluation value {key}')
    for case in cases:
        doc = encode_document(tokenizer, case.messages)
        if doc['prompt_tokens'] + 16 > 256:
            raise ValueError(f'Prompt exceeds the qualified generation geometry: {case.case_id}')
        if case.view != 'absent' and int(sum(doc['labels'] != -100)) - 1 != metadata[case.group_id]['value_width']:
            raise ValueError(f'Reference value crosses the requested answer BPE width: {case.case_id}')


def held_recipe(old_holdout, groups, metadata_pins):
    """Freeze only descriptions and pins. Never open the old held fixture here."""
    if old_holdout['groups'] != 1024 or groups not in EXTENSION_OPTIONS:
        raise ValueError('The extension recipe anchors the original 1024-group sealed cohort')
    return {'kind': 'alice.m699.closed-held-extension.v1', 'groups': groups, 'original_groups': 1024,
            'extension_groups': groups - 1024, 'original_panel': old_holdout, 'input_pins': metadata_pins,
            'generator': 'training.m698_panels._factual_plan("holdout", ..., groups)',
            'prefix_contract': ('Preserve all 1024 original groups byte-for-byte when materializing after an eligible '
                                'lock. Extend by complete 256-group blocks in the same frozen design. Shared lexical '
                                'pairs retain the same lexical block identifiers across the original and extension.')}


def audit_training_overlap(tokenizer, inventories, seeds=TRAINING_SEEDS):
    """Check time-of-freeze D2 inventories against this dev and existing held reservations."""
    seeds = tuple(seeds)
    if set(inventories) != {str(seed) for seed in seeds}:
        raise ValueError('Expected one actual training inventory for every paired seed')
    cases, metadata, _ = _build_dev(tokenizer, seeds)
    lexicon, _, _, _, _, _, _ = _references(seeds)
    held = {(language, lexical_identity(value)) for language, by_width in lexicon['pools']['holdout'].items()
            for values in by_width.values() for value in values}
    novel = {(item['language'], value) for item in metadata.values() if item['value_novel']
             for value in item['lexical_types']}
    bindings = {(case.language, _words(key), _words(value)) for case in cases for key, value in case.facts}
    novel_keys = {(case.language, _words(case.query_key)) for case in cases
                  if case.view == 'absent' or metadata[case.group_id]['key_novel']}
    known = defaultdict(set)
    for case in cases:
        if metadata[case.group_id]['familiar_rebinding'] and case.view == '4_verified':
            known[case.group_id].add((case.language, _words(case.query_key)))
    output = {}
    for seed, inventory in inventories.items():
        values = {(language, lexical_identity(value)) for language, items in inventory['values'].items() for value in items}
        train_keys = {(language, _words(key)) for language, keys in inventory['keys'].items() for key in keys}
        train_bindings = {(language, _words(key), _words(value)) for language, pairs in inventory['bindings'].items()
                          for key, value in pairs}
        overlap = {'dev_novel_target_types': len(novel & values), 'old_held_novel_reservations': len(held & values),
                   'dev_exact_bindings': len(bindings & train_bindings), 'dev_novel_query_keys': len(novel_keys & train_keys)}
        if any(overlap.values()):
            raise ValueError(f'D2 split contamination on seed {seed}: {overlap}')
        output[seed] = {**overlap, 'rebinding_groups_both_keys_seen_in_d2': sum(keys <= train_keys for keys in known.values()),
                        'rebinding_groups_one_or_both_keys_seen_in_d2': sum(bool(keys & train_keys) for keys in known.values())}
    return output
