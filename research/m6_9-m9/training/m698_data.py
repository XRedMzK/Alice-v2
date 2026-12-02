"""M6.9.8 lexical substitution on the exact frozen D0 grounding skeletons."""

from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import random

from training.m68_evaluation import ROOT
from training.m691_protocol import checked_ref, digest, read
from training.m694_data import TrainingStream
from training.m697_data import HardGroundingStream, TRAINING_SEEDS, TRAINING_STEPS
from training.m698_lexicon import LANGUAGES, lexical_geometry, lexical_identity, lexical_inventory
from training.m69_grounding import _EXPANDED_END, _HEADINGS, _MISSING, _STYLES, suite_sha256


D0_FREEZE = ROOT / 'experiments/m6_9_7/freeze-v1.json'


def _record_style(case):
    for style, template in enumerate(_STYLES[case.language]):
        context = '\n'.join((_HEADINGS[case.language], *(
            template.format(key=key, value=value) for key, value in case.facts)))
        if context == case.context:
            return style, template
    raise ValueError(f'Unsupported frozen D0 template in {case.case_id}')


def _suffix(case):
    """Preserve the exact assistant format already represented in D0."""
    if case.value is None and case.answer == _MISSING[case.language]:
        return None
    if case.answer == case.value:
        return ''
    if case.value and case.answer == case.value + _EXPANDED_END[case.language]:
        return _EXPANDED_END[case.language]
    raise ValueError(f'Unsupported frozen D0 answer in {case.case_id}')


def _bindings(case):
    _, template = _record_style(case)
    size = len(case.context)
    if case.prompt[size:size + 1] != '\n' or not case.prompt.startswith(case.context):
        raise ValueError(f'Prompt changed outside canonical context in {case.case_id}')
    return template, case.prompt[size:], _suffix(case)


def skeleton_sha256(cases):
    """Hash all nonlexical fields and within-group value correspondence."""
    slot_maps = defaultdict(dict)
    rows = []
    for case in cases:
        slots = slot_maps[case.group_id]
        style, tail, suffix = _bindings(case)
        facts = [(key, slots.setdefault(value, len(slots))) for key, value in case.facts]
        rows.append((case.case_id, case.group_id, case.split, case.language, case.category, case.key_kind, case.view,
                     case.query_key, case.key_slot, case.position, case.focal_slot, case.archive_key,
                     case.distractor_value, style, tail, suffix, facts))
    return digest(rows)


class LexicallyDiverseHardStream:
    """Retain the D0 row mechanics, replace eligible one-word lexical types only."""

    def __init__(self, tokenizer, seed):
        if seed not in TRAINING_SEEDS:
            raise ValueError('Use one of the paired M6.9.7 seeds')
        self.tokenizer = tokenizer
        self.seed = seed
        self.step = 0
        self.rng = random.Random(seed + 698_031)
        self.reference = None
        self.counts = Counter()
        self.input_length_delta = Counter()
        self.changed_row_lengths = Counter()
        self.binding_ids = set()
        self.type_groups = Counter()
        self.one_shot = set()
        self.candidate_repeated, self.candidate_unique = self._prepare(lexical_inventory(tokenizer))

    def _prepare(self, catalog):
        repeated, unique = defaultdict(list), defaultdict(list)
        for language in LANGUAGES:
            for width, values in catalog['pools']['train'][language].items():
                buckets = defaultdict(list)
                for value in values:
                    _, leading = lexical_geometry(self.tokenizer, language, value)
                    buckets[leading].append((value, lexical_identity(value)))
                for leading, choices in buckets.items():
                    # These words never leave the one-shot reserve once chosen.
                    quota = min(40, len(choices)//8) if width >= 2 else 0
                    key = (language, width, leading)
                    universal = (language, width, None)
                    unique[key].extend(choices[:quota])
                    unique[universal].extend(choices[:quota])
                    repeated[key].extend(choices[quota:])
                    repeated[universal].extend(choices[quota:])
        return dict(repeated), dict(unique)

    def _sample(self, choices, forbidden, language, keys, *, unique=False):
        def eligible(candidate):
            _, form = candidate
            return (form not in forbidden and (not unique or (language, form) not in self.one_shot)
                    and all((language, key, form) not in self.binding_ids for key in keys))

        picks = self.rng.sample(choices, min(16, len(choices)))
        valid = [pick for pick in picks if eligible(pick)]
        if valid:
            return min(valid, key=lambda pair: self.type_groups[language, pair[1]])
        return next((pick for pick in choices if eligible(pick)), None)

    def _group_mapping(self, cases):
        first = cases[0]
        language = first.language
        style, _ = _record_style(first)
        group_number = int(first.group_id.rsplit('-', 1)[1])
        seen_by_type = defaultdict(set)
        for case in cases:
            if case.language != language or case.distractor_value is not None:
                raise ValueError('Expected one pure-language D0 training group')
            for key, value in case.facts:
                seen_by_type[value].add(lexical_identity(key))
        original = set(map(lexical_identity, seen_by_type))
        forbidden = set(original)
        changed = {}
        one_shot_due = group_number % 5 == 0
        for slot, (value, keys) in enumerate(seen_by_type.items()):
            width, leading = lexical_geometry(self.tokenizer, language, value)
            form = lexical_identity(value)
            if ' ' in value or not 1 <= width <= 4:
                self.counts['unchanged_outside_short_one_word_scope'] += 1
                continue
            # Deterministic 1/8 passthrough supports measured familiar controls.
            if (group_number + slot + self.seed) % 8 == 0:
                self.counts['unchanged_familiar_anchor'] += 1
                continue
            geometry = (language, width, leading if style in (0, 1) else None)
            options = self.candidate_unique.get(geometry, ())
            pick = self._sample(options, forbidden, language, keys, unique=True) if one_shot_due else None
            if pick is not None:
                self.one_shot.add((language, pick[1]))
                one_shot_due = False
            else:
                options = self.candidate_repeated.get(geometry, ())
                pick = self._sample(options, forbidden, language, keys)
            if pick is None:
                self.counts[f'unchanged_no_matching_context_bpe/{language}/{width}/{leading}'] += 1
                continue
            new_value, new_form = pick
            changed[value] = new_value
            forbidden.add(new_form)
            self.counts[f'changed/{language}/{width}'] += 1
        used = set()
        for value, keys in seen_by_type.items():
            form = lexical_identity(changed.get(value, value))
            for key in keys:
                binding = (language, key, form)
                if binding in self.binding_ids:
                    raise ValueError(f'Lexical substitution reused a key/value binding: {first.group_id}')
                self.binding_ids.add(binding)
            used.add(form)
        self.type_groups.update((language, form) for form in used)
        return changed

    def _remap_case(self, case, replacements):
        record, tail, suffix = _bindings(case)
        facts = tuple((key, replacements.get(value, value)) for key, value in case.facts)
        context = '\n'.join((_HEADINGS[case.language], *(
            record.format(key=key, value=value) for key, value in facts)))
        answer = _MISSING[case.language] if suffix is None else dict(facts)[case.query_key] + suffix
        updated = replace(case, facts=facts, answer=answer, context=context, prompt=context + tail)
        if updated != case:
            self.counts['changed_rows'] += 1
        return updated

    def remap(self, step, cases):
        if type(step) is not int or step != self.step:
            raise ValueError('Request successive zero-indexed M6.9.8 packets')
        cases = tuple(cases)
        if len(cases) != 14 or len({case.group_id for case in cases}) != 3 or any(
                case.split != 'train' or not case.group_id.startswith(f'697-train-{self.seed}-') for case in cases):
            raise ValueError('Expected exactly one frozen D0 packet for this seed')
        groups = defaultdict(list)
        for case in cases:
            groups[case.group_id].append(case)
        maps = {group: self._group_mapping(rows) for group, rows in groups.items()}
        updated = tuple(self._remap_case(case, maps[case.group_id]) for case in cases)
        if skeleton_sha256(updated) != skeleton_sha256(cases):
            raise ValueError(f'Nonlexical packet change at step {step + 1}')
        old_supervised = new_supervised = 0
        for old, new in zip(cases, updated, strict=True):
            encode = self.tokenizer.encode_user_text
            old_prompt, new_prompt = (len(encode(case.prompt)) for case in (old, new))
            old_response, new_response = (len(encode(case.answer)) for case in (old, new))
            if old_response != new_response or 1 + new_prompt + new_response > 256:
                raise ValueError(f'Geometry or supervised length changed in {new.case_id}')
            delta = new_prompt - old_prompt
            self.input_length_delta[delta] += 1
            if delta:
                self.changed_row_lengths[old.language, old.view] += 1
            old_supervised += old_response + 1
            new_supervised += new_response + 1
        self.counts.update(old_supervised_targets=old_supervised, supervised_targets=new_supervised,
                           groups=len(groups), rows=len(cases))
        self.step += 1
        return updated

    def packet(self, step, *, target_tokens=None, target_expanded=None):
        if self.reference is None:
            self.reference = HardGroundingStream(self.tokenizer, self.seed)
        return self.remap(step, self.reference.packet(step, target_tokens=target_tokens,
                                                      target_expanded=target_expanded))

    def coverage(self):
        return {
            'steps': self.step,
            **dict(self.counts),
            'input_length_delta_histogram': dict(sorted(self.input_length_delta.items())),
            'changed_row_lengths_by_language_and_view': {'/'.join(key): value for key, value in self.changed_row_lengths.items()},
            'unique_key_value_bindings': len(self.binding_ids),
            'reserved_one_shot_types': {lang: sum(key[0] == lang for key in self.one_shot) for lang in LANGUAGES},
            'reserved_one_shot_verified': all(self.type_groups[key] == 1 for key in self.one_shot),
        }


def paired_packets(tokenizer, seed, steps=TRAINING_STEPS):
    """Independently replay exactly the frozen D0 stream and derive D1."""
    frozen = read(D0_FREEZE)
    old = TrainingStream(tokenizer, seed=seed)
    control = HardGroundingStream(tokenizer, seed)
    trial = LexicallyDiverseHardStream(tokenizer, seed)
    reference = checked_ref(frozen['schedules'][str(seed)]['grounding']['hard']['records'])
    with reference.open(encoding='utf-8') as manifest:
        for index in range(steps):
            old_rows = old.packet(index)[1]
            budget = sum(len(tokenizer.encode_user_text(case.answer)) + 1 for case in old_rows)
            expanded = sum(case.view == 'expanded' for case in old_rows)
            d0 = control.packet(index, target_tokens=budget, target_expanded=expanded)
            approved = json.loads(next(manifest))
            if approved['step'] != index + 1 or approved['suite_sha256'] != suite_sha256(d0):
                raise ValueError(f'D0 replay differs from M6.9.7 at seed {seed} step {index + 1}')
            yield d0, trial.remap(index, d0), trial


class _Exposure:
    def __init__(self):
        self.inputs = {lang: Counter() for lang in LANGUAGES}
        self.targets = {lang: Counter() for lang in LANGUAGES}
        self.groups = {lang: Counter() for lang in LANGUAGES}
        self.type_by_width = defaultdict(set)
        self.supervised_tokens = 0
        self.total_input_tokens = 0
        self.expanded_rows = 0
        self.stream = hashlib.sha256()
        self.skeleton = hashlib.sha256()

    def update(self, cases, tokenizer):
        self.stream.update(bytes.fromhex(suite_sha256(cases)))
        self.skeleton.update(bytes.fromhex(skeleton_sha256(cases)))
        group_presence = defaultdict(set)
        for case in cases:
            language = case.language
            response_tokens = len(tokenizer.encode_user_text(case.answer))
            self.supervised_tokens += response_tokens + 1
            prefix = 'Пользователь: ' + case.prompt + '\nАлиса: '
            self.total_input_tokens += 1 + len(tokenizer.encode_user_text(prefix)) + response_tokens
            self.expanded_rows += case.category == 'expanded'
            for _, text in case.facts:
                key = lexical_identity(text)
                self.inputs[language][key] += 1
                group_presence[language, case.group_id].add(key)
                width = lexical_geometry(tokenizer, language, text)[0]
                if ' ' not in text:
                    self.type_by_width[language, width].add(key)
            if case.value is not None:
                self.targets[language][lexical_identity(case.value)] += 1
        for (language, _), seen in group_presence.items():
            self.groups[language].update(seen)

    def result(self):
        return {'inputs': {key: dict(value) for key, value in self.inputs.items()},
                'targets': {key: dict(value) for key, value in self.targets.items()},
                'input_groups': {key: dict(value) for key, value in self.groups.items()},
                'simple_input_types_by_bpe': {f'{lang}/{width}': len(values) for (lang, width), values in self.type_by_width.items()},
                'supervised_targets': self.supervised_tokens, 'input_tokens': self.total_input_tokens,
                'expanded_rows': self.expanded_rows, 'stream_sha256': self.stream.hexdigest(),
                'skeleton_sha256': self.skeleton.hexdigest()}


@lru_cache(maxsize=4)
def corpus_inventory(tokenizer, seeds=TRAINING_SEEDS):
    """Count exact D0/D1 fact-input and supervised factual-value exposure maps."""
    observed = {'D0': {}, 'D1': {}}
    catalogs = lexical_inventory(tokenizer)['pools']
    reserved = {language: {
        lexical_identity(value) for split in ('dev', 'holdout')
        for bucket in catalogs[split][language].values() for value in bucket
    } for language in LANGUAGES}
    for seed in seeds:
        d0, d1 = _Exposure(), _Exposure()
        for left, right, stream in paired_packets(tokenizer, seed):
            d0.update(left, tokenizer)
            d1.update(right, tokenizer)
        baseline, trial = d0.result(), d1.result()
        for result in (baseline, trial):
            if any((set(result['inputs'][lang]) | set(result['targets'][lang])) & reserved[lang]
                   for lang in LANGUAGES):
                raise ValueError(f'Held lexical type appears in training for seed {seed}')
        if (baseline['supervised_targets'] != 82658 or trial['supervised_targets'] != 82658
                or baseline['expanded_rows'] != trial['expanded_rows']
                or baseline['skeleton_sha256'] != trial['skeleton_sha256']):
            raise ValueError(f'Mismatched D0/D1 budget or skeleton for seed {seed}')
        observed['D0'][seed] = baseline
        observed['D1'][seed] = {**trial, 'coverage': stream.coverage()}
    return observed
