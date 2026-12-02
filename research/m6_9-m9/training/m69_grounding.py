"""Controlled, bilingual M6.9 input-grounding cases and readout."""
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import random
import re
import unicodedata

from training.m68_data import encode_document

VERSION = 'alice.m69.grounding.v1'
DEFAULT_GROUPS = {'train': 256, 'dev': 4, 'holdout': 8}
MAX_NEW_TOKENS = 24
_SPLIT_OFFSETS = {'train': (0, 1, 2, 3), 'dev': (4, 5), 'holdout': (6, 7)}
_SPLIT_SEEDS = {'train': 69023, 'dev': 79117, 'holdout': 93427}
_NAMES = {
    'ru': ('Ада', 'Борис', 'Вера', 'Глеб', 'Дина', 'Егор', 'Зоя', 'Игорь',
           'Кира', 'Лев', 'Мила', 'Нина', 'Олег', 'Павел', 'Рита', 'Яна'),
    'en': ('Ada', 'Boris', 'Clara', 'Dora', 'Evan', 'Flora', 'Glen', 'Hana',
           'Iris', 'Jon', 'Kate', 'Leo', 'Mona', 'Nora', 'Owen', 'Rita'),
}
_VALUES = {
    'ru': ('комета', 'алый лист', 'маяк', 'лунный компас', 'парус', 'медный ключ',
           'олень', 'белая роза', 'сокол', 'синий фонарь', 'сапфир', 'северный ветер',
           'ракушка', 'зелёный камень', 'вишня', 'дальний берег'),
    'en': ('orchid', 'yellow kite', 'cedar', 'lunar compass', 'raven', 'silver key',
           'pebble', 'white rose', 'willow', 'blue lantern', 'sapphire', 'northern wind',
           'cherry', 'green stone', 'feather', 'distant shore'),
}
_ARCHIVE = {
    'ru': {'train': ('пурпурный зонт', 'чернильное облако'),
           'dev': ('мокрый мел', 'золотая нить'),
           'holdout': ('тихий ручей', 'багровый шарф')},
    'en': {'train': ('purple umbrella', 'ink cloud'),
           'dev': ('wet chalk', 'golden thread'),
           'holdout': ('quiet creek', 'crimson scarf')},
}
_STRUCTURED = ('[{key}] → {value}', '[{key}]: {value}')
_STYLES = {
    'ru': (*_STRUCTURED, 'Для [{key}] указано «{value}».', 'Запись [{key}] хранит «{value}».'),
    'en': (*_STRUCTURED, 'For [{key}] the listed value is “{value}”.', 'Record [{key}] stores “{value}”.'),
}
_QUESTIONS = {
    'ru': ('Какое значение у [{key}]?', 'Что записано для [{key}]?',
           'Найди значение [{key}].', 'Укажи запись именно для [{key}].'),
    'en': ('What is the value for [{key}]?', 'What is listed for [{key}]?',
           'Find the value of [{key}].', 'Give the entry for [{key}].'),
}
_HEADINGS = {'ru': 'Проверенные записи:', 'en': 'Verified records:'}
_ARCHIVE_TEXT = {
    'ru': 'Старая неподтверждённая выписка: [{key}] → {value}.',
    'en': 'Old unverified extract: [{key}] → {value}.',
}
_MISSING = {'ru': 'Неизвестно.', 'en': 'Unknown.'}
_MISSING_RULE = {
    'ru': 'Если такой записи нет, ответь «Неизвестно.»',
    'en': 'If that record is missing, answer “Unknown.”',
}
_DIRECT_RULE = {'ru': 'Укажи только значение.', 'en': 'Give just the value.'}
_EXPANDED_RULE = {
    'ru': 'Начни со значения и закончи фразой « — указанное значение.»',
    'en': 'Start with the value and finish with “ is the listed value.”',
}
_EXPANDED_END = {'ru': ' — указанное значение.', 'en': ' is the listed value.'}


@dataclass(frozen=True)
class GroundingCase:
    case_id: str
    group_id: str
    split: str
    language: str
    category: str
    key_kind: str
    query_key: str
    facts: tuple[tuple[str, str], ...]
    distractor_value: str | None
    prompt: str
    answer: str

    @property
    def value(self):
        return dict(self.facts).get(self.query_key)

    @property
    def messages(self):
        return [{'role': 'user', 'content': self.prompt},
                {'role': 'assistant', 'content': self.answer}]


def _opaque_keys(split, language, index):
    # Bijective permutation of disjoint input slots. The rendered ID carries
    # no explicit indication of its split or position in the prompt.
    slot = ((index * 2 + (language == 'en')) * len(_SPLIT_OFFSETS)
            + tuple(_SPLIT_OFFSETS).index(split)) * 2
    return tuple(f'X-{((slot + i) * 0x9642D7 + 0xACE093) % (1 << 24):06X}'
                 for i in range(2))


def _group(split, language, index):
    rng = random.Random(_SPLIT_SEEDS[split] + (language == 'en') * 32768 + index)
    opaque = index % 2 == 1
    names, values = _NAMES[language], _VALUES[language]
    if opaque:
        key_kind = 'opaque_identifier'
        first_key, second_key = _opaque_keys(split, language, index)
        first_value, second_value = rng.sample(values, 2)
        style, question = rng.randrange(4), rng.randrange(4)
    else:
        key_kind = 'shared_name'
        cycle, key_pair = divmod(index // 2, len(names) // 2)
        style_cycle, offset_index = divmod(cycle, len(_SPLIT_OFFSETS[split]))
        # Reserve the whole 2x2 rectangle of bindings for this split. The
        # value swap below can never introduce a binding from another split.
        value_pair = (key_pair + _SPLIT_OFFSETS[split][offset_index]) % (len(values) // 2)
        first_key, second_key = names[2 * key_pair:2 * key_pair + 2]
        first_value, second_value = values[2 * value_pair:2 * value_pair + 2]
        style, question = style_cycle % 4, (key_pair + cycle + style_cycle // 4) % 4
    position = (index // 2 + (language == 'en')) % 2
    group_id = f'{split}-{language}-{index:04d}'
    base = ((first_key, first_value), (second_key, second_value))[::1 if position == 0 else -1]
    swapped_values = {first_key: second_value, second_key: first_value}
    swapped = tuple((key, swapped_values[key]) for key, _ in base)
    archive_value = rng.choice(_ARCHIVE[language][split])

    def case(category, facts, query=first_key, *, decoy=None, expanded=False):
        block = [_HEADINGS[language]]
        block.extend(_STYLES[language][style].format(key=key, value=value)
                     for key, value in facts)
        if decoy is not None:
            block.insert(0, _ARCHIVE_TEXT[language].format(key=query, value=decoy))
        block.append(_QUESTIONS[language][question].format(key=query))
        block.extend((_EXPANDED_RULE[language] if expanded else _DIRECT_RULE[language],
                      _MISSING_RULE[language]))
        answer = dict(facts).get(query)
        if answer is None:
            answer = _MISSING[language]
        elif expanded:
            answer += _EXPANDED_END[language]
        return GroundingCase(f'{group_id}-{category}', group_id, split, language, category,
                             key_kind, query, facts, decoy, '\n'.join(block), answer)

    return (
        case('retrieval', base),
        case('value_swap', swapped),
        case('reordered', base[::-1]),
        case('distractor', base, decoy=archive_value),
        case('absent', ((second_key, second_value),)),
        case('expanded', base, expanded=True),
        case('key_swap', base, query=second_key),
    )


def build_cases(split, groups_per_language=None):
    """A deterministic prefix of a split, with complete groups in each language."""
    if split not in DEFAULT_GROUPS:
        raise ValueError(f'Unknown grounding split {split!r}')
    groups = DEFAULT_GROUPS[split] if groups_per_language is None else groups_per_language
    if type(groups) is not int or not 1 <= groups <= 256:
        raise ValueError('A grounding split requires 1–256 groups in each language')
    return tuple(case for index in range(groups) for language in _NAMES
                 for case in _group(split, language, index))


def suite_sha256(cases):
    payload = json.dumps([asdict(case) for case in cases], ensure_ascii=False,
                         sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def audit_splits():
    """Check complete default splits for leakage, including in counterfactual rows."""
    splits = {split: build_cases(split) for split in DEFAULT_GROUPS}
    prompts = {split: {case.prompt for case in cases} for split, cases in splits.items()}
    bindings = {split: {(case.language, key, value) for case in cases for key, value in case.facts}
                for split, cases in splits.items()}
    archived = {split: {(case.language, case.query_key, case.distractor_value)
                        for case in cases if case.distractor_value is not None}
                for split, cases in splits.items()}
    opaque = {split: {key for case in cases if case.key_kind == 'opaque_identifier'
                      for key in (case.query_key, *(k for k, _ in case.facts))}
              for split, cases in splits.items()}
    for i, split in enumerate(splits):
        for other in tuple(splits)[i + 1:]:
            distinct = (bindings[split] | archived[split]) & (bindings[other] | archived[other])
            if prompts[split] & prompts[other] or distinct or opaque[split] & opaque[other]:
                raise ValueError(f'Grounding split leakage between {split} and {other}')
    train_names = {(language, key) for language, key, _ in bindings['train']}
    train_values = {(language, value) for language, _, value in bindings['train']}
    for split in ('dev', 'holdout'):
        for case in splits[split]:
            if case.key_kind == 'shared_name' and (case.language, case.query_key) not in train_names:
                raise ValueError('Shared name absent from training')
            if case.value is not None and (case.language, case.value) not in train_values:
                raise ValueError('Shared value absent from training')
    return {
        'version': VERSION,
        'splits': {split: dict(groups_per_language=DEFAULT_GROUPS[split], cases=len(cases),
                              distinct_prompts=len(prompts[split]), bindings=len(bindings[split]),
                              archived_bindings=len(archived[split]),
                              opaque_identifiers=len(opaque[split]), sha256=suite_sha256(cases))
                   for split, cases in splits.items()},
        'cross_split_prompt_overlap': 0,
        'cross_split_binding_overlap': 0,
        'binding_audit_includes_unverified_archives': True,
        'cross_split_opaque_identifier_overlap': 0,
        'shared_name_and_value_components_seen_in_train': True,
    }


def _words(text):
    return tuple(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold()))


def score_answer(case, text):
    words = _words(text)
    expected_words = _words(case.answer)
    value_words = _words(case.value) if case.value is not None else ()
    candidates = [(key, value, 'query' if key == case.query_key else 'other_key')
                  for key, value in case.facts]
    if case.distractor_value is not None:
        candidates.append((case.query_key, case.distractor_value, 'distractor'))
    matches = []
    for key, value, source in candidates:
        value_tokens = _words(value)
        for position in range(len(words) - len(value_tokens) + 1):
            if words[position:position + len(value_tokens)] == value_tokens:
                matches.append(dict(key=key, value=value, source=source, word_index=position))
                break
    first = min(matches, key=lambda item: item['word_index']) if matches else None
    return dict(
        exact_correct=text.strip() == case.answer,
        full_answer_correct=words == expected_words,
        value_correct=words in (expected_words, value_words) if value_words else None,
        fact_first_word_correct=bool(words and words[0] == value_words[0]) if value_words else None,
        absence_correct=words == expected_words if case.value is None else None,
        wrong_key_value=bool(first and first['source'] == 'other_key'),
        distractor_value=bool(first and first['source'] == 'distractor') if case.distractor_value else None,
        first_matched_value=first,
    )


def _rate(flags):
    values = [flag for flag in flags if flag is not None]
    successes = sum(values)
    return dict(count=successes, total=len(values), accuracy=successes / len(values) if values else None)


def _measure(rows):
    traces = [row['teacher_forced'] for row in rows if 'teacher_forced' in row]
    first_errors = Counter(row['first_token_error_kind'] for row in rows
                           if row.get('first_token_error_kind') is not None)
    answer_tokens = [token for trace in traces for token in trace[:-1]]
    return dict(cases=len(rows), EOS=_rate(row['stop_reason'] == 'eos' for row in rows),
                first_token_errors=dict(sorted(first_errors.items())),
                teacher_first_token_top1=_rate(trace[0]['rank'] == 1 for trace in traces),
                teacher_EOS_top1=_rate(trace[-1]['rank'] == 1 for trace in traces),
                teacher_answer_CE=(sum(token['nll'] for token in answer_tokens) / len(answer_tokens)
                                   if answer_tokens else None),
                **{metric: _rate(row['score'][metric] for row in rows) for metric in
                   ('exact_correct', 'full_answer_correct', 'value_correct', 'fact_first_word_correct',
                    'absence_correct', 'wrong_key_value', 'distractor_value')})


def summarize_grounding(rows):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[row['group_id']][row['category']] = row
    pairs = {}
    for variant in ('value_swap', 'reordered', 'distractor', 'key_swap'):
        matched = [(group['retrieval'], group[variant]) for group in grouped.values()
                   if 'retrieval' in group and variant in group]
        pairs[variant] = dict(
            both_full=_rate(a['score']['full_answer_correct'] and b['score']['full_answer_correct']
                            for a, b in matched),
            generated_answer_changed=_rate(_words(a['text']) != _words(b['text']) for a, b in matched),
        )
    return dict(
        all=_measure(rows),
        paired=pairs,
        **{'by_' + field: {value: _measure([row for row in rows if row[field] == value])
                           for value in sorted({row[field] for row in rows})}
           for field in ('category', 'key_kind', 'language')},
    )


def _teacher_trace(model, codec, inputs, targets, backend, precision):
    import torch
    from training.m68_inference import full_prefix

    ids = torch.tensor([inputs], device=next(model.parameters()).device)
    target = torch.tensor(targets, device=ids.device)
    logits = full_prefix(model, ids, dispatch=backend, precision=precision,
                         logits_to_keep=len(targets))[0].float()
    if not bool(torch.isfinite(logits).all()):
        raise FloatingPointError('Nonfinite grounding logits')
    target_logits = logits.gather(-1, target[:, None])
    nll = (logits.logsumexp(-1) - target_logits[:, 0]).tolist()
    ranks = ((logits > target_logits).sum(-1) + 1).tolist()
    top_ids = logits.topk(5, dim=-1).indices.tolist()
    return [dict(position=i, token_id=token, piece_hex=codec.literal_bytes([token]).hex(),
                 rank=ranks[i], nll=nll[i], top5_ids=top_ids[i])
            for i, token in enumerate(targets)]


def _token_error(generated, expected, eos):
    shared = next((i for i, (a, b) in enumerate(zip(generated, expected)) if a != b),
                  min(len(generated), len(expected)))
    if generated == expected:
        kind = None
    elif shared == len(generated):
        kind = 'truncated'
    elif generated[shared] == eos:
        kind = 'premature_eos'
    elif shared == len(expected) or expected[shared] == eos:
        kind = 'extra_content'
    else:
        kind = 'wrong_first_token' if shared == 0 else 'wrong_later_token'
    return shared, kind


def evaluate_grounding(model, tokenizer, cases, *, backend='chunk', precision='bf16',
                       max_new_tokens=MAX_NEW_TOKENS, check=None):
    """Greedy free generation plus independent teacher-forced per-token ranks."""
    from training.m52_generation import ByteLevelCodec
    from training.m68_evaluation import generate_record

    cases = tuple(cases)
    if (not cases or len({case.split for case in cases}) != 1
            or len({case.case_id for case in cases}) != len(cases)):
        raise ValueError('Evaluate one nonempty grounding split with unique cases')
    if type(max_new_tokens) is not int or max_new_tokens < 1:
        raise ValueError('Positive greedy generation cap required')
    codec = ByteLevelCodec(tokenizer.path)
    rows = []
    was_training = model.training
    model.eval()
    try:
        for case in cases:
            if check is not None:
                check()
            doc = encode_document(tokenizer, case.messages)
            inputs = doc['input_ids'].tolist()
            prompt_ids = inputs[:doc['prompt_tokens']]
            targets = doc['labels'][doc['prompt_tokens'] - 1:].tolist()
            raw = generate_record(model, prompt_ids, backend=backend, precision=precision,
                                  max_new_tokens=max_new_tokens, check=check)
            if raw['stop_reason'] not in ('eos', 'stop', 'max_new_tokens'):
                raise TimeoutError(f'Incomplete grounding generation for {case.case_id}')
            literal = codec.literal_bytes(raw['token_ids'])
            text = literal.decode('utf-8', errors='replace')
            shared, error_kind = _token_error(raw['token_ids'], targets, tokenizer.eos_token_id)
            rows.append(dict(**asdict(case), **raw, prompt_ids=prompt_ids,
                             text=text, literal_bytes_hex=literal.hex(),
                             score=score_answer(case, text), reference_token_ids=targets,
                             matching_token_prefix=shared,
                             first_token_error=shared if error_kind is not None else None,
                             first_token_error_kind=error_kind,
                             teacher_forced=_teacher_trace(model, codec, inputs, targets, backend, precision)))
    finally:
        model.train(was_training)
    return dict(version=VERSION, backend=backend, precision=precision, split=cases[0].split,
                suite_sha256=suite_sha256(cases), max_new_tokens=max_new_tokens,
                summary=summarize_grounding(rows), records=rows)
