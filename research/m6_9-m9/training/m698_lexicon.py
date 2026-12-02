"""Measured whole-word BPE inventory and disjoint lexical-transfer reservations."""

from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from pathlib import Path
import re
import unicodedata

from training.m68_evaluation import ROOT, ref
from training.m691_protocol import checked_ref
from training.m697_data import _catalog
from training.m69_grounding import _EXPANDED_END


LANGUAGES = ('ru', 'en')
WIDTHS = (1, 2, 3, 4)
WORD_PATTERNS = {
    'ru': re.compile(r'(?<!\w)[а-яёА-ЯЁ]{2,18}(?!\w)'),
    'en': re.compile(r'(?<!\w)[A-Za-z]{2,18}(?!\w)'),
}
RESERVED_TEXT = {
    'ru': {'неизвестно', 'алиса', 'пользователь', 'нет', 'да', 'зд', 'пр', 'го'},
    'en': {'unknown', 'alice', 'user', 'assistant', 'yes', 'no', 'true', 'false', 'null'},
}


def lexical_identity(value):
    return ' '.join(unicodedata.normalize('NFC', value).casefold().split())


@lru_cache(maxsize=65536)
def lexical_geometry(tokenizer, language, value):
    """Return standalone and space-prefixed widths if expansion keeps the exact prefix."""
    direct = tokenizer.encode_user_text(value)
    expanded = tokenizer.encode_user_text(value + _EXPANDED_END[language])
    suffix = tokenizer.encode_user_text(_EXPANDED_END[language])
    if expanded != direct + suffix:
        raise ValueError(f'Expanded answer BPE crosses the value boundary: {language}/{value}')
    return len(direct), len(tokenizer.encode_user_text(' ' + value))


def _source(tokenizer):
    paths = tokenizer.manifest['source_files']
    if len(paths) != 1 or paths[0]['declared_split'] != 'train':
        raise ValueError('Expected the qualified tokenizer trained on one local text source')
    source = paths[0]
    path = Path(source['path'])
    if not path.is_relative_to(ROOT):
        raise ValueError('Tokenizer source must resolve inside the local workspace')
    pin = {key: source[key] for key in ('bytes', 'sha256')}
    return checked_ref({**pin, 'path': str(path.relative_to(ROOT))})


def _frequency(path):
    result = {lang: Counter() for lang in LANGUAGES}
    with path.open(encoding='utf-8') as stream:
        for line in stream:
            line = unicodedata.normalize('NFC', line)
            for language, expression in WORD_PATTERNS.items():
                result[language].update(expression.findall(line))
    return result


def _hash_order(language, width, value):
    return hashlib.sha256(f'698-lexical-v1\0{language}\0{width}\0{value}'.encode()).digest()


@lru_cache(maxsize=4)
def lexical_inventory(tokenizer):
    """Allocate a case-folded type to exactly one train, dev, or held pool."""
    source = _source(tokenizer)
    observed = _frequency(source)
    baseline, old_panels = _catalog(tokenizer)
    entries = {}
    pools = {part: {lang: {} for lang in LANGUAGES} for part in ('train', 'dev', 'holdout')}
    counts = {}
    for language in LANGUAGES:
        old = {lexical_identity(value) for panel in (baseline[language], old_panels[language])
               for values in panel.values() for value in values}
        by_type = defaultdict(Counter)
        for form, count in observed[language].items():
            by_type[lexical_identity(form)][form] = count
        selected = defaultdict(list)
        entries[language] = {}
        for identity, forms in sorted(by_type.items()):
            frequency = sum(forms.values())
            if identity in RESERVED_TEXT[language] or frequency < 2:
                continue
            variants = []
            for form, count in forms.items():
                if not (form.islower() or form.istitle()):
                    continue
                width, leading = lexical_geometry(tokenizer, language, form)
                if width in WIDTHS:
                    variants.append((width, not form.islower(), -count, form, leading))
            if not variants:
                continue
            width, _, negative_count, literal, leading = min(variants)
            row = {'literal': literal, 'bpe': width, 'leading_bpe': leading,
                   'tokenizer_source_count': frequency, 'literal_source_count': -negative_count,
                   'in_m697_catalog': identity in old}
            entries[language][identity] = row
            if identity not in old:
                selected[width].append(identity)
        counts[language] = {}
        for width in WIDTHS:
            identities = sorted(selected[width], key=lambda value: _hash_order(language, width, value))
            # Prioritize independent evaluation identities without exhausting the train reserve.
            split_size = min(48, (len(identities) - min(24, len(identities)//3))//2)
            held = identities[:split_size]
            dev = identities[split_size:2*split_size]
            train = identities[2*split_size:]
            if min(len(held), len(dev), len(train)) < 2:
                raise ValueError(f'Tokenizer does not support disjoint lexical pairs: {language}/{width}')
            for part, reserved in (('train', train), ('dev', dev), ('holdout', held)):
                pools[part][language][width] = tuple(entries[language][key]['literal'] for key in reserved)
                for key in reserved:
                    entries[language][key]['partition'] = part
            counts[language][width] = {
                'qualified': sum(row['bpe'] == width for row in entries[language].values()),
                'eligible_after_m697_catalog_exclusion': len(identities),
                'train': len(train), 'dev': len(dev), 'holdout': len(held),
                'train_same_width_with_leading_space': sum(entries[language][x]['leading_bpe'] == width for x in train),
            }
    return {
        'kind': 'alice.m698.lexical-inventory.v1',
        'tokenizer': ref(tokenizer.path), 'tokenizer_source': ref(source),
        'candidate_scope': 'Whole words of 2–18 script-specific letters. Case-folded frequency must be at least two in '
                           'the exact local tokenizer training source. The shortest verified observed lowercase or titlecase '
                           'form determines the BPE cell. Protocol/refusal literals and M6.9.7 value-catalog entries are '
                           'excluded from lexical reservations. The source is not an inventory of Core pretraining.',
        'pools': pools, 'types': entries, 'counts': counts,
    }
