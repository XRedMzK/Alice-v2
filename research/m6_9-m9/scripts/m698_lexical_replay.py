"""Count measured word types in the actual matched, bounded natural replay."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata

from alice.native.tokenizer import NativeTokenizer
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read
from training.m695_language import replay_source_refs
from training.m695_training import batch_sha, language_batch
from training.m696_protocol import replay_pairs
from training.m698_data import D0_FREEZE
from training.m698_lexicon import LANGUAGES, WORD_PATTERNS, lexical_identity, lexical_inventory


EXPERIMENTS = ROOT/'experiments/m6_9_8'
REFERENCE = ROOT/'configs/m6_9_7/experiment_v1.json'
SPECIAL = re.compile(r'<\|[^|<>]+\|>')


def _count(tokenizer, ids, types):
    value = unicodedata.normalize('NFC', SPECIAL.sub(' ', tokenizer.decode([int(i) for i in ids])))
    counts = {}
    for language, regex in WORD_PATTERNS.items():
        words = map(lexical_identity, regex.findall(value))
        counts[language] = Counter(word for word in words if word in types[language])
    return counts


def lexical_replay_frequency(output):
    output = Path(output).absolute()
    if output == EXPERIMENTS or not output.is_relative_to(EXPERIMENTS) or output.exists():
        raise ValueError('Choose a new M6.9.8 artifact path')
    config = read(REFERENCE)
    freeze = read(D0_FREEZE)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    types = {lang: set(rows) for lang, rows in lexical_inventory(tokenizer)['types'].items()}
    reports, decoded = {}, {}
    for seed in config['training']['seeds']:
        schedule, _ = replay_pairs(config, seed)
        approved = checked_ref(freeze['schedules'][str(seed)]['replay']['reference_kl']['records'])
        counters = {role: {kind: {language: Counter() for language in LANGUAGES}
                           for kind in ('visible_words', 'label_span_words')} for role in ('clm', 'assistant')}
        documents = Counter()
        unique = {role: set() for role in counters}
        with approved.open(encoding='utf-8') as manifest:
            for rows, line in zip(schedule, manifest, strict=True):
                record = json.loads(line)
                ids = [row[0] for subset in rows for row in subset]
                if record != {'ids': ids, 'sha256': batch_sha(language_batch(tokenizer, rows))}:
                    raise ValueError(f'Replay packet changed for seed {seed}')
                for role, subset in zip(counters, rows, strict=True):
                    for name, x, y in subset:
                        documents[role] += 1
                        unique[role].add(name)
                        if name not in decoded:
                            decoded[name] = {'visible_words': _count(tokenizer, x, types),
                                             'label_span_words': _count(tokenizer, y[y >= 0], types)}
                        for kind, sections in decoded[name].items():
                            for language, counter in sections.items():
                                counters[role][kind][language].update(counter)
        reports[str(seed)] = {'presentations': dict(documents), 'unique_documents': {k: len(v) for k, v in unique.items()},
                              'lexical_counts': counters, 'record_manifest': ref(approved)}
    write_new(output, {'kind': 'alice.m698.replay-lexical-frequency.v1', 'status': 'PASS',
                       'scope': 'Whole-word frequencies in exact decoded windows presented to Reference KL, including '
                                'repeated presentations. Label spans are the inherited replay labels, while Reference '
                                'KL samples eligible positions and uses teacher distributions. Counts concern decoded '
                                'windows, where outer edges can truncate a word. No claim about full Core pretraining.',
                       'tokenizer': config['tokenizer'], 'd0_freeze': ref(D0_FREEZE),
                       'replay_sources': replay_source_refs(), 'by_seed': reports})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    lexical_replay_frequency(parser.parse_args().output)
