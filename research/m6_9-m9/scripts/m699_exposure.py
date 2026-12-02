"""Count selected candidate phrases in the exact paired M6.9.8 KL windows."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from alice.native.tokenizer import NativeTokenizer
from scripts.m699_diagnose import artifact_paths, candidate_values, fresh, paired_rows, selection, SEEDS
from scripts.m696_diagnose import case_from_row
from training.m52_generation import ByteLevelCodec
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read
from training.m695_training import batch_sha, language_batch
from training.m696_protocol import replay_pairs
from training.m698_data import D0_FREEZE
from training.m69_grounding import _words


LEGACY_CONFIG = ROOT/'configs/m6_9_7/experiment_v1.json'
SPECIAL = re.compile(r'<\|[^|<>]+\|>')


def phrases(bytes_, requested):
    normalized = _words(SPECIAL.sub(' ', bytes_.decode(errors='replace')))
    return Counter(span for width, options in requested.items()
                   for i in range(len(normalized) - width + 1)
                   if (span := normalized[i:i + width]) in options)


def audit_replay(output):
    output = fresh(output)
    config, freeze, selected, final, panel = artifact_paths()
    legacy = read(LEGACY_CONFIG)
    frozen = read(D0_FREEZE)
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    codec = ByteLevelCodec(tokenizer.path)
    candidates = {}
    union = defaultdict(set)
    for seed in SEEDS:
        rows, _ = paired_rows(selected, final, panel, seed)
        indices, _ = selection(rows, panel['metadata'], seed)
        terms = set()
        for i in indices:
            left, right = rows['D0'][i], rows['D1'][i]
            terms.update(filter(None, map(_words, candidate_values(case_from_row(left), (left['text'], right['text'])))))
        for term in terms:
            union[len(term)].add(term)
        candidates[seed] = terms
    documents, results = {}, {}
    for seed in SEEDS:
        schedule, _ = replay_pairs(legacy, seed)
        pin = frozen['schedules'][str(seed)]['replay']['reference_kl']['records']
        verified = 0
        counts = {role: Counter() for role in ('clm', 'assistant')}
        windows = Counter()
        with checked_ref(pin).open(encoding='utf-8') as manifest:
            for rows, line in zip(schedule, manifest, strict=True):
                ids = [row[0] for subset in rows for row in subset]
                expected = {'ids': ids, 'sha256': batch_sha(language_batch(tokenizer, rows))}
                if json.loads(line) != expected:
                    raise ValueError(f'Natural KL schedule differs on seed {seed}')
                for role, subset in zip(counts, rows, strict=True):
                    for name, x, _ in subset:
                        windows[role] += 1
                        if name not in documents:
                            documents[name] = phrases(codec.literal_bytes(x.tolist()), union)
                        counts[role].update(documents[name])
                verified += 1
        if verified != 1024:
            raise ValueError('Natural KL audit requires exactly 1024 packets')
        results[str(seed)] = {'replay_packet_receipt': pin, 'windows': dict(windows), 'verified_packets': verified,
            'phrase_occurrences': {' '.join(term): {role: values[term] for role, values in counts.items()}
                                   for term in sorted(candidates[seed])}}
        print('verified', seed, verified, 'packets and', len(candidates[seed]), 'candidate phrases', flush=True)
    write_new(output, {'status': 'PASS', 'kind': 'alice.m699.exact-kl-exposure.v1', 'code': ref(Path(__file__)),
        'diagnostic_code': ref(ROOT/'scripts/m699_diagnose.py'), 'tokenizer': config['tokenizer'],
        'selection': ref(ROOT/'experiments/m6_9_8/selection-v1.json'), 'historical_held_closed': True,
        'scope': 'NFKC/casefold normalized candidate phrase appearances in exact bounded natural inputs. Each window '
                 'presentation counts, including reuse. Boundary fragments and earlier Core pretraining are unassessed. '
                 'The measured KL windows were identical between D0 and D1. Candidate phrases have no natural CE labels.',
        'by_seed': results})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    audit_replay(parser.parse_args().output)
