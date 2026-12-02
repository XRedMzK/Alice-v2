"""Summarize direct and activation readouts without changing their protocol."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from scripts.m699_diagnose import fresh, FAMILY
from training.m68_evaluation import ref, write_new
from training.m691_protocol import checked_ref, read
from training.m69_grounding import _words


def direct_conclusion(direct_path, exposure_path):
    diagnosis = read(direct_path)
    exposure = read(exposure_path)
    if diagnosis['status'] != 'PASS' or exposure['status'] != 'PASS':
        raise ValueError('Expected completed direct and natural-exposure audits')
    stats = {arm: {family: Counter() for family in FAMILY} for arm in ('D0', 'D1')}
    margins = defaultdict(list)
    frequencies = {arm: {family: {scope: [] for scope in ('natural', 'synthetic_inputs', 'synthetic_targets')}
                         for family in FAMILY} for arm in ('D0', 'D1')}
    variants = {arm: {family: defaultdict(Counter) for family in FAMILY} for arm in ('D0', 'D1')}
    lengths = {arm: {family: Counter() for family in FAMILY} for arm in ('D0', 'D1')}
    for name, endpoint in diagnosis['by_endpoint'].items():
        arm, seed = name.split('-')
        counts = exposure['by_seed'][seed]['phrase_occurrences']
        traces = read(checked_ref(endpoint['artifact']))['records']
        for trace in traces:
            family = trace['family']
            original = trace['interventions']['original']
            target = original['case']['answer']
            candidate_by_text = {item['value']: item for item in original['candidates']}
            correct = candidate_by_text[target]
            first = len(correct['response_ids']) == 1
            metric = 'first_token_logp' if first else 'sequence_sum_logp'
            primary = original['rank'][metric]
            stats[arm][family]['cases'] += 1
            is_error = not original['score']['full_answer_correct']
            nearest = candidate_by_text[primary['nearest_competitor']]
            stats[arm][family]['free_errors'] += is_error
            stats[arm][family]['prompt_value_spans'] += len(trace['prompt_record_spans'])
            stats[arm][family]['prompt_value_bpe_mismatch'] += sum(
                not item['identical_ids'] for item in trace['prompt_record_spans'])
            if not is_error:
                continue
            stats[arm][family]['B_strict_correct_in_free_error'] += primary['correct_strict_winner']
            stats[arm][family]['B_tie_in_free_error'] += primary['margin'] == 0
            stats[arm][family]['B_neighbor_winner_in_free_error'] += primary['margin'] < 0 and nearest['role'] == 'neighbor'
            stats[arm][family]['B_refusal_winner_in_free_error'] += primary['margin'] < 0 and nearest['role'] == 'refusal'
            stats[arm][family]['B_sequence_mean_correct_in_free_error'] += (
                original['rank']['sequence_mean_logp']['correct_strict_winner'])
            stats[arm][family]['B_first_correct_in_free_error'] += original['rank']['first_token_logp']['correct_strict_winner']
            for key in ('wrong_neighbor', 'out_of_context_value', 'false_refusal'):
                stats[arm][family]['free_' + key] += trace['attribution'][key]
            stats[arm][family]['free_first_answer_token_differs'] += original['free']['token_ids'][:1] != correct['response_ids'][:1]
            lengths[arm][family][str(len(original['case']['facts']))] += 1
            margins[arm, family].append(primary['margin'])
            normalized = _words(original['free']['text'])
            observed = next((item for item in original['candidates'] if _words(item['value']) == normalized), None)
            if observed is not None and normalized:
                for label, key in (('synthetic_inputs', 'inputs'), ('synthetic_targets', 'targets')):
                    frequencies[arm][family][label].append((correct['synthetic'][key], observed['synthetic'][key]))
                expected = ' '.join(_words(target))
                generated = ' '.join(normalized)
                frequencies[arm][family]['natural'].append((sum(counts[expected].values()), sum(counts[generated].values())))
            for label, state in trace['interventions'].items():
                if label == 'original':
                    continue
                values = variants[arm][family][label]
                values['available_free_errors'] += 1
                values['intervention_correct'] += state['score']['full_answer_correct']
                if label == 'target_isolation' and family == 'ru-1bpe':
                    stats[arm][family]['B_neighbor_and_target_isolation_rescue'] += (
                        primary['margin'] < 0 and nearest['role'] == 'neighbor' and state['score']['full_answer_correct'])
    output = {}
    for arm, families in stats.items():
        output[arm] = {}
        for family, row in families.items():
            scopes = {}
            for name, pairs in frequencies[arm][family].items():
                if pairs:
                    scopes[name] = {'count': len(pairs), 'expected_median': median(x for x, _ in pairs),
                                    'observed_median': median(x for _, x in pairs),
                                    'expected_frequency_higher': sum(x > y for x, y in pairs),
                                    'observed_frequency_higher': sum(y > x for x, y in pairs)}
            output[arm][family] = {**row,
                'case_lengths_of_free_errors': dict(lengths[arm][family]),
                'median_primary_context_margin_nats_on_free_errors': median(margins[arm, family]),
                'frequencies_on_free_errors': scopes, 'counterfactuals_on_free_errors': dict(variants[arm][family])}
    return output


def causal_conclusion(path):
    causal = read(path)
    if causal['status'] != 'PASS':
        raise ValueError('Expected completed activation audit')
    all_effects, controls, scoped = defaultdict(list), Counter(), defaultdict(list)
    for endpoint in causal['by_endpoint'].values():
        raw = read(checked_ref(endpoint['artifact']))
        for row in raw['rows']:
            for site, modes in row['sites'].items():
                for label, values in modes.items():
                    if label == 'descriptive_residual':
                        continue
                    effects = (values['delta_margin'], values['first_token_margin'])
                    scoped[site.split('/')[0], site.split('/')[-1], label].append(effects)
                    all_effects[site, label].append(effects)
                    if label == 'clean-to-clean':
                        controls['identity_calls'] += 1
                        controls['identity_exact'] += values['delta_margin'] == 0
    return {'identity': dict(controls), 'site_and_intervention': {
        '/'.join(pieces): {'rows': len(values), 'median_delta_nats': median(x for x, _ in values),
                          'median_abs_delta_nats': median(abs(x) for x, _ in values),
                          'final_margin_positive': sum(y > 0 for _, y in values)}
        for pieces, values in sorted(scoped.items())},
        'largest_median_positive_reorder_patches': [
            {'site': site, 'median_delta_nats': center, 'positive_result': positive, 'rows': n}
            for center, site, positive, n in sorted((median(x for x, _ in values), site,
                sum(y > 0 for _, y in values), len(values))
                for (site, label), values in all_effects.items() if label == 'reorder-to-original')[-10:][::-1]]}


def run(direct, exposure, causal, output):
    output = fresh(output)
    result = direct_conclusion(direct, exposure)
    ru = result['D1']['ru-1bpe']
    cause = causal_conclusion(causal)
    write_new(output, {'status': 'PASS', 'kind': 'alice.m699.mechanism-conclusions.v1',
        'direct': ref(direct), 'natural_replay': ref(exposure), 'causal': ref(causal), 'code': ref(Path(__file__)),
        'direct_by_arm_and_family': result, 'activation_summary': cause,
        'ru1_binding_diagnosis_observed': bool(ru.get('B_neighbor_and_target_isolation_rescue')),
        'scope': 'A purposive matched diagnosis on already open M6.9.8 dev. B and C are counterfactual probes. '
                 'No population generalization or promotion claim. Correct isolation after a neighbor preference '
                 'supports sensitivity to record competition on the observed cases.'})


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for arg in ('direct', 'exposure', 'causal', 'output'):
        parser.add_argument(f'--{arg}', required=True, type=Path)
    run(**vars(parser.parse_args()))
