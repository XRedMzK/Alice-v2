"""Freeze D0 provenance, independent cohorts and the exact D1 packet stream."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import time

from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read
from training.m694_protocol import checked_cache


CONFIG = ROOT/'configs/m6_9_8/experiment_v1.json'
EXPERIMENTS = ROOT/'experiments/m6_9_8'
LEGACY = ROOT/'experiments/m6_9_7'


def fresh(path):
    target = Path(path).absolute()
    if target.resolve() != target or not target.is_relative_to(EXPERIMENTS) or target == EXPERIMENTS or target.exists():
        raise ValueError('Choose a fresh local M6.9.8 output path')
    return target


def load_config():
    config = read(CONFIG)
    training = config['training']
    historical_config = read(ROOT/training['baseline_config'])
    ancestor = read(ROOT/historical_config['training']['source_recipe'])['training']
    if (config['kind'] != 'alice.m698.lexical-transfer.v1' or config['historical_m652_gate'] != 'FAIL'
            or config['historical_m697_promotion'] != 'FAIL' or training['grounding_targets'] != 82658
            or any(config[key] != historical_config[key] for key in ('source', 'tokenizer', 'runtime'))
            or any(training[key] != historical_config['training'][key] for key in ('seeds', 'readouts', 'updates', 'kl_weight'))
            or training['kl_weight'] != .30 or training['kl_temperature'] != 2.0 or ancestor['kl_temperature'] != 2.0):
        raise ValueError('The M6.9.7 source, runtime or optimizer schedule differs')
    return config, historical_config, ancestor


def baseline_provenance(config):
    from scripts.m697_select import verify_arm
    from training.m697_protocol import load_freeze as old_freeze

    training = config['training']
    legacy_pin, selection_pin, reload_pin = (ref(ROOT/training[field]) for field in (
        'baseline_freeze', 'baseline_selection', 'baseline_checkpoint_verification'))
    legacy, frozen, _ = old_freeze(checked_ref(legacy_pin))
    selected, reloads = (read(checked_ref(pin)) for pin in (selection_pin, reload_pin))
    if (selected['status'] != 'PASS' or selected['freeze'] != legacy_pin or selected['source'] != config['source']
            or selected['common_step'] != training['updates'] or selected['seeds'] != training['seeds']
            or reloads['status'] != 'PASS' or reloads['freeze'] != legacy_pin):
        raise ValueError('The historical D checkpoint controls are not verified')
    baseline = {}
    for seed in training['seeds']:
        endpoint = selected['endpoints'][f'D-{seed}']
        receipt = read(checked_ref(endpoint['receipt']))
        model = checked_ref(endpoint['checkpoint'])
        metadata = read(model.with_suffix('.json'))
        physical = verify_arm(legacy, frozen, 'D', seed, receipt)
        if (receipt['status'] != 'PASS' or receipt['source'] != config['source'] or receipt['regularizer'] != 'reference_kl'
                or receipt['freeze'] != legacy_pin or receipt['seed'] != seed or receipt['arm'] != 'D'
                or receipt['checkpoints']['1024'] != endpoint['checkpoint'] or receipt['inventories']['1024'] != endpoint['inventory']
                or metadata['source'] != config['source'] or metadata['checkpoint'] != endpoint['checkpoint']
                or metadata['step'] != 1024 or metadata['seed'] != seed
                or physical['targets'] != training['grounding_targets'] or reloads['result'][f'D-{seed}']['status'] != 'PASS'):
            raise ValueError(f'Historical D0 provenance differs for seed {seed}')
        checked_ref(endpoint['inventory'])
        baseline[str(seed)] = {**endpoint, 'grounding': physical['grounding'], 'replay': physical['replay'],
                                 'metadata': ref(model.with_suffix('.json')), 'historical_dev': receipt['dev'],
                                 'grounding_targets': physical['targets'], 'model_tensor_sha256': metadata['model_tensor_sha256']}
    return baseline, (legacy_pin, selection_pin, reload_pin)


def design_power(config, n, q):
    from scripts.m696_statistics import _binomial_cdf, _difference_lower, noninferiority_power

    alpha = config['evaluation']['ni_alpha_one_sided']
    margin = config['selection']['four_record_noninferiority_margin']
    if q == 0:
        return float(_difference_lower(0, 0, n, alpha) > -margin)
    if q == 1:
        lower, upper = 0, n + 1
        while lower < upper:
            mid = (lower + upper) // 2
            if _difference_lower(mid, n - mid, n, alpha) > -margin:
                upper = mid
            else:
                lower = mid + 1
        return 1 - _binomial_cdf(lower - 1, n, .5)
    return noninferiority_power(n, q, alpha=alpha, margin=margin)


def power_plan(config):
    settings = config['evaluation']
    return {'scenarios_by_groups': {str(n): [{'discordance': q, 'power_at_true_equality': design_power(config, n, q)}
                 for q in settings['expected_discordance']] for n in settings['holdout_group_options']},
            'target_power': settings['power_target'], 'alpha': settings['ni_alpha_one_sided'],
            'margin': config['selection']['four_record_noninferiority_margin'],
            'scope': 'Context-group exact paired NI power conditional on the design. Lexical-block uncertainty is '
                     'reported separately. The locked cohort size uses only the maximum empirical dev discordance.'}


def _schedule(path, paired, expected):
    counts, deltas = Counter(), Counter()
    steps = tokens = 0
    with path.open('x', encoding='utf-8') as output:
        for row, _, _ in paired:
            steps += 1
            tokens += row['targets']
            deltas.update(row['prompt_token_length_deltas'])
            counts.update({k: row[k] for k in ('changed_fact_occurrences', 'fact_occurrences', 'expanded_rows')})
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    if steps != expected['updates'] or tokens != expected['grounding_targets'] or counts['changed_fact_occurrences'] == 0:
        raise ValueError('D1 ground budget or meaningful lexical intervention differs')
    return {'records': ref(path), 'steps': steps, 'targets': tokens, **counts,
            'prompt_length_delta_histogram': dict(sorted(deltas.items())), 'max_abs_prompt_length_delta': max(map(abs, deltas))}


def freeze_protocol(args):
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m698_evaluate import persist_panel
    from training.m698_data import corpus_inventory
    from training.m698_lexicon import lexical_inventory
    from training.m698_natural import audit_natural
    from training.m698_panels import audit_split_isolation
    from training.m698_training import paired_packets

    config, legacy, _ = load_config()
    audit, cuda_test = ref(args.audit), ref(args.cuda_test)
    diagnosis = read(checked_ref(audit))
    if (diagnosis['status'] != 'PASS' or diagnosis['summary']['operational_hits'] != 15
            or diagnosis['summary']['scoring_defects'] != 0 or diagnosis['summary']['token_exact_reproductions'] != 39
            or diagnosis['cohort']['branch_hits'] != {'B': 8, 'D': 7}):
        raise ValueError('The 15-event historical audit has not passed')
    if not re.search(r'\b1 passed\b', checked_ref(cuda_test).read_text()):
        raise ValueError('Expected the separate qualified CUDA regression receipt')
    old_held = ref(LEGACY/'holdout-v1/result.json')
    if read(checked_ref(old_held))['scaling_decision'] != 'FAIL':
        raise ValueError('M6.9.7 promotion decision changed')
    baseline, sources = baseline_provenance(config)
    out, bundles = fresh(args.output), fresh(args.schedules)
    bundles.mkdir()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    plan = config['training']
    seeds = tuple(plan['seeds'])
    lexical, corpora = bundles/'tokenizer-lexicon.json', bundles/'grounding-corpora.json'
    write_new(lexical, lexical_inventory(tokenizer))
    write_new(corpora, corpus_inventory(tokenizer, seeds=seeds))
    schedules = {}
    for seed in seeds:
        schedules[str(seed)] = _schedule(bundles/f'd1-{seed}.jsonl', paired_packets(legacy, tokenizer, seed,
                                                                                    baseline[str(seed)]['grounding']), plan)
        print(f'{seed}: {schedules[str(seed)]["targets"]} D1 targets, same D0 layouts', flush=True)
    suites = {'dev': persist_panel('dev', tokenizer, seeds, bundles/'dev-scored-inputs.json'),
              'holdout': {str(n): persist_panel('holdout', tokenizer, seeds, bundles/f'holdout-{n}-scored-inputs.json', groups=n)
                          for n in config['evaluation']['holdout_group_options']}}
    panel_audit = audit_split_isolation(tokenizer, seeds, dev_groups=config['evaluation']['dev_groups'],
                                        held_groups=config['evaluation']['holdout_groups'])
    protected = ('training/m698_protocol.py', 'training/m698_training.py', 'training/m698_data.py', 'training/m698_lexicon.py',
                 'training/m698_panels.py', 'training/m698_natural.py', 'scripts/m698_evaluate.py',
                 'scripts/m698_select.py', 'scripts/m698_holdout.py',
                 'training/m697_data.py', 'training/m695_training.py', 'alice/native/model.py', 'alice/native/config.py',
                 'scripts/m696_statistics.py')
    write_new(out, {'kind': 'alice.m698.freeze.v1', 'status': 'PASS', 'created_unix': time.time(), 'config': ref(CONFIG),
        'audit': audit, 'cuda_regression': cuda_test, 'baseline': baseline, 'd1_schedules': schedules, 'suites': suites,
        'tokenizer_lexicon': ref(lexical), 'grounding_corpora': ref(corpora), 'power': power_plan(config),
        'panel_isolation': panel_audit, 'natural_audit': audit_natural(tokenizer),
        'inputs': [*sources, old_held, ref(EXPERIMENTS/'replay-lexical-frequency-v1.json')],
        'code': {name: ref(ROOT/name) for name in protected},
        'historical_m652_gate': 'FAIL', 'historical_m697_promotion': 'FAIL'})


def load_freeze(path):
    config, legacy, recipe = load_config()
    frozen = read(path)
    if frozen['kind'] != 'alice.m698.freeze.v1' or frozen['status'] != 'PASS' or frozen['config'] != ref(CONFIG):
        raise ValueError('Expected the unchanged M6.9.8 preregistration')
    for pin in (frozen['audit'], frozen['cuda_regression'], *frozen['code'].values(), *frozen['inputs']):
        checked_ref(pin)
    return config, frozen, legacy, recipe


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('audit', 'cuda_test', 'output', 'schedules'):
        parser.add_argument(f'--{key.replace("_", "-")}', required=True, type=Path)
    freeze_protocol(parser.parse_args())
