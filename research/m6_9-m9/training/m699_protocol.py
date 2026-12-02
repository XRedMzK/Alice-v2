"""Preregister the binding intervention, archived comparators, and isolated cohorts."""

import argparse
from math import exp, lgamma, log, log1p
from pathlib import Path
import re
from time import time

from scripts.m696_statistics import _binomial_cdf, _difference_lower
from training.m68_evaluation import ROOT, ref, write_new
from training.m691_protocol import checked_ref, read
from training.m694_protocol import checked_cache
from training.m698_protocol import load_freeze as load_previous


CONFIG = ROOT/'configs/m6_9_9/experiment_v1.json'
EXPERIMENTS = ROOT/'experiments/m6_9_9'
KIND = 'alice.m699.freeze.v1'


def fresh(path):
    target = Path(path).absolute()
    if target.resolve() != target or not target.is_relative_to(EXPERIMENTS) or target == EXPERIMENTS or target.exists():
        raise ValueError('Choose a fresh local M6.9.9 output path')
    return target


def provenance(config):
    from scripts.m698_select import _check_budget, _valid_run

    plan = config['training']
    previous, previous_selection, previous_final = (ref(ROOT/plan[name]) for name in (
        'baseline_freeze', 'baseline_selection', 'baseline_final'))
    old, frozen, legacy, recipe = load_previous(checked_ref(previous))
    selected, final = (read(checked_ref(pin)) for pin in (previous_selection, previous_final))
    if (selected['status'] != 'PASS' or selected['execution'] != 'PASS' or selected['freeze'] != previous
            or final['freeze'] != previous or final['selection'] != previous_selection
            or final['criteria']['promotion'] != 'FAIL' or final['held']['status'] != 'CLOSED_DEV_GATE'
            or final['historical_m652_gate'] != 'FAIL' or final['historical_m697_promotion'] != 'FAIL'
            or any(config[name] != old[name] for name in ('source', 'tokenizer', 'runtime'))
            or any(plan[name] != old['training'][name] for name in (
                'updates', 'readouts', 'grounding_targets', 'seeds', 'kl_temperature', 'kl_weight'))):
        raise ValueError('Immutable archived controls or historical experimental decisions differ')
    controls = {}
    for name, endpoint in selected['endpoints'].items():
        run = _valid_run(endpoint['receipt'], previous, old)
        _check_budget(run, old, frozen)
        if (run['verification']['status'] != 'PASS' or run['checkpoint'] != endpoint['checkpoint']
                or endpoint['checkpoint'] != final['checkpoints'][name] or run['inventory'] != endpoint['inventory']
                or run['seed'] != endpoint['seed'] or run['arm'] != endpoint['arm']):
            raise ValueError(f'Unverified archived control {name}')
        checked_ref(endpoint['checkpoint'])
        checked_ref(endpoint['inventory'])
        controls[name] = endpoint
    if set(controls) != {f'{arm}-{seed}' for arm in ('D0', 'D1') for seed in plan['seeds']}:
        raise ValueError('The paired archive rectangle is incomplete')
    return old, frozen, legacy, recipe, controls, (previous, previous_selection, previous_final)


def load_freeze(path):
    config, frozen = read(CONFIG), read(path)
    if (config['kind'] != 'alice.m699.binding-discrimination.v1' or frozen['kind'] != KIND
            or frozen['status'] != 'PASS' or frozen['config'] != ref(CONFIG)):
        raise ValueError('Expected the unchanged M6.9.9 freeze')
    for pin in (*frozen['code'].values(), *frozen['inputs']):
        checked_ref(pin)
    _, old, legacy, recipe = load_previous(checked_ref(frozen['previous']))
    return config, frozen, legacy, recipe, old


def single_power(groups, q, *, alpha=.05, margin=.05):
    """Exact design power at true equality using stable binomial probabilities."""
    if not 0 <= q <= 1:
        raise ValueError('Discordance must be a probability')
    total = 0.0
    log_groups = lgamma(groups + 1)
    for discordance in range(groups + 1):
        if q in (0, 1):
            if discordance != groups * q:
                continue
            weight = 1.0
        else:
            weight = exp(log_groups - lgamma(discordance + 1) - lgamma(groups - discordance + 1)
                         + discordance * log(q) + (groups - discordance) * log1p(-q))
            if weight < 1e-15:
                continue
        lo, hi = -1, discordance + 1
        while hi - lo > 1:
            wins = (hi + lo) // 2
            if _difference_lower(wins, discordance - wins, groups, alpha) > -margin:
                hi = wins
            else:
                lo = wins
        total += weight * _binomial_cdf(discordance - hi, discordance, .5)
    return min(1.0, total)


def power_design(config, by_seed):
    settings, selection = config['evaluation'], config['selection']
    sizes = settings['holdout_group_options']
    table = {}
    for n in sizes:
        by_q = {q: single_power(n, q, alpha=settings['ni_alpha_one_sided'],
                               margin=selection['four_record_noninferiority_margin']) for q in set(by_seed.values())}
        separate = {seed: by_q[q] for seed, q in by_seed.items()}
        joint = max(0., 1 - sum(1 - power for power in separate.values()))
        table[str(n)] = {'per_seed': separate, 'joint_lower': joint}
    preferred = next((n for n in sizes if table[str(n)]['joint_lower'] >= settings['power_target']), None)
    return {'discordance': by_seed, 'candidate_sizes': table, 'size': preferred, 'target': settings['power_target'],
            'method': 'Exact marginal paired power at true equality with frozen NI bounds. The Bonferroni lower bound '
                      'for the power of an all-seed decision permits arbitrary dependence across seeds scored on the '
                      'same cohort. Context-level model conditional on the frozen lexical design.'}


def freeze_protocol(args):
    from alice.native.tokenizer import NativeTokenizer
    from scripts.m699_evaluate import persist_panel
    from training.m699_panels import audit_training_overlap, held_recipe, isolation_audit
    from training.m699_data import paired_packets, write_schedule

    config = read(CONFIG)
    _, previous, legacy, _, controls, sources = provenance(config)
    diagnostic, cuda = ref(args.diagnostic), ref(args.cuda_test)
    diagnosis = read(checked_ref(diagnostic))
    if diagnosis['status'] != 'PASS' or not re.search(r'\b1 passed\b', checked_ref(cuda).read_text()):
        raise ValueError('Pre-training diagnosis and CUDA qualification must pass execution')
    for pin in diagnosis['artifacts'].values():
        checked_ref(pin)
    output, bundle = fresh(args.output), fresh(args.bundle)
    bundle.mkdir()
    tokenizer = NativeTokenizer(checked_ref(config['tokenizer']))
    plan = config['training']
    dev = persist_panel('dev', tokenizer, plan['seeds'], bundle/'dev-inputs.json', groups=config['evaluation']['dev_groups'])
    held_pins = [sources[0], previous['tokenizer_lexicon'], previous['grounding_corpora'],
                 ref(ROOT/'training/m698_panels.py')]
    held = {str(n): held_recipe(previous['suites']['holdout']['1024'], n, held_pins)
            for n in config['evaluation']['holdout_group_options']}
    isolation = isolation_audit(tokenizer, plan['seeds'])
    schedules = {}
    for seed in plan['seeds']:
        locked_d1 = controls[f'D1-{seed}']['inventory']
        packets = paired_packets(legacy, tokenizer, seed, previous['baseline'][str(seed)]['grounding'],
                                 previous['d1_schedules'][str(seed)]['records'], d1_inventory=locked_d1)
        receipt = write_schedule(bundle/f'd2-{seed}.jsonl', packets, expected_targets=plan['grounding_targets'],
                                 inventory_path=bundle/f'd2-{seed}-inventory.json')
        if read(checked_ref(receipt['inventory']))['values'] != read(checked_ref(locked_d1))['values']:
            raise ValueError(f'D2 changed the sealed synthetic value inventory for seed {seed}')
        schedules[str(seed)] = receipt
        print(f'{seed}: D2 schedule frozen', flush=True)
    isolation['actual_d2_inventory'] = audit_training_overlap(tokenizer, {
        seed: read(checked_ref(receipt['inventory'])) for seed, receipt in schedules.items()}, plan['seeds'])
    named = ('training/m699_data.py', 'training/m699_panels.py', 'training/m699_protocol.py',
             'training/m699_checkpoint.py', 'training/m699_training.py', 'scripts/m699_evaluate.py',
             'scripts/m699_select.py', 'scripts/m699_holdout.py', 'scripts/m699_diagnose.py',
             'scripts/m699_causal.py', 'scripts/m699_exposure.py', 'scripts/m699_finalize.py')
    code = {name: ref(ROOT/name) for name in named}
    write_new(output, {'kind': KIND, 'status': 'PASS', 'config': ref(CONFIG), 'created_unix': time(),
        'previous': sources[0], 'controls': controls, 'suites': {'dev': dev, 'holdout': held}, 'd2_schedules': schedules,
        'diagnostic': diagnostic, 'cuda_regression': cuda, 'panel_isolation': isolation,
        'inputs': [*sources, diagnostic, cuda, *diagnosis['artifacts'].values(),
                   previous['grounding_corpora'], previous['tokenizer_lexicon']], 'code': code,
        'historical_m652_gate': 'FAIL', 'historical_m697_promotion': 'FAIL', 'historical_m698_promotion': 'FAIL'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('diagnostic', 'cuda-test', 'output', 'bundle'):
        parser.add_argument(f'--{name}', required=True, type=Path)
    freeze_protocol(parser.parse_args())
