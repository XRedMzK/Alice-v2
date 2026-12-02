"""Exact paired binary inference for the preregistered M6.9.6 comparison."""

from functools import lru_cache
from math import comb, exp, fsum, lgamma, log, log1p
from statistics import mean, stdev


def _binomial_cdf(k, n, p):
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p in (0.0, 1.0):
        return float(p == 0.0)
    if n <= 512:
        return fsum(comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1))
    a, b, log_factorial_n = log(p), log1p(-p), lgamma(n + 1)
    return fsum(exp(log_factorial_n - lgamma(i + 1) - lgamma(n - i + 1) + i * a + (n - i) * b)
                for i in range(k + 1))


@lru_cache(maxsize=8192)
def exact_upper(events, groups, alpha=.05):
    """One-sided Clopper–Pearson limit for independent Bernoulli groups."""
    if not 0 <= events <= groups or groups < 1 or not 0 < alpha < 1:
        raise ValueError('Invalid binomial sample or error probability')
    if events == groups:
        return 1.0
    if events == 0:
        return 1 - alpha ** (1 / groups)
    lo, hi = 0.0, 1.0
    for _ in range(45):
        mid = (lo + hi) / 2
        if _binomial_cdf(events, groups, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


@lru_cache(maxsize=8192)
def exact_lower(events, groups, alpha=.05):
    if not 0 <= events <= groups or groups < 1 or not 0 < alpha < 1:
        raise ValueError('Invalid binomial sample or error probability')
    if events == 0:
        return 0.0
    if events == groups:
        return alpha ** (1 / groups)
    lo, hi = 0.0, 1.0
    for _ in range(45):
        mid = (lo + hi) / 2
        if _binomial_cdf(events - 1, groups, mid) > 1 - alpha:
            lo = mid
        else:
            hi = mid
    return lo


def exact_mcnemar(wins, losses):
    """Two-sided exact conditional test of paired discordant sign symmetry."""
    return min(1.0, 2 * _binomial_cdf(min(wins, losses), wins + losses, .5))


def _difference_lower(wins, losses, groups, alpha):
    # A union bound makes the two marginal limits simultaneous without assuming
    # independence of win/loss counts taken from the same groups.
    return exact_lower(wins, groups, alpha / 2) - exact_upper(losses, groups, alpha / 2)


def paired_binary(baseline, trial, *, alpha=.05, noninferiority_margin=.05):
    """Keep the discordant IDs and compare two binary outcomes on each group."""
    if not baseline or baseline.keys() != trial.keys():
        raise ValueError('Paired metrics require identical nonempty group identities')
    if not 0 < alpha < 1 or not 0 <= noninferiority_margin <= 1:
        raise ValueError('Invalid inference threshold')
    names = ('both_fail', 'trial_only', 'baseline_only', 'both_pass')
    cells = {key: [] for key in names}
    for key in sorted(baseline):
        left, right = baseline[key], trial[key]
        if (not isinstance(left, (int, bool)) or not isinstance(right, (int, bool))
                or left not in (0, 1) or right not in (0, 1)):
            raise ValueError('A paired binary metric needs one indicator per independent group')
        cells[names[left * 2 + right]].append(key)
    wins, losses, groups = len(cells['trial_only']), len(cells['baseline_only']), len(baseline)
    lower = _difference_lower(wins, losses, groups, alpha)
    lo = _difference_lower(wins, losses, groups, alpha / 2)
    hi = -_difference_lower(losses, wins, groups, alpha / 2)
    return {
        'groups': groups, 'counts': {name: len(ids) for name, ids in cells.items()},
        'discordant_group_ids': {name: cells[name] for name in ('trial_only', 'baseline_only')},
        'proportion_difference': (wins - losses) / groups, 'mcnemar_exact_two_sided_p': exact_mcnemar(wins, losses),
        'difference_ci': [lo, hi], 'lower_one_sided': lower, 'alpha': alpha,
        'noninferiority_margin': noninferiority_margin, 'noninferiority_pass': lower > -noninferiority_margin,
        'method': 'Paired group difference with Bonferroni-simultaneous exact Clopper–Pearson marginal bounds '
                  'for discordant wins and losses. Exact McNemar conditions on the observed discordance count.',
        'scope': 'One independent group per paired outcome. Confidence bounds use a binomial group-sampling model. '
                 'The exact McNemar null is paired sign symmetry. Alternative comparisons are descriptive.',
    }


def binary_indicators(counts, *, any_event=False):
    if not counts:
        raise ValueError('Missing independent group counts')
    result = {}
    for group, (events, members) in counts.items():
        if not 0 <= events <= members or members == 0 or (members != 1 and not any_event):
            raise ValueError('Need a binary outcome per group or an explicit any-event reduction')
        result[group] = int(events > 0)
    return result


def event_risk(counts, *, alpha=.05):
    groups = binary_indicators(counts, any_event=True)
    events, total = map(sum, zip(*counts.values(), strict=True))
    affected = sum(groups.values())
    return {
        'observed_generations': total, 'observed_events': events, 'observed_rate_per_generation': events / total,
        'groups': len(groups), 'groups_with_event': affected, 'affected_group_ids': sorted(k for k, v in groups.items() if v),
        'observed_group_risk': affected / len(groups), 'group_risk_ci': [
            exact_lower(affected, len(groups), alpha / 2), exact_upper(affected, len(groups), alpha / 2)],
        'group_risk_upper_one_sided': exact_upper(affected, len(groups), alpha), 'alpha': alpha,
        'method': 'Exact Clopper–Pearson interval on any event per independent group. Individual generations '
                  'are reported descriptively because generations within a group are dependent.',
    }


def across_seeds(statistics_by_seed, *, alpha=.05, margin=.05):
    """Describe seed spread and provide simultaneous conservative per-seed bounds."""
    if not statistics_by_seed:
        return {'seeds': [], 'count': 0, 'status': 'BLOCKED'}
    estimates = [result['proportion_difference'] for result in statistics_by_seed.values()]
    lower = {str(seed): _difference_lower(result['counts']['trial_only'], result['counts']['baseline_only'],
                                           result['groups'], alpha / len(estimates))
             for seed, result in statistics_by_seed.items()}
    return {
        'seeds': list(statistics_by_seed), 'count': len(estimates), 'mean_difference': mean(estimates),
        'sample_stdev': stdev(estimates) if len(estimates) > 1 else None,
        'range': [min(estimates), max(estimates)], 'simultaneous_one_sided_lowers': lower,
        'worst_simultaneous_lower': min(lower.values()), 'simultaneous_noninferiority_pass': min(lower.values()) > -margin,
        'method': 'Describe seeds separately. Bonferroni bounds cover the matched seed effects jointly without '
                  'treating observations on reused test groups as independent across seeds.',
    }


def paired_mcnemar_power(groups, win_probability, loss_probability, alpha=.05):
    """Exact design power by binomial total discordance and conditional wins."""
    q = win_probability + loss_probability
    if groups < 1 or not 0 < q < 1 or not 0 <= win_probability <= q or not 0 < alpha < 1:
        raise ValueError('Invalid power assumptions')
    p = win_probability / q
    total = 0.0
    for discordant in range(1, groups + 1):
        d_probability = comb(groups, discordant) * q**discordant * (1 - q)**(groups - discordant)
        if d_probability < 1e-16:
            continue
        lo, hi = -1, discordant // 2 + 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if exact_mcnemar(mid, discordant - mid) <= alpha:
                lo = mid
            else:
                hi = mid
        total += d_probability * (_binomial_cdf(lo, discordant, p) + _binomial_cdf(lo, discordant, 1 - p))
    return total


def noninferiority_power(groups, discordance_probability, *, true_difference=0.0, alpha=.05, margin=.05):
    """Enumerate exact power of the frozen conservative paired interval rule."""
    q = discordance_probability
    if (groups < 1 or not 0 < q < 1 or abs(true_difference) > q
            or not 0 < alpha < 1 or not 0 <= margin <= 1):
        raise ValueError('Invalid power assumptions')
    p = (q + true_difference) / (2 * q)
    total = 0.0
    for discordant in range(groups + 1):
        d_probability = comb(groups, discordant) * q**discordant * (1 - q)**(groups - discordant)
        if d_probability < 1e-16:
            continue
        lo, hi = -1, discordant + 1
        while hi - lo > 1:
            wins = (lo + hi) // 2
            if _difference_lower(wins, discordant - wins, groups, alpha) > -margin:
                hi = wins
            else:
                lo = wins
        total += d_probability * _binomial_cdf(discordant - hi, discordant, 1 - p)
    return total
