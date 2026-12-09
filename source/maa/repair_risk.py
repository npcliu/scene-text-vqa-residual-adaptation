"""One-sided exact binomial bounds for a fixed, finite independent policy family."""
import math


def clopper_pearson_upper(harms, baseline_correct, alpha):
    if not isinstance(harms, int) or not isinstance(baseline_correct, int):
        raise ValueError('Binomial counts must be integers')
    n, k = baseline_correct, harms
    if n < 0 or k < 0 or k > n or not 0 < alpha < 1:
        raise ValueError('Invalid binomial counts or alpha')
    if n == 0 or k == n:
        return 1.
    if k == 0:
        return -math.expm1(math.log(alpha) / n)
    coefficients = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) for j in range(k + 1)]
    def log_cdf(p):
        terms = [v + j * math.log(p) + (n - j) * math.log1p(-p) for j, v in enumerate(coefficients)]
        largest = max(terms)
        return largest + math.log(math.fsum(math.exp(t - largest) for t in terms))
    lower, upper = k / n, 1.
    target = math.log(alpha)
    for _ in range(80):
        midpoint = (lower + upper) / 2
        if midpoint == lower or midpoint == upper:
            break
        if log_cdf(midpoint) > target:
            lower = midpoint
        else:
            upper = midpoint
    return upper


def minimum_zero_harm_cases(delta=.02, alpha=.05, family_size=63):
    if not 0 < delta < 1 or not 0 < alpha < 1 or family_size < 1:
        raise ValueError('Invalid risk settings')
    return math.ceil(math.log(alpha / family_size) / math.log1p(-delta))


def calibrate_fixed_policies(correctness, proposed_actions, maximum_utilities, thresholds,
                             harm_budget=.02, family_alpha=.05, family_size=63):
    import numpy as np
    correct = np.asarray(correctness, dtype=int)
    actions = np.asarray(proposed_actions, dtype=int)
    utility = np.asarray(maximum_utilities, dtype=float)
    if correct.ndim != 2 or len(correct) != len(actions) or len(actions) != len(utility):
        raise ValueError('Invalid calibration dimensions')
    if not np.isin(correct, [0, 1]).all() or not ((actions >= 0) & (actions < correct.shape[1])).all():
        raise ValueError('Invalid correctness/actions')
    if len(thresholds) > family_size or not np.isfinite(utility).all():
        raise ValueError('Invalid fixed family or non-finite utility')
    baseline = correct[:, 0] == 1
    n = int(baseline.sum())
    policies = []
    for threshold in thresholds:
        chosen = np.where(utility > threshold, actions, 0)
        predicted = correct[np.arange(len(correct)), chosen]
        k = int(((predicted == 0) & baseline).sum())
        upper = clopper_pearson_upper(k, n, family_alpha / family_size)
        policies.append({'threshold': float(threshold), 'baseline_correct': n, 'harms': k,
                         'CP_upper': upper, 'coverage': float((chosen != 0).mean()),
                         'accuracy': float(predicted.mean()), 'passes_bound': upper <= harm_budget})
    available = [p for p in policies if p['passes_bound']]
    chosen = min(available, key=lambda p: p['threshold']) if available else None
    return {'policies': policies, 'chosen': chosen, 'fallback': 'identity' if chosen is None else None,
            'known_identity_harm': 0., 'baseline_correct': n, 'family_size': family_size,
            'family_alpha': family_alpha, 'harm_budget': harm_budget,
            'minimum_zero_harm_baseline_correct_cases': minimum_zero_harm_cases(harm_budget, family_alpha, family_size),
            'nontrivial_policy_certified': chosen is not None and chosen['coverage'] > 0}
