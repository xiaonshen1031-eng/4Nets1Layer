"""Complete-window scores and the finite-sample radius used by the episode bank."""
from fractions import Fraction as Q
from math import ceil


ALPHA = Q(1, 30)


HORIZON = 28


def checked(condition, message):
    if not condition:
        raise ValueError(message)


def minimum_finite_rank(alpha):
    alpha = Q(alpha)
    checked(0 < alpha < 1, "risk fraction outside (0,1)")
    return ceil(1 / alpha) - 1


def conformal_radius(scores, alpha=ALPHA):
    """One score per complete event. None represents the appended +infinity."""
    scores = tuple(Q(x) for x in scores)
    checked(scores and all(x >= 0 for x in scores) and 0 < Q(alpha) < 1, "invalid complete-event scores")
    rank = ceil((len(scores) + 1) * (1 - Q(alpha)))
    return None if rank == len(scores) + 1 else sorted(scores)[rank - 1]


def component_norm(actual, forecast, scales):
    checked(set(actual) == set(forecast) == set(scales) and bool(scales), "incomplete or extra features")
    checked(all(Q(x) > 0 for x in scales.values()), "missing strictly positive TRAIN scale")
    return sum(abs(Q(actual[k]) - Q(forecast[k])) / Q(scales[k]) for k in scales)


def trajectory_score(observed, forecast, scales):
    """A maximum over the complete 28 slots and both exogenous blocks."""
    checked(len(observed) == len(forecast) == HORIZON and set(scales) == {"met", "comp"}, "complete 28-slot support")
    values = []
    for a, f in zip(observed, forecast, strict=True):
        checked(set(a) == set(f) == set(scales), "complete exogenous partition")
        values.append({block: component_norm(a[block], f[block], scales[block]) for block in scales})
    return max(value for row in values for value in row.values()), values


def prefix_in_tube(observed, forecast, scales, radius):
    """Membership of the revealed prefix in the fixed simultaneous tube."""
    checked(len(observed) <= len(forecast) == HORIZON and set(scales) == {"met","comp"}, "invalid causal prefix")
    checked(radius is not None and Q(radius) >= 0, "a finite radius is required for a statistical tube")
    for a,f in zip(observed,forecast,strict=False):
        checked(set(a) == set(f) == set(scales), "incomplete prefix")
        if any(component_norm(a[b],f[b],scales[b]) > Q(radius) for b in scales):
            return False
    return True
