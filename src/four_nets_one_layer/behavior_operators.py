"""Frozen R/B definitions; pure functions, no optimizer or campaign entry."""
from __future__ import annotations

import math
from typing import Sequence


def _domain(costs: Sequence[float], prior: Sequence[float]) -> tuple[list[float], list[float]]:
    g, p = list(map(float, costs)), list(map(float, prior))
    if len(g) != 4 or len(p) != 4:
        raise ValueError('FOUR_FROZEN_STATIONS_REQUIRED')
    if not all(math.isfinite(v) for v in g + p) or not all(v > 0 for v in p):
        raise ValueError('FINITE_COST_AND_STRICTLY_POSITIVE_FROZEN_PRIOR_REQUIRED')
    if abs(math.fsum(p) - 1.0) > 1e-12:
        raise ValueError('PRIOR_MUST_SUM_TO_ONE')
    return g, p


def bounded_rational(costs: Sequence[float], prior: Sequence[float], epsilon: float = 14.0) -> list[float]:
    """argmin g.p/epsilon + KL(p||prior), dimensionless entropy weight one."""
    g, p = _domain(costs, prior)
    if not 12.0 <= float(epsilon) <= 16.0:
        raise ValueError('FROZEN_EPSILON_DOMAIN_IS_12_TO_16_MINUTES')
    logits = [math.log(x) - c / float(epsilon) for c, x in zip(g, p)]
    shift = max(logits)
    weights = [math.exp(x - shift) for x in logits]
    total = math.fsum(weights)
    return [x / total for x in weights]


def rational(costs: Sequence[float], prior: Sequence[float]) -> list[float]:
    """Exact min-cost; among exact minimizers minimize KL(p||prior).

    No small temperature, numerical tie band, or station-order tie breaker.
    """
    g, p = _domain(costs, prior)
    smallest = min(g)
    chosen = [c == smallest for c in g]
    total = math.fsum(x for x, yes in zip(p, chosen) if yes)
    return [x / total if yes else 0.0 for x, yes in zip(p, chosen)]


def formal_nominal_response(operator: str, saved_response: Sequence[float], prior: Sequence[float]) -> list[float]:
    """The sole Batch-1 condition: four exact zero incremental costs.

    The saved response is retained byte-for-value after checking the original
    positive-prior model. This avoids introducing different floating evaluation
    paths into mathematically equivalent R and B all-tie conditions.
    """
    if operator not in {'R', 'B', 'RIGID_REFERENCE'}:
        raise ValueError('UNKNOWN_OPERATOR')
    _, p = _domain([0.0] * 4, prior)
    saved = list(map(float, saved_response))
    if len(saved) != 4 or not all(math.isfinite(x) and x > 0.0 for x in saved):
        raise ValueError('INVALID_SAVED_BEHAVIOR_RESPONSE')
    # Existing input helper uses 1e-12 to validate a probability distribution.
    if abs(math.fsum(saved) - 1.0) > 1e-12 or max(abs(a - b) for a, b in zip(saved, p)) > 1e-12:
        raise ValueError('SAVED_RESPONSE_NOT_THE_FROZEN_ZERO_COST_PRIOR')
    return saved.copy()
