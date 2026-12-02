"""Finite-support empirical, Wasserstein, and Sinkhorn chance-risk oracles.

The bad event is a failure anywhere in one complete scenario window. The
adversarial marginal returned with a lower bound supplies a valid cut in
scenario failure indicators. The dual upper bound is used to admit a plan.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp


@dataclass(frozen=True)
class RiskBounds:
    lower: float
    upper: float
    adversary: np.ndarray


def probability(values):
    mass = np.asarray(values, dtype=float)
    if mass.ndim != 1 or len(mass) == 0 or not np.all(np.isfinite(mass)) or np.any(mass < 0):
        raise ValueError("invalid finite probability vector")
    if not np.isclose(mass.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("finite probability weights must sum to 1")
    return mass / mass.sum()


def ground_cost(values, n):
    matrix = np.asarray(values, dtype=float)
    if matrix.shape != (n, n) or not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError("invalid transport cost on the common support")
    if np.any(np.diag(matrix) != 0):
        raise ValueError("same-scenario transport must have zero cost")
    return matrix


class EmpiricalChance:
    def __init__(self, weights):
        self.weights = probability(weights)

    def failure_mask(self, mask):
        result = np.asarray(mask, dtype=bool)
        if result.shape != self.weights.shape:
            raise ValueError("a complete-window failure flag is required for every scenario")
        return result

    def risk(self, mask):
        bad = self.failure_mask(mask)
        risk = float(self.weights[bad].sum())
        return RiskBounds(risk, risk, self.weights.copy())


class WassersteinChance(EmpiricalChance):
    """Exact transport of positive source mass into the bad set."""

    def __init__(self, weights, costs, radius):
        super().__init__(weights)
        self.costs = ground_cost(costs, len(self.weights))
        if not np.isfinite(radius) or radius < 0:
            raise ValueError("Wasserstein radius must be finite and nonnegative")
        self.radius = float(radius)

    def risk(self, mask):
        bad = self.failure_mask(mask)
        if not bad.any() or bad.all():
            return super().risk(bad)
        destinations = np.flatnonzero(bad)
        cheapest = np.argmin(self.costs[:, bad], axis=1)
        distance = self.costs[np.arange(len(bad)), destinations[cheapest]]
        marginal = self.weights.copy()
        budget = self.radius
        multiplier = 0.0
        for source in np.argsort(np.where(bad, np.inf, distance), kind="stable"):
            if bad[source]:
                break
            d = distance[source]
            available = self.weights[source]
            moved = min(available, budget / d) if d > 0 else available
            if moved:
                marginal[source] -= moved
                marginal[destinations[cheapest[source]]] += moved
                budget = max(0., budget - d * moved)
            if moved < available:
                multiplier = 1.0 / d
                break
        lower = float(marginal[bad].sum())
        row_dual = np.where(bad, 1.0, np.maximum(0.0, 1.0 - multiplier * distance))
        upper = float(multiplier * self.radius + self.weights @ row_dual)
        return RiskBounds(lower, min(1.0, max(lower, upper)), marginal)


class SinkhornChance(EmpiricalChance):
    r"""Entropy-regularized transport with a fixed positive reference measure.

    For Gibbs rows K, kl_radius is the transport radius above its empty-ball
    boundary, divided by epsilon. The original radius is the shifted radius
    epsilon * (kl_radius - sum(weights * log_normalizers)).
    """

    def __init__(self, weights, costs, epsilon, kl_radius, reference):
        super().__init__(weights)
        costs = ground_cost(costs, len(self.weights))
        reference = probability(reference)
        if len(reference) != len(self.weights) or np.any(reference <= 0):
            raise ValueError("the reference measure must charge every possible target scenario")
        if not np.isfinite(epsilon) or epsilon <= 0 or not np.isfinite(kl_radius) or kl_radius < 0:
            raise ValueError("invalid entropic regularization or shifted radius")
        unnormalized = np.log(reference)[None, :] - costs / epsilon
        self.log_normalizers = logsumexp(unnormalized, axis=1)
        self.log_kernel = unnormalized - self.log_normalizers[:, None]
        self.kl_radius = float(kl_radius)
        self.transport_radius = float(epsilon * (kl_radius - self.weights @ self.log_normalizers))

    def risk(self, mask):
        bad = self.failure_mask(mask)
        if not bad.any() or bad.all():
            mass = float(bad.all())
            return RiskBounds(mass, mass, self.weights @ np.exp(self.log_kernel))
        log_bad = logsumexp(self.log_kernel[:, bad], axis=1)
        log_good = logsumexp(self.log_kernel[:, ~bad], axis=1)
        full_bad_kl = -float(self.weights @ log_bad)
        if self.kl_radius >= full_bad_kl:
            marginal = np.zeros_like(self.weights)
            marginal[bad] = self.weights @ np.exp(self.log_kernel[:, bad] - log_bad[:, None])
            return RiskBounds(1.0, 1.0, marginal)
        if self.kl_radius == 0:
            marginal = self.weights @ np.exp(self.log_kernel)
            mass = float(marginal[bad].sum())
            return RiskBounds(mass, mass, marginal)

        def tilt(beta):
            norm = np.logaddexp(log_good, log_bad + beta)
            p = np.exp(log_bad + beta - norm)
            entropy = float(self.weights @ (beta * p - norm))
            return p, norm, entropy

        a, b = 0.0, 1.0
        while tilt(b)[2] < self.kl_radius:
            b *= 2
            if not np.isfinite(b):
                raise ArithmeticError("could not bracket the Sinkhorn multiplier")
        for _ in range(70):
            beta = (a + b) / 2
            if tilt(beta)[2] <= self.kl_radius:
                a = beta
            else:
                b = beta
        p, _, _ = tilt(a)
        marginal = np.zeros_like(self.weights)
        marginal[bad] = (self.weights * p) @ np.exp(self.log_kernel[:, bad] - log_bad[:, None])
        marginal[~bad] = (self.weights * (1.0 - p)) @ np.exp(self.log_kernel[:, ~bad] - log_good[:, None])
        lower = float(marginal[bad].sum())
        _, norm, _ = tilt(b)
        upper = (self.kl_radius + float(self.weights @ norm)) / b
        return RiskBounds(lower, min(1.0, max(lower, upper)), marginal)


def whole_window_cost(features, behavior):
    """L1 means in common TRAIN-scaled coordinate units."""
    exogenous = np.asarray(features, dtype=float)
    ev = np.asarray(behavior, dtype=float)
    if exogenous.ndim != 2 or ev.ndim != 2 or len(exogenous) != len(ev):
        raise ValueError("cost needs both full exogenous and EV coordinates for each scenario")
    if not np.all(np.isfinite(exogenous)) or not np.all(np.isfinite(ev)):
        raise ValueError("transport coordinates must be finite")
    n = len(exogenous)
    cost = np.empty((n, n), dtype=float)
    for k in range(n):
        cost[k] = np.abs(exogenous - exogenous[k]).mean(axis=1) + np.abs(ev - ev[k]).mean(axis=1)
    np.fill_diagonal(cost, 0.0)
    return cost
