"""Independent AC loss-cut construction used in synthesis."""
from dataclasses import dataclass

import numpy as np

from .. import coupled_dryrun_v5_1 as phys
from .bank import require


CUT_PAD_MW = 2e-10


DUAL_PAD_MW = 2e-9


@dataclass
class ACPlanes:
    # In root MW. Coefficients multiply bus net demand in p.u.
    p: np.ndarray
    q: np.ndarray
    intercept: np.ndarray
    max_dual_identity_residual: float

    def at(self, demand):
        return np.sum(self.p * demand.real + self.q * demand.imag, axis=-1) + self.intercept


class DistFlowCuts:
    """Eliminate branch balances in a valid supporting lower bound on import."""
    def __init__(self, grid):
        self.grid = grid
        lines = grid.case["branch"][grid.case["branch"][:, 10] > .5]
        parent = lines[:, 0].astype(int) - 1
        child = lines[:, 1].astype(int) - 2
        self.parent = parent
        self.p_path = grid.path
        preceding = np.column_stack((np.zeros(32), grid.path))[:, parent].T
        downstream_lines = grid.path[:, child]
        r, x = lines[:, 2], lines[:, 3]
        self.loss_p = downstream_lines * r
        self.loss_q = downstream_lines * x
        self.volt_p = -2 * (preceding * r) @ self.p_path
        self.volt_q = -2 * (preceding * x) @ self.p_path
        self.volt_loss = (-2 * (preceding * r) @ self.loss_p
                          - 2 * (preceding * x) @ self.loss_q + preceding * (r**2 + x**2))

    def support(self, injection):
        shape = injection.shape[:-1]
        demand = injection.reshape((-1, 32))
        v = np.full_like(demand, phys.SLACK_VOLTAGE)
        for _ in range(100):
            nxt = phys.SLACK_VOLTAGE - np.conj(demand / v) @ self.grid.z.T
            if np.max(abs(nxt - v)) <= 1e-13:
                v = nxt
                break
            v = nxt
        require(np.max(abs(v - phys.SLACK_VOLTAGE + np.conj(demand / v) @ self.grid.z.T)) < 1e-11,
                "AC cut anchor was not solved")
        vp = np.column_stack((np.full(len(v), phys.SLACK_VOLTAGE), v))[:, self.parent]
        ie = np.conj(demand / v) @ self.grid.path.T
        # a,b = (P,Q)/v_parent_squared. Any real a,b give a valid cone plane.
        u = np.conj(ie / vp)
        a, b, c = 2 * u.real[..., None], 2 * u.imag[..., None], abs(u)[..., None]**2
        remaining = np.eye(32) - a * self.loss_p - b * self.loss_q + c * self.volt_loss
        r = np.broadcast_to(self.grid.r, demand.shape)
        w = np.linalg.solve(remaining.swapaxes(-2, -1), r[..., None]).squeeze(-1)
        w = np.maximum(w, 0)
        residual = r - np.einsum("nij,ni->nj", remaining, w)
        hp = a * self.p_path - c * self.volt_p
        hq = b * self.p_path - c * self.volt_q
        pc = 1 + np.einsum("nij,ni->nj", hp, w)
        qc = np.einsum("nij,ni->nj", hq, w)
        constant = (-phys.SLACK_VOLTAGE**2 * np.sum(w * c.squeeze(-1), axis=-1)
                    + self.grid.imax**2 * np.minimum(residual, 0).sum(axis=-1))
        return ACPlanes(pc.reshape((*shape, 32)) * self.grid.base,
                        qc.reshape((*shape, 32)) * self.grid.base,
                        constant.reshape(shape) * self.grid.base - CUT_PAD_MW,
                        float(np.max(abs(residual))))
