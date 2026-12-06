"""Finite-support robust R5 affine control, with independent AC admission."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from .. import coupled_dryrun_v5_1 as phys
from .bank import N, require

ELECTRIC, HEAT = "E_DOWN_180", "H_DELIVERY_180"
RESPONSE = slice(4, 16)
RECOVERY = slice(16, 28)
CAPS = {ELECTRIC: (.03, .05), HEAT: (.33, .37, .41)}
SOLVE_SECONDS = 75.0
HARD_TOL = 1e-8
SERVICE_TOL = 1e-7
BALL = 1e-8
ROUND_PAD = 1e-12
HP_FACTOR = phys.HEAT_CAPTURE_FRACTION / (phys.HEAT_PUMP_COP - 1)
DC_FACTOR = 1 + phys.COOLING_FACTOR + HP_FACTOR
IT_HEAT = phys.HEAT_CAPTURE_FRACTION + HP_FACTOR
Q_DC = (phys.q_from_pf(1, phys.IT_PF) + phys.q_from_pf(phys.COOLING_FACTOR, phys.COOLING_PF)
        + phys.q_from_pf(HP_FACTOR, phys.HEAT_PUMP_PF))
Q_EV = phys.q_from_pf(1, phys.EV_PF)
DC_BUSES = np.array(phys.DC_BUSES) - 2
EV_BUSES = np.array(phys.STATION_POWER_BUSES) - 2
ROUTES = tuple((i, j) for i in range(3) for j in range(3) if i != j)


class AffineLP:
    def __init__(self):
        self.bounds = []
        self.triplets = ([], [], [])
        self.rhs = []

    def var(self, lower=0, upper=None):
        i = len(self.bounds)
        self.bounds.append((lower, upper))
        return i

    def le(self, terms, upper):
        rows, cols, values = self.triplets
        for col, value in terms:
            if value:
                rows.append(len(self.rhs))
                cols.append(col)
                values.append(value)
        self.rhs.append(upper)

    def solve(self, objective):
        rows, cols, values = self.triplets
        matrix = coo_matrix((values, (rows, cols)), shape=(len(self.rhs), len(self.bounds))).tocsr()
        c = np.zeros(len(self.bounds))
        for col, value in objective:
            c[col] = value
        return linprog(c, A_ub=matrix, b_ub=self.rhs, bounds=self.bounds, method="highs-ds",
                       options={"time_limit": SOLVE_SECONDS, "primal_feasibility_tolerance": 1e-9,
                                "dual_feasibility_tolerance": 1e-9})


def weighted(terms, multiplier):
    return [(i, a * multiplier) for i, a in terms]


class RadialGrid:
    """Original P33 constant-power equations, evaluated on complete support.

    A ball around the solved voltage is checked by an a posteriori contraction.
    The ball and specified margins are engineering floating-point enclosures.
    Actual dispatch is also tested by the unchanged Formal AC replay.
    """
    def __init__(self, data_root="data"):
        self.data_root = Path(data_root)
        case = phys.load_p33_case(self.data_root / "processed/power/ieee33.json")
        branches = case["branch"][case["branch"][:, 10] > .5]
        require(len(branches) == 32 and np.array_equal(case["bus"][:, phys.BUS_I], np.arange(1, 34))
                and np.all(case["bus"][:, 4:6] == 0) and np.all(branches[:, 4] == 0)
                and np.all(np.isin(branches[:, 8], (0, 1))) and np.all(branches[:, 9] == 0)
                and case["gen"].shape[0] == 1 and case["gen"][0, 0] == 1
                and np.all(case["bus"][0, [phys.PD, phys.QD]] == 0), "P33 radial equation scope")
        self.case = case
        self.base = case["baseMVA"]
        self.net0 = phys.BACKGROUND_LOAD_MULTIPLIER * (
            case["bus"][1:, phys.PD] + 1j * case["bus"][1:, phys.QD])
        self.path = np.zeros((32, 32))
        parents = {int(row[1]): (int(row[0]), i) for i, row in enumerate(branches)}
        for bus in range(2, 34):
            parent = bus
            while parent != 1:
                parent, e = parents[parent]
                self.path[e, bus - 2] = 1
        self.r = branches[:, 2]
        z = self.r + 1j * branches[:, 3]
        self.z = self.path.T @ (z[:, None] * self.path)
        self.imax = phys.CURRENT_LIMIT_A * np.sqrt(3) * phys.BASE_KV_NOMINAL * 1e3 / (self.base * 1e6)

    def injection(self, mu, scale, ev_mw, res_mw):
        out = np.broadcast_to(self.net0, (*mu.shape[:-1], 32)).copy()
        it = .04 + .16 * mu / np.asarray(scale)
        for i, bus in enumerate(DC_BUSES):
            out[..., bus] += (DC_FACTOR + 1j * Q_DC) * it[..., i] - res_mw[..., i]
        for i, bus in enumerate(EV_BUSES):
            out[..., bus] += (1 + 1j * Q_EV) * ev_mw[..., i]
        return out / self.base

    def certificate(self, injection):
        shape = injection.shape[:-1]
        net = injection.reshape((-1, 32))
        v = np.full(net.shape, phys.SLACK_VOLTAGE, dtype=complex)
        for _ in range(100):
            cur = np.conj(net / v)
            next_v = phys.SLACK_VOLTAGE - cur @ self.z.T
            if np.max(np.abs(v - next_v)) <= 1e-13:
                v = next_v
                break
            v = next_v
        cur = np.conj(net / v)
        extent = abs(v)
        low = extent - BALL
        err = np.max(abs(v - phys.SLACK_VOLTAGE + cur @ self.z.T), axis=-1)
        derivative = abs(net) / low**2
        lip = np.max(derivative @ abs(self.z).T, axis=-1)
        contraction = (np.min(low, axis=-1) > 0) & (lip < 1) & (err + ROUND_PAD + BALL * lip <= BALL)
        line = abs(cur @ self.path.T)
        width = BALL * (derivative @ self.path.T) + ROUND_PAD
        p0 = net.real.sum(axis=-1)
        p_point = self.base * (p0 + line**2 @ self.r)
        p_lo = self.base * (p0 + np.maximum(0, line - width)**2 @ self.r) - ROUND_PAD
        p_hi = self.base * (p0 + (line + width)**2 @ self.r) + ROUND_PAD
        return dict(
            root=p_point.reshape(shape), lower=p_lo.reshape(shape), upper=p_hi.reshape(shape),
            min_voltage_lower=low.min(axis=-1).reshape(shape),
            min_voltage_upper=(extent.min(axis=-1) + BALL).reshape(shape),
            max_voltage_upper=(extent.max(axis=-1) + BALL).reshape(shape),
            max_voltage_lower=low.max(axis=-1).reshape(shape),
            max_current_upper=(line + width).max(axis=-1).reshape(shape),
            max_current_lower=np.maximum(0, line - width).max(axis=-1).reshape(shape),
            contraction=contraction.reshape(shape), max_map_residual=float(err.max()),
            max_lipschitz=float(lip.max()),
        )

    def surrogate_sensitivity(self, injection, reference):
        # LP only proposes controls. Acceptance uses the direction-correct AC
        # interval for the actual and matched NO_CALL injections at each point.
        step = 1e-4  # MW, numerical derivative step, not an acceptance tolerance.
        d_dc, d_ev = [], []
        for buses, coefficient, result in ((DC_BUSES, DC_FACTOR + 1j * Q_DC, d_dc),
                                           (EV_BUSES, 1 + 1j * Q_EV, d_ev)):
            for bus in buses:
                shifted = injection.copy()
                shifted[..., bus] += coefficient * step / self.base
                alternate = self.certificate(shifted)
                require(np.all(alternate["contraction"]), "unresolved electrical surrogate")
                result.append((alternate["root"] - reference["root"]) / step)
        return np.moveaxis(d_dc, 0, -1), np.moveaxis(d_ev, 0, -1)


@dataclass
class Plan:
    defer_const: list
    defer_gain: list
    migration_const: list
    migration_gain: list
    ev_mw: list
    # Each gain multiplies only the corresponding origin site's previous F residual.
    def commands(self, slot, residual):
        deferred = np.array(self.defer_const[slot]) + np.array(self.defer_gain[slot]) * residual
        routes = np.array(self.migration_const[slot]) + np.array(self.migration_gain[slot]) * residual[:, None]
        return deferred, routes, np.asarray(self.ev_mw)[:, slot, :]


class Admission:
    def __init__(self, bank, notice_clock, center, radius):
        self.members = bank.support(notice_clock, center, radius)
        self.offered = bank.offered[self.members]
        self.flex = bank.flex[self.members]
        self.scale = np.array(bank.rows[0]["compute_scale_gpu_h"])
        require(np.all(self.offered - self.flex >= 0), "v6.1 nonnegative rigid work")
        ev = bank.ev[str(notice_clock)]
        self.arrivals = np.array(ev["ev_arrival_mwh_by_deadline"])
        self.rigid_ev = np.array(ev["ev_uncontrolled_baseline_mw"]).T
        self.nc_ev = np.array(ev["ev_baseline_mw"]).T
        self.residual = (bank.values[self.members, :-1, 6:9] - center[6:9]) / bank.flex_scale
        self.residual[:, 0, :] = 0  # notice prefix is already observed; no free innovation
        self.res = np.concatenate((bank.wind[self.members], bank.values[self.members, 1:, 0, None]), axis=-1)
        self.grid = RadialGrid(bank.data_root)
        injected = self.grid.injection(self.offered, self.scale, self.nc_ev, self.res)
        self.nc = self.grid.certificate(injected)
        self.dc_derivative, self.ev_derivative = self.grid.surrogate_sensitivity(injected, self.nc)
        self.verify_shared_thermal()
        self.it_nc = .04 + .16 * self.offered / self.scale
        self.nc_pass = self.electrical_pass(self.nc)
        require(np.all(self.nc_pass), "some same-clock in-tube NO_CALL worlds lack checked original P33")

    def verify_shared_thermal(self):
        # Fixed H23 head temperature and pipe flow. With the source history,
        # the transport recursion is invariant across policies and input paths.
        thermal = self.grid.data_root / "processed/heat/THERMAL_DELAY_REGISTRY_v5_1.csv"
        pipes = pd.read_csv(thermal).sort_values("pipe_id")
        prior = {"H": 80.0}
        loss = 0.0
        for pipe in pipes.itertuples(index=False):
            head, tail = str(pipe.head), str(pipe.tail)
            require(tail not in prior and int(pipe.delay_slots) > 0, "H23 source path or lag")
            upstream = prior[head]
            downstream = 10.0 + pipe.attenuation_a_p * (upstream - 10.0)
            require(abs(upstream - pipe.no_call_head_temperature_c) <= HARD_TOL
                    and abs(downstream - pipe.no_call_tail_temperature_c) <= HARD_TOL
                    and 10 <= downstream <= 80, "H23 source fixed point")
            prior[tail] = downstream
            loss += pipe.no_call_pipe_heat_loss_mwth
        require(len(prior) == 23 and np.all(self.rigid_ev >= 0)
                and self.rigid_ev.sum() > 0, "H23 or original fixed EV ledger")
        self.heat_upper = phys.HEAT_DEMAND_MWTH + loss

    def electrical_pass(self, ac):
        return (ac["contraction"] & (ac["min_voltage_lower"] >= phys.VOLTAGE_MIN)
                & (ac["max_voltage_upper"] <= phys.VOLTAGE_MAX) & (ac["max_current_upper"] <= self.grid.imax))

    def propose(self, family, capacity):
        require(capacity in CAPS[family], "frozen fixed-q capacity")
        model = AffineLP()
        d = {}
        m = {}
        # All 3 DCs and 6 directed migrations stay available. The affine gain
        # class uses the latest released eligible-work observation at its origin.
        for t in range(N):
            for i in range(3):
                if t == N - 1:
                    d[t, i] = (model.var(0, 0), None)
                else:
                    d[t, i] = (model.var(0), None if t == 0 else model.var(-self.scale[i], self.scale[i]))
            for i, j in ROUTES:
                m[t, i, j] = (model.var(0), None if t == 0 else model.var(-self.scale[i], self.scale[i]))

        ev = {}
        by_st = {}
        for s in range(4):
            for k in range(1, N + 1):
                pieces = []
                seen = 0.0
                for t in range(k):
                    seen += self.arrivals[s, t, k]
                    if seen > 0:
                        col = ev[s, t, k] = model.var(0, .088)
                        pieces.append((col, 1))
                        by_st.setdefault((t, s), []).append((col, 1))
                        model.le(pieces, seen / .25)
                if pieces:
                    model.le(weighted(pieces, -1), -seen / .25)
            for t in range(N):
                model.le(by_st.get((t, s), ()), .088 - self.rigid_ev[t, s])

        slack = model.var(None, None)
        heat_gradient = IT_HEAT * .16 / self.scale
        for w in range(len(self.members)):
            def command(pair, t, i):
                base, gain = pair
                terms = [(base, 1)]
                if gain is not None:
                    terms.append((gain, self.residual[w, t, i]))
                return terms

            for t in range(N):
                routes = {(i, j): command(m[t, i, j], t, i) for i, j in ROUTES}
                deltas = []
                for i in range(3):
                    defer = command(d[t, i], t, i)
                    out = [term for j in range(3) if j != i for term in routes[i, j]]
                    inc = [term for j in range(3) if j != i for term in routes[j, i]]
                    previous = command(d[t - 1, i], t - 1, i) if t else []
                    model.le(weighted(defer, -1), 0)
                    for j in range(3):
                        if i != j:
                            model.le(weighted(routes[i, j], -1), 0)
                    model.le(defer + out, self.flex[w, t, i])
                    diff = weighted(defer + out, -1) + inc + previous
                    model.le(diff, self.scale[i] - self.offered[w, t, i])
                    deltas.append(diff)
                if t < 4:
                    continue
                if family == ELECTRIC:
                    diff = [term for i in range(3) for term in
                            weighted(deltas[i], self.dc_derivative[w, t, i] * .16 / self.scale[i])]
                    change0 = float(np.dot(self.ev_derivative[w, t], self.rigid_ev[t] - self.nc_ev[t]))
                    for s in range(4):
                        diff.extend(weighted(by_st.get((t, s), ()), self.ev_derivative[w, t, s]))
                    # Offset positive for recovery. Maximize common signed headroom.
                    model.le(diff + [(slack, 1)], (capacity if t >= 16 else -capacity) - change0)
                else:
                    diff = [term for i in range(3) for term in weighted(deltas[i], -heat_gradient[i])]
                    bound = capacity if t >= 16 else IT_HEAT * sum(self.it_nc[w, t]) - capacity
                    model.le(diff + [(slack, 1)], bound)

        result = model.solve([(slack, -1)])
        receipt = {"solver": "SciPy HiGHS dual simplex", "solver_status": int(result.status),
                   "solver_message": result.message, "num_variables": len(model.bounds),
                   "num_linear_rows": len(model.rhs), "budget_seconds": SOLVE_SECONDS}
        if result.status != 0:
            receipt["state"] = "MODEL_CLASS_INFEASIBLE" if result.status == 2 else "INCOMPLETE"
            return None, receipt
        receipt["surrogate_margin_MW_or_MWth"] = float(result.x[slack])
        x = result.x
        defer0, k_defer = np.zeros((N, 3)), np.zeros((N, 3))
        migration0, k_migration = np.zeros((N, 3, 3)), np.zeros((N, 3, 3))
        power = np.zeros_like(self.arrivals)
        for (t, i), (a, g) in d.items():
            defer0[t, i], k_defer[t, i] = x[a], 0 if g is None else x[g]
        for (t, i, j), (a, g) in m.items():
            migration0[t, i, j], k_migration[t, i, j] = x[a], 0 if g is None else x[g]
        for key, col in ev.items():
            power[key] = x[col]
        plan = Plan(defer0.tolist(), k_defer.tolist(), migration0.tolist(), k_migration.tolist(), power.tolist())
        return plan, dict(receipt, **self.validate(plan, family, capacity))

    def validate(self, plan, family, q):
        n = len(self.members)
        d = np.array(plan.defer_const) + np.array(plan.defer_gain) * self.residual
        m = (np.array(plan.migration_const)
             + np.array(plan.migration_gain) * self.residual[..., :, None])
        prev = np.concatenate((np.zeros((n, 1, 3)), d[:, :-1, :]), axis=1)
        mu = self.offered - d + prev + m.sum(axis=-2) - m.sum(axis=-1)
        allocations = np.array(plan.ev_mw)
        power = self.rigid_ev + allocations.sum(axis=-1).T
        debt = (self.arrivals - .25 * allocations).cumsum(axis=1)
        close_debt = np.array([debt[:, k - 1, k] for k in range(1, N + 1)])
        t_or_after_deadline = np.arange(N + 1)[None, :] <= np.arange(N)[:, None]
        compute_ok = ((d >= -HARD_TOL).all(axis=-1) & (m >= -HARD_TOL).all(axis=(-1, -2))
                      & (d + m.sum(axis=-1) <= self.flex + HARD_TOL).all(axis=-1)
                      & (mu >= -HARD_TOL).all(axis=-1) & (mu <= self.scale + HARD_TOL).all(axis=-1))
        ev_ok = bool(np.all(debt >= -HARD_TOL) and np.max(abs(close_debt)) <= HARD_TOL
                     and np.max(abs(debt[:, -1, :])) <= HARD_TOL and np.all(allocations >= -HARD_TOL)
                     and np.max(abs(allocations[:, t_or_after_deadline])) <= HARD_TOL
                     and np.all(power >= -HARD_TOL) and np.all(power <= .088 + HARD_TOL))
        heat = IT_HEAT * (.04 + .16 * mu / self.scale).sum(axis=-1)
        nc_heat = IT_HEAT * self.it_nc.sum(axis=-1)
        ac = self.grid.certificate(self.grid.injection(mu, self.scale, power, self.res))
        deliver = ((self.nc["lower"] - ac["upper"] if family == ELECTRIC else heat)[:, RESPONSE])
        rebound = ((ac["upper"] - self.nc["lower"] if family == ELECTRIC else nc_heat - heat)[:, RECOVERY])
        original = self.electrical_pass(ac) & compute_ok & (heat >= 0) & (heat <= self.heat_upper)
        if not ev_ok or np.max(abs(d[:, -1])) > HARD_TOL:
            original[:] = False
        original[:, RESPONSE] &= deliver >= q - SERVICE_TOL
        original[:, RECOVERY] &= rebound <= q + SERVICE_TOL
        bad = np.argwhere(~original)
        first = None if not len(bad) else (self.members[bad[0, 0]] + 1, int(bad[0, 1]))
        delivered_at = np.unravel_index(np.argmin(deliver), deliver.shape)
        rebound_at = np.unravel_index(np.argmax(rebound), rebound.shape)
        require(np.isfinite(deliver).all() and np.isfinite(rebound).all(), "unresolved AC/nonfinite original margin")
        state = ("CERTIFIED_IN_DECLARED_SUPPORT" if not len(bad) else
                 "INCOMPLETE" if not np.all(ac["contraction"]) else "PROPOSED_PLAN_NOT_CERTIFIED")
        return {"state": state, "support_events": n, "support_slots": n * N, "failing_slots": len(bad),
                "first_failing_source_ordinal_and_slot": first, "all_ev_deadlines_close": ev_ok,
                "compute_slots_with_violation": int((~compute_ok).sum()),
                "min_delivery_lower": float(deliver[delivered_at]),
                "min_delivery_source_and_slot": (self.members[delivered_at[0]] + 1, int(delivered_at[1]) + 4),
                "max_rebound_upper": float(rebound[rebound_at]),
                "max_rebound_source_and_slot": (self.members[rebound_at[0]] + 1, int(rebound_at[1]) + 16),
                "minimum_voltage_lower": float(ac["min_voltage_lower"].min()),
                "maximum_voltage_upper": float(ac["max_voltage_upper"].max()),
                "maximum_current_upper_pu": float(ac["max_current_upper"].max()),
                "max_ac_map_residual": ac["max_map_residual"], "max_ac_lipschitz": ac["max_lipschitz"],
                "full_support_original_ac_ball": bool(np.all(ac["contraction"]))}
