"""C2 site choice with frozen directed paths and reference BPR costs."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import shortest_path

from .. import coupled_dryrun_v5_1 as phys
from .bank import require


PAIRS = {5:12, 10:3, 20:10, 25:15}


BUS = tuple(phys.STATION_POWER_BUSES)


class Behavior:
    """Reference transport fit, then the original entropy-price tilt on each OD."""
    def __init__(self, frozen, data_root="data"):
        self.f = frozen
        traffic = Path(data_root) / "processed/traffic"
        link = pd.read_csv(traffic / "siouxfalls_links.csv")
        flow = pd.read_csv(traffic / "T24_reference_flows.tntp", sep=r"\s+").rename(columns={"From":"init_node", "To":"term_node"})
        link = link.merge(flow, on=["init_node","term_node"], validate="one_to_one")
        require(len(link) == 76 and len(set(link.init_node)) == 24, "T24 24/76 topology")
        link["recomputed"] = link.free_flow_time * (1 + link.b * (link.Volume / link.capacity)**link.power)
        require(float(abs(link.recomputed-link.Cost).max()) < 1e-8, "T24 archived BPR reference cost")
        m = np.zeros((24,24))
        node_a, node_b = link.init_node.to_numpy()-1, link.term_node.to_numpy()-1
        m[node_a,node_b] = link.recomputed.to_numpy() * .6  # 0.01 hours = 0.6 minutes.
        T = shortest_path(m, directed=True)
        od = pd.read_csv(traffic / "ev_od_station_assignment.csv")
        o, d = od.origin.to_numpy()-1, od.destination.to_numpy()-1
        s = [PAIRS[b]-1 for b in BUS]
        self.extra = T[o[:,None],s] + T[np.array(s),d[:,None]] - T[o,d,None]
        self.weights = od.demand_raw.to_numpy(dtype=float)
        self.weights /= self.weights.sum()
        self.kernel = np.exp(-self.extra/14)
        require(np.all(np.isfinite(self.extra)), "all four stations reachable in benchmark OD alternatives")
        self.reference_bias = {}
        self.cached = {}

    def p0(self, prior):
        support = prior > 0
        old = self.kernel[:,support].copy()
        c = prior[support]
        for _ in range(500):
            p = old / old.sum(axis=1,keepdims=True)
            observed = self.weights @ p
            if np.max(abs(observed-c)) <= 1e-13:
                return p, support
            old *= c / observed
        raise ArithmeticError("reference station–OD balancing failed")

    def ledger(self, inp, policy, eps):
        key = (inp.weather_start_utc[11:16], policy, eps)
        if key in self.cached:
            fields, info = self.cached[key]
            return replace(inp, **fields), info
        native = np.asarray(inp.ev_arrival_mwh_by_deadline, dtype=float)
        energy = native.copy()
        energy[:,:,0] = .25*np.asarray(inp.ev_uncontrolled_baseline_mw)
        result = energy.copy()
        target = None if policy == "zero" else self.f[("main_discount_bus" if policy == "rebate" else "fixed_headroom_pressure_bus")]
        shift = np.array([-self.f["incremental_discount_generalized_minutes"] if b == target else 0. for b in BUS])
        delay0, delay1 = 0., 0.
        for t,d in np.argwhere(energy.sum(axis=0)>0):
            available = energy[:,t,d].sum()
            p0, active = self.p0(energy[:,t,d]/available)
            tilt = p0 * np.exp(-shift[active]/eps)
            probs = tilt / tilt.sum(axis=1,keepdims=True)
            if target is not None:
                result[active,t,d] = available * (self.weights @ probs)
            delay0 += float(np.sum(self.weights[:,None]*p0*self.extra[:,active])) * available
            delay1 += float(np.sum(self.weights[:,None]*probs*self.extra[:,active])) * available
        require(np.max(abs(energy.sum(axis=0)-result.sum(axis=0))) <= 1e-12, "each slot and cohort energy conserved")
        flexible = result.copy()
        flexible[:,:,0] = 0
        total = result.sum(axis=-1) / .25
        mass = result.sum(axis=(1,2))
        p = mass / mass.sum()
        fields = {
            "ev_baseline_mw": total.tolist(),
            "ev_uncontrolled_baseline_mw": (result[:,:,0]/.25).tolist(),
            "ev_arrival_mwh_by_deadline": flexible.tolist(),
            "behavior_station_probabilities": p.tolist(),
            "behavior_flow_conservation_error": float(abs(p.sum()-1)),
        }
        cap_excess = np.maximum(total-.088, 0)
        info = {
            "policy": policy, "eps_minutes": eps, "discount_bus": target, "cost_change_minutes": shift.tolist(),
            "station_choice_share": p.tolist(), "station_energy_kwh": (mass*1000).tolist(),
            "station_mean_detour_minutes_reference": delay0/energy.sum(),
            "station_mean_detour_minutes_policy": delay1/energy.sum(),
            "station_nonzero_overload_slots": int((cap_excess>1e-8).sum()),
            "station_peak_load_kw": (1000*total.max(axis=1)).tolist(),
            "station_max_excess_kw": float(1000*cap_excess.max()),
            "route_scope": "reference T24 BPR and directed OD station paths; no new endogenous road equilibrium",
        }
        self.cached[key] = fields, info
        return replace(inp, **fields), info


@dataclass(frozen=True)
class World:
    index: int
    kind: str
    eta: float
    inputs: object
    features: np.ndarray


def enact(bank, response, i, policy, eps):
    src = bank.inputs(i, bank.rows[i]["source_id"])
    inp, info = response.ledger(src, policy, eps)
    return World(i, policy, eps, inp, bank.values[i,1:].copy()), info
