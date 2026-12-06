"""One-event coupled P33/H23/C3/T24-B SCIP engineering dry-run.

The implementation is deliberately limited to the v5.1-authorized first valid
TRAIN composite event and three TEST_ONLY_NONSCIENTIFIC solves.  It does not
enumerate TEST, calibrate action levels, or run formal S0--S7/R0--R5 results.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd
from pypower.api import ppoption, runpf
from pypower.idx_bus import BASE_KV as BUS_BASE_KV, BUS_I, PD, QD, VM
from pypower.idx_gen import VG
from pyscipopt import quicksum

from .scientific_materialization_v5_1 import (
    NOTIFICATION_SLOTS,
    RECOVERY_SLOTS,
    SERVICE_SLOTS,
    SLOT_MINUTES,
    SLOT_SECONDS,
    STATION_POWER_BUSES,
    STATION_PROFILE_COLUMNS,
    WINDOW_SLOTS,
    tolerance_normalized_entropy_response,
)
from .scip_adapter import ScipAdapter, SolveSummary


BASE_MVA = 10.0
BASE_KV_NOMINAL = 12.66
VOLTAGE_MIN = 0.95
VOLTAGE_MAX = 1.05
SLACK_VOLTAGE = 1.02
CURRENT_LIMIT_A = 300.0
BACKGROUND_LOAD_MULTIPLIER = 0.60
DC_BUSES = (6, 24, 30)
RES_COLUMNS = {6: "wt1_mw", 24: "wt2_mw", 30: "pv_ac_mw"}
HEAT_DEMAND_MWTH = 3.0
COOLING_FACTOR = 0.30
HEAT_CAPTURE_FRACTION = 0.80
HEAT_PUMP_COP = 4.0
IT_PF = 0.99
COOLING_PF = 0.95
HEAT_PUMP_PF = 0.95
EV_PF = 0.95
RELATIVE_LEXICOGRAPHIC_TOLERANCE = 1e-6
PHYSICS_TOLERANCES = {
    "AC_equation_replay_max_normalized_residual": 1e-7,
    "AC_limit_excess_normalized": 5e-6,
    "SOC_relaxation_gap_normalized": 5e-5,
    "compute_work_energy_conservation_normalized": 5e-5,
    "behavior_flow_conservation_normalized": 5e-5,
    "thermal_source_replay_relative_error": 5e-3,
    "terminal_normalized_deviation": 5e-3,
}


def _matrix(text: str, name: str) -> np.ndarray:
    match = re.search(rf"mpc\.{re.escape(name)}\s*=\s*\[(.*?)\];", text, flags=re.S)
    if not match:
        raise ValueError(f"missing matrix mpc.{name}")
    rows: list[list[float]] = []
    for raw_line in match.group(1).splitlines():
        line = raw_line.split("%", 1)[0].strip().rstrip(";")
        if line:
            rows.append([float(value) for value in line.split()])
    return np.asarray(rows, dtype=float)


def load_p33_case(path: Path) -> dict[str, Any]:
    if path.suffix.lower() == ".json":
        case = json.loads(path.read_text(encoding="utf-8"))
        for matrix in ("bus", "gen", "branch", "gencost"):
            case[matrix] = np.asarray(case[matrix], dtype=float)
        return case
    text = path.read_text(encoding="utf-8")
    base_match = re.search(r"mpc\.baseMVA\s*=\s*([0-9.]+)\s*;", text)
    if not base_match:
        raise ValueError("baseMVA not found")
    base_mva = float(base_match.group(1))
    bus = _matrix(text, "bus")
    gen = _matrix(text, "gen")
    branch = _matrix(text, "branch")
    gencost = _matrix(text, "gencost")
    bus[:, [PD, QD]] /= 1000.0
    vbase = bus[0, BUS_BASE_KV] * 1e3
    sbase = base_mva * 1e6
    branch[:, [2, 3]] /= vbase**2 / sbase
    return {
        "version": "2",
        "baseMVA": base_mva,
        "bus": bus,
        "gen": gen,
        "branch": branch,
        "gencost": gencost,
    }


def q_from_pf(p: Any, pf: float) -> Any:
    return p * math.tan(math.acos(pf))


@dataclass(frozen=True)
class EventInputs:
    event_id: str
    weather_start_utc: str
    compute_start_trace_s: int
    weather: list[dict[str, Any]]
    compute_baseline_work_gpu_h: list[list[float]]
    compute_flexible_work_gpu_h: list[list[float]]
    compute_scale_gpu_h: list[float]
    ev_baseline_mw: list[list[float]]
    ev_uncontrolled_baseline_mw: list[list[float]]
    ev_arrival_mwh_by_deadline: list[list[list[float]]]
    behavior_station_probabilities: list[float]
    behavior_flow_conservation_error: float


def _overlap_work_profile(
    tasks: pd.DataFrame,
    *,
    start_s: int,
) -> tuple[np.ndarray, np.ndarray]:
    baseline = np.zeros(WINDOW_SLOTS, dtype=float)
    flexible = np.zeros(WINDOW_SLOTS, dtype=float)
    window_end = start_s + WINDOW_SLOTS * SLOT_SECONDS
    subset = tasks.loc[
        tasks["first_instance_start_s"].lt(window_end)
        & tasks["last_instance_end_s"].gt(start_s)
    ]
    for row in subset.itertuples(index=False):
        request = float(row.inst_num) * float(row.plan_gpu) / 100.0
        left = max(float(row.first_instance_start_s), float(start_s))
        right = min(float(row.last_instance_end_s), float(window_end))
        first = max(0, int(math.floor((left - start_s) / SLOT_SECONDS)))
        last = min(WINDOW_SLOTS - 1, int(math.floor(np.nextafter(right, -np.inf) - start_s) // SLOT_SECONDS))
        for slot in range(first, last + 1):
            slot_left = start_s + slot * SLOT_SECONDS
            overlap = max(0.0, min(right, slot_left + SLOT_SECONDS) - max(left, slot_left))
            work = request * overlap / 3600.0
            baseline[slot] += work
            if float(row.paper_latency_s) > 600.0:
                flexible[slot] += work
    return baseline, flexible


def _event_ev_inputs(
    root: Path,
    cohort_registry: pd.DataFrame,
    weather_start: pd.Timestamp,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    traffic = pd.read_csv(root / "processed/traffic/ev_uncontrolled_calibration_profile.csv")
    by_minute = traffic.set_index("minute_of_day")
    baseline = np.zeros((len(STATION_POWER_BUSES), WINDOW_SLOTS), dtype=float)
    uncontrolled = np.zeros_like(baseline)
    arrivals = np.zeros(
        (len(STATION_POWER_BUSES), WINDOW_SLOTS, WINDOW_SLOTS + 1), dtype=float
    )
    daily_station_energy = np.asarray(
        [float(traffic[STATION_PROFILE_COLUMNS[bus]].sum() * 0.25) for bus in STATION_POWER_BUSES]
    )
    nominal = daily_station_energy / daily_station_energy.sum()
    behavior = tolerance_normalized_entropy_response([0.0] * 4, nominal, 14.0)
    flow_error = abs(float(behavior.sum()) - 1.0)
    for station_index, bus in enumerate(STATION_POWER_BUSES):
        station_rows = cohort_registry.loc[cohort_registry["station_power_bus"].eq(bus)]
        for slot in range(WINDOW_SLOTS):
            timestamp = weather_start + pd.Timedelta(minutes=SLOT_MINUTES * slot)
            minute = int(timestamp.hour * 60 + timestamp.minute)
            arrival_bin = minute // SLOT_MINUTES
            power = float(by_minute.loc[minute, STATION_PROFILE_COLUMNS[bus]])
            baseline[station_index, slot] = power
            energy_mwh = power * 0.25
            conditional = station_rows.loc[station_rows["arrival_bin"].eq(arrival_bin)].copy()
            if conditional.empty or energy_mwh <= 0.0:
                # No observed-next-departure cohort means the entire slot is
                # unresolved and therefore stays fixed at baseline.
                uncontrolled[station_index, slot] = power
                continue
            observed_share = float(
                conditional["observed_energy_share_at_arrival"].iloc[0]
            )
            if not 0.0 <= observed_share <= 1.0:
                raise RuntimeError("invalid observed-next-departure energy share")
            uncontrolled[station_index, slot] = power * (1.0 - observed_share)
            flexible_energy_mwh = energy_mwh * observed_share
            weights = conditional[
                "observed_departure_conditional_fraction"
            ].to_numpy(float)
            if not np.isclose(weights.sum(), 1.0, atol=1e-12):
                raise RuntimeError("departure conditionals do not sum to one")
            for record, weight in zip(conditional.itertuples(index=False), weights, strict=True):
                relative_deadline = slot + int(record.departure_bin_exclusive) - arrival_bin
                deadline = min(WINDOW_SLOTS, max(slot + 1, relative_deadline))
                arrivals[station_index, slot, deadline] += flexible_energy_mwh * float(weight)
    return baseline, uncontrolled, arrivals, behavior, flow_error


class CoupledDryRunModel:
    def __init__(
        self,
        root: Path,
        output: Path,
        inputs: EventInputs,
        *,
        family: str,
        no_call_reference: Mapping[str, Any] | None = None,
        hide_output: bool = True,
    ) -> None:
        if family not in {"NO_CALL", "E_DOWN_180", "H_DELIVERY_180"}:
            raise ValueError(f"unsupported dry-run family {family}")
        if family != "NO_CALL" and no_call_reference is None:
            raise ValueError("service solve requires matched NO_CALL reference")
        self.root = root
        self.output = output
        self.inputs = inputs
        self.family = family
        self.no_call_reference = no_call_reference
        self.adapter = ScipAdapter(f"v5_1_{family}", hide_output=hide_output)
        self.model = self.adapter.model
        self.case = load_p33_case(root / "processed/power/ieee33.json")
        self.variables: dict[str, Any] = {}
        self.soc_constraints: list[Any] = []
        self.stage_1_incumbent_values: dict[str, float] = {}
        self.stage_2_warm_start_accepted: bool | None = None
        self._build()

    def _build(self) -> None:
        self._build_compute()
        self._build_ev()
        self._build_thermal()
        self._build_p33()
        self._build_service()

    def _build_compute(self) -> None:
        mu: dict[tuple[int, int], Any] = {}
        deferred: dict[tuple[int, int], Any] = {}
        migration: dict[tuple[int, int, int], Any] = {}
        server_on: dict[tuple[int, int], Any] = {}
        for dc in range(3):
            scale = self.inputs.compute_scale_gpu_h[dc]
            for t in range(WINDOW_SLOTS):
                deferred[dc, t] = self.adapter.continuous_var(
                    f"compute_defer_dc{dc+1}_t{t:02d}",
                    lb=0.0,
                    ub=float(self.inputs.compute_flexible_work_gpu_h[dc][t]),
                )
                mu[dc, t] = self.adapter.continuous_var(
                    f"compute_service_dc{dc+1}_t{t:02d}", lb=0.0, ub=scale
                )
                server_on[dc, t] = self.adapter.binary_var(f"server_on_dc{dc+1}_t{t:02d}")
                rigid_work = (
                    float(self.inputs.compute_baseline_work_gpu_h[dc][t])
                    - float(self.inputs.compute_flexible_work_gpu_h[dc][t])
                )
                if rigid_work <= 0.0:
                    raise RuntimeError(
                        "selected dry-run event lacks a positive rigid-work lower bound; "
                        "server-on cannot be fixed by logical implication"
                    )
                # mu >= baseline - (defer + outgoing) >= rigid_work > 0,
                # therefore u_norm <= z_srv forces this binary to one.  Expose
                # the implied bound so SCIP does not branch on 84 fixed states.
                self.adapter.add_equality(
                    server_on[dc, t],
                    1.0,
                    name=f"event_implied_server_on_dc{dc+1}_t{t:02d}",
                )
                self.adapter.add_less_equal(
                    mu[dc, t] / scale,
                    server_on[dc, t],
                    name=f"compute_utilization_on_dc{dc+1}_t{t:02d}",
                )
                for destination in range(3):
                    if destination != dc:
                        migration[dc, destination, t] = self.adapter.continuous_var(
                            f"admission_route_dc{dc+1}_to_dc{destination+1}_t{t:02d}",
                            lb=0.0,
                            ub=float(self.inputs.compute_flexible_work_gpu_h[dc][t]),
                        )
            self.adapter.add_equality(
                deferred[dc, WINDOW_SLOTS - 1],
                0.0,
                name=f"compute_terminal_deferral_zero_dc{dc+1}",
            )
        for dc in range(3):
            for t in range(WINDOW_SLOTS):
                outgoing = quicksum(
                    migration[dc, destination, t]
                    for destination in range(3)
                    if destination != dc
                )
                incoming = quicksum(
                    migration[source, dc, t]
                    for source in range(3)
                    if source != dc
                )
                self.adapter.add_less_equal(
                    deferred[dc, t] + outgoing,
                    float(self.inputs.compute_flexible_work_gpu_h[dc][t]),
                    name=f"admission_only_flexible_budget_dc{dc+1}_t{t:02d}",
                )
                previous_deferral = deferred[dc, t - 1] if t > 0 else 0.0
                self.adapter.add_equality(
                    mu[dc, t],
                    float(self.inputs.compute_baseline_work_gpu_h[dc][t])
                    - deferred[dc, t]
                    + previous_deferral
                    + incoming
                    - outgoing,
                    name=f"compute_one_slot_conservation_dc{dc+1}_t{t:02d}",
                )
                if self.family == "NO_CALL":
                    self.adapter.add_equality(
                        deferred[dc, t], 0.0, name=f"no_call_no_deferral_dc{dc+1}_t{t:02d}"
                    )
                    for destination in range(3):
                        if destination != dc:
                            self.adapter.add_equality(
                                migration[dc, destination, t],
                                0.0,
                                name=f"no_call_no_route_{dc+1}_{destination+1}_t{t:02d}",
                            )
        self.variables.update(
            {
                "compute_mu": mu,
                "compute_deferred": deferred,
                "compute_migration": migration,
                "server_on": server_on,
            }
        )

    def _build_ev(self) -> None:
        charge: dict[tuple[int, int], Any] = {}
        allocation: dict[tuple[int, int, int], Any] = {}
        debt: dict[tuple[int, int, int], Any] = {}
        arrivals = np.asarray(self.inputs.ev_arrival_mwh_by_deadline, dtype=float)
        for station in range(len(STATION_POWER_BUSES)):
            for deadline in range(1, WINDOW_SLOTS + 1):
                debt[station, deadline, 0] = self.adapter.continuous_var(
                    f"ev_debt_s{station}_d{deadline:02d}_b00", lb=0.0, ub=None
                )
                self.adapter.add_equality(
                    debt[station, deadline, 0],
                    0.0,
                    name=f"ev_initial_debt_s{station}_d{deadline:02d}",
                )
                for t in range(WINDOW_SLOTS):
                    debt[station, deadline, t + 1] = self.adapter.continuous_var(
                        f"ev_debt_s{station}_d{deadline:02d}_b{t+1:02d}", lb=0.0, ub=None
                    )
                    allocation[station, deadline, t] = self.adapter.continuous_var(
                        f"ev_charge_alloc_s{station}_d{deadline:02d}_t{t:02d}",
                        lb=0.0,
                        ub=0.088,
                    )
                    arrival = float(arrivals[station, t, deadline])
                    self.adapter.add_equality(
                        debt[station, deadline, t + 1],
                        debt[station, deadline, t]
                        + arrival
                        - 0.25 * allocation[station, deadline, t],
                        name=f"ev_debt_update_s{station}_d{deadline:02d}_t{t:02d}",
                    )
                    if t >= deadline:
                        self.adapter.add_equality(
                            allocation[station, deadline, t],
                            0.0,
                            name=f"ev_no_charge_after_departure_s{station}_d{deadline:02d}_t{t:02d}",
                        )
                self.adapter.add_equality(
                    debt[station, deadline, deadline],
                    0.0,
                    name=f"ev_hard_departure_closure_s{station}_d{deadline:02d}",
                )
                self.adapter.add_equality(
                    debt[station, deadline, WINDOW_SLOTS],
                    0.0,
                    name=f"ev_terminal_closure_s{station}_d{deadline:02d}",
                )
            for t in range(WINDOW_SLOTS):
                charge[station, t] = self.adapter.continuous_var(
                    f"ev_station_charge_s{station}_t{t:02d}", lb=0.0, ub=0.088
                )
                self.adapter.add_equality(
                    charge[station, t],
                    float(self.inputs.ev_uncontrolled_baseline_mw[station][t])
                    + quicksum(
                        allocation[station, deadline, t]
                        for deadline in range(1, WINDOW_SLOTS + 1)
                    ),
                    name=f"ev_station_charge_sum_s{station}_t{t:02d}",
                )
                if self.family == "NO_CALL":
                    self.adapter.add_equality(
                        charge[station, t],
                        float(self.inputs.ev_baseline_mw[station][t]),
                        name=f"ev_no_call_baseline_s{station}_t{t:02d}",
                    )
        self.variables.update(
            {"ev_charge": charge, "ev_allocation": allocation, "ev_debt": debt}
        )

    def _it_power(self, dc: int, t: int) -> Any:
        mu = self.variables["compute_mu"][dc, t]
        z = self.variables["server_on"][dc, t]
        return 0.04 * z + 0.16 * mu / self.inputs.compute_scale_gpu_h[dc]

    def _build_thermal(self) -> None:
        thermal = pd.read_csv(self.output / "THERMAL_DELAY_REGISTRY_v5_1.csv")
        nodes = ["H"] + [str(i) for i in range(1, 23)]
        node_temperature: dict[tuple[str, int], Any] = {}
        pipe_out: dict[tuple[int, int], Any] = {}
        for t in range(WINDOW_SLOTS):
            node_temperature["H", t] = self.adapter.continuous_var(
                f"heat_temp_H_t{t:02d}", lb=80.0, ub=80.0
            )
        for row in thermal.sort_values("pipe_id").itertuples(index=False):
            head = str(row.head)
            tail = str(row.tail)
            delay = int(row.delay_slots)
            attenuation = float(row.attenuation_a_p)
            history_head = float(row.no_call_head_temperature_c)
            for t in range(WINDOW_SLOTS):
                if (tail, t) not in node_temperature:
                    node_temperature[tail, t] = self.adapter.continuous_var(
                        f"heat_temp_{tail}_t{t:02d}", lb=10.0, ub=80.0
                    )
                pipe_out[int(row.pipe_id), t] = self.adapter.continuous_var(
                    f"heat_pipe_out_p{int(row.pipe_id):02d}_t{t:02d}", lb=10.0, ub=80.0
                )
                delayed_head = (
                    node_temperature[head, t - delay]
                    if t - delay >= 0
                    else history_head
                )
                self.adapter.add_equality(
                    pipe_out[int(row.pipe_id), t],
                    10.0 + attenuation * (delayed_head - 10.0),
                    name=f"heat_delay_p{int(row.pipe_id):02d}_t{t:02d}",
                )
                self.adapter.add_equality(
                    node_temperature[tail, t],
                    pipe_out[int(row.pipe_id), t],
                    name=f"heat_radial_node_temp_{tail}_t{t:02d}",
                )
        total_loss = float(thermal["no_call_pipe_heat_loss_mwth"].sum())
        source_upper = HEAT_DEMAND_MWTH + total_loss
        central_source: dict[int, Any] = {}
        heat_delivery: dict[int, Any] = {}
        hp_power: dict[tuple[int, int], Any] = {}
        for t in range(WINDOW_SLOTS):
            q_dh_terms = []
            for dc in range(3):
                it = self._it_power(dc, t)
                captured = HEAT_CAPTURE_FRACTION * it
                hp_power[dc, t] = captured / (HEAT_PUMP_COP - 1.0)
                q_dh_terms.append(captured + hp_power[dc, t])
            heat_delivery[t] = quicksum(q_dh_terms)
            central_source[t] = self.adapter.continuous_var(
                f"central_heat_source_t{t:02d}", lb=0.0, ub=source_upper
            )
            self.adapter.add_equality(
                central_source[t] + heat_delivery[t],
                HEAT_DEMAND_MWTH + total_loss,
                name=f"heat_source_balance_t{t:02d}",
            )
        self.variables.update(
            {
                "heat_node_temperature": node_temperature,
                "heat_pipe_out": pipe_out,
                "heat_central_source": central_source,
                "heat_delivery": heat_delivery,
                "heat_pump_power": hp_power,
                "heat_total_loss_mwth": total_loss,
                "heat_source_upper_mwth": source_upper,
            }
        )

    def _build_p33(self) -> None:
        branch_data = self.case["branch"]
        active_rows = branch_data[branch_data[:, 10] > 0.5]
        if len(active_rows) != 32:
            raise RuntimeError(f"frozen radial P33 requires 32 active branches, found {len(active_rows)}")
        branches = [
            (index, int(row[0]), int(row[1]), float(row[2]), float(row[3]))
            for index, row in enumerate(active_rows)
        ]
        children: dict[int, list[int]] = {bus: [] for bus in range(1, 34)}
        parent: dict[int, tuple[int, int]] = {}
        for branch_index, head, tail, _r, _x in branches:
            children[head].append(branch_index)
            parent[tail] = (branch_index, head)
        if set(parent) != set(range(2, 34)):
            raise RuntimeError("active P33 branches are not a rooted 33-bus radial tree")
        i_base = BASE_MVA * 1e6 / (math.sqrt(3.0) * BASE_KV_NOMINAL * 1e3)
        l_max = (CURRENT_LIMIT_A / i_base) ** 2
        p_flow: dict[tuple[int, int], Any] = {}
        q_flow: dict[tuple[int, int], Any] = {}
        current_sq: dict[tuple[int, int], Any] = {}
        voltage_sq: dict[tuple[int, int], Any] = {}
        root_import: dict[int, Any] = {}
        root_reactive: dict[int, Any] = {}
        bus_rows = {int(row[BUS_I]): row for row in self.case["bus"]}
        for t in range(WINDOW_SLOTS):
            for bus in range(1, 34):
                if bus == 1:
                    voltage_sq[bus, t] = self.adapter.continuous_var(
                        f"v2_bus01_t{t:02d}",
                        lb=SLACK_VOLTAGE**2,
                        ub=SLACK_VOLTAGE**2,
                    )
                else:
                    voltage_sq[bus, t] = self.adapter.continuous_var(
                        f"v2_bus{bus:02d}_t{t:02d}",
                        lb=VOLTAGE_MIN**2,
                        ub=VOLTAGE_MAX**2,
                    )
            for branch_index, head, tail, _r, _x in branches:
                p_flow[branch_index, t] = self.adapter.continuous_var(
                    f"P_branch{head:02d}_{tail:02d}_t{t:02d}", lb=-2.0, ub=2.0
                )
                q_flow[branch_index, t] = self.adapter.continuous_var(
                    f"Q_branch{head:02d}_{tail:02d}_t{t:02d}", lb=-2.0, ub=2.0
                )
                current_sq[branch_index, t] = self.adapter.continuous_var(
                    f"l_branch{head:02d}_{tail:02d}_t{t:02d}", lb=0.0, ub=l_max
                )
                self.adapter.add_equality(
                    voltage_sq[tail, t],
                    voltage_sq[head, t]
                    - 2.0
                    * (
                        _r * p_flow[branch_index, t]
                        + _x * q_flow[branch_index, t]
                    )
                    + (_r * _r + _x * _x) * current_sq[branch_index, t],
                    name=f"p33_voltage_drop_b{branch_index:02d}_t{t:02d}",
                )
                cons = self.adapter.add_branch_flow_soc(
                    p_flow[branch_index, t],
                    q_flow[branch_index, t],
                    voltage_sq[head, t],
                    current_sq[branch_index, t],
                    name=f"branch_flow_soc_b{branch_index:02d}_t{t:02d}",
                )
                self.soc_constraints.append(cons)
            for bus in range(2, 34):
                parent_branch, _head = parent[bus]
                outgoing_p = quicksum(p_flow[index, t] for index in children[bus])
                outgoing_q = quicksum(q_flow[index, t] for index in children[bus])
                row = bus_rows[bus]
                p_load: Any = BACKGROUND_LOAD_MULTIPLIER * float(row[PD])
                q_load: Any = BACKGROUND_LOAD_MULTIPLIER * float(row[QD])
                if bus in DC_BUSES:
                    dc = DC_BUSES.index(bus)
                    it = self._it_power(dc, t)
                    cooling = COOLING_FACTOR * it
                    hp = self.variables["heat_pump_power"][dc, t]
                    p_load = p_load + it + cooling + hp
                    q_load = q_load + q_from_pf(it, IT_PF) + q_from_pf(cooling, COOLING_PF) + q_from_pf(hp, HEAT_PUMP_PF)
                    p_load = p_load - float(self.inputs.weather[t][RES_COLUMNS[bus]])
                if bus in STATION_POWER_BUSES:
                    station = STATION_POWER_BUSES.index(bus)
                    ev = self.variables["ev_charge"][station, t]
                    p_load = p_load + ev
                    q_load = q_load + q_from_pf(ev, EV_PF)
                _branch_index, _f, _to, resistance, reactance = branches[parent_branch]
                self.adapter.add_equality(
                    p_flow[parent_branch, t],
                    outgoing_p + p_load / BASE_MVA + resistance * current_sq[parent_branch, t],
                    name=f"p33_active_balance_bus{bus:02d}_t{t:02d}",
                )
                self.adapter.add_equality(
                    q_flow[parent_branch, t],
                    outgoing_q + q_load / BASE_MVA + reactance * current_sq[parent_branch, t],
                    name=f"p33_reactive_balance_bus{bus:02d}_t{t:02d}",
                )
            root_branches = children[1]
            root_import[t] = BASE_MVA * quicksum(p_flow[index, t] for index in root_branches)
            root_reactive[t] = BASE_MVA * quicksum(q_flow[index, t] for index in root_branches)
        expected_soc = 32 * WINDOW_SLOTS
        if len(self.soc_constraints) != expected_soc:
            raise RuntimeError(f"P33 SOC count {len(self.soc_constraints)} != {expected_soc}")
        self.variables.update(
            {
                "p_flow": p_flow,
                "q_flow": q_flow,
                "current_sq": current_sq,
                "voltage_sq": voltage_sq,
                "root_import_mw": root_import,
                "root_reactive_mvar": root_reactive,
                "p33_branches": branches,
                "p33_children": children,
                "p33_parent": parent,
                "p33_lmax": l_max,
            }
        )

    def _build_service(self) -> None:
        service_range = range(NOTIFICATION_SLOTS, NOTIFICATION_SLOTS + SERVICE_SLOTS)
        recovery_range = range(
            NOTIFICATION_SLOTS + SERVICE_SLOTS,
            NOTIFICATION_SLOTS + SERVICE_SLOTS + RECOVERY_SLOTS,
        )
        if self.family == "NO_CALL":
            # Every scientific control is fixed to matched baseline above.  A
            # loss-monotone state-selection objective makes the SOC relaxation
            # tight without changing any control or adding an economic weight.
            self.adapter.set_objective(
                quicksum(self.variables["current_sq"].values()), "minimize"
            )
            self.variables["capacity"] = None
            return
        capacity_name = "b_P" if self.family == "E_DOWN_180" else "b_H"
        capacity = self.adapter.continuous_var(capacity_name, lb=0.0, ub=None)
        self.variables["capacity"] = capacity
        if self.family == "E_DOWN_180":
            baseline_root = self.no_call_reference["root_import_mw"]
            for t in service_range:
                self.adapter.add_less_equal(
                    self.variables["root_import_mw"][t],
                    float(baseline_root[t]) - capacity,
                    name=f"electrical_down_delivery_t{t:02d}",
                )
            for t in recovery_range:
                self.adapter.add_less_equal(
                    self.variables["root_import_mw"][t],
                    float(baseline_root[t]) + capacity,
                    name=f"electric_rebound_cap_t{t:02d}",
                )
        else:
            for t in service_range:
                self.adapter.add_greater_equal(
                    self.variables["heat_delivery"][t],
                    capacity,
                    name=f"heat_delivery_service_t{t:02d}",
                )
            baseline_source = self.no_call_reference["heat_central_source_mwth"]
            for t in recovery_range:
                self.adapter.add_less_equal(
                    self.variables["heat_central_source"][t],
                    float(baseline_source[t]) + capacity,
                    name=f"heat_rebound_cap_t{t:02d}",
                )
        self.adapter.set_objective(capacity, "maximize")

    def solve_stage_1(self) -> SolveSummary:
        summary = self.adapter.optimize()
        if summary.has_solution:
            self.stage_1_incumbent_values = {
                variable.name: self.adapter.value(variable)
                for variable in self.model.getVars(transformed=False)
            }
        return summary

    def add_stage_2_objective(self, stage_1_capacity: float) -> None:
        if self.family == "NO_CALL":
            raise RuntimeError("NO_CALL has no lexicographic stage 2")
        self.adapter.free_transform()
        capacity = self.variables["capacity"]
        floor = stage_1_capacity * (1.0 - RELATIVE_LEXICOGRAPHIC_TOLERANCE)
        self.adapter.add_greater_equal(
            capacity,
            floor,
            name="lexicographic_stage1_capacity_floor_relative_1e_6",
        )
        reference = self.no_call_reference
        deviations: list[Any] = []

        def add_abs(expression: Any, scale: float, name: str) -> None:
            auxiliary = self.adapter.continuous_var(name, lb=0.0, ub=None)
            self.adapter.add_greater_equal(auxiliary, expression, name=f"{name}_pos")
            self.adapter.add_greater_equal(auxiliary, -expression, name=f"{name}_neg")
            deviations.append(auxiliary / scale)

        for dc in range(3):
            scale = self.inputs.compute_scale_gpu_h[dc]
            for t in range(WINDOW_SLOTS):
                add_abs(
                    self.variables["compute_mu"][dc, t]
                    - float(reference["compute_service_gpu_h"][dc][t]),
                    scale,
                    f"l1_compute_dc{dc+1}_t{t:02d}",
                )
                add_abs(
                    self.variables["server_on"][dc, t]
                    - float(reference["server_on"][dc][t]),
                    1.0,
                    f"l1_server_dc{dc+1}_t{t:02d}",
                )
                for destination in range(3):
                    if destination != dc:
                        add_abs(
                            self.variables["compute_migration"][dc, destination, t],
                            scale,
                            f"l1_route_{dc+1}_{destination+1}_t{t:02d}",
                        )
        for station in range(len(STATION_POWER_BUSES)):
            for t in range(WINDOW_SLOTS):
                add_abs(
                    self.variables["ev_charge"][station, t]
                    - float(reference["ev_charge_mw"][station][t]),
                    0.088,
                    f"l1_ev_s{station}_t{t:02d}",
                )
        for t in range(WINDOW_SLOTS):
            add_abs(
                self.variables["heat_central_source"][t]
                - float(reference["heat_central_source_mwth"][t]),
                float(self.variables["heat_source_upper_mwth"]),
                f"l1_heat_source_t{t:02d}",
            )
        self.variables["stage2_l1_auxiliaries"] = deviations
        self.variables["stage2_l1_expression"] = quicksum(deviations)
        self.adapter.set_objective(self.variables["stage2_l1_expression"], "minimize")

        # Preserve the certified Stage-1 incumbent as an explicit Stage-2
        # feasibility witness.  SCIP discards transformed incumbents when new
        # epigraph variables are added after freeTransform(); without this
        # reconstruction it can spend minutes proving a numerically false
        # infeasibility at the 1e-6 lexicographic floor.  The large auxiliary
        # values only seed feasibility and cannot change the feasible region or
        # the final L1 optimum.
        warm_start = self.model.createSol()
        for variable in self.model.getVars(transformed=False):
            if variable.name in self.stage_1_incumbent_values:
                value = self.stage_1_incumbent_values[variable.name]
            else:
                value = 1.0e6
            self.model.setSolVal(warm_start, variable, value)
        # addSol is the SCIP API that accepts original-space candidates during
        # problem creation.  trySol is intentionally unavailable at this stage
        # and would raise SCIP_INVALIDCALL before optimize().
        self.stage_2_warm_start_accepted = bool(
            self.model.addSol(warm_start, free=True)
        )

    def solve_stage_2(self) -> SolveSummary:
        return self.adapter.optimize()

    def polish_electrical_state(self, stage_2_objective: float) -> SolveSummary:
        """Select the tight SOC state without changing lexicographic controls.

        Capacity is already held by the Stage-1 floor.  This post-solve state
        selection holds the Stage-2 equal-weight normalized L1 objective at its
        certified value within the already frozen 1e-8 feasibility tolerance,
        then minimizes branch current squared.  It is not a weighted objective
        and cannot trade service or control deviation against electrical loss.
        """

        self.adapter.free_transform()
        self.adapter.add_less_equal(
            self.variables["stage2_l1_expression"],
            stage_2_objective + 1e-8,
            name="post_lexicographic_hold_stage2_l1_within_feastol",
        )
        self.adapter.set_objective(
            quicksum(self.variables["current_sq"].values()), "minimize"
        )
        return self.adapter.optimize()

    def extract(
        self,
        *,
        stage_1: SolveSummary,
        stage_2: SolveSummary | None,
        electrical_state_polish: SolveSummary | None = None,
    ) -> dict[str, Any]:
        value = self.adapter.value
        variables = self.variables
        result: dict[str, Any] = {
            "schema_version": "5.1",
            "classification": "TEST_ONLY_NONSCIENTIFIC",
            "manuscript_evidence": False,
            "event_id": self.inputs.event_id,
            "family": self.family,
            "stage_1": asdict(stage_1),
            "stage_2": asdict(stage_2) if stage_2 is not None else None,
            "post_lexicographic_electrical_state_polish": (
                asdict(electrical_state_polish)
                if electrical_state_polish is not None
                else None
            ),
            "lexicographic_weighted_sum_used": False,
            "lexicographic_relative_tolerance": RELATIVE_LEXICOGRAPHIC_TOLERANCE,
            "stage_2_stage_1_incumbent_warm_start_accepted": (
                self.stage_2_warm_start_accepted
            ),
            "capacity": value(variables["capacity"]) if variables["capacity"] is not None else None,
            "p33_soc_constraint_count": len(self.soc_constraints),
            "expected_p33_soc_constraint_count": 32 * WINDOW_SLOTS,
            "root_import_mw": [value(variables["root_import_mw"][t]) for t in range(WINDOW_SLOTS)],
            "root_reactive_mvar": [value(variables["root_reactive_mvar"][t]) for t in range(WINDOW_SLOTS)],
            "compute_service_gpu_h": [
                [value(variables["compute_mu"][dc, t]) for t in range(WINDOW_SLOTS)]
                for dc in range(3)
            ],
            "compute_deferred_gpu_h": [
                [value(variables["compute_deferred"][dc, t]) for t in range(WINDOW_SLOTS)]
                for dc in range(3)
            ],
            "server_on": [
                [value(variables["server_on"][dc, t]) for t in range(WINDOW_SLOTS)]
                for dc in range(3)
            ],
            "ev_charge_mw": [
                [value(variables["ev_charge"][station, t]) for t in range(WINDOW_SLOTS)]
                for station in range(len(STATION_POWER_BUSES))
            ],
            "ev_uncontrolled_baseline_mw": self.inputs.ev_uncontrolled_baseline_mw,
            "heat_central_source_mwth": [
                value(variables["heat_central_source"][t]) for t in range(WINDOW_SLOTS)
            ],
            "heat_delivery_mwth": [
                value(variables["heat_delivery"][t]) for t in range(WINDOW_SLOTS)
            ],
            "p33_voltage_squared": [
                [value(variables["voltage_sq"][bus, t]) for bus in range(1, 34)]
                for t in range(WINDOW_SLOTS)
            ],
            "p33_active_flow_pu": [
                [value(variables["p_flow"][branch, t]) for branch in range(32)]
                for t in range(WINDOW_SLOTS)
            ],
            "p33_reactive_flow_pu": [
                [value(variables["q_flow"][branch, t]) for branch in range(32)]
                for t in range(WINDOW_SLOTS)
            ],
            "p33_current_squared_pu": [
                [value(variables["current_sq"][branch, t]) for branch in range(32)]
                for t in range(WINDOW_SLOTS)
            ],
            "ups_charge_mw": 0.0,
            "ups_discharge_mw": 0.0,
            "risk_margin": 0.0,
            "formal_batch_1": "NOT_AUTHORIZED",
        }
        return result


def solve_family(
    root: Path,
    output: Path,
    inputs: EventInputs,
    family: str,
    *,
    no_call_reference: Mapping[str, Any] | None,
    export_path: Path,
) -> tuple[dict[str, Any], CoupledDryRunModel]:
    runner = CoupledDryRunModel(
        root,
        output,
        inputs,
        family=family,
        no_call_reference=no_call_reference,
    )
    stage_1 = runner.solve_stage_1()
    if not stage_1.readiness_eligible:
        raise RuntimeError(f"{family} stage 1 is not certified: {stage_1}")
    stage_2: SolveSummary | None = None
    if family != "NO_CALL":
        if stage_1.objective is None:
            raise RuntimeError(f"{family} stage 1 has no objective")
        runner.add_stage_2_objective(stage_1.objective)
        stage_2 = runner.solve_stage_2()
        if not stage_2.readiness_eligible:
            raise RuntimeError(f"{family} stage 2 is not certified: {stage_2}")
    runner.adapter.export(export_path)
    result = runner.extract(stage_1=stage_1, stage_2=stage_2)
    recovered = recover_fixed_control_p33_state(runner, result)
    result.update(recovered["state_arrays"])
    result["post_lexicographic_electrical_state_recovery"] = recovered["summary"]
    return result, runner


def _fixed_bus_loads(
    runner: CoupledDryRunModel,
    result: Mapping[str, Any],
    t: int,
) -> tuple[dict[int, float], dict[int, float]]:
    bus_rows = {int(row[BUS_I]): row for row in runner.case["bus"]}
    p_load = {
        bus: BACKGROUND_LOAD_MULTIPLIER * float(bus_rows[bus][PD])
        for bus in range(1, 34)
    }
    q_load = {
        bus: BACKGROUND_LOAD_MULTIPLIER * float(bus_rows[bus][QD])
        for bus in range(1, 34)
    }
    for dc, bus in enumerate(DC_BUSES):
        mu = float(result["compute_service_gpu_h"][dc][t])
        z = float(result["server_on"][dc][t])
        it = 0.04 * z + 0.16 * mu / runner.inputs.compute_scale_gpu_h[dc]
        cooling = COOLING_FACTOR * it
        hp = HEAT_CAPTURE_FRACTION * it / (HEAT_PUMP_COP - 1.0)
        p_load[bus] += it + cooling + hp - float(runner.inputs.weather[t][RES_COLUMNS[bus]])
        q_load[bus] += (
            q_from_pf(it, IT_PF)
            + q_from_pf(cooling, COOLING_PF)
            + q_from_pf(hp, HEAT_PUMP_PF)
        )
    for station, bus in enumerate(STATION_POWER_BUSES):
        power = float(result["ev_charge_mw"][station][t])
        p_load[bus] += power
        q_load[bus] += q_from_pf(power, EV_PF)
    return p_load, q_load


def recover_fixed_control_p33_state(
    runner: CoupledDryRunModel,
    result: Mapping[str, Any],
) -> dict[str, Any]:
    """Recover tight 28-slot P33 states with all scientific controls fixed.

    The service model already contains all 896 SOC relations.  This auxiliary
    solve removes unrelated compute/EV/thermal variables only after their
    optimal controls are fixed, and minimizes branch-current squared solely to
    select the tight electrical state.  It cannot alter capacity or controls.
    """

    adapter = ScipAdapter(f"v5_1_{runner.family}_fixed_control_p33_state")
    case = runner.case
    active_rows = case["branch"][case["branch"][:, 10] > 0.5]
    branches = [
        (index, int(row[0]), int(row[1]), float(row[2]), float(row[3]))
        for index, row in enumerate(active_rows)
    ]
    children: dict[int, list[int]] = {bus: [] for bus in range(1, 34)}
    parent: dict[int, tuple[int, int]] = {}
    for branch_index, head, tail, _r, _x in branches:
        children[head].append(branch_index)
        parent[tail] = (branch_index, head)
    i_base = BASE_MVA * 1e6 / (math.sqrt(3.0) * BASE_KV_NOMINAL * 1e3)
    l_max = (CURRENT_LIMIT_A / i_base) ** 2
    p: dict[tuple[int, int], Any] = {}
    q: dict[tuple[int, int], Any] = {}
    l: dict[tuple[int, int], Any] = {}
    v: dict[tuple[int, int], Any] = {}
    p_loads: dict[int, dict[int, float]] = {}
    q_loads: dict[int, dict[int, float]] = {}
    for t in range(WINDOW_SLOTS):
        p_loads[t], q_loads[t] = _fixed_bus_loads(runner, result, t)
        for bus in range(1, 34):
            bounds = (
                (SLACK_VOLTAGE**2, SLACK_VOLTAGE**2)
                if bus == 1
                else (VOLTAGE_MIN**2, VOLTAGE_MAX**2)
            )
            v[bus, t] = adapter.continuous_var(
                f"v2_bus{bus:02d}_t{t:02d}", lb=bounds[0], ub=bounds[1]
            )
        for branch_index, head, tail, resistance, reactance in branches:
            p[branch_index, t] = adapter.continuous_var(
                f"P_b{branch_index:02d}_t{t:02d}", lb=-2.0, ub=2.0
            )
            q[branch_index, t] = adapter.continuous_var(
                f"Q_b{branch_index:02d}_t{t:02d}", lb=-2.0, ub=2.0
            )
            l[branch_index, t] = adapter.continuous_var(
                f"l_b{branch_index:02d}_t{t:02d}", lb=0.0, ub=l_max
            )
            adapter.add_equality(
                v[tail, t],
                v[head, t]
                - 2.0 * (resistance * p[branch_index, t] + reactance * q[branch_index, t])
                + (resistance**2 + reactance**2) * l[branch_index, t],
                name=f"voltage_b{branch_index:02d}_t{t:02d}",
            )
            adapter.add_branch_flow_soc(
                p[branch_index, t],
                q[branch_index, t],
                v[head, t],
                l[branch_index, t],
                name=f"soc_b{branch_index:02d}_t{t:02d}",
            )
        for bus in range(2, 34):
            parent_branch, _ = parent[bus]
            resistance = branches[parent_branch][3]
            reactance = branches[parent_branch][4]
            adapter.add_equality(
                p[parent_branch, t],
                quicksum(p[index, t] for index in children[bus])
                + p_loads[t][bus] / BASE_MVA
                + resistance * l[parent_branch, t],
                name=f"p_balance_bus{bus:02d}_t{t:02d}",
            )
            adapter.add_equality(
                q[parent_branch, t],
                quicksum(q[index, t] for index in children[bus])
                + q_loads[t][bus] / BASE_MVA
                + reactance * l[parent_branch, t],
                name=f"q_balance_bus{bus:02d}_t{t:02d}",
            )
    adapter.set_objective(quicksum(l.values()), "minimize")
    solve = adapter.optimize()
    if not solve.readiness_eligible:
        raise RuntimeError(f"fixed-control P33 state recovery is not certified: {solve}")
    root_import = [
        BASE_MVA * sum(adapter.value(p[index, t]) for index in children[1])
        for t in range(WINDOW_SLOTS)
    ]
    root_reactive = [
        BASE_MVA * sum(adapter.value(q[index, t]) for index in children[1])
        for t in range(WINDOW_SLOTS)
    ]
    arrays = {
        "root_import_mw": root_import,
        "root_reactive_mvar": root_reactive,
        "p33_voltage_squared": [
            [adapter.value(v[bus, t]) for bus in range(1, 34)]
            for t in range(WINDOW_SLOTS)
        ],
        "p33_active_flow_pu": [
            [adapter.value(p[branch, t]) for branch in range(32)]
            for t in range(WINDOW_SLOTS)
        ],
        "p33_reactive_flow_pu": [
            [adapter.value(q[branch, t]) for branch in range(32)]
            for t in range(WINDOW_SLOTS)
        ],
        "p33_current_squared_pu": [
            [adapter.value(l[branch, t]) for branch in range(32)]
            for t in range(WINDOW_SLOTS)
        ],
    }
    return {
        "summary": {
            **asdict(solve),
            "classification": "POST_LEXICOGRAPHIC_FIXED_CONTROL_STATE_SELECTION",
            "scientific_controls_changed": False,
            "capacity_changed": False,
            "soc_constraint_count": 32 * WINDOW_SLOTS,
            "outer_approximation_used": False,
        },
        "state_arrays": arrays,
    }


def _build_ac_case(
    runner: CoupledDryRunModel,
    result: Mapping[str, Any],
    t: int,
) -> dict[str, Any]:
    case = deepcopy(runner.case)
    case["bus"][:, PD] *= BACKGROUND_LOAD_MULTIPLIER
    case["bus"][:, QD] *= BACKGROUND_LOAD_MULTIPLIER
    slack_index = int(np.flatnonzero(case["bus"][:, BUS_I] == 1)[0])
    case["bus"][slack_index, VM] = SLACK_VOLTAGE
    case["gen"][0, VG] = SLACK_VOLTAGE
    bus_index = {int(row[BUS_I]): index for index, row in enumerate(case["bus"])}
    for dc, bus in enumerate(DC_BUSES):
        mu = float(result["compute_service_gpu_h"][dc][t])
        z = float(result["server_on"][dc][t])
        it = 0.04 * z + 0.16 * mu / runner.inputs.compute_scale_gpu_h[dc]
        cooling = COOLING_FACTOR * it
        hp = HEAT_CAPTURE_FRACTION * it / (HEAT_PUMP_COP - 1.0)
        p = it + cooling + hp
        q = q_from_pf(it, IT_PF) + q_from_pf(cooling, COOLING_PF) + q_from_pf(hp, HEAT_PUMP_PF)
        case["bus"][bus_index[bus], PD] += p - float(runner.inputs.weather[t][RES_COLUMNS[bus]])
        case["bus"][bus_index[bus], QD] += q
    for station, bus in enumerate(STATION_POWER_BUSES):
        p = float(result["ev_charge_mw"][station][t])
        case["bus"][bus_index[bus], PD] += p
        case["bus"][bus_index[bus], QD] += q_from_pf(p, EV_PF)
    return case


def audit_solution(
    runner: CoupledDryRunModel,
    result: Mapping[str, Any],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    def record(check: str, value: float, tolerance: float, passed: bool, unit: str, detail: str) -> None:
        rows.append(
            {
                "family": runner.family,
                "check": check,
                "value": value,
                "tolerance": tolerance,
                "pass": bool(passed),
                "unit": unit,
                "detail": detail,
            }
        )

    p = np.asarray(result["p33_active_flow_pu"], dtype=float)
    q = np.asarray(result["p33_reactive_flow_pu"], dtype=float)
    l = np.asarray(result["p33_current_squared_pu"], dtype=float)
    v = np.asarray(result["p33_voltage_squared"], dtype=float)
    branches = runner.variables["p33_branches"]
    children = runner.variables["p33_children"]
    parent = runner.variables["p33_parent"]

    # Replay every DistFlow balance and voltage-drop equality from extracted
    # arrays rather than accepting SCIP's internal feasibility flag.
    balance_residuals: list[float] = []
    voltage_drop_residuals: list[float] = []
    for t in range(WINDOW_SLOTS):
        p_load, q_load = _fixed_bus_loads(runner, result, t)
        for bus in range(2, 34):
            parent_branch, _head = parent[bus]
            _index, head, tail, resistance, reactance = branches[parent_branch]
            expected_p = (
                sum(p[t, index] for index in children[bus])
                + p_load[bus] / BASE_MVA
                + resistance * l[t, parent_branch]
            )
            expected_q = (
                sum(q[t, index] for index in children[bus])
                + q_load[bus] / BASE_MVA
                + reactance * l[t, parent_branch]
            )
            balance_residuals.extend(
                [
                    abs(p[t, parent_branch] - expected_p),
                    abs(q[t, parent_branch] - expected_q),
                ]
            )
            expected_v_tail = (
                v[t, head - 1]
                - 2.0
                * (
                    resistance * p[t, parent_branch]
                    + reactance * q[t, parent_branch]
                )
                + (resistance**2 + reactance**2) * l[t, parent_branch]
            )
            voltage_drop_residuals.append(abs(v[t, tail - 1] - expected_v_tail))
    max_balance_residual = float(max(balance_residuals))
    record(
        "P33_independent_active_reactive_nodal_balance_replay",
        max_balance_residual,
        PHYSICS_TOLERANCES["AC_equation_replay_max_normalized_residual"],
        max_balance_residual
        <= PHYSICS_TOLERANCES["AC_equation_replay_max_normalized_residual"],
        "p.u.",
        "all 32 non-slack bus active/reactive balances replayed for 28 slots",
    )
    max_voltage_drop_residual = float(max(voltage_drop_residuals))
    record(
        "P33_independent_voltage_drop_equation_replay",
        max_voltage_drop_residual,
        PHYSICS_TOLERANCES["AC_equation_replay_max_normalized_residual"],
        max_voltage_drop_residual
        <= PHYSICS_TOLERANCES["AC_equation_replay_max_normalized_residual"],
        "p.u.-squared",
        "all 896 branch/time voltage-drop equations replayed",
    )
    soc_gap = []
    for t in range(WINDOW_SLOTS):
        for branch_index, _head, _tail, _r, _x in branches:
            sending = v[t, _head - 1]
            # Normalize by the declared 1 p.u. squared electrical scale rather
            # than by a near-zero local branch product; the latter would turn
            # an absolute 1e-9 feasibility residual on an unloaded leaf into a
            # spurious order-one relative error.
            denominator = max(
                1.0,
                abs(sending * l[t, branch_index]),
                p[t, branch_index] ** 2 + q[t, branch_index] ** 2,
            )
            soc_gap.append((sending * l[t, branch_index] - p[t, branch_index] ** 2 - q[t, branch_index] ** 2) / denominator)
    max_soc_gap = max(0.0, float(max(soc_gap)))
    max_soc_violation = max(0.0, -float(min(soc_gap)))
    record(
        "SOC_residual_gap_normalized",
        max_soc_gap,
        PHYSICS_TOLERANCES["SOC_relaxation_gap_normalized"],
        max_soc_gap <= PHYSICS_TOLERANCES["SOC_relaxation_gap_normalized"]
        and max_soc_violation <= 1e-7,
        "fraction",
        f"maximum normalized SOC violation={max_soc_violation:.12g}",
    )
    voltage = np.sqrt(np.maximum(v, 0.0))
    voltage_excess = max(float(np.max(VOLTAGE_MIN - voltage)), float(np.max(voltage - VOLTAGE_MAX)), 0.0)
    current_excess = max(float(np.max(l - runner.variables["p33_lmax"])), 0.0)
    record(
        "P33_voltage_current_limits",
        max(voltage_excess, current_excess),
        PHYSICS_TOLERANCES["AC_limit_excess_normalized"],
        voltage_excess <= PHYSICS_TOLERANCES["AC_limit_excess_normalized"]
        and current_excess <= PHYSICS_TOLERANCES["AC_limit_excess_normalized"],
        "normalized",
        f"voltage_excess={voltage_excess:.12g}; current_squared_excess={current_excess:.12g}",
    )

    # Independent AC power-flow replay for every slot.
    options = ppoption(VERBOSE=0, OUT_ALL=0, PF_ALG=1, PF_TOL=1e-10, PF_MAX_IT=100)
    ac_success = True
    ac_limit_excess = 0.0
    for t in range(WINDOW_SLOTS):
        replay, success = runpf(_build_ac_case(runner, result, t), options)
        ac_success = ac_success and bool(success)
        if success:
            volts = replay["bus"][:, VM]
            ac_limit_excess = max(
                ac_limit_excess,
                float(max(VOLTAGE_MIN - float(volts.min()), float(volts.max()) - VOLTAGE_MAX, 0.0)),
            )
    record(
        "AC_replay_interface_and_limits",
        ac_limit_excess,
        PHYSICS_TOLERANCES["AC_limit_excess_normalized"],
        ac_success and ac_limit_excess <= PHYSICS_TOLERANCES["AC_limit_excess_normalized"],
        "p.u.",
        f"all_{WINDOW_SLOTS}_slots_converged={ac_success}",
    )

    compute_mu = np.asarray(result["compute_service_gpu_h"], dtype=float)
    deferred = np.asarray(result["compute_deferred_gpu_h"], dtype=float)
    baseline = np.asarray(runner.inputs.compute_baseline_work_gpu_h, dtype=float)
    compute_conservation = abs(float(compute_mu.sum() - baseline.sum())) / max(float(baseline.sum()), 1e-12)
    record(
        "computing_work_conservation",
        compute_conservation,
        PHYSICS_TOLERANCES["compute_work_energy_conservation_normalized"],
        compute_conservation <= PHYSICS_TOLERANCES["compute_work_energy_conservation_normalized"],
        "fraction",
        "includes zero-sum admission routing and one-slot deferral",
    )
    terminal_deferral = float(np.max(np.abs(deferred[:, -1])))
    flexible = np.asarray(runner.inputs.compute_flexible_work_gpu_h, dtype=float)
    max_budget_excess = float(np.max(deferred - flexible))
    record(
        "one_slot_flexible_compute_contract",
        max(terminal_deferral, max_budget_excess, 0.0),
        1e-8,
        terminal_deferral <= 1e-8 and max_budget_excess <= 1e-8,
        "GPU-equivalent-hour",
        "terminal deferral zero and no slot exceeds source-eligible work",
    )

    debt_values = [
        runner.adapter.value(variable)
        for (station, deadline, boundary), variable in runner.variables["ev_debt"].items()
        if boundary in {deadline, WINDOW_SLOTS}
    ]
    max_debt = float(max(abs(value) for value in debt_values)) if debt_values else 0.0
    record(
        "EV_cohort_debt_departure_and_terminal_closure",
        max_debt,
        1e-8,
        max_debt <= 1e-8,
        "MWh",
        "only observed-next-departure cohorts are flexible",
    )
    unresolved_errors: list[float] = []
    unresolved_total = 0.0
    for station in range(len(STATION_POWER_BUSES)):
        for t in range(WINDOW_SLOTS):
            uncontrolled = float(
                runner.inputs.ev_uncontrolled_baseline_mw[station][t]
            )
            unresolved_total += uncontrolled * 0.25
            flexible_charge = sum(
                runner.adapter.value(
                    runner.variables["ev_allocation"][station, deadline, t]
                )
                for deadline in range(1, WINDOW_SLOTS + 1)
            )
            unresolved_errors.append(
                abs(
                    float(result["ev_charge_mw"][station][t])
                    - uncontrolled
                    - flexible_charge
                )
            )
    max_unresolved_error = float(max(unresolved_errors))
    record(
        "EV_unresolved_last_of_day_energy_fixed_at_baseline",
        max_unresolved_error,
        1e-8,
        unresolved_total > 0.0 and max_unresolved_error <= 1e-8,
        "MW",
        f"fixed unresolved energy in event window={unresolved_total:.12g} MWh",
    )

    heat_delivery = np.asarray(result["heat_delivery_mwth"], dtype=float)
    central = np.asarray(result["heat_central_source_mwth"], dtype=float)
    heat_balance = np.max(
        np.abs(
            central
            + heat_delivery
            - (HEAT_DEMAND_MWTH + float(runner.variables["heat_total_loss_mwth"]))
        )
    )
    record(
        "server_heat_heat_pump_and_source_algebra",
        float(heat_balance),
        1e-8,
        heat_balance <= 1e-8,
        "MWth",
        "capture=0.8*P_IT; COP=4; Q_DH=Q_capture+P_HP",
    )
    thermal = pd.read_csv(runner.output / "THERMAL_DELAY_REGISTRY_v5_1.csv")
    thermal_replay = []
    for row in thermal.itertuples(index=False):
        pipe = int(row.pipe_id)
        head = str(row.head)
        delay = int(row.delay_slots)
        for t in range(WINDOW_SLOTS):
            observed = runner.adapter.value(runner.variables["heat_pipe_out"][pipe, t])
            upstream = (
                runner.adapter.value(runner.variables["heat_node_temperature"][head, t - delay])
                if t - delay >= 0
                else float(row.no_call_head_temperature_c)
            )
            expected = 10.0 + float(row.attenuation_a_p) * (upstream - 10.0)
            thermal_replay.append(abs(observed - expected) / max(abs(expected), 1e-12))
    max_thermal = float(max(thermal_replay))
    record(
        "H23_delayed_temperature_and_source_replay",
        max_thermal,
        PHYSICS_TOLERANCES["thermal_source_replay_relative_error"],
        max_thermal <= PHYSICS_TOLERANCES["thermal_source_replay_relative_error"],
        "fraction",
        "multi-slot d_p=ceil(tau_p/900) with matched NO_CALL fixed-point history",
    )

    behavior_error = float(runner.inputs.behavior_flow_conservation_error)
    record(
        "behavior_flow_conservation",
        behavior_error,
        PHYSICS_TOLERANCES["behavior_flow_conservation_normalized"],
        behavior_error <= PHYSICS_TOLERANCES["behavior_flow_conservation_normalized"],
        "fraction",
        "costs normalized by epsilon_h; dimensionless entropy temperature exactly 1",
    )
    record(
        "UPS_dispatch_zero",
        max(abs(float(result["ups_charge_mw"])), abs(float(result["ups_discharge_mw"]))),
        0.0,
        result["ups_charge_mw"] == 0.0 and result["ups_discharge_mw"] == 0.0,
        "MW",
        "UPS/BESS disabled in deterministic Section 3.2/3.3",
    )
    record(
        "risk_margin_zero",
        abs(float(result["risk_margin"])),
        0.0,
        result["risk_margin"] == 0.0,
        "MW-equivalent",
        "COMMON_DETERMINISTIC_NO_RISK",
    )
    if runner.family != "NO_CALL":
        capacity = float(result["capacity"])
        service_start = NOTIFICATION_SLOTS
        recovery_start = NOTIFICATION_SLOTS + SERVICE_SLOTS
        if runner.family == "E_DOWN_180":
            baseline_root = np.asarray(runner.no_call_reference["root_import_mw"], dtype=float)
            actual_root = np.asarray(result["root_import_mw"], dtype=float)
            delivery_violation = float(
                np.max(actual_root[service_start:recovery_start] - (baseline_root[service_start:recovery_start] - capacity))
            )
            rebound_violation = float(
                np.max(actual_root[recovery_start:] - (baseline_root[recovery_start:] + capacity))
            )
        else:
            delivery_violation = float(
                np.max(capacity - heat_delivery[service_start:recovery_start])
            )
            baseline_source = np.asarray(
                runner.no_call_reference["heat_central_source_mwth"], dtype=float
            )
            rebound_violation = float(
                np.max(central[recovery_start:] - (baseline_source[recovery_start:] + capacity))
            )
        record(
            "service_delivery_and_recovery_rebound",
            max(delivery_violation, rebound_violation, 0.0),
            1e-7,
            delivery_violation <= 1e-7 and rebound_violation <= 1e-7,
            "MW_or_MWth",
            f"delivery_violation={delivery_violation:.12g}; rebound_violation={rebound_violation:.12g}",
        )
    return pd.DataFrame(rows)
