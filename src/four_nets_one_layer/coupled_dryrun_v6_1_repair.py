"""User-authorized warm-start repair; the v6.1 scientific model is unchanged."""
from __future__ import annotations

import math
from typing import Any

from pyscipopt import quicksum

from .coupled_dryrun_v6_1 import CoupledDryRunModelV61
from .coupled_dryrun_v5_1 import RELATIVE_LEXICOGRAPHIC_TOLERANCE
from .scientific_materialization_v5_1 import STATION_POWER_BUSES, WINDOW_SLOTS


class CoupledDryRunModelV61Repair(CoupledDryRunModelV61):
    """Same rows/objective/order; tight, checked initial epigraph values."""

    def add_stage_2_objective(self, stage_1_capacity: float) -> None:
        if self.family == "NO_CALL":
            raise RuntimeError("NO_CALL has no lexicographic stage 2")
        self.adapter.free_transform()
        capacity = self.variables["capacity"]
        floor = stage_1_capacity * (1.0 - RELATIVE_LEXICOGRAPHIC_TOLERANCE)
        self.adapter.add_greater_equal(
            capacity, floor,
            name="lexicographic_stage1_capacity_floor_relative_1e_6",
        )
        reference = self.no_call_reference
        deviations: list[Any] = []
        epigraphs: list[tuple[Any, Any]] = []

        def add_abs(expression: Any, scale: float, name: str) -> None:
            auxiliary = self.adapter.continuous_var(name, lb=0.0, ub=None)
            self.adapter.add_greater_equal(auxiliary, expression, name=f"{name}_pos")
            self.adapter.add_greater_equal(auxiliary, -expression, name=f"{name}_neg")
            deviations.append(auxiliary / scale)
            epigraphs.append((auxiliary, expression))

        for dc in range(3):
            scale = self.inputs.compute_scale_gpu_h[dc]
            for t in range(WINDOW_SLOTS):
                add_abs(self.variables["compute_mu"][dc, t]
                        - float(reference["compute_service_gpu_h"][dc][t]),
                        scale, f"l1_compute_dc{dc+1}_t{t:02d}")
                add_abs(self.variables["server_on"][dc, t]
                        - float(reference["server_on"][dc][t]),
                        1.0, f"l1_server_dc{dc+1}_t{t:02d}")
                for destination in range(3):
                    if destination != dc:
                        add_abs(self.variables["compute_migration"][dc, destination, t],
                                scale, f"l1_route_{dc+1}_{destination+1}_t{t:02d}")
        for station in range(len(STATION_POWER_BUSES)):
            for t in range(WINDOW_SLOTS):
                add_abs(self.variables["ev_charge"][station, t]
                        - float(reference["ev_charge_mw"][station][t]),
                        0.088, f"l1_ev_s{station}_t{t:02d}")
        for t in range(WINDOW_SLOTS):
            add_abs(self.variables["heat_central_source"][t]
                    - float(reference["heat_central_source_mwth"][t]),
                    float(self.variables["heat_source_upper_mwth"]),
                    f"l1_heat_source_t{t:02d}")
        self.variables["stage2_l1_auxiliaries"] = deviations
        self.variables["stage2_l1_expression"] = quicksum(deviations)
        self.adapter.set_objective(self.variables["stage2_l1_expression"], "minimize")

        # Only this initialization differs from the inherited formulation.
        # First preserve every physical/control/state variable exactly, then
        # evaluate the actual epigraph expressions. No epsilon or bound change.
        warm = self.model.createSol()
        auxiliary_names = {var.name for var, _ in epigraphs}
        for variable in self.model.getVars(transformed=False):
            if variable.name not in auxiliary_names:
                if variable.name not in self.stage_1_incumbent_values:
                    raise RuntimeError(f"Unbound original variable: {variable.name}")
                self.model.setSolVal(warm, variable, self.stage_1_incumbent_values[variable.name])
        for auxiliary, expression in epigraphs:
            self.model.setSolVal(warm, auxiliary, abs(float(self.model.getSolVal(warm, expression))))
        feasible = bool(self.model.checkSol(warm, printreason=True, completely=True, original=True))
        self.stage_2_seed_audit = {
            "original_problem_feasible": feasible,
            "objective": float(self.model.getSolObjVal(warm, original=True)),
            "auxiliary_count": len(epigraphs),
            "physical_controls_changed": False,
            "scientific_constraints_changed": False,
            "solver_parameters_changed": False,
        }
        if not feasible:
            self.model.freeSol(warm)
            raise RuntimeError("STAGE2_TIGHT_WARM_START_NOT_ORIGINAL_FEASIBLE")
        self.stage_2_warm_start_accepted = bool(self.model.addSol(warm, free=True))
        if not self.stage_2_warm_start_accepted:
            raise RuntimeError("STAGE2_TIGHT_WARM_START_NOT_STORED")

    def independent_l1_terms(self) -> list[dict[str, Any]]:
        """Recompute from physical controls, not the objective expression."""
        reference = self.no_call_reference
        var_by_name = {v.name: v for v in self.model.getVars(transformed=False)}
        terms = []

        def term(name: str, variable: Any, baseline: float, scale: float) -> None:
            auxiliary = var_by_name[name]
            terms.append({"name": name, "value": self.adapter.value(variable),
                          "reference": float(baseline), "scale": float(scale),
                          "auxiliary": self.adapter.value(auxiliary),
                          "objective_coefficient": float(auxiliary.getObj())})

        for dc in range(3):
            scale = self.inputs.compute_scale_gpu_h[dc]
            for t in range(WINDOW_SLOTS):
                term(f"l1_compute_dc{dc+1}_t{t:02d}", self.variables["compute_mu"][dc, t],
                     reference["compute_service_gpu_h"][dc][t], scale)
                term(f"l1_server_dc{dc+1}_t{t:02d}", self.variables["server_on"][dc, t],
                     reference["server_on"][dc][t], 1.0)
                for dest in range(3):
                    if dest != dc:
                        term(f"l1_route_{dc+1}_{dest+1}_t{t:02d}",
                             self.variables["compute_migration"][dc, dest, t], 0.0, scale)
        for station in range(len(STATION_POWER_BUSES)):
            for t in range(WINDOW_SLOTS):
                term(f"l1_ev_s{station}_t{t:02d}", self.variables["ev_charge"][station, t],
                     reference["ev_charge_mw"][station][t], 0.088)
        for t in range(WINDOW_SLOTS):
            term(f"l1_heat_source_t{t:02d}", self.variables["heat_central_source"][t],
                 reference["heat_central_source_mwth"][t], self.variables["heat_source_upper_mwth"])
        return terms

    def solve_stage_2(self):
        summary = self.adapter.optimize()
        if not summary.readiness_eligible:
            return summary
        terms = self.independent_l1_terms()
        projected = math.fsum(abs(row["value"] - row["reference"]) / row["scale"] for row in terms)
        epigraph = math.fsum(row["auxiliary"] / row["scale"] for row in terms)
        reported, bound = float(summary.objective), float(summary.best_bound)
        gap_limit = float(self.model.getParam("limits/gap"))
        feastol = float(self.model.getParam("numerics/feastol"))
        denom = min(abs(projected), abs(reported))
        relative = abs(reported - projected) / denom if denom > 0 else (0.0 if reported == projected else math.inf)
        consistency = bool(self.model.isFeasEQ(reported, projected)) or relative <= gap_limit
        bound_valid = bool(self.model.isFeasLE(bound, projected))
        coefficient_valid = all(self.model.isEQ(row["objective_coefficient"], 1 / row["scale"]) for row in terms)
        original_feasible = bool(self.model.checkSol(self.model.getBestSol(), printreason=True, completely=True, original=True))
        complete = len(terms) == WINDOW_SLOTS * (12 + len(STATION_POWER_BUSES) + 1) == len({row["name"] for row in terms})
        passed = (consistency and bound_valid and coefficient_valid and original_feasible
                  and complete and bool(self.model.isFeasEQ(reported, epigraph)))
        self.stage_2_l1_audit = {
            "pass": passed, "physical_control_l1": projected, "epigraph_l1": epigraph,
            "reported_objective": reported, "best_bound": bound,
            "epigraph_excess": reported - projected, "relative_difference": relative,
            "frozen_gap_limit": gap_limit, "frozen_feasibility_tolerance": feastol,
            "objective_consistent": consistency, "dual_bound_not_above_feasible_projection": bound_valid,
            "coefficient_check": coefficient_valid, "original_problem_feasible": original_feasible,
            "term_coverage_complete": complete, "terms": terms,
            "seed": self.stage_2_seed_audit,
        }
        if not passed:
            raise RuntimeError(f"STAGE2_L1_INDEPENDENT_AUDIT_FAILED: reported={reported}, physical={projected}, bound={bound}")
        return summary

    def extract(self, *, stage_1, stage_2):
        result = super().extract(stage_1=stage_1, stage_2=stage_2)
        if self.family != "NO_CALL":
            result["stage2_l1_audit"] = self.stage_2_l1_audit
        return result
