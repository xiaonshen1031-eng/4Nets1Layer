"""Thin, scientific-model-neutral SCIP adapter for Journal A.

All executable deterministic model code targets this interface.  Keeping the
solver boundary here prevents physical equations from becoming solver-specific
copies and makes the no-Gurobi dependency audit mechanical.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import tempfile
from typing import Any, Literal

from pyscipopt import Model

from .deterministic_core_v5_1 import bind_deterministic_scip_settings


AcceptedSense = Literal["minimize", "maximize"]


SCIP_STATUS_MAP: dict[str, dict[str, Any]] = {
    "optimal": {
        "category": "CERTIFIED",
        "readiness_eligible": True,
        "requires_gap_check": False,
    },
    "gaplimit": {
        "category": "CERTIFIED_GAP_LIMIT",
        "readiness_eligible": True,
        "requires_gap_check": True,
    },
    "timelimit": {
        "category": "TIME_LIMITED_INCUMBENT_OR_NO_SOLUTION",
        "readiness_eligible": False,
        "requires_gap_check": False,
    },
    "infeasible": {
        "category": "SCIENTIFIC_OR_DEBUG_INFEASIBILITY",
        "readiness_eligible": False,
        "requires_gap_check": False,
    },
    "unbounded": {
        "category": "MODEL_UNBOUNDED",
        "readiness_eligible": False,
        "requires_gap_check": False,
    },
    "inforunbd": {
        "category": "INFEASIBLE_OR_UNBOUNDED",
        "readiness_eligible": False,
        "requires_gap_check": False,
    },
    "userinterrupt": {
        "category": "USER_INTERRUPTED",
        "readiness_eligible": False,
        "requires_gap_check": False,
    },
    "unknown": {
        "category": "UNKNOWN_OR_ERROR",
        "readiness_eligible": False,
        "requires_gap_check": False,
    },
}


@dataclass(frozen=True)
class SolveSummary:
    status: str
    mapped_category: str
    has_solution: bool
    objective: float | None
    best_bound: float | None
    relative_gap: float | None
    nodes: int
    runtime_seconds: float
    readiness_eligible: bool


def status_is_readiness_eligible(
    status: str,
    gap: float | None,
    *,
    maximum_gap: float = 1e-4,
) -> bool:
    normalized = status.lower()
    mapping = SCIP_STATUS_MAP.get(normalized, SCIP_STATUS_MAP["unknown"])
    if not mapping["readiness_eligible"]:
        return False
    if mapping["requires_gap_check"]:
        return gap is not None and gap <= maximum_gap
    return normalized == "optimal"


class ScipAdapter:
    """Adapter exposing the operations required by the v5 migration prompt."""

    def __init__(self, name: str, *, hide_output: bool = True) -> None:
        self.model = Model(name)
        if hide_output:
            self.model.hideOutput(True)
        self.parameter_bindings = bind_deterministic_scip_settings(self.model)

    def continuous_var(
        self,
        name: str,
        *,
        lb: float | None = 0.0,
        ub: float | None = None,
    ) -> Any:
        return self.model.addVar(name=name, vtype="C", lb=lb, ub=ub)

    def binary_var(self, name: str) -> Any:
        return self.model.addVar(name=name, vtype="B")

    def integer_var(
        self,
        name: str,
        *,
        lb: int | None = 0,
        ub: int | None = None,
    ) -> Any:
        return self.model.addVar(name=name, vtype="I", lb=lb, ub=ub)

    def add_equality(self, lhs: Any, rhs: Any, *, name: str) -> Any:
        return self.model.addCons(lhs == rhs, name=name)

    def add_less_equal(self, lhs: Any, rhs: Any, *, name: str) -> Any:
        return self.model.addCons(lhs <= rhs, name=name)

    def add_greater_equal(self, lhs: Any, rhs: Any, *, name: str) -> Any:
        return self.model.addCons(lhs >= rhs, name=name)

    def add_branch_flow_soc(
        self,
        active_flow: Any,
        reactive_flow: Any,
        sending_voltage_squared: Any,
        current_squared: Any,
        *,
        name: str,
    ) -> Any:
        """Add the squared explicit-norm rotated branch-flow SOC.

        With adapter-enforced nonnegative voltage/current variables this is
        exactly equivalent to the v5 explicit norm form because its right side
        ``v+l`` is nonnegative.  Squaring avoids the expensive power-1/2
        expression while retaining the recognizable quadratic cone.  No outer
        approximation is used.
        """

        return self.model.addCons(
            (2.0 * active_flow) * (2.0 * active_flow)
            + (2.0 * reactive_flow) * (2.0 * reactive_flow)
            + (sending_voltage_squared - current_squared)
            * (sending_voltage_squared - current_squared)
            <= (sending_voltage_squared + current_squared)
            * (sending_voltage_squared + current_squared),
            name=name,
        )

    def set_objective(self, expression: Any, sense: AcceptedSense) -> None:
        self.model.setObjective(expression, sense=sense)

    def optimize(self) -> SolveSummary:
        self.model.optimize()
        status = str(self.model.getStatus()).lower()
        has_solution = int(self.model.getNSols()) > 0
        gap = float(self.model.getGap()) if has_solution else None
        mapping = SCIP_STATUS_MAP.get(status, SCIP_STATUS_MAP["unknown"])
        return SolveSummary(
            status=status,
            mapped_category=str(mapping["category"]),
            has_solution=has_solution,
            objective=float(self.model.getObjVal()) if has_solution else None,
            best_bound=float(self.model.getDualbound()) if has_solution else None,
            relative_gap=gap,
            nodes=int(self.model.getNNodes()),
            runtime_seconds=float(self.model.getSolvingTime()),
            readiness_eligible=status_is_readiness_eligible(status, gap),
        )

    def value(self, variable: Any) -> float:
        if int(self.model.getNSols()) <= 0:
            raise RuntimeError("SCIP model has no incumbent solution")
        return float(self.model.getVal(variable))

    def free_transform(self) -> None:
        """Return a solved model to problem stage for lexicographic stage 2."""

        self.model.freeTransform()

    def export(self, path: Path) -> None:
        if path.suffix.lower() not in {".cip", ".lp"}:
            raise ValueError("SCIP model export path must end in .cip or .lp")
        path.parent.mkdir(parents=True, exist_ok=True)
        # SCIP's native Windows writer rejects the project's non-ASCII path.
        # Export to an ASCII temporary directory, then copy exact bytes through
        # Python's Unicode-aware filesystem API.
        with tempfile.TemporaryDirectory(prefix="journal_a_scip_export_") as temporary:
            temporary_path = Path(temporary) / f"model{path.suffix.lower()}"
            self.model.writeProblem(str(temporary_path))
            shutil.copy2(temporary_path, path)

    def count_constraints_by_handler(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for constraint in self.model.getConss():
            handler = str(constraint.getConshdlrName())
            counts[handler] = counts.get(handler, 0) + 1
        return counts
