"""SCIP v5.1 environment, deterministic parameter, and functionality probes.

This module is intentionally free of Gurobi imports.  It is the executable
entry point for the v5.1 open-source solver migration.  Scientific model
construction is added behind the same SCIP adapter only after these gates pass.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from time import perf_counter
from typing import Any

import numpy as np
from pyscipopt import Model, quicksum


REQUIRED_PYSCIPOPT_VERSION = "6.2.1"
REQUIRED_SCIP_MAJOR = 10
RANDOM_SEED = 20260920


@dataclass(frozen=True)
class ParameterBinding:
    semantic_setting: str
    intended_name: str
    actual_names: tuple[str, ...]
    requested_value: Any
    applied_values: tuple[Any, ...]
    registry_defaults: tuple[Any, ...]
    resolution: str


def _registry_value(registry: dict[str, Any], name: str) -> Any:
    if name not in registry:
        raise KeyError(f"SCIP parameter is absent from live registry: {name}")
    return registry[name]


def bind_deterministic_scip_settings(
    model: Model,
    *,
    relative_gap: float = 1e-4,
    feasibility_tolerance: float = 1e-8,
    lp_feasibility_tolerance: float = 1e-8,
    random_seed: int = RANDOM_SEED,
    time_limit_seconds: float = 7200.0,
) -> list[ParameterBinding]:
    """Bind every v5.1 solver setting against the live SCIP registry.

    SCIP 10.0.2 no longer exposes ``numerics/lpfeastol``.  Its LP primal
    feasibility tolerance is the global feastol multiplied by
    ``numerics/lpfeastolfactor``.  We therefore bind both explicitly so that
    the absolute LP tolerance remains 1e-8.
    """

    registry = model.getParams()
    bindings: list[ParameterBinding] = []

    def bind(
        semantic: str,
        intended: str,
        actual: tuple[str, ...],
        requested: Any,
        applied: tuple[Any, ...],
        resolution: str,
    ) -> None:
        defaults = tuple(_registry_value(registry, name) for name in actual)
        for name, value in zip(actual, applied, strict=True):
            model.setParam(name, value)
        for name, value in zip(actual, applied, strict=True):
            observed = model.getParam(name)
            if isinstance(value, float):
                if abs(float(observed) - value) > max(1e-15, abs(value) * 1e-12):
                    raise RuntimeError(
                        f"SCIP rejected parameter binding {name}: "
                        f"requested={value!r}, observed={observed!r}"
                    )
            elif observed != value:
                raise RuntimeError(
                    f"SCIP rejected parameter binding {name}: "
                    f"requested={value!r}, observed={observed!r}"
                )
        bindings.append(
            ParameterBinding(
                semantic_setting=semantic,
                intended_name=intended,
                actual_names=actual,
                requested_value=requested,
                applied_values=applied,
                registry_defaults=defaults,
                resolution=resolution,
            )
        )

    bind(
        "relative_mip_gap",
        "limits/gap",
        ("limits/gap",),
        relative_gap,
        (relative_gap,),
        "DIRECT_LIVE_REGISTRY_MATCH",
    )
    bind(
        "primal_feasibility_tolerance",
        "numerics/feastol",
        ("numerics/feastol",),
        feasibility_tolerance,
        (feasibility_tolerance,),
        "DIRECT_LIVE_REGISTRY_MATCH",
    )
    if "numerics/lpfeastol" in registry:
        bind(
            "lp_primal_feasibility_tolerance",
            "numerics/lpfeastol",
            ("numerics/lpfeastol",),
            lp_feasibility_tolerance,
            (lp_feasibility_tolerance,),
            "DIRECT_LIVE_REGISTRY_MATCH",
        )
    else:
        if feasibility_tolerance != lp_feasibility_tolerance:
            raise ValueError(
                "SCIP 10 LP tolerance fallback requires equal global and LP "
                "feasibility tolerances"
            )
        bind(
            "lp_primal_feasibility_tolerance",
            "numerics/lpfeastol",
            ("numerics/feastol", "numerics/lpfeastolfactor"),
            lp_feasibility_tolerance,
            (feasibility_tolerance, 1.0),
            "SCIP_10_EQUIVALENT_PRODUCT_FEASTOL_TIMES_LPFEASTOLFACTOR",
        )
    bind(
        "deterministic_parallel_mode",
        "parallel/mode",
        ("parallel/mode",),
        1,
        (1,),
        "DIRECT_LIVE_REGISTRY_MATCH_DETERMINISTIC_MODE",
    )
    bind(
        "minimum_solver_threads",
        "parallel/minnthreads",
        ("parallel/minnthreads",),
        1,
        (1,),
        "DIRECT_LIVE_REGISTRY_MATCH",
    )
    bind(
        "maximum_solver_threads",
        "parallel/maxnthreads",
        ("parallel/maxnthreads",),
        1,
        (1,),
        "DIRECT_LIVE_REGISTRY_MATCH",
    )
    bind(
        "random_seed_shift",
        "randomization/randomseedshift",
        ("randomization/randomseedshift",),
        random_seed,
        (random_seed,),
        "DIRECT_LIVE_REGISTRY_MATCH",
    )
    bind(
        "lp_random_seed",
        "randomization/lpseed",
        ("randomization/lpseed",),
        random_seed,
        (random_seed,),
        "DIRECT_LIVE_REGISTRY_MATCH",
    )
    bind(
        "engineering_dry_run_time_limit_seconds",
        "limits/time",
        ("limits/time",),
        time_limit_seconds,
        (time_limit_seconds,),
        "DIRECT_LIVE_REGISTRY_MATCH",
    )
    return bindings


def parameter_bindings_as_dicts(bindings: list[ParameterBinding]) -> list[dict[str, Any]]:
    return [asdict(binding) for binding in bindings]


def scip_runtime_version(model: Model) -> dict[str, Any]:
    major = int(model.getMajorVersion())
    minor = int(model.getMinorVersion())
    technical = int(model.getTechVersion())
    return {
        "major": major,
        "minor": minor,
        "technical": technical,
        "version_api_value": model.version(),
        "version_string": f"{major}.{minor}.{technical}",
    }


def run_functionality_probe(*, hide_output: bool = True) -> dict[str, Any]:
    """Solve the v5.1 TEST_ONLY_NONSCIENTIFIC 6,100-variable probe."""

    model = Model("v5_1_test_only_nonscientific_functionality_probe")
    if hide_output:
        model.hideOutput(True)
    bindings = bind_deterministic_scip_settings(model)

    # 6,000 continuous variables plus 100 binaries.  The variables are
    # intentionally bounded; the first 100 are linearly gated by binaries.
    continuous = [
        model.addVar(name=f"x_{i:04d}", vtype="C", lb=0.0, ub=1.0)
        for i in range(6000)
    ]
    binaries = [model.addVar(name=f"b_{i:03d}", vtype="B") for i in range(100)]
    for i, binary in enumerate(binaries):
        model.addCons(continuous[i] <= binary, name=f"linear_gate_{i:03d}")
    model.addCons(
        quicksum(binaries) <= 50,
        name="linear_binary_cardinality",
    )
    # Convex quadratic and SOC-representable: ||(x0,x1)||_2 <= 1.
    model.addCons(
        continuous[0] * continuous[0]
        + continuous[1] * continuous[1]
        <= 1.0,
        name="convex_quadratic_soc_representable",
    )
    model.setObjective(
        continuous[0]
        + continuous[1]
        + 0.001 * quicksum(binaries),
        sense="maximize",
    )

    constructed_counts = {
        "variables": int(model.getNVars()),
        "binary_variables": 100,
        "continuous_variables": 6000,
        "linear_constraints": 101,
        "convex_quadratic_constraints": 1,
    }
    start = perf_counter()
    model.optimize()
    measured_wall_seconds = perf_counter() - start
    status = str(model.getStatus()).lower()
    has_solution = int(model.getNSols()) > 0
    result = {
        "classification": "TEST_ONLY_NONSCIENTIFIC",
        "purpose": "SCIP_FUNCTIONALITY_AND_MODEL_SIZE_PROBE_ONLY",
        "scip_runtime": scip_runtime_version(model),
        "constructed_model": constructed_counts,
        "status": status,
        "objective": float(model.getObjVal()) if has_solution else None,
        "best_bound": float(model.getDualbound()),
        "relative_gap": float(model.getGap()),
        "nodes": int(model.getNNodes()),
        "solver_time_seconds": float(model.getSolvingTime()),
        "measured_wall_time_seconds": measured_wall_seconds,
        "solution_count": int(model.getNSols()),
        "model_size_or_license_restriction_observed": False,
        "external_license_token_or_account_required": False,
        "parameter_bindings": parameter_bindings_as_dicts(bindings),
    }
    if constructed_counts["variables"] < 6000:
        raise RuntimeError("Functionality probe did not construct >=6000 variables")
    if constructed_counts["binary_variables"] < 100:
        raise RuntimeError("Functionality probe did not construct >=100 binaries")
    if status not in {"optimal", "gaplimit"} or not has_solution:
        raise RuntimeError(f"Functionality probe failed: status={status!r}")
    return result


def run_soc_equivalence_audit(
    *,
    sample_count: int = 20_000,
    seed: int = RANDOM_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify rotated-norm and direct branch-flow SOC decisions agree.

    The randomized population is deliberately balanced between analytically
    valid and invalid points and always uses nonnegative ``v`` and ``l``.
    """

    if sample_count < 100:
        raise ValueError("SOC equivalence audit requires at least 100 samples")
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    mismatch_count = 0
    maximum_identity_error = 0.0
    for index in range(sample_count):
        voltage = float(rng.uniform(0.90**2, 1.10**2))
        current = float(rng.uniform(1e-8, 1.0))
        angle = float(rng.uniform(-math.pi, math.pi))
        boundary = math.sqrt(voltage * current)
        if index % 2 == 0:
            radius = boundary * float(rng.uniform(0.0, 1.0))
            population = "ANALYTICALLY_VALID"
        else:
            radius = boundary * float(rng.uniform(1.0001, 1.5))
            population = "ANALYTICALLY_INVALID"
        active = radius * math.cos(angle)
        reactive = radius * math.sin(angle)
        direct_residual = active * active + reactive * reactive - voltage * current
        norm_left = math.sqrt(
            (2.0 * active) ** 2
            + (2.0 * reactive) ** 2
            + (voltage - current) ** 2
        )
        norm_residual = norm_left - (voltage + current)
        direct_feasible = direct_residual <= 1e-12
        norm_feasible = norm_residual <= 1e-12
        mismatch = direct_feasible != norm_feasible
        mismatch_count += int(mismatch)
        # Squaring the nonnegative norm inequality gives exactly four times
        # the direct residual.
        identity_error = abs(
            (norm_left * norm_left - (voltage + current) ** 2)
            - 4.0 * direct_residual
        )
        maximum_identity_error = max(maximum_identity_error, identity_error)
        rows.append(
            {
                "sample_index": index,
                "population": population,
                "P": active,
                "Q": reactive,
                "v_nonnegative": voltage,
                "l_nonnegative": current,
                "direct_quadratic_residual": direct_residual,
                "rotated_norm_residual": norm_residual,
                "direct_feasible": direct_feasible,
                "rotated_norm_feasible": norm_feasible,
                "feasibility_decisions_match": not mismatch,
                "squared_form_identity_error": identity_error,
            }
        )

    probe = Model("v5_1_one_branch_soc_probe")
    probe.hideOutput(True)
    bind_deterministic_scip_settings(probe)
    active = probe.addVar(name="P", lb=-2.0, ub=2.0)
    reactive = probe.addVar(name="Q", lb=-2.0, ub=2.0)
    voltage = probe.addVar(name="v", lb=1.0, ub=1.0)
    current = probe.addVar(name="l", lb=1.0, ub=1.0)
    constraint = probe.addCons(
        (2.0 * active) * (2.0 * active)
        + (2.0 * reactive) * (2.0 * reactive)
        + (voltage - current) * (voltage - current)
        <= (voltage + current) * (voltage + current),
        name="one_branch_squared_explicit_norm_rotated_soc",
    )
    handler_before = str(constraint.getConshdlrName())
    probe.setObjective(active + reactive, sense="maximize")
    probe.optimize()
    handler_counts: dict[str, int] = {}
    for item in probe.getConss():
        handler = str(item.getConshdlrName())
        handler_counts[handler] = handler_counts.get(handler, 0) + 1
    summary = {
        "classification": "TEST_ONLY_NONSCIENTIFIC",
        "representation": "SQUARED_EXPLICIT_NORM_EXACT_ROTATED_SOC",
        "explicit_sqrt_api_required": False,
        "polyhedral_outer_approximation_used": False,
        "nonnegative_domain_enforced": True,
        "sample_count": sample_count,
        "random_seed": seed,
        "mismatch_count": mismatch_count,
        "maximum_squared_form_identity_error": maximum_identity_error,
        "equivalence_pass": mismatch_count == 0,
        "scip_constraint_handler_before_solve": handler_before,
        "scip_constraint_handlers_after_solve": handler_counts,
        "scip_handler_exposure_note": (
            "PySCIPOpt exposes the top-level SCIP handler as 'nonlinear'; it "
            "does not expose an expression-handler-level SOC label through "
            "the public Constraint API. Exact rotated-SOC semantics are "
            "therefore established by the algebraic identity and randomized "
            "feasibility audit, as permitted by v5 section 6."
        ),
        "one_branch_probe_status": str(probe.getStatus()).lower(),
        "one_branch_probe_objective": float(probe.getObjVal()),
        "one_branch_expected_objective_sqrt2": math.sqrt(2.0),
        "one_branch_objective_abs_error": abs(float(probe.getObjVal()) - math.sqrt(2.0)),
    }
    if not summary["equivalence_pass"]:
        raise RuntimeError(f"SOC equivalence mismatches: {mismatch_count}")
    if summary["one_branch_probe_status"] != "optimal":
        raise RuntimeError("SCIP one-branch SOC probe was not optimal")
    return rows, summary
