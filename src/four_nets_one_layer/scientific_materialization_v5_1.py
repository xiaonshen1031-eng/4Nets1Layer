"""Scientific constants and responses consumed by the coupled builder."""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


SLOT_MINUTES = 15
SLOT_SECONDS = 900
WINDOW_SLOTS = 28
NOTIFICATION_SLOTS = 4
SERVICE_SLOTS = 12
RECOVERY_SLOTS = 12
STATION_POWER_BUSES = (5, 10, 20, 25)
STATION_PROFILE_COLUMNS = {
    5: "station_T12_P5_mw",
    10: "station_T3_P10_mw",
    20: "station_T10_P20_mw",
    25: "station_T15_P25_mw",
}


def materialize_thermal_delay_registry(v3_registry: pd.DataFrame) -> pd.DataFrame:
    required = {
        "pipe_id",
        "water_volume_transport_delay_s",
        "attenuation_a_p",
        "no_call_head_temperature_c",
        "no_call_tail_temperature_c",
    }
    if not required.issubset(v3_registry.columns):
        raise ValueError("v3 thermal registry is missing required fields")
    frame = v3_registry.copy()
    frame["delay_slots"] = np.ceil(
        frame["water_volume_transport_delay_s"].astype(float) / SLOT_SECONDS
    ).astype(int)
    frame["delay_rule"] = "ceil(tau_p/900)"
    frame["pre_event_history"] = "MATCHED_NO_CALL_FIXED_POINT"
    frame["temperature_equation"] = "T_out[p,t]=10+a_p*(T_in[p,t-d_p]-10)"
    frame["multi_slot_delay_materialized"] = True
    frame["v4_amendment_status"] = "BOUND_MULTI_SLOT_NO_ONE_SLOT_GUARD"
    if int(frame["delay_slots"].max()) < 2:
        raise RuntimeError("expected the approved pipe-7 two-slot delay")
    pipe7 = frame.loc[frame["pipe_id"].eq(7), "delay_slots"]
    if len(pipe7) != 1 or int(pipe7.iloc[0]) != 2:
        raise RuntimeError("pipe 7 must have exactly a two-slot delay")
    return frame


def tolerance_normalized_entropy_response(
    generalized_cost_minutes: Sequence[float],
    nominal_probabilities: Sequence[float],
    epsilon_minutes: float,
) -> np.ndarray:
    if not 12.0 <= epsilon_minutes <= 16.0:
        raise ValueError("epsilon must remain inside the frozen 12–16 minute class range")
    costs = np.asarray(generalized_cost_minutes, dtype=float)
    nominal = np.asarray(nominal_probabilities, dtype=float)
    if costs.ndim != 1 or nominal.shape != costs.shape or len(costs) == 0:
        raise ValueError("cost and nominal vectors must be nonempty and aligned")
    if np.any(nominal < 0.0) or not np.isclose(nominal.sum(), 1.0, atol=1e-12):
        raise ValueError("nominal probabilities must be nonnegative and sum to one")
    normalized_cost = costs / epsilon_minutes
    logits = np.log(np.maximum(nominal, np.finfo(float).tiny)) - normalized_cost
    logits -= logits.max()
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum()
    return probabilities


def behavior_operator_binding() -> dict[str, Any]:
    reference_response = tolerance_normalized_entropy_response(
        [0.0, 0.0, 0.0, 0.0], [0.25, 0.25, 0.25, 0.25], 14.0
    )
    return {
        "operator": "BOUNDED_RATIONAL_ENTROPY_NORMALIZED_BY_INDIFFERENCE_TOLERANCE",
        "generalized_cost_unit": "equivalent_travel_time_minutes",
        "heterogeneous_epsilon_distribution": "Uniform(12,16) minutes",
        "epsilon_lower_minutes": 12.0,
        "epsilon_upper_minutes": 16.0,
        "epsilon_reference_minutes": 14.0,
        "normalized_cost": "C_tilde_r=C_r/epsilon_h",
        "dimensionless_entropy_temperature": 1.0,
        "independent_free_temperature": None,
        "exact_rational_comparator": "T-R",
        "small_temperature_approximation_used": False,
        "perception_noise_active": False,
        "partial_compliance_fraction": 1.0,
        "extra_smoothing_active": False,
        "zero_cost_reference_response": reference_response.tolist(),
        "v4_amendment_status": "BOUND_NO_NEW_FREE_TEMPERATURE",
    }


def reactive_power_binding() -> dict[str, Any]:
    pf = {"IT": 0.99, "cooling": 0.95, "heat_pump": 0.95, "EV_charging": 0.95}
    return {
        "convention": "LAGGING_WITHDRAWAL_POSITIVE_Q",
        "equation": "Q=P*tan(acos(pf))",
        "power_factors": pf,
        "q_over_p": {name: math.tan(math.acos(value)) for name, value in pf.items()},
        "baseline_P33_Q": "UNCHANGED_0.6_TIMES_CASE33BW_BASELINE",
        "v4_amendment_status": "BOUND_FIXED_REACTIVE_POWER_FACTORS",
    }
