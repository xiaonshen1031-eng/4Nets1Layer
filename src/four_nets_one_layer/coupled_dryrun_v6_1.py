"""v6.1 zero-rigid-work domain amendment for the frozen v5.1 S7 core.

Only ``_build_compute`` is replaced.  The amended method retains the same
variables, constraints, coefficients, order, and names as v5.1, except that
exactly zero rigid work is accepted.  The aggregate server pool remains fixed
online in every C3 node-slot; no shutdown or power-gating decision is added.
"""

from __future__ import annotations

from typing import Any

from pyscipopt import quicksum

from .coupled_dryrun_v5_1 import CoupledDryRunModel
from .scientific_materialization_v5_1 import WINDOW_SLOTS


class CoupledDryRunModelV61(CoupledDryRunModel):
    """Frozen v5.1 model with the approved v6.1 input-domain correction."""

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
                server_on[dc, t] = self.adapter.binary_var(
                    f"server_on_dc{dc+1}_t{t:02d}"
                )
                rigid_work = (
                    float(self.inputs.compute_baseline_work_gpu_h[dc][t])
                    - float(self.inputs.compute_flexible_work_gpu_h[dc][t])
                )
                if rigid_work < 0.0:
                    raise RuntimeError(
                        "v6.1 rigid work must be nonnegative; no epsilon or "
                        "negative-domain substitution is authorized"
                    )
                # Amendment v6.1 fixes the aggregate server pool online for
                # all node-slots, including exact-zero rigid-work slots.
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
                        deferred[dc, t],
                        0.0,
                        name=f"no_call_no_deferral_dc{dc+1}_t{t:02d}",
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

