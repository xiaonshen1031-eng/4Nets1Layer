"""Reviewable S0-S7 masks on the unchanged approved coupled builder.

This module constructs models only. It contains no solve, launch, retry, resume,
publication, data-split materialization, or optimizer-supervisor entry point.
The desktop executor must qualify its existing lifecycle before calling solve.
"""
from __future__ import annotations

from .coupled_dryrun_v6_1_repair import CoupledDryRunModelV61Repair
from .scientific_materialization_v5_1 import WINDOW_SLOTS


SCENARIOS = {
    'S0': dict(name='BAU', C=False, H=False, T=False, behavior='RIGID_REFERENCE', canonical='S0'),
    'S1': dict(name='C', C=True, H=False, T=False, behavior='RIGID_REFERENCE', canonical='S1'),
    'S2': dict(name='H', C=False, H=True, T=False, behavior='RIGID_REFERENCE', canonical='S0'),
    'S3': dict(name='C-H', C=True, H=True, T=False, behavior='RIGID_REFERENCE', canonical='S1'),
    'S4': dict(name='T-R', C=False, H=False, T=True, behavior='R', canonical='S4'),
    'S5': dict(name='T-B', C=False, H=False, T=True, behavior='B', canonical='S4'),
    'S6': dict(name='C-H-T-R', C=True, H=True, T=True, behavior='R', canonical='S7'),
    'S7': dict(name='Full', C=True, H=True, T=True, behavior='B', canonical='S7'),
}


class ScenarioModel(CoupledDryRunModelV61Repair):
    def __init__(self, *args, scenario_id: str, **kwargs):
        if scenario_id not in SCENARIOS:
            raise ValueError('UNKNOWN_SCENARIO_ID')
        if kwargs.get('family') == 'NO_CALL':
            raise ValueError('COMMON_NO_CALL_USES_UNMODIFIED_ORIGINAL_BUILDER')
        self.scenario_id = scenario_id
        self.formal_mask = SCENARIOS[scenario_id]
        super().__init__(*args, **kwargs)

    def _build_compute(self):
        super()._build_compute()
        if not self.formal_mask['C']:
            for key, var in self.variables['compute_deferred'].items():
                dc, t = key
                self.adapter.add_equality(var, 0.0, name=f'formal_C_off_defer_dc{dc+1}_t{t:02d}')
            for key, var in self.variables['compute_migration'].items():
                source, destination, t = key
                self.adapter.add_equality(var, 0.0, name=f'formal_C_off_route_{source+1}_{destination+1}_t{t:02d}')

    def _build_ev(self):
        super()._build_ev()
        if not self.formal_mask['T']:
            for (station, t), var in self.variables['ev_charge'].items():
                value = float(self.no_call_reference['ev_charge_mw'][station][t])
                self.adapter.add_equality(var, value, name=f'formal_T_off_station{station}_t{t:02d}')

    # H has no independent decision under frozen v3/v4 heat algebra. Never fix
    # passive heat/cooling/HP quantities to NO_CALL when C is enabled. The H flag
    # is preserved in the scientific identity and identifiability disclosures.
