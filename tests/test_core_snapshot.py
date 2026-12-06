"""Offline checks of the released code and frozen inputs."""
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pytest

from four_nets_one_layer.behavior_operators import bounded_rational, rational
from four_nets_one_layer.causal import benchmark_synthesis, p123_solver
from four_nets_one_layer.causal.bank import Bank
from four_nets_one_layer.causal.forecast import Prefix, TrainingForecaster
from four_nets_one_layer.causal.p123_feeder import Feeder
from four_nets_one_layer.causal.trajectory import conformal_radius
from four_nets_one_layer.causal.transport import Behavior, enact
from four_nets_one_layer.coupled_dryrun_v5_1 import CoupledDryRunModel
from four_nets_one_layer.verify import check_data


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def config(name):
    return json.loads((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_release_inputs():
    assert check_data(DATA) == {
        "train_episodes": 195, "slots_per_episode": 28, "p33_buses": 33, "h23_pipes": 22,
    }


def test_station_operators_and_rebate_conserve_energy():
    prior = [.1, .2, .3, .4]
    assert bounded_rational([0] * 4, prior) == pytest.approx(prior)
    assert rational([1., 0., 0., 1.], prior) == pytest.approx([0., .4, .6, 0.])
    assert bounded_rational([-1., 0., 0., 0.], prior)[0] > prior[0]
    bank = Bank(DATA)
    behavior = Behavior(config("transport_response.json"), DATA)
    nominal, nominal_info = enact(bank, behavior, 0, "zero", 14.0)
    rebate, rebate_info = enact(bank, behavior, 0, "rebate", 14.0)
    for name in ("ev_baseline_mw", "ev_arrival_mwh_by_deadline"):
        actual = np.asarray(getattr(rebate.inputs, name)).sum(axis=0)
        original = np.asarray(getattr(nominal.inputs, name)).sum(axis=0)
        assert actual == pytest.approx(original, abs=1e-12)
    site = (5, 10, 20, 25).index(rebate_info["discount_bus"])
    assert rebate_info["station_choice_share"][site] > nominal_info["station_choice_share"][site]


def test_notice_time_forecast_builds_fixed_support():
    forecaster = TrainingForecaster(config("train_forecast_roles.json"), DATA)
    bank = forecaster.inputs.bank
    i = int(forecaster.calibration[0])
    context = Prefix(bank.rows[i]["clock"], bank.forecast(i))
    result = forecaster.predict(context, bank.rows[i]["weather_start"], "offline-smoke")
    assert result.features.shape == (28, 9)
    assert result.feedback.shape == (28, 2)
    assert len(result.scenarios) == 2 * len(result.analogs) == 32
    assert i not in result.analogs
    assert set(result.analogs).issubset(forecaster.fit)


def test_finite_sample_rank_preserves_unbounded_case():
    assert conformal_radius(range(28), Fraction(1, 30)) is None
    assert conformal_radius(range(29), Fraction(1, 30)) == 28


def test_build_models_and_load_three_phase_feeder():
    bank = Bank(DATA)
    event = bank.inputs(0, bank.rows[0]["source_id"])
    runner = CoupledDryRunModel(DATA, DATA / "processed/heat", event, family="NO_CALL")
    assert runner.model.getNConss() > 0
    assert callable(benchmark_synthesis.select) and callable(p123_solver.select_tiers)
    feeder = Feeder(1.0, DATA)
    assert len(feeder.dc) == 3 and len(feeder.ev) == 4
    assert feeder.engine.Solution.Converged()
