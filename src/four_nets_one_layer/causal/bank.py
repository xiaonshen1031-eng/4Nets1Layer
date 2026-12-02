"""The 195 released TRAIN input episodes and notice-time support."""
from datetime import datetime, timedelta
from fractions import Fraction
from hashlib import file_digest
from pathlib import Path
import json

import numpy as np

from .. import coupled_dryrun_v5_1 as phys
from .trajectory import trajectory_score


N = 28


STEP = timedelta(minutes=15)


SEED = 0x4A41563557484F4C4557494E32303236


MET = ("pv_ac_mw", "wind_cf", "ambient_temperature_c")


COMP = tuple(f"{name}{i}" for name in ("rigid", "flex") for i in (1, 2, 3))


ALPHA = Fraction(1, 30)


def require(condition, message):
    if not condition:
        raise ValueError(str(message))


def read(path):
    return Path(path).read_bytes().decode("utf-8-sig")


def js(path):
    return json.loads(read(path))


def sha(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def record(path):
    return {"path": str(path), "sha256": sha(path)}


def feature_dict(values):
    return {"met": dict(zip(MET, map(str, values[:3]), strict=True)),
            "comp": dict(zip(COMP, map(str, values[3:]), strict=True))}


def score(window, center, scales):
    return trajectory_score([feature_dict(z) for z in window], [feature_dict(center)] * N, scales)


def draw_index(pool, trial, count):
    # Different SeedSequence child keys for the two pools and each draw.
    key = {"CAL_SIM": 0, "DIAG_SIM": 1}[pool], trial
    generator = np.random.Generator(np.random.PCG64DXSM(np.random.SeedSequence(SEED, spawn_key=key)))
    return int(generator.integers(count))


class Bank:
    def __init__(self, data_root="data"):
        self.data_root = Path(data_root)
        bank_dir = self.data_root / "processed/episodes/train"
        blob = js(bank_dir / "BANK.json")
        require(blob["split"] == "TRAIN" and len(blob["rows"]) == 195, "TRAIN episode bank required")
        self.rows = tuple(blob["rows"])
        self.ev = blob["traffic_by_notice_clock"]
        with np.load(bank_dir / "BANK.npz", allow_pickle=False) as file:
            self.values = file["features"]
            self.offered, self.flex, self.wind = file["offered"], file["flex"], file["wind"]
        self.scales = blob["scales"]
        self.flex_scale = np.array([float(Fraction(self.scales["comp"][f"flex{i}"])) for i in (1, 2, 3)])

    def inputs(self, i, event_id):
        r = self.rows[i]
        start = datetime.fromisoformat(r["weather_start"])
        weather = [{"timestamp_utc": (start + t * STEP).isoformat(),
                    "pv_ac_mw": float(met[0]), "ambient_temperature_c": float(met[2]),
                    "wt1_mw": float(self.wind[i, t, 0]), "wt2_mw": float(self.wind[i, t, 1])}
                   for t, met in enumerate(self.values[i, 1:, :3])]
        return phys.EventInputs(event_id, start.isoformat(), r["compute_start"], weather,
                                self.offered[i].T.tolist(), self.flex[i].T.tolist(), r["compute_scale_gpu_h"],
                                **self.ev[str(r["clock"])])

    def draw(self, pool, j):
        i = draw_index(pool, j, len(self.rows))
        return {"id": f"{pool}_{j+1:02d}", "kind": "SIMULATION_DRAW", "source_index": i,
                "source_ordinal": i + 1, "rng_spawn_key": [int(pool == "DIAG_SIM"), j]}

    def forecast(self, i):
        # Input is exactly the slot that closed at notice, with no fixed bank lookup by its value.
        return self.values[i, 0].copy()

    def support(self, clock, center, radius):
        # Use all same-clock sources in the calibrated tube, without equality-matching
        # the realized prefix or accessing its source ID.
        eligible = []
        for j, row in enumerate(self.rows):
            if row["clock"] == clock:
                value, _ = score(self.values[j, 1:], center, self.scales)
                if value <= radius:
                    eligible.append(j)
        require(eligible, "empty notice support")
        return eligible
