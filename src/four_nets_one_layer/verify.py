"""Validate the bundled model inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .causal.bank import Bank
from .causal.r5_affine_v61 import RadialGrid


def check_data(data_root: Path) -> dict[str, int]:
    bank = Bank(data_root)
    expected = {"values": (195, 29, 9), "offered": (195, 28, 3),
                "flex": (195, 28, 3), "wind": (195, 28, 2)}
    for label, shape in expected.items():
        array = getattr(bank, label)
        if array.shape != shape or not np.all(np.isfinite(array)):
            raise ValueError(f"Invalid episode array: {label}")
    if np.min(bank.flex) < 0 or np.min(bank.offered - bank.flex) < -1e-12:
        raise ValueError("Inconsistent offered and flexible computing work")
    if sorted(row["ordinal"] for row in bank.rows) != list(range(1, 196)):
        raise ValueError("Invalid TRAIN episode ordinals")
    if len({row["source_id"] for row in bank.rows}) != 195:
        raise ValueError("Duplicate TRAIN identity")
    for i, row in enumerate(bank.rows):
        start = pd.Timestamp(row["weather_start"])
        if start.year != 2018 or start.month not in range(1, 10):
            raise ValueError("The bank must use the frozen TRAIN weather window")
        event = bank.inputs(i, row["source_id"])
        arrival = np.asarray(event.ev_arrival_mwh_by_deadline)
        rigid = np.asarray(event.ev_uncontrolled_baseline_mw)
        base = np.asarray(event.ev_baseline_mw)
        if arrival.shape != (4, 28, 29) or not np.allclose(
            rigid + arrival.sum(axis=2) / .25, base, atol=1e-12, rtol=0,
        ):
            raise ValueError("Invalid EV energy balance")
    p33 = RadialGrid(data_root)
    h23 = pd.read_csv(data_root / "processed/heat/THERMAL_DELAY_REGISTRY_v5_1.csv")
    return {"train_episodes": len(bank.rows), "slots_per_episode": 28,
            "p33_buses": len(p33.case["bus"]), "h23_pipes": len(h23)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    args = parser.parse_args()
    result = check_data(args.data_root)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
