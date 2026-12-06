"""Notice-time forecast, using the original frozen TRAIN role division."""
from dataclasses import dataclass, replace
from datetime import datetime
from fractions import Fraction
from math import ceil

import numpy as np

from .bank import ALPHA, COMP, MET, N, STEP, feature_dict
from .control import public_features
from .forecast_inputs import Inputs
from .trajectory import conformal_radius, trajectory_score
from .transport import World


CLOCKS = (0, 24, 48, 72)


N_ANALOGS = 16


@dataclass(frozen=True)
class Prefix:
    clock: int
    last_completed_slot: np.ndarray


@dataclass
class Forecast:
    clock: int
    analogs: tuple[int, ...]
    features: np.ndarray
    feedback: np.ndarray
    point: World
    scenarios: list[World]


class TrainingForecaster:
    def __init__(self, binding, data_root="data"):
        self.inputs = Inputs(data_root)
        self.fit = np.asarray(binding["fit_ordinals"], dtype=int)-1
        self.calibration = np.asarray(binding["calibration_ordinals"],dtype=int)-1
        groups = self.inputs.bank.scales
        self.scale_vector = np.array([float(Fraction(groups[k][v])) for k, cols in
                                      (("met", MET), ("comp", COMP)) for v in cols])
        self.clock_bank = {c:self.fit[[self.inputs.clock(i)==c for i in self.fit]]
                           for c in CLOCKS}

    def neighbors(self, prefix):
        available = prefix.last_completed_slot
        if available.shape != self.scale_vector.shape or not np.all(np.isfinite(available)):
            raise ValueError("missing final pre-notification observation")
        pool = self.clock_bank[prefix.clock]
        distance = np.abs((self.inputs.bank.values[pool,0]-available)/self.scale_vector).mean(axis=1)
        order = np.lexsort((pool,distance))
        return tuple(map(int,pool[order[:N_ANALOGS]]))

    def predict(self, prefix, notice_utc, event_id):
        """Receive only clock, closed history and public clock-time metering law."""
        pool = self.neighbors(prefix)
        bank = self.inputs.bank
        features = bank.values[list(pool),1:].mean(axis=0)
        feedback = np.mean([public_features(self.inputs.world(i,"MEAN"),self.inputs.norm) for i in pool],axis=0)
        generic = self.inputs.world(pool[0],"MEAN",event_id)
        source = replace(generic.inputs, weather_start_utc=notice_utc, compute_start_trace_s=0,
                         weather=[{"timestamp_utc":(datetime.fromisoformat(notice_utc)+t*STEP).isoformat(),
                                   "pv_ac_mw":float(features[t,0]),
                                   "ambient_temperature_c":float(features[t,2]),
                                   "wt1_mw": float(bank.wind[list(pool),t,0].mean()),
                                   "wt2_mw": float(bank.wind[list(pool),t,1].mean())} for t in range(N)],
                         compute_baseline_work_gpu_h=bank.offered[list(pool)].mean(axis=0).T.tolist(),
                         compute_flexible_work_gpu_h=bank.flex[list(pool)].mean(axis=0).T.tolist())
        scenarios = [self.inputs.world(i,kind) for i in pool for kind in ("ETA12","ETA16")]
        return Forecast(prefix.clock,pool,features,feedback,
                        World(-1,"MEAN",14.,source,features),scenarios)

    def score(self, path, prediction):
        return trajectory_score([feature_dict(x) for x in path],
                                [feature_dict(x) for x in prediction],
                                self.inputs.bank.scales)[0]

    def calibrate(self):
        bank = self.inputs.bank
        scores = []
        distances = []
        for i in self.calibration:
            prefix = Prefix(self.inputs.clock(i),bank.values[i,0].copy())
            neighbors = self.neighbors(prefix)
            paths = bank.values[list(neighbors),1:]
            actual = bank.values[i,1:]
            s = self.score(actual,paths.mean(axis=0))
            distance = float(np.abs((paths-actual)/self.scale_vector).mean(axis=(1,2)).min())
            distances.append(distance)
            scores.append({"ordinal":int(i)+1,"event_id":bank.rows[i]["source_id"],
                           "score_exact":str(s),"nearest_full_window_L1":distance,
                           "prefix_role":"only last closed slot in prediction"})
        radius = conformal_radius([Fraction(r["score_exact"]) for r in scores],ALPHA)
        rank = ceil((len(scores)+1)*(1-ALPHA))
        if radius is None:
            raise ValueError("whole-window TRAIN calibration did not attain a finite quantile")
        return {"n":len(scores),"rank":rank,"Q_exact":str(radius),
                "median_heldout_analog_L1":float(np.median(distances)),
                "scope":"TRAIN engineering block calibration. Deployment exchangeability and action-conditional assurance remain separate.",
                "complete_score_rows":scores}
