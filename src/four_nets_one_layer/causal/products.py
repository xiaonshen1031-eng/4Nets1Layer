"""Frozen product levels and response ceiling."""
import numpy as np

from .r5_affine_v61 import IT_HEAT


E = "E_DOWN_180"


H = "H_DELIVERY_180"


LEVELS = {E:(.03,.05), H:(.33,.37,.41)}


def thermal_ceiling(offered, flex, scale):
    """First principles response upper. Current flexible jobs can move once."""
    weights = .16 / scale
    base = IT_HEAT * (.12 + offered @ weights)
    return base[:,4:16]+IT_HEAT*(weights.max()*flex[:,3:15].sum(axis=-1)+
                                  np.ptp(weights)*flex[:,4:16].sum(axis=-1))


SOLVE_CAP = 75.


FIXED_TIERS = {"E_DOWN_180": .03, "H_DELIVERY_180": .33}
