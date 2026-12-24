"""Same-population 2x2 origin/facility representation comparison of physical projects."""

import numpy as np
import pandas as pd

from flood_access.routing.services import load_city


def load_paired(city, directory):
    model = load_city(city, directory)
    d = model["directory"]
    coarse = pd.read_csv(d / "paired_lsoa_origins.csv")
    fine = pd.read_csv(d / "oa_origins.csv")
    coarse = coarse.loc[coarse.primary].copy()
    fine = fine.loc[fine.primary].copy()
    coarse["origin_level"] = "lsoa"
    coarse["LSOA21CD"] = coarse.CODE
    fine["origin_level"] = "oa"
    assert len(coarse) > 0 and len(fine) > len(coarse)
    for name in ["households", "no_car_households"]:
        assert abs(coarse[name].sum() - fine[name].sum()) < 1e-5
    model["origins"] = pd.concat([coarse, fine], ignore_index=True)
    return model


def paired_weights(model):
    o = model["origins"]
    w = np.stack(
        [o.no_car_households.values * (o.origin_level == level).values for level in ("lsoa", "oa")]
    )
    assert w[0].sum() > 0 and np.isclose(w[0].sum(), w[1].sum())
    return w / w.sum(axis=1)[:, None]
