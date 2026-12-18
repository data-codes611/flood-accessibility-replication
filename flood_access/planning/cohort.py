"""Same-population 2x2 origin/facility representation comparison of physical projects."""

import numpy as np
import pandas as pd

from flood_access.routing.multimodal import load_city


def load_paired(city):
    model = load_city(city)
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
    rows = []
    for level in ["lsoa", "oa"]:
        for name in ["no_car_households", "households", "unweighted"]:
            v = np.ones(len(o)) if name == "unweighted" else o[name].values.astype(float)
            rows.append(v * (o.origin_level == level).values)
    w = np.stack(rows)
    assert np.allclose(w[:2].sum(axis=1), w[3:5].sum(axis=1))
    return w / w.sum(axis=1)[:, None]
