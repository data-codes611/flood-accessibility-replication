"""Household-weighted comparisons on a common set of feasible physical projects."""

import json

import numpy as np
import pandas as pd

from flood_access import RESULTS, ROOT
from flood_access.inputs.sources import CITIES
from flood_access.planning.projects import CAPS
from flood_access.planning.selection import REPRESENTATIONS as REPS
from flood_access.routing.multimodal import cases

OUT = RESULTS / "estimates"
CITY = list(CITIES)
SCOPES = {"daily3": [0, 1, 2], "all4": [0, 1, 2, 3]}
SPLIT = np.array([c["train"] for c in cases({"centre": np.zeros(2)})[:-1]])
assert SPLIT.sum() == 5 and len(SPLIT) == 9
DATA = {}
csv = pd.read_csv


def js(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(name, rows, fields, integers):
    frame = pd.DataFrame(rows)[fields]
    assert not frame.isna().any().any(), name
    assert np.isfinite(frame.select_dtypes(include="number").to_numpy()).all(), name
    for key in integers:
        assert np.allclose(frame[key], np.rint(frame[key]), atol=1e-6), key
    OUT.mkdir(parents=True, exist_ok=True)
    frame.to_csv(OUT / f"{name}.csv", index=False)


def city_data(city):
    if city not in DATA:
        DATA[city] = {
            "origins": csv(ROOT / f"results/mechanisms/{city}_origins.csv.gz"),
            "universe": csv(ROOT / f"results/paired_scan/{city}_universe.csv"),
            "decisions": csv(ROOT / f"results/paired_summary/{city}_decisions.csv"),
            "values": np.load(ROOT / f"results/paired_scan/{city}_values.npz")["values"],
            "car_ties": csv(ROOT / f"results/paired_summary/{city}_car_ties.csv"),
        }
        u = DATA[city]["universe"]
        assert np.array_equal(u.project, np.arange(len(u)))
        assert DATA[city]["values"].shape[0] == len(u) + 1
    return DATA[city]


def weighted_quantile(values, weights, probability):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    use = w > 0
    assert use.any() and np.isfinite(v[use]).all()
    order = np.argsort(v[use])
    x = v[use][order]
    mass = np.cumsum(w[use][order])
    mass /= mass[-1]
    return float(x[min(np.searchsorted(mass, probability), len(x) - 1)])


def comparison(city, scope, cap):
    d = city_data(city)
    bi = CAPS.index(cap)
    services = SCOPES[scope]
    v = d["values"]
    q = np.stack(
        [
            v[:, gi, :, :, 0, bi, wi][:, services, :].mean(axis=1)
            for gi, wi in [(0, 0), (1, 0), (0, 3), (1, 3)]
        ],
        axis=1,
    )
    train = q[:, :, SPLIT].mean(axis=2)
    held = q[:, :, ~SPLIT].mean(axis=2)
    lengths = np.r_[0.0, d["universe"].protected_length_m.values]
    valid = np.flatnonzero((lengths <= 1000 + 1e-07) & np.isfinite(train).all(axis=1))
    decisions = d["decisions"]
    rows = decisions.loc[
        (decisions["aggregate"] == scope)
        & decisions.weight.eq("no_car_households")
        & decisions.cap_seconds.eq(cap)
        & decisions.budget_m.eq(1000)
        & decisions.cost_convention.eq("risk_length")
    ].set_index("objective")
    assert len(rows) == 7 and len(valid) > 1
    for row in rows.itertuples():
        pi = int(row.project) + 1
        for ri, rep in enumerate(REPS):
            assert abs(train[pi, ri] - getattr(row, "train_" + rep)) < 1e-08
            assert abs(held[pi, ri] - getattr(row, "holdout_" + rep)) < 1e-08
    return (d, train, held, lengths, valid, rows)
