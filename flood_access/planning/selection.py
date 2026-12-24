from itertools import product

import numpy as np
import pandas as pd

from ..routing.services import cases
from .projects import BUDGET, CAPS

REPRESENTATIONS = ("LSOA_point", "LSOA_entrance", "OA_point", "OA_entrance")
SCOPES = {"daily3": 3, "all4": 4}


def choose(scores, costs, projects):
    valid = np.flatnonzero(costs <= BUDGET + 1e-7)
    selected = {}
    for name, score in scores.items():
        assert np.isfinite(score[valid]).all()
        tied = valid[score[valid] >= score[valid].max() - 1e-8]
        selected[name] = min(tied, key=lambda i: (costs[i], projects[i]))
    return selected


def select(city, out):
    table = pd.read_csv(out / f"{city}_universe.csv")
    origins = pd.read_csv(out / f"{city}_paired_origins.csv.gz")
    households = origins.loc[origins.origin_level == "oa", "no_car_households"].sum()
    costs = np.r_[0.0, table.protected_length_m]
    projects = np.r_[-1, table.project.to_numpy(dtype=int)]
    with np.load(out / f"{city}_values.npz", allow_pickle=False) as cache:
        assert cache["done"][costs <= BUDGET + 1e-7].all(), "Incomplete project scan"
        values = cache["values"]
    assert values.shape == (len(costs), 2, 4, 9, 2, 3, 2) and np.all(values[0] == 0)
    split = np.array([c["train"] for c in cases({"centre": np.zeros(2)})[:-1]])
    assert split.sum() == 5 and (~split).sum() == 4
    decisions = []
    for (scope, n), (k, cap) in product(SCOPES.items(), enumerate(CAPS)):
        # index zero represents no protection and competes under the same budget
        windows = np.stack(
            [
                values[:, geometry, :n, :, 0, k, origin].mean(axis=1)
                for origin, geometry in product(range(2), repeat=2)
            ],
            axis=1,
        )
        train = windows[:, :, split].mean(axis=2)
        car = values[:, 1, :n, :, 1, k, 1].mean(axis=1)[:, split].mean(axis=1)
        scores = dict(zip(REPRESENTATIONS, train.T))
        scores.update(
            hazard=np.r_[0.0, table.exposed_length_m],
            car_OA_entrance=car,
            robust_four=train.min(axis=1),
        )
        choices = choose(scores, costs, projects)
        # Every rule is evaluated on the same held-out locations with OA origins and entrances.
        test = windows[:, 3, ~split].mean(axis=1) * households / 60
        for name, idx in choices.items():
            decisions.append(
                dict(
                    city=city,
                    scope=scope,
                    window=cap // 60,
                    objective=name,
                    project=projects[idx],
                    length=costs[idx],
                    households=households,
                    household_hours=test[idx],
                )
            )
    return pd.DataFrame(decisions)
