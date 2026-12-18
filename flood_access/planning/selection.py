"""Compare fixed physical actions across the four population/access representations."""

import numpy as np
import pandas as pd

from flood_access.inputs.sources import ROOT
from flood_access.planning.projects import CAPS
from flood_access.routing.multimodal import cases

REPRESENTATIONS = ["LSOA_point", "LSOA_entrance", "OA_point", "OA_entrance"]
AGGREGATES = {
    "daily3": [0, 1, 2],
    "all4": [0, 1, 2, 3],
    "gp_nhs": [0],
    "pharmacy": [1],
    "grocery": [2],
    "hospital": [3],
}

WEIGHTS = ["no_car_households", "households", "unweighted"]


def run(city):
    source = ROOT / "results" / "paired_scan"
    out = ROOT / "results" / "paired_summary"
    out.mkdir(exist_ok=True)
    cache = np.load(source / f"{city}_values.npz")
    table = pd.read_csv(source / f"{city}_universe.csv")
    assert cache["done"][1:][table.protected_length_m.values <= 2000 + 1e-7].all(), (
        "Wait for complete scan"
    )
    plans = pd.concat(
        [
            pd.DataFrame(
                [
                    {
                        "project": -1,
                        "protected_length_m": 0.0,
                        "full_cell_street_length_m": 0.0,
                        "walk_only_length_m": 0.0,
                        "exposed_length_m": 0.0,
                    }
                ]
            ),
            table,
        ],
        ignore_index=True,
    )
    v = cache["values"]
    split = np.array([c["train"] for c in cases({"centre": np.zeros(2)})[:-1]])
    rows = []
    raw = []
    ties = []
    for aggregate, services in AGGREGATES.items():
        for wi, weight in enumerate(WEIGHTS):
            for bi, cap in enumerate(CAPS):
                # project x representation x case; average services with equal explicit weights.
                q = np.stack(
                    [
                        v[:, gi, :, :, 0, bi, ow][:, services, :].mean(axis=1)
                        for ow, gi in [(wi, 0), (wi, 1), (wi + 3, 0), (wi + 3, 1)]
                    ],
                    axis=1,
                )
                assert q.shape == (len(plans), 4, 9)
                train = q[:, :, split].mean(axis=2)
                test = q[:, :, ~split].mean(axis=2)
                car = (
                    v[:, 1, :, :, 1, bi, wi + 3][:, services, :].mean(axis=1)[:, split].mean(axis=1)
                )
                assert np.allclose(q[0], 0) and train.shape == (len(plans), 4)
                if wi == 0 and bi == 1:
                    for pi, p in plans.iterrows():
                        if not np.isfinite(train[pi]).all():
                            continue
                        for ri, rep in enumerate(REPRESENTATIONS):
                            raw.append(
                                {
                                    "city": city,
                                    "aggregate": aggregate,
                                    "project": int(p.project),
                                    "length_m": p.protected_length_m,
                                    "representation": rep,
                                    "train_gain_minutes": train[pi, ri],
                                    "holdout_gain_minutes": test[pi, ri],
                                }
                            )
                objectives = {rep: train[:, ri] for ri, rep in enumerate(REPRESENTATIONS)}
                objectives.update(
                    robust_four=train.min(axis=1),
                    car_OA_entrance=car,
                    hazard=plans.exposed_length_m.values,
                )
                for convention in ["risk_length", "whole_cell_length", "walk_links_double_cost"]:
                    cost = {
                        "risk_length": plans.protected_length_m.values,
                        "whole_cell_length": plans.full_cell_street_length_m.values,
                        "walk_links_double_cost": plans.protected_length_m.values
                        + plans.walk_only_length_m.values,
                    }[convention]
                    for budget in [500, 1000, 2000]:
                        valid = np.flatnonzero(
                            (cost <= budget + 1e-7) & np.isfinite(train).all(axis=1)
                        )
                        chosen = {}
                        sets = {}
                        for name, score in objectives.items():
                            ids = valid[score[valid] >= score[valid].max() - 1e-8]
                            sets[name] = ids
                            # Reproducible tie: minimum resource, then physical project ID.
                            chosen[name] = int(
                                min(ids, key=lambda i: (cost[i], plans.project.iloc[i]))
                            )
                        reference = chosen["OA_entrance"]
                        for name, index in chosen.items():
                            row = {
                                "city": city,
                                "aggregate": aggregate,
                                "weight": weight,
                                "cap_seconds": cap,
                                "budget_m": budget,
                                "cost_convention": convention,
                                "objective": name,
                                "project": int(plans.project.iloc[index]),
                                "resource_length_m": cost[index],
                                "protected_length_m": plans.protected_length_m.iloc[index],
                                "tie_count": len(sets[name]),
                                "feasible_count": len(valid),
                                "reference_project": int(plans.project.iloc[reference]),
                                "reference_train_gain_minutes": train[reference, 3],
                                "reference_holdout_gain_minutes": test[reference, 3],
                                "reference_train_gap_minutes": max(
                                    0.0, train[reference, 3] - train[index, 3]
                                ),
                                "reference_holdout_gap_minutes": test[reference, 3]
                                - test[index, 3],
                                "train_min_four_minutes": train[index].min(),
                                "holdout_min_four_minutes": test[index].min(),
                            }
                            for ri, rep in enumerate(REPRESENTATIONS):
                                row["train_" + rep] = train[index, ri]
                                row["holdout_" + rep] = test[index, ri]
                            rows.append(row)
                        best = car[valid].max()
                        for epsilon in [0.0, 0.01, 0.05, 0.1, 0.25]:
                            ids = valid[car[valid] >= best - epsilon - 1e-8]
                            ties.append(
                                {
                                    "city": city,
                                    "aggregate": aggregate,
                                    "weight": weight,
                                    "cap_seconds": cap,
                                    "budget_m": budget,
                                    "cost_convention": convention,
                                    "epsilon_car_minutes": epsilon,
                                    "near_best_count": len(ids),
                                    "feasible_count": len(valid),
                                    "best_car_train_minutes": best,
                                    "train_LC_min": train[ids, 3].min(),
                                    "train_LC_max": train[ids, 3].max(),
                                    "holdout_LC_min": test[ids, 3].min(),
                                    "holdout_LC_max": test[ids, 3].max(),
                                }
                            )
    pd.DataFrame(rows).to_csv(out / f"{city}_decisions.csv", index=False)
    pd.DataFrame(raw).to_csv(out / f"{city}_project_scores.csv", index=False)
    pd.DataFrame(ties).to_csv(out / f"{city}_car_ties.csv", index=False)
    print(city, len(rows), "project decisions", flush=True)
