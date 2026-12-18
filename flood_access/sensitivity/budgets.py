"""Outcome-independent feasible-count matching of cost scales; preserve primary gates."""

import json

import numpy as np
import pandas as pd

from flood_access.inputs.entrances import entrance_representation
from flood_access.inputs.sources import CITIES, ROOT
from flood_access.planning.cohort import load_paired, paired_weights
from flood_access.planning.projects import SERVICES, projects, solve, window
from flood_access.routing.multimodal import cases, closures


def run():
    out = ROOT / "results" / "cost_scale"
    out.mkdir(exist_ok=True)
    rows = []
    consensus = []
    for city in CITIES:
        folder = ROOT / "results" / "paired_scan"
        saved = np.load(folder / f"{city}_values.npz")
        v = saved["values"].copy()
        done = saved["done"].copy()
        table = pd.read_csv(folder / f"{city}_universe.csv")
        if not done.all():
            model = load_paired(city)
            point = model["facilities"].copy()
            entrance = entrance_representation(model)[0]
            _, groups = projects(model)
            weights = paired_weights(model)
            baselines = np.load(folder / f"{city}_baselines.npz")
            initial = baselines["initial"]
            free = baselines["free"]
            for index in np.flatnonzero(~done):
                project = index - 1
                v[index] = 0.0
                for gi, facilities in enumerate([point, entrance]):
                    model["facilities"] = facilities
                    for ci, case in enumerate(cases(model)[:-1]):
                        closed = closures(model, case)
                        if not closed[groups[project]].any():
                            continue
                        fixed = closed.copy()
                        fixed[groups[project]] = False
                        for si, service in enumerate(SERVICES):
                            r = solve(model, fixed, service)
                            for mi, key in enumerate(["lc", "car"]):
                                for bi, cap in enumerate([2700, 3600, 5400]):
                                    gain = window(r[key], cap) - window(
                                        initial[gi, si, ci, mi], cap
                                    )
                                    assert gain.min(initial=0) > -1e-7
                                    assert np.all(
                                        gain
                                        <= window(free[gi, si, mi], cap)
                                        - window(initial[gi, si, ci, mi], cap)
                                        + 1e-6
                                    )
                                    v[index, gi, si, ci, mi, bi] = weights @ gain
                done[index] = True
                print("cost scale supplementary action", city, project, flush=True)
            np.savez_compressed(
                out / f"{city}_supplementary_values.npz",
                indices=np.flatnonzero(~saved["done"]),
                values=v[~saved["done"]],
                parent_signature=saved["signature"],
            )
        assert done.all() and np.isfinite(v).all()
        p = pd.concat(
            [
                pd.DataFrame(
                    [
                        {
                            "project": -1,
                            "protected_length_m": 0.0,
                            "full_cell_street_length_m": 0.0,
                            "walk_only_length_m": 0.0,
                        }
                    ]
                ),
                table,
            ],
            ignore_index=True,
        )
        costs = {
            "risk_length": p.protected_length_m.values,
            "whole_cell_length": p.full_cell_street_length_m.values,
            "walk_links_double_cost": (p.protected_length_m + p.walk_only_length_m).values,
        }
        for aggregate, services in [("daily3", [0, 1, 2]), ("all4", [0, 1, 2, 3])]:
            q = np.stack(
                [
                    v[:, gi, :, :, 0, 1, wi][:, services, :].mean(axis=1)
                    for wi, gi in [(0, 0), (0, 1), (3, 0), (3, 1)]
                ],
                axis=1,
            )
            train = q[:, :, ::2].mean(axis=2)
            test = q[:, :, 1::2].mean(axis=2)
            assert train.shape == (len(p), 4)
            for risk_budget in [500, 1000, 2000]:
                count = int((costs["risk_length"] <= risk_budget + 1e-7).sum())
                for convention, cost in costs.items():
                    limit = float(np.sort(cost)[count - 1])
                    valid = np.flatnonzero(cost <= limit + 1e-7)
                    assert len(valid) >= count
                    if convention == "risk_length":
                        assert np.array_equal(valid, np.flatnonzero(cost <= risk_budget + 1e-7))
                    opt = train[valid].max(axis=0)
                    sets = [set(valid[train[valid, ri] >= opt[ri] - 1e-8]) for ri in range(4)]
                    common = set.intersection(*sets)
                    consensus.append(
                        {
                            "city": city,
                            "aggregate": aggregate,
                            "risk_budget_reference_m": risk_budget,
                            "cost_convention": convention,
                            "normalized_resource_limit_m": limit,
                            "target_feasible_count": count,
                            "actual_feasible_count": len(valid),
                            "common_winner_count": len(common),
                            "common_projects": json.dumps(
                                sorted(int(p.project.iloc[i]) for i in common)
                            ),
                        }
                    )
                    for ri, name in enumerate(
                        ["LSOA_point", "LSOA_entrance", "OA_point", "OA_entrance"]
                    ):
                        index = min(sets[ri], key=lambda i: (cost[i], int(p.project.iloc[i])))
                        rows.append(
                            {
                                "city": city,
                                "aggregate": aggregate,
                                "risk_budget_reference_m": risk_budget,
                                "cost_convention": convention,
                                "normalized_resource_limit_m": limit,
                                "target_feasible_count": count,
                                "actual_feasible_count": len(valid),
                                "representation": name,
                                "project": int(p.project.iloc[index]),
                                "train_own_gain_minutes": train[index, ri],
                                "train_OA_entrance_gain_minutes": train[index, 3],
                                "holdout_OA_entrance_gain_minutes": test[index, 3],
                            }
                        )
    pd.DataFrame(rows).to_csv(out / "feasibility_matched_decisions.csv", index=False)
    pd.DataFrame(consensus).to_csv(out / "feasibility_matched_consensus.csv", index=False)
    (out / "interpretation.json").write_text(
        json.dumps(
            {
                "scope": "Feasibility-matched budgets retain all fixed-length null outcomes.",
                "matching": "Cost order statistic matches primary feasible-action count; no gain values used to set resource limits.",
                "not_equivalent_to": "Same money, true engineering cost, or same construction effort.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
