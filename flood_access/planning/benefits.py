"""Retain origin-level consequences for the fixed primary decision shortlist."""

import json

import numpy as np
import pandas as pd

from flood_access.inputs.entrances import entrance_representation
from flood_access.inputs.sources import ROOT
from flood_access.planning.cohort import load_paired, paired_weights
from flood_access.planning.projects import GEOMETRIES, SERVICES, projects, solve, window
from flood_access.planning.selection import AGGREGATES
from flood_access.routing.multimodal import cases, closures


def run(city):
    out = ROOT / "results" / "mechanisms"
    out.mkdir(exist_ok=True)
    decisions = pd.read_csv(ROOT / "results" / "paired_summary" / f"{city}_decisions.csv")
    primary = decisions.query(
        "aggregate in ['daily3','all4'] and weight=='no_car_households' and cap_seconds==3600 and budget_m==1000 and cost_convention=='risk_length'"
    )
    ids = sorted(set(primary.project) - {-1})
    model = load_paired(city)
    o = model["origins"]
    _table, groups = projects(model)
    targets = [model["facilities"].copy(), entrance_representation(model)[0]]
    source = np.load(ROOT / "results" / "paired_scan" / f"{city}_baselines.npz")
    initial = source["initial"]
    masks = [closures(model, c) for c in cases(model)[:-1]]
    gains = np.zeros((len(ids), 2, 4, 9, len(o)), dtype=np.float32)
    binary = np.zeros_like(gains)
    for ai, project in enumerate(ids):
        for gi, geometry in enumerate(GEOMETRIES):
            model["facilities"] = targets[gi]
            for ci, closed in enumerate(masks):
                if not closed[groups[project]].any():
                    continue
                fixed = closed.copy()
                fixed[groups[project]] = False
                for si, service in enumerate(SERVICES):
                    r = solve(model, fixed, service)["lc"]
                    gain = window(r, 3600) - window(initial[gi, si, ci, 0], 3600)
                    assert gain.min(initial=0) > -1e-7
                    gains[ai, gi, si, ci] = np.maximum(gain, 0)
                    binary[ai, gi, si, ci] = (r <= 1800).astype(float) - (
                        initial[gi, si, ci, 0] <= 1800
                    )
        print("mechanism", city, project, flush=True)
    np.savez_compressed(out / f"{city}_origin_gains.npz", projects=ids, gains=gains, binary=binary)
    o.to_csv(out / f"{city}_origins.csv.gz", index=False)
    # Independently reproduce primary project-cache means from retained origin gains.
    cached = np.load(ROOT / "results" / "paired_scan" / f"{city}_values.npz")["values"]
    w = paired_weights(model)
    for ai, project in enumerate(ids):
        reproduced = np.einsum("gscn,wn->gscw", gains[ai], w)
        assert np.allclose(reproduced, cached[project + 1, :, :, :, 0, 1, :], atol=1e-6), city
    rows = []
    parent_rows = []
    for ai, project in enumerate(ids):
        for gi, geometry in enumerate(GEOMETRIES):
            for aggregate, services in AGGREGATES.items():
                for scope, selected in [
                    ("train", np.arange(9) % 2 == 0),
                    ("holdout", np.arange(9) % 2 == 1),
                    ("all", np.ones(9, bool)),
                ]:
                    delta = gains[ai, gi][services][:, selected, :].mean(axis=(0, 1))
                    for level in ["lsoa", "oa"]:
                        use = o.origin_level.eq(level).values
                        mass = o.no_car_households.values * use
                        total = mass.sum()
                        contribution = mass * delta
                        parents = pd.DataFrame(
                            {
                                "parent": o.LSOA21CD,
                                "contribution": contribution,
                                "mass": mass,
                                "affected": mass * (delta > 1e-7),
                            }
                        )
                        grouped = parents.groupby("parent")[
                            ["contribution", "mass", "affected"]
                        ].sum()
                        total_gain = contribution.sum()
                        affected = mass[delta > 1e-7].sum()
                        max_index = int(np.argmax(contribution))
                        rows.append(
                            {
                                "city": city,
                                "project": project,
                                "geometry": geometry,
                                "aggregate": aggregate,
                                "scope": scope,
                                "origin_level": level,
                                "mean_gain_minutes": total_gain / total,
                                "weighted_gain_household_minutes": total_gain,
                                "affected_no_car_household_weight_union": affected,
                                "cohort_no_car_weight": total,
                                "mean_gain_among_affected_minutes": total_gain / affected
                                if affected
                                else 0.0,
                                "max_origin_contribution_share": contribution.max() / total_gain
                                if total_gain
                                else 0.0,
                                "max_parent_contribution_share": grouped.contribution.max()
                                / total_gain
                                if total_gain
                                else 0.0,
                                "top_origin": o.CODE.iloc[max_index] if total_gain else "",
                                "top_parent": str(grouped.contribution.idxmax())
                                if total_gain
                                else "",
                            }
                        )
                        for parent, row in grouped.loc[grouped.contribution > 1e-7].iterrows():
                            parent_rows.append(
                                {
                                    "city": city,
                                    "project": project,
                                    "geometry": geometry,
                                    "aggregate": aggregate,
                                    "scope": scope,
                                    "origin_level": level,
                                    "parent": parent,
                                    **row.to_dict(),
                                }
                            )
    pd.DataFrame(rows).to_csv(out / f"{city}_concentration.csv", index=False)
    pd.DataFrame(parent_rows).to_csv(out / f"{city}_parent_contributions.csv", index=False)
    primary.to_csv(out / f"{city}_shortlist_roles.csv", index=False)
    (out / f"{city}_audit.json").write_text(
        json.dumps(
            {
                "city": city,
                "projects": ids,
                "cache_means_reproduced": True,
                "interpretation": "Affected weight is a union of aggregate origin representatives over fixed cases and service classes, not unique observed households/trips.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
