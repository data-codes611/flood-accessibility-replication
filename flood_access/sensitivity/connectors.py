"""Separate origin and destination access-link sensitivity without new assets."""

import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from flood_access.inputs.entrances import entrance_representation
from flood_access.inputs.sources import ROOT
from flood_access.planning.cohort import load_paired, paired_weights
from flood_access.planning.projects import SERVICES, projects, solve, window
from flood_access.routing.multimodal import cases, closures


def alternatives(frame, net, k):
    ids = np.unique(np.r_[net["u"][net["walk"]], net["v"][net["walk"]]])
    distance, index = cKDTree(net["xy"][ids]).query(frame[["x", "y"]].values, k=k)
    distance = np.asarray(distance).reshape(len(frame), k)
    index = np.asarray(index).reshape(len(frame), k)
    parent = np.repeat(np.arange(len(frame)), k)
    valid = distance.ravel() <= 200
    result = frame.iloc[parent[valid]].reset_index(drop=True).copy()
    result["walk_node"] = ids[index.ravel()[valid]]
    result["walk_snap_m"] = distance.ravel()[valid]
    assert np.array_equal(np.unique(parent[valid]), np.arange(len(frame)))
    return result, parent[valid], distance[distance <= 200]


def run(city):
    out = ROOT / "results" / "connector_sweep"
    out.mkdir(exist_ok=True)
    model = load_paired(city)
    o = model["origins"].copy()
    f = entrance_representation(model)[0]
    w = paired_weights(model)
    _, groups = projects(model)
    d = pd.read_csv(ROOT / "results" / "paired_summary" / f"{city}_decisions.csv")
    d = d.query(
        "aggregate in ['daily3','all4'] and weight=='no_car_households' and cap_seconds==3600 and budget_m==1000 and cost_convention=='risk_length' and objective in ['LSOA_point','OA_entrance']"
    )
    selected = sorted(set(d.project) - {-1})
    rows = []
    link_rows = []
    # Explicit finite alternatives, optimistic straight connectors; not mapped rights of way.
    for k in [1, 2, 4, 8, 16, 64]:
        for side in ["both"] if k == 1 else ["origin", "facility", "both"]:
            oi = np.arange(len(o))
            model["origins"] = o
            model["facilities"] = f
            for name, frame in [("origin", o), ("facility", f)]:
                if k == 1 or side not in [name, "both"]:
                    continue
                expanded, parent, distance = alternatives(frame, model["net"], k)
                model["origins" if name == "origin" else "facilities"] = expanded
                if name == "origin":
                    oi = parent
                link_rows.append(
                    {
                        "city": city,
                        "side": side,
                        "k": k,
                        "endpoint": name,
                        "links": len(distance),
                        "median_connector_m": np.median(distance),
                        "p95_connector_m": np.quantile(distance, 0.95),
                        "max_connector_m": distance.max(),
                    }
                )
            for ci, case in enumerate(cases(model)[:-1]):
                closed = closures(model, case)
                for si, service in enumerate(SERVICES):

                    def label(mask, service=service, oi=oi):
                        values = solve(model, mask, service)["lc"]
                        combined = np.full(len(o), np.inf)
                        np.minimum.at(combined, oi, values)
                        return combined

                    baseline = label(closed)
                    for project in selected:
                        if closed[groups[project]].any():
                            fixed = closed.copy()
                            fixed[groups[project]] = False
                            protected = label(fixed)
                        else:
                            protected = baseline
                        gain = window(protected, 3600) - window(baseline, 3600)
                        assert gain.min(initial=0) > -1e-6
                        for wi, name in [(0, "LSOA_no_car"), (3, "OA_no_car")]:
                            rows.append(
                                {
                                    "city": city,
                                    "side": side,
                                    "k": k,
                                    "project": project,
                                    "service": service,
                                    "case": case["name"],
                                    "train": case["train"],
                                    "weight": name,
                                    "gain_minutes": w[wi] @ gain,
                                }
                            )
            pd.DataFrame(rows).to_csv(out / f"{city}_access_links.csv", index=False)
            print("access links", city, k, side, flush=True)
    pd.DataFrame(link_rows).to_csv(out / f"{city}_connector_lengths.csv", index=False)
    (out / f"{city}_audit.json").write_text(
        json.dumps(
            {
                "city": city,
                "profiles": 16,
                "projects": selected,
                "interpretation": "Alternative <=200m straight access links to the same representative coordinate. Origin and facility varied separately. These are optimistic geometric assumptions, not verified pedestrian routes.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
