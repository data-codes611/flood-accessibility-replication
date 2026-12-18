import math

import numpy as np

from flood_access import ROOT
from flood_access.evaluation.common import (
    CITY,
    city_data,
    csv,
    save,
    weighted_quantile,
)

SERVICES = {"gp_nhs": "GP", "pharmacy": "Pharmacy", "grocery": "Grocery", "hospital": "Hospital"}


def facilities():
    rows = []
    for city in CITY:
        folder = ROOT / f"data/processed/{city}"
        points = csv(folder / "facilities.csv", dtype={"source_id": str})
        targets = csv(folder / "facilities_entrances.csv", dtype={"source_id": str})
        for kind, label in SERVICES.items():
            p = points.loc[points.kind.eq(kind)]
            t = targets.loc[targets.kind.eq(kind)].copy()
            t["base_id"] = t.source_id.str.split("_entrance_", n=1).str[0]
            assert set(t.base_id) == set(p.source_id), (city, kind)
            mapped = t.source_id.str.contains("_entrance_", regex=False)
            rows.append(
                {
                    "city": city.title(),
                    "service": label,
                    "sites": len(p),
                    "targets": len(t),
                    "mapped_sites": t.loc[mapped, "base_id"].nunique(),
                    "mapped_targets": int(mapped.sum()),
                    "point_nodes": p.walk_node.nunique(),
                    "target_nodes": t.walk_node.nunique(),
                    "point_med": p.walk_snap_m.median(),
                    "point_p90": p.walk_snap_m.quantile(0.9),
                    "target_med": t.walk_snap_m.median(),
                    "target_p90": t.walk_snap_m.quantile(0.9),
                    "car_target_p90": t.car_snap_m.quantile(0.9),
                }
            )
    save(
        "facility_coverage",
        rows,
        [
            "city",
            "service",
            "sites",
            "targets",
            "mapped_sites",
            "mapped_targets",
            "point_nodes",
            "target_nodes",
            "point_med",
            "point_p90",
            "target_med",
            "target_p90",
            "car_target_p90",
        ],
        ["sites", "targets", "mapped_sites", "mapped_targets", "point_nodes", "target_nodes"],
    )


def population():
    rows = []
    for city in CITY:
        o = city_data(city)["origins"]
        mass = o.groupby("origin_level")[["households", "no_car_households"]].sum()
        assert np.allclose(mass.loc["lsoa"], mass.loc["oa"], atol=1e-06)
        for level, label in [("lsoa", "LSOA"), ("oa", "OA")]:
            x = o.loc[o.origin_level.eq(level)]
            w = x.no_car_households.to_numpy()
            rows.append(
                {
                    "city": city.title(),
                    "level": label,
                    "origins": len(x),
                    "households": x.households.sum(),
                    "no_car": w.sum(),
                    "mean": w.mean(),
                    "median": np.median(w),
                    "sd": w.std(ddof=0),
                    "p90": np.quantile(w, 0.9),
                    "p99": np.quantile(w, 0.99),
                    "maximum": w.max(),
                    "equivalent": w.sum() ** 2 / (w * w).sum(),
                    "top_share": w.max() / w.sum() * 100,
                }
            )
    save(
        "paired_population",
        rows,
        [
            "city",
            "level",
            "origins",
            "households",
            "no_car",
            "mean",
            "median",
            "sd",
            "p90",
            "p99",
            "maximum",
            "equivalent",
            "top_share",
        ],
        ["origins", "households", "no_car"],
    )


def connectors():
    rows = []
    for city in CITY:
        o = city_data(city)["origins"]
        for level, label in [("lsoa", "LSOA"), ("oa", "OA")]:
            x = o.loc[o.origin_level.eq(level)]
            w = x.no_car_households.to_numpy()
            positive = w > 0
            for mode in ["walk", "car"]:
                a = x[mode + "_snap_m"].to_numpy()
                assert a[positive].max() <= 200 + 1e-06
                mean = np.average(a, weights=w)
                rows.append(
                    {
                        "city": city.title(),
                        "level": label,
                        "mode": mode.title(),
                        "nodes": x.loc[positive, mode + "_node"].nunique(),
                        "mean": mean,
                        "sd": math.sqrt(np.average((a - mean) ** 2, weights=w)),
                        "p50": weighted_quantile(a, w, 0.5),
                        "p90": weighted_quantile(a, w, 0.9),
                        "p95": weighted_quantile(a, w, 0.95),
                        "p99": weighted_quantile(a, w, 0.99),
                        "maximum": a[positive].max(),
                        "over50": w[a > 50].sum() / w.sum() * 100,
                        "over100": w[a > 100].sum() / w.sum() * 100,
                    }
                )
    save(
        "origin_connectors",
        rows,
        [
            "city",
            "level",
            "mode",
            "nodes",
            "mean",
            "sd",
            "p50",
            "p90",
            "p95",
            "p99",
            "maximum",
            "over50",
        ],
        ["nodes"],
    )
