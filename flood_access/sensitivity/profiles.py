"""Fixed selected physical projects under operating, connector and flood assumptions."""

import json
import time

import numpy as np
import pandas as pd
import rasterio

from flood_access import peak_mib
from flood_access.inputs.entrances import entrance_representation
from flood_access.inputs.sources import ROOT
from flood_access.planning.cohort import load_paired, paired_weights
from flood_access.planning.projects import SERVICES, projects, solve, window
from flood_access.routing.multimodal import cases, closures

PROFILES = [
    {"name": "primary"},
    {"name": "connectors_64_optimistic", "route": {"connector_count": 64}},
    {"name": "midday_1230", "deadline": 45000},
    {"name": "evening_1730", "deadline": 63000},
    {"name": "saturday", "route": {"date": "2026-12-19"}},
    {"name": "slow_walk_08", "route": {"walk_speed": 0.8}},
    {"name": "whole_trip_cancellation", "route": {"operations": "trip"}},
    {"name": "bus_detours", "route": {"operations": "detour"}},
    {"name": "depth_02", "closure": {"depth": "02"}},
    {"name": "depth_06", "closure": {"depth": "06"}},
    {"name": "facility_unavailability", "facility_unavailability": True},
    {"name": "boundary_optimistic", "route": {"boundary_upper": True}},
    {"name": "rail_optimistic", "route": {"rail_upper": True}},
    {"name": "cycling_available_union", "route": {"extra_modes": True}, "cycling": True},
]


def run(city):
    started = time.perf_counter()
    out = ROOT / "results" / "robustness"
    out.mkdir(exist_ok=True)
    (out / "profiles.json").write_text(json.dumps(PROFILES, indent=2), encoding="utf-8")
    decisions = pd.read_csv(ROOT / "results" / "paired_summary" / f"{city}_decisions.csv")
    primary = decisions.query(
        "aggregate in ['daily3','all4'] and weight=='no_car_households' and cap_seconds==3600 and budget_m==1000 and cost_convention=='risk_length' and objective in ['LSOA_point','OA_entrance']"
    )
    ids = sorted(set(primary.project) - {-1})
    model = load_paired(city)
    model["facilities"] = entrance_representation(model)[0]
    f = model["facilities"]
    with rasterio.open(model["directory"] / "hazard_03.tif") as grid:
        bands = np.array([v[0] for v in grid.sample(f[["x", "y"]].values)])
    w = paired_weights(model)
    _, groups = projects(model)
    empty = np.zeros(len(model["net"]["u"]), bool)
    rows = []
    negative = 0
    for profile in PROFILES:
        options = profile.get("route", {})
        deadline = profile.get("deadline", 30600)
        for si, service in enumerate(SERVICES):
            free = solve(model, empty, service, deadline, **options)
            free_label = (
                np.minimum(free["lc"], free["cycle"]) if profile.get("cycling") else free["lc"]
            )
            for ci, case in enumerate(cases(model)[:-1]):
                closed = closures(model, case, **profile.get("closure", {}))
                changed = options.copy()
                if profile.get("facility_unavailability"):
                    changed["facility_open"] = ~(
                        (bands >= 2)
                        & (
                            np.linalg.norm(f[["x", "y"]].values - case["centre"], axis=1)
                            <= case["radius"]
                        )
                    )
                base = solve(model, closed, service, deadline, **changed)
                b = np.minimum(base["lc"], base["cycle"]) if profile.get("cycling") else base["lc"]
                for project in ids:
                    if closed[groups[project]].any():
                        fixed = closed.copy()
                        fixed[groups[project]] = False
                        result = solve(model, fixed, service, deadline, **changed)
                        label = (
                            np.minimum(result["lc"], result["cycle"])
                            if profile.get("cycling")
                            else result["lc"]
                        )
                    else:
                        label = b
                    gain = window(label, 3600) - window(b, 3600)
                    negative += int((gain < -1e-6).sum())
                    score = w @ gain
                    headroom = w @ (window(free_label, 3600) - window(b, 3600))
                    binary = w @ ((label <= 1800).astype(float) - (b <= 1800).astype(float))
                    for wi, name in enumerate(
                        [
                            "LSOA_no_car",
                            "LSOA_households",
                            "LSOA_unweighted",
                            "OA_no_car",
                            "OA_households",
                            "OA_unweighted",
                        ]
                    ):
                        rows.append(
                            {
                                "city": city,
                                "profile": profile["name"],
                                "project": project,
                                "service": service,
                                "case": case["name"],
                                "train": case["train"],
                                "weight": name,
                                "gain_minutes": score[wi],
                                "no_flood_headroom_minutes": headroom[wi],
                                "binary_30_gain_share": binary[wi],
                            }
                        )
        pd.DataFrame(rows).to_csv(out / f"{city}_selected_project_profiles.csv", index=False)
        print(
            "robustness",
            city,
            profile["name"],
            "seconds",
            round(time.perf_counter() - started, 1),
            flush=True,
        )
    (out / f"{city}_audit.json").write_text(
        json.dumps(
            {
                "city": city,
                "physical_projects": ids,
                "profiles": len(PROFILES),
                "rows": len(rows),
                "negative_origin_gain_states": negative,
                "runtime_seconds": time.perf_counter() - started,
                "peak_memory_mib": peak_mib(),
                "scope": "Re-evaluation of primary selected projects, not re-optimisation under each profile. Optimistic connections, rail and boundary are bounds on represented routes, not observed travel alternatives.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
