"""Same-population 2x2 origin/facility representation comparison of physical projects."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from flood_access import RAW, peak_mib
from flood_access.inputs.entrances import entrance_representation
from flood_access.inputs.sources import ROOT
from flood_access.planning.cohort import load_paired, paired_weights
from flood_access.planning.projects import (
    CAPS,
    GEOMETRIES,
    SERVICES,
    projects,
    solve,
    window,
)
from flood_access.routing.multimodal import cases, closures


def run(city):
    out = ROOT / "results" / "paired_scan"
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = load_paired(city)
    d = model["directory"]
    digest = hashlib.sha256()
    files = sorted(Path(__file__).resolve().parents[1].rglob("*.py"))
    files += [
        d / name
        for name in [
            "streets.npz",
            "exposure.npz",
            "assets.csv.gz",
            "facilities.csv",
            "oa_origins.csv",
            "paired_lsoa_origins.csv",
            "events_with_legs.csv.gz",
            "trips.csv.gz",
            "stops_attached.csv",
            "bus_legs.csv.gz",
            "bus_footprints.npz",
        ]
    ]
    files += [
        RAW / f"{city}_facility_geometry.json",
        RAW / f"{city}_entrance_nodes.json",
        RAW / "rail_stations.csv",
    ]
    for path in files:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
    sig = digest.hexdigest()
    cache = out / f"{city}_values.npz"
    if cache.exists():
        with np.load(cache) as old:
            assert str(old["signature"]) == sig, (
                "Code or inputs changed. Move the previous results aside before restarting."
            )
    point = model["facilities"].copy()
    entrance, _audit = entrance_representation(model)
    targets = {"point": point, "entrance": entrance}
    table, groups = projects(model)
    table.to_csv(out / f"{city}_universe.csv", index=False)
    model["origins"].to_csv(out / f"{city}_paired_origins.csv.gz", index=False)
    w = paired_weights(model)
    n = len(model["origins"])
    empty = np.zeros(len(model["net"]["u"]), bool)
    closed_masks = [closures(model, c) for c in cases(model)[:-1]]
    free = np.full((2, 4, 2, n), np.inf)
    initial = np.full((2, 4, 9, 2, n), np.inf)
    for gi, geometry in enumerate(GEOMETRIES):
        model["facilities"] = targets[geometry]
        for si, service in enumerate(SERVICES):
            b = solve(model, empty, service)
            free[gi, si] = [b["lc"], b["car"]]
            for ci, closed in enumerate(closed_masks):
                r = solve(model, closed, service)
                initial[gi, si, ci] = [r["lc"], r["car"]]
    np.savez_compressed(out / f"{city}_baselines.npz", free=free, initial=initial)
    values = np.full((len(table) + 1, 2, 4, 9, 2, 3, 6), np.nan)
    values[0] = 0.0
    done = np.zeros(len(table) + 1, bool)
    done[0] = True
    if cache.exists():
        with np.load(cache) as old:
            values[:] = old["values"]
            done[:] = old["done"]
    calls = 80
    for pi, row in table.iterrows():
        index = pi + 1
        if done[index] or row.protected_length_m > 2000 + 1e-7:
            continue
        edges = groups[pi]
        values[index] = 0.0
        for gi, geometry in enumerate(GEOMETRIES):
            model["facilities"] = targets[geometry]
            for ci, closed in enumerate(closed_masks):
                if not closed[edges].any():
                    continue
                protected = closed.copy()
                protected[edges] = False
                for si, service in enumerate(SERVICES):
                    result = solve(model, protected, service)
                    calls += 1
                    for bi, cap in enumerate(CAPS):
                        for mi, key in enumerate(["lc", "car"]):
                            delta = window(result[key], cap) - window(initial[gi, si, ci, mi], cap)
                            upper = window(free[gi, si, mi], cap) - window(
                                initial[gi, si, ci, mi], cap
                            )
                            assert delta.min(initial=0) > -1e-7 and np.all(delta <= upper + 1e-6), (
                                city,
                                pi,
                                "paired restoration bounds",
                            )
                            values[index, gi, si, ci, mi, bi] = w @ np.maximum(delta, 0)
        done[index] = True
        if pi % 20 == 0:
            temporary = cache.with_suffix(".part.npz")
            np.savez_compressed(temporary, values=values, done=done, signature=sig)
            temporary.replace(cache)
            print(
                "paired full universe",
                city,
                pi,
                "/",
                len(table),
                "calls",
                calls,
                "seconds",
                round(time.perf_counter() - started, 1),
                flush=True,
            )
    np.savez_compressed(cache, values=values, done=done, signature=sig)
    assert done[1:][table.protected_length_m.values <= 2000 + 1e-7].all()
    report = {
        "city": city,
        "paired_lsoas": int((model["origins"].origin_level == "lsoa").sum()),
        "paired_oa_points": int((model["origins"].origin_level == "oa").sum()),
        "no_car_weight_same_population": float(
            (model["origins"].loc[model["origins"].origin_level == "oa", "no_car_households"]).sum()
        ),
        "projects": len(table),
        "evaluated": int(done.sum() - 1),
        "calls": calls,
        "runtime_seconds": time.perf_counter() - started,
        "peak_memory_mib": peak_mib(),
        "signature": sig,
        "interpretation": "Same parent household mass, fixed physical actions; OA remains aggregate population representation.",
    }
    (out / f"{city}_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)
