"""Same-population 2x2 origin/facility representation comparison of physical projects."""

import hashlib
import time
from pathlib import Path

import numpy as np

from flood_access.inputs.timetables import inputs
from flood_access.inputs.entrances import entrance_representation

from flood_access.planning.cohort import load_paired, paired_weights
from flood_access.planning.projects import (
    BUDGET,
    CAPS,
    GEOMETRIES,
    SERVICES,
    projects,
    solve,
    window,
)
from flood_access.routing.services import cases, closures


def run(city, source, out):
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = load_paired(city, source / "processed" / city)
    digest = hashlib.sha256()
    package = Path(__file__).resolve().parents[1]
    files = sorted(
        p
        for name in ("planning", "inputs", "routing")
        for p in (package / name).glob("*.py")
        if p.name not in {"selection.py", "equity.py", "neighbourhoods.py", "roads.py"}
    )
    files.extend(source / p for p in inputs(city))
    for path in files:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1048576), b""):
                digest.update(block)
    sig = digest.hexdigest()
    cache = out / f"{city}_values.npz"
    if cache.exists():
        with np.load(cache) as old:
            assert (
                str(old["signature"]) == sig
            ), "Code or inputs changed. Move the previous results aside before restarting."
    point = model["facilities"].copy()
    entrance, _ = entrance_representation(model, source / "raw")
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
    values = np.full((len(table) + 1, 2, 4, 9, 2, 3, 2), np.nan)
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
        if done[index] or row.protected_length_m > BUDGET + 1e-7:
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
    assert done[1:][table.protected_length_m.values <= BUDGET + 1e-7].all()
