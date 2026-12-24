"""Fixed-deadline departure windows and a complete local-project universe."""

import numpy as np
import pandas as pd

from flood_access.routing.services import cases, closures
from flood_access.routing.multimodal import route

SERVICES = ["gp_nhs", "pharmacy", "grocery", "hospital"]
GEOMETRIES = ["point", "entrance"]
DEADLINE = 8.5 * 3600
BUDGET = 1000
HORIZON = 90 * 60
CAPS = [2700, 3600, 5400]


def window(lead, cap):
    return np.maximum(0.0, cap - np.minimum(lead, cap)) / 60


def solve(model, closed, service, deadline=DEADLINE, **options):
    return route(
        model, closed, departure=deadline - HORIZON, budget=HORIZON, service=service, **options
    )


def projects(model, size=500):
    net = model["net"]
    risk = closures(model, cases(model)[-1])
    ids = np.flatnonzero(risk)
    all_cell, all_inverse = np.unique(
        np.floor(model["midpoint"] / size).astype(np.int32), axis=0, return_inverse=True
    )
    all_length = np.bincount(all_inverse, weights=net["length"])
    full_cost = {tuple(key): float(value) for key, value in zip(all_cell, all_length)}
    xy = model["midpoint"][ids]
    cell = np.floor(xy / size).astype(np.int32)
    keys, inverse = np.unique(cell, axis=0, return_inverse=True)
    groups = []
    records = []
    for i, key in enumerate(keys):
        centre = (key + 0.5) * size
        if np.max(abs(centre - model["centre"])) > 5000:
            continue
        edges = ids[inverse == i]
        cost = float(net["length"][edges].sum())
        assert cost > 0
        groups.append(edges)
        records.append(
            {
                "project": len(records),
                "grid_x": int(key[0]),
                "grid_y": int(key[1]),
                "x": centre[0],
                "y": centre[1],
                "size_m": size,
                "protected_length_m": cost,
                "physical_segments": len(edges),
                "full_cell_street_length_m": full_cost[tuple(key)],
                "walk_only_length_m": float(
                    net["length"][edges][net["walk"][edges] & ~net["car"][edges]].sum()
                ),
                "car_length_m": float(net["length"][edges][net["car"][edges]].sum()),
                "exposed_length_m": float(model["exposure"][edges, 1, 1].sum()),
            }
        )
    table = pd.DataFrame(records)
    all_edges = np.concatenate(groups)
    assert len(np.unique(all_edges)) == len(
        all_edges
    ), "Nonoverlapping project cells must partition physical assets"
    return table, groups
