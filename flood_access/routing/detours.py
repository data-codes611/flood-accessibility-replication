"""Optimistic immediate bus detours with proportional running-time delay propagation."""

import numpy as np
from numba import njit

from flood_access.routing.graph import shortest, street_csr


@njit(cache=True)
def propagate(arr, dep, group, leg, ratio):
    a, d = arr.copy(), dep.copy()
    delay = 0.0
    for i in range(len(arr)):
        if i == 0 or group[i] != group[i - 1]:
            delay = 0.0
        a[i] += delay
        d[i] += delay
        if i + 1 < len(arr) and group[i + 1] == group[i] and leg[i] >= 0:
            delay += max(0.0, arr[i + 1] - dep[i]) * max(0.0, ratio[leg[i]] - 1.0)
    return a, d


def retime(model, event, closed, leg_failed):
    if "bus_forward" not in model:
        model["bus_forward"] = street_csr(model["net"], "bus")
    pointer, head, cost, edge = model["bus_forward"]
    available = cost.copy()
    available[closed[edge]] = np.inf
    legs = model["legs"]
    ratio = np.ones(len(legs), float)
    residual = np.zeros(len(legs), bool)
    affected = legs.loc[leg_failed]
    for source, frame in affected.groupby("source_node"):
        if source < 0:
            residual[frame.leg_id.values] = True
            continue
        distance, _, _ = shortest(pointer, head, available, int(source))
        for row in frame.itertuples(index=False):
            if row.target_node < 0 or not np.isfinite(distance[row.target_node]):
                residual[row.leg_id] = True
            elif row.path_length_m > 0:
                ratio[row.leg_id] = max(1.0, distance[row.target_node] / row.path_length_m)
    new = event.copy()
    new["arr"], new["dep"] = propagate(
        event["arr"], event["dep"], event["group"], event["leg"], ratio
    )
    delay = new["arr"] - event["arr"]
    return (
        new,
        residual,
        {
            "detoured_legs": int((leg_failed & ~residual).sum()),
            "unroutable_legs": int(residual.sum()),
            "maximum_local_trip_delay_seconds": float(delay.max(initial=0.0)),
            "p95_event_delay_seconds": float(np.quantile(delay, 0.95)),
        },
    )
