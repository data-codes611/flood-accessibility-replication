"""Fixed-data planning model. Outputs are conditional accessibility, not observed trips."""

import numpy as np
import pandas as pd


from flood_access.inputs.sources import CITIES, TO_BNG
from flood_access.routing.graph import (
    event_incoming,
    street_csr,
)


def load_city(city, directory):
    assert (directory / "bus_audit.json").exists(), "Complete footprint audit first"
    net = dict(np.load(directory / "streets.npz"))
    n = len(net["xy"])
    facilities = pd.read_csv(directory / "facilities.csv")
    stops = pd.read_csv(directory / "stops_attached.csv", dtype={"stop_id": str}).set_index(
        "stop_id"
    )
    events = pd.read_csv(
        directory / "events_with_legs.csv.gz",
        dtype={"trip_id": str, "stop_id": str, "pickup_type": str, "drop_off_type": str},
        keep_default_na=False,
    )
    trips = pd.read_csv(directory / "trips.csv.gz", dtype=str, keep_default_na=False).set_index(
        "trip_id"
    )
    footprints = dict(np.load(directory / "bus_footprints.npz"))
    date = "2026-12-15"
    selected = set(trips.index[trips[date] == "True"])
    frame = events.loc[events.trip_id.isin(selected)].reset_index(drop=True)
    stop = stops.loc[frame.stop_id]
    nodes = stop.walk_node.values.astype(np.int32)
    change = np.r_[True, frame.trip_id.values[1:] != frame.trip_id.values[:-1]]
    starts = np.flatnonzero(change).astype(np.int32)
    first = np.maximum.accumulate(np.where(change, np.arange(len(frame)), 0)).astype(np.int32)
    group = np.cumsum(change).astype(np.int32) - 1
    valid = stop.walk_snap_m.values <= 150
    event = {
        "node": nodes,
        "arr": frame.arr.values.astype(float),
        "dep": frame.dep.values.astype(float),
        "offset_m": stop.walk_snap_m.values,
        "pickup": frame.pickup_type.isin(["", "0"]).values & valid,
        "dropoff": frame.drop_off_type.isin(["", "0"]).values & valid,
        "first": first,
        "group": group,
        "starts": starts,
        "leg": frame.leg_id.values.astype(np.int32),
        "incoming": event_incoming(n, nodes),
    }
    centre = np.array(TO_BNG.transform(CITIES[city][1], CITIES[city][0]))
    return {
        "city": city,
        "directory": directory,
        "net": net,
        "n": n,
        "facilities": facilities,
        "event": event,
        "footprints": footprints,
        "exposure": np.load(directory / "exposure.npz")["length_by_depth_band"],
        "midpoint": (net["xy"][net["u"]] + net["xy"][net["v"]]) / 2,
        "centre": centre,
        "walk": street_csr(net, "walk", reverse=True),
        "car": street_csr(net, "car", reverse=True),
    }


def cases(model):
    result = []
    for ix, dx in enumerate([-2500, 0, 2500]):
        for iy, dy in enumerate([-2500, 0, 2500]):
            result.append(
                {
                    "name": f"patch_{ix}_{iy}",
                    "centre": model["centre"] + [dx, dy],
                    "radius": 2500.0,
                    "train": (ix + iy) % 2 == 0,
                }
            )
    result.append({"name": "global_envelope", "centre": None, "radius": None, "train": False})
    return result


def closures(model, case, depth="03", band=2, min_exposure=4.0, bridge_immunity=True, protect=()):
    index = ["02", "03", "06"].index(depth)
    exposed = model["exposure"][:, index, band - 1]
    closed = exposed >= min_exposure if min_exposure > 0 else exposed > 0
    if bridge_immunity:
        closed &= ~model["net"]["elevated"]
    if case["centre"] is not None:
        closed &= np.linalg.norm(model["midpoint"] - case["centre"], axis=1) <= case["radius"]
    if len(protect):
        closed &= ~np.isin(model["net"]["asset"], protect)
    return closed


def failed_bus_segments(model, event, closed):
    footprint = model["footprints"]
    prefix = np.r_[0, np.cumsum(closed[footprint["edge"]], dtype=np.int32)]
    leg_failed = prefix[footprint["pointer"][1:]] > prefix[footprint["pointer"][:-1]]
    segment_failed = np.zeros(len(event["node"]), np.bool_)
    valid = event["leg"] >= 0
    segment_failed[valid] = leg_failed[event["leg"][valid]]
    return segment_failed
