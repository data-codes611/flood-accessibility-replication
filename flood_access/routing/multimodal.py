"""Fixed-data planning model. Outputs are conditional accessibility, not observed trips."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from flood_access.inputs.sources import CITIES, RAW, ROOT, TO_BNG
from flood_access.routing.graph import (
    csr,
    event_incoming,
    latest,
    no_events,
    street_csr,
)


def load_city(city):
    directory = ROOT / "data" / "processed" / city
    assert (directory / "bus_audit.json").exists(), "Complete footprint audit first"
    net = dict(np.load(directory / "streets.npz"))
    n = len(net["xy"])
    origins = pd.read_csv(directory / "origins_attached.csv")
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
    legs = pd.read_csv(directory / "bus_legs.csv.gz")
    footprints = dict(np.load(directory / "bus_footprints.npz"))
    event_sets = {}
    for date in ["2026-12-15", "2026-12-19"]:
        selected = set(trips.index[trips[date] == "True"])
        frame = events.loc[events.trip_id.isin(selected)].reset_index(drop=True)
        stop = stops.loc[frame.stop_id]
        nodes = stop.walk_node.values.astype(np.int32)
        change = np.r_[True, frame.trip_id.values[1:] != frame.trip_id.values[:-1]]
        starts = np.flatnonzero(change).astype(np.int32)
        first = np.maximum.accumulate(np.where(change, np.arange(len(frame)), 0)).astype(np.int32)
        group = np.cumsum(change).astype(np.int32) - 1
        valid = stop.walk_snap_m.values <= 150
        event_sets[date] = {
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
    assets = pd.read_csv(directory / "assets.csv.gz")
    stairs = assets.highway.eq("steps").values[net["asset"]]
    centre = np.array(TO_BNG.transform(CITIES[city][1], CITIES[city][0]))
    rail = pd.read_csv(RAW / "rail_stations.csv")
    rail = rail.loc[rail.StopType.isin(["RLY", "RSE"]) & rail.Status.eq("active")].copy()
    rail["x"], rail["y"] = rail.Easting, rail.Northing
    rail = rail.loc[((rail.x - centre[0]).abs() <= 8000) & ((rail.y - centre[1]).abs() <= 8000)]
    ids = np.unique(np.r_[net["u"][net["walk"]], net["v"][net["walk"]]])
    distances, indices = cKDTree(net["xy"][ids]).query(rail[["x", "y"]].values)
    rail["walk_node"], rail["snap_m"] = ids[indices], distances
    rail.to_csv(directory / "rail_stations.csv", index=False)
    return {
        "city": city,
        "directory": directory,
        "net": net,
        "n": n,
        "origins": origins,
        "facilities": facilities,
        "events": event_sets,
        "footprints": footprints,
        "legs": legs,
        "exposure": np.load(directory / "exposure.npz")["length_by_depth_band"],
        "midpoint": (net["xy"][net["u"]] + net["xy"][net["v"]]) / 2,
        "assets": assets,
        "stairs": stairs,
        "centre": centre,
        "rail_nodes": rail.loc[rail.snap_m <= 200, "walk_node"].values.astype(np.int32),
        "walk": street_csr(net, "walk", reverse=True),
        "car": street_csr(net, "car", reverse=True),
        "cycle": street_csr(net, "cycle", reverse=True),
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


def failed_bus_segments(model, event, closed, operations, extra_leg_failed=None):
    footprint = model["footprints"]
    prefix = np.r_[0, np.cumsum(closed[footprint["edge"]], dtype=np.int32)]
    leg_failed = prefix[footprint["pointer"][1:]] > prefix[footprint["pointer"][:-1]]
    if extra_leg_failed is not None:
        leg_failed |= extra_leg_failed
    segment_failed = np.zeros(len(event["node"]), np.bool_)
    valid = event["leg"] >= 0
    segment_failed[valid] = leg_failed[event["leg"][valid]]
    if operations == "trip":
        trip_failed = np.maximum.reduceat(segment_failed, event["starts"])
        segment_failed = trip_failed[event["group"]]
    elif operations != "segment":
        raise ValueError(f"Unsupported operations: {operations}")
    return segment_failed, leg_failed


def walking_csr(model, walk_speed, rail_upper):
    base = model["walk"]
    if not rail_upper or not len(model["rail_nodes"]):
        return (base[0], base[1], base[2] * 1.3 / walk_speed, base[3]), model["n"]
    # An explicitly optimistic rail bound: zero-time fully connected stations.
    stations = model["rail_nodes"]
    hub = model["n"]
    rows = np.repeat(np.arange(hub, dtype=np.int32), np.diff(base[0]))
    tail = np.r_[rows, stations, np.full(len(stations), hub, np.int32)]
    head = np.r_[base[1], np.full(len(stations), hub, np.int32), stations]
    cost = np.r_[base[2] * 1.3 / walk_speed, np.zeros(2 * len(stations))]
    edge = np.r_[base[3], np.full(2 * len(stations), len(model["net"]["u"]), np.int32)]
    return csr(hub + 1, tail, head, cost, edge), hub + 1


def route(
    model,
    closed,
    *,
    date="2026-12-15",
    departure=8 * 3600,
    budget=30 * 60,
    service="gp_nhs",
    operations="segment",
    walk_speed=1.3,
    car_factor=0.6,
    parking=120.0,
    boarding=60.0,
    stairs=True,
    extra_modes=False,
    rail_upper=False,
    facility_snap_limit=200.0,
    facility_open=None,
    extra_leg_failed=None,
    boundary_upper=False,
    connector_count=1,
):
    """Binary reachability by departure+budget. lc is required deadline lead time.

    Its threshold <=budget is exact for fixed-departure accessibility. The lc
    value itself is not a fixed-departure earliest-arrival journey duration.
    Car is static, so its lead time also equals its shortest journey duration.
    """
    assert len(closed) == len(model["net"]["u"]) and walk_speed > 0 and car_factor > 0
    facilities = model["facilities"].loc[model["facilities"].kind == service]
    assert len(facilities), f"No target facilities: {model['city']}/{service}"
    if facility_open is not None:
        facilities = facilities.loc[facility_open[facilities.index]]
    origins = model["origins"]
    deadline = departure + budget
    walking, n = walking_csr(model, walk_speed, rail_upper)
    walk_failed = closed | (model["stairs"] if not stairs else False)
    if n > model["n"]:
        walk_failed = np.r_[walk_failed, False]
    valid = facilities.walk_snap_m <= facility_snap_limit
    destination = facilities.loc[valid, "walk_node"].values.astype(np.int32)
    offsets = facilities.loc[valid, "walk_snap_m"].values / walk_speed
    origin_nodes = origins.walk_node.values[:, None]
    origin_offsets = origins.walk_snap_m.values[:, None] / walk_speed
    if connector_count > 1:
        if "connector_trees" not in model:
            model["connector_trees"] = {}
            for mode in ["walk", "car"]:
                ids = np.unique(
                    np.r_[
                        model["net"]["u"][model["net"][mode]], model["net"]["v"][model["net"][mode]]
                    ]
                )
                model["connector_trees"][mode] = (ids, cKDTree(model["net"]["xy"][ids]))
        ids, tree = model["connector_trees"]["walk"]
        fd, fi = tree.query(facilities[["x", "y"]].values, k=connector_count)
        mask = fd <= facility_snap_limit
        destination, offsets = ids[fi[mask]], fd[mask] / walk_speed
        od, oi = tree.query(origins[["x", "y"]].values, k=connector_count)
        origin_nodes = ids[oi]
        origin_offsets = np.where(od <= 200, od / walk_speed, np.inf)
    if boundary_upper:
        border = np.max(abs(model["net"]["xy"] - model["centre"]), axis=1) >= 7800
        ids = np.unique(
            np.r_[model["net"]["u"][model["net"]["walk"]], model["net"]["v"][model["net"]["walk"]]]
        )
        destination = np.r_[destination, ids[border[ids]]]
        offsets = np.r_[offsets, np.zeros(border[ids].sum())]
    event = model["events"][date]
    incoming = event["incoming"] if n == model["n"] else event_incoming(n, event["node"])
    detour_audit = {}
    broken, leg_failed = failed_bus_segments(
        model, event, closed, "segment" if operations == "detour" else operations, extra_leg_failed
    )
    if operations == "detour":
        from flood_access.routing.detours import retime

        event, leg_failed, detour_audit = retime(model, event, closed, leg_failed)
        valid_leg = event["leg"] >= 0
        broken = np.zeros(len(event["node"]), bool)
        broken[valid_leg] = leg_failed[event["leg"][valid_leg]]
        broken = np.maximum.reduceat(broken, event["starts"])[event["group"]]
    label = latest(
        *walking,
        walk_failed,
        destination,
        offsets,
        float(deadline),
        *incoming,
        event["node"],
        event["arr"],
        event["dep"],
        event["offset_m"] / walk_speed,
        event["pickup"],
        event["dropoff"],
        event["first"],
        broken,
        float(boarding),
        float(departure),
    )
    car = model["car"]
    valid = facilities.car_snap_m <= facility_snap_limit
    car_destination = facilities.loc[valid, "car_node"].values.astype(np.int32)
    car_offsets = facilities.loc[valid, "car_snap_m"].values / walk_speed + parking
    car_origin_nodes = origins.car_node.values[:, None]
    car_origin_offsets = origins.car_snap_m.values[:, None] / walk_speed
    if connector_count > 1:
        ids, tree = model["connector_trees"]["car"]
        fd, fi = tree.query(facilities[["x", "y"]].values, k=connector_count)
        mask = fd <= facility_snap_limit
        car_destination, car_offsets = ids[fi[mask]], fd[mask] / walk_speed + parking
        od, oi = tree.query(origins[["x", "y"]].values, k=connector_count)
        car_origin_nodes = ids[oi]
        car_origin_offsets = np.where(od <= 200, od / walk_speed, np.inf)
    if boundary_upper:
        ids = np.unique(
            np.r_[model["net"]["u"][model["net"]["car"]], model["net"]["v"][model["net"]["car"]]]
        )
        car_destination = np.r_[car_destination, ids[border[ids]]]
        car_offsets = np.r_[car_offsets, np.zeros(border[ids].sum())]
    car_label = latest(
        car[0],
        car[1],
        car[2] * 0.6 / car_factor,
        car[3],
        closed,
        car_destination,
        car_offsets,
        float(deadline),
        *no_events(model["n"]),
        0.0,
        float(departure),
    )
    time_l = np.min(deadline - label[origin_nodes] + origin_offsets, axis=1)
    time_c = np.min(deadline - car_label[car_origin_nodes] + car_origin_offsets, axis=1)
    result = {
        "lc": time_l,
        "car": time_c,
        "bus_legs_failed": int(leg_failed.sum()),
        "bus_trips_failed": int(np.maximum.reduceat(broken, event["starts"]).sum()),
        **detour_audit,
    }
    if extra_modes:
        pure = latest(
            *walking,
            walk_failed,
            destination,
            offsets,
            float(deadline),
            *no_events(n),
            0.0,
            float(departure),
        )
        result["walk"] = np.min(deadline - pure[origin_nodes] + origin_offsets, axis=1)
        cycle = model["cycle"]
        wrows = np.repeat(np.arange(model["n"], dtype=np.int32), np.diff(model["walk"][0]))
        crows = np.repeat(np.arange(model["n"], dtype=np.int32), np.diff(cycle[0]))
        combined = csr(
            model["n"],
            np.r_[wrows, crows],
            np.r_[model["walk"][1], cycle[1]],
            np.r_[model["walk"][2] * 1.3 / walk_speed, cycle[2]],
            np.r_[model["walk"][3], cycle[3]],
        )
        bike_label = latest(
            *combined,
            walk_failed[: len(closed)],
            destination,
            offsets,
            float(deadline),
            *no_events(model["n"]),
            0.0,
            float(departure),
        )
        result["cycle"] = np.min(deadline - bike_label[origin_nodes] + origin_offsets, axis=1)
    return result
