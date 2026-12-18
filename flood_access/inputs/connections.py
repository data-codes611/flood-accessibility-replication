"""Attach public locations and reconstruct/audit bus footprints on shared streets."""

import gc
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from flood_access.inputs.sources import RAW, ROOT, TO_BNG
from flood_access.routing.graph import shortest, street_csr


def snap(frame, net, mode):
    valid = np.flatnonzero(net[mode])
    nodes = np.unique(np.r_[net["u"][valid], net["v"][valid]])
    tree = cKDTree(net["xy"][nodes])
    # shortcut: densified node snapping approximates entrances; use explicit
    # entrance/edge splitting if snap sensitivity changes the substantive result.
    distance, index = tree.query(frame[["x", "y"]].values)
    frame[mode + "_node"], frame[mode + "_snap_m"] = nodes[index], distance
    return frame


def path_from(previous, arc, edge, source, target):
    path = []
    current = target
    while current != source:
        if previous[current] < 0:
            return np.empty(0, np.int32)
        path.append(edge[arc[current]])
        current = previous[current]
        if len(path) > len(previous):
            raise ValueError("Predecessor cycle")
    return np.asarray(path[::-1], np.int32)


def build(city):
    dest = ROOT / "data" / "processed" / city
    if (dest / "bus_audit.json").exists():
        print("cached bus preparation", city, flush=True)
        return
    assert (dest / "street_audit.json").exists(), "Complete and audit street preprocessing first"
    net = dict(np.load(dest / "streets.npz"))
    cx, cy = json.loads((dest / "subset_audit.json").read_text(encoding="utf-8"))["centre_bng"]
    origins = pd.read_csv(dest / "origins.csv")
    stops = pd.read_csv(dest / "stops.csv", dtype={"stop_id": str})
    for mode in ["walk", "car", "cycle"]:
        snap(origins, net, mode)
    for mode in ["walk", "bus"]:
        snap(stops, net, mode)
    origins.to_csv(dest / "origins_attached.csv", index=False)
    stops.to_csv(dest / "stops_attached.csv", index=False)
    nhs = pd.DataFrame(json.loads((RAW / "nhs_regional_geocoded.json").read_text(encoding="utf-8")))
    x, y = TO_BNG.transform(nhs.longitude.values, nhs.latitude.values)
    nhs["x"], nhs["y"] = x, y
    nhs = nhs.loc[((nhs.x - cx).abs() <= 8000) & ((nhs.y - cy).abs() <= 8000)].copy()
    nhs = nhs.drop_duplicates(["x", "y"])
    nhs = nhs.rename(columns={"Name": "name", "OrgId": "source_id"})
    nhs["kind"] = "gp_nhs"
    osm = pd.read_csv(dest / "osm_facilities.csv")
    osm["kind"] = osm.kind.replace({"doctors": "gp_osm"})
    osm = osm.rename(columns={"osm_id": "source_id"})
    facilities = pd.concat(
        [
            nhs[["source_id", "name", "x", "y", "kind"]],
            osm.loc[
                osm.kind.isin(["gp_osm", "hospital", "pharmacy"]),
                ["source_id", "name", "x", "y", "kind"],
            ],
        ],
        ignore_index=True,
    )
    assert (facilities.kind == "gp_nhs").sum() >= 3, "Review official GP source coverage"
    facilities = facilities.drop_duplicates(["x", "y", "kind"]).reset_index(drop=True)
    for mode in ["walk", "car", "cycle"]:
        snap(facilities, net, mode)
    facilities.to_csv(dest / "facilities.csv", index=False)
    times = pd.read_csv(dest / "stop_times.csv.gz", dtype={"trip_id": str, "stop_id": str})
    trips = pd.read_csv(dest / "trips.csv.gz", dtype=str, keep_default_na=False)
    times["next_stop"] = times.stop_id.shift(-1)
    not_last = times.trip_id.eq(times.trip_id.shift(-1))
    pairs = times.loc[not_last, ["stop_id", "next_stop"]].drop_duplicates().reset_index(drop=True)
    pairs["leg_id"] = np.arange(len(pairs), dtype=np.int32)
    mapping = dict(zip(zip(pairs.stop_id, pairs.next_stop), pairs.leg_id))
    times["leg_id"] = [mapping.get((a, b), -1) for a, b in zip(times.stop_id, times.next_stop)]
    times.loc[~not_last, "leg_id"] = -1
    stop_lookup = stops.set_index("stop_id")
    nodes = stop_lookup.bus_node.to_dict()
    stop_xy = stop_lookup[["x", "y"]].T.to_dict("list")
    pairs["source_node"] = pairs.stop_id.map(nodes).astype(np.int32)
    pairs["target_node"] = pairs.next_stop.map(nodes).astype(np.int32)
    pair_shape = {}
    shape_by_trip = trips.set_index("trip_id").shape_id.to_dict()
    for row in times.loc[not_last, ["trip_id", "leg_id"]].itertuples(index=False):
        shape = shape_by_trip[row.trip_id]
        if shape and row.leg_id not in pair_shape:
            pair_shape[row.leg_id] = shape
    shapes = pd.read_csv(dest / "shapes.csv.gz", dtype={"shape_id": str})
    if len(shapes):
        xx, yy = TO_BNG.transform(shapes.shape_pt_lon.values, shapes.shape_pt_lat.values)
        shapes["x"], shapes["y"] = xx, yy
    reference = {}
    for sid, group in shapes.groupby("shape_id", sort=False):
        group = group.sort_values("shape_pt_sequence")
        xy = group[["x", "y"]].values
        reference[sid] = (xy, cKDTree(xy))
    del shapes
    bus = street_csr(net, "bus")
    midpoint = (net["xy"][net["u"]] + net["xy"][net["v"]]) / 2
    physical_paths = [None] * len(pairs)
    audit_rows = []
    start_time = time.perf_counter()
    for source, group in pairs.groupby("source_node", sort=False):
        targets = group.target_node.values
        maximum = np.linalg.norm(net["xy"][targets] - net["xy"][source], axis=1).max()
        _distance, previous, arc = shortest(*bus[:3], int(source), max(1500.0, maximum * 3 + 500))
        for row in group.itertuples(index=False):
            path = path_from(previous, arc, bus[3], int(source), row.target_node)
            p95, ratio, endpoint_error = np.nan, np.nan, np.nan
            changed = False
            shape = pair_shape.get(row.leg_id)
            if shape in reference:
                points, tree = reference[shape]
                d, ix = tree.query(np.asarray([stop_xy[row.stop_id], stop_xy[row.next_stop]]))
                endpoint_error = float(max(d))
                first, last = int(ix[0]), int(ix[1])
                if first < last and endpoint_error <= 100:
                    segment = points[first : last + 1]
                    reference_length = np.linalg.norm(np.diff(segment, axis=0), axis=1).sum()
                    segment_tree = cKDTree(segment)
                    if len(path):
                        p95 = float(np.quantile(segment_tree.query(midpoint[path])[0], 0.95))
                        ratio = float(net["length"][path].sum() / max(reference_length, 1))
                    if not len(path) or p95 > 50 or ratio < 0.65 or ratio > 1.8:
                        # Geometry-only repair: no flood outcome or accessibility gain is used.
                        offset = segment_tree.query(midpoint[bus[3]])[0]
                        guided = bus[2] * (1 + (offset / 40.0) ** 2)
                        _, gp, ga = shortest(bus[0], bus[1], guided, int(source), np.inf)
                        candidate = path_from(gp, ga, bus[3], int(source), row.target_node)
                        if len(candidate):
                            candidate_p95 = float(
                                np.quantile(segment_tree.query(midpoint[candidate])[0], 0.95)
                            )
                            candidate_ratio = float(
                                net["length"][candidate].sum() / max(reference_length, 1)
                            )
                            if (
                                not len(path)
                                or candidate_p95 < p95
                                or abs(candidate_ratio - 1) < abs(ratio - 1)
                            ):
                                path, p95, ratio = candidate, candidate_p95, candidate_ratio
                                changed = True
            physical_paths[row.leg_id] = path
            audit_rows.append(
                {
                    "leg_id": row.leg_id,
                    "path_segments": len(path),
                    "path_length_m": float(net["length"][path].sum()),
                    "straight_m": float(
                        np.linalg.norm(np.array(stop_xy[row.stop_id]) - stop_xy[row.next_stop])
                    ),
                    "has_reference_shape": shape is not None,
                    "shape_endpoint_error_m": endpoint_error,
                    "shape_distance_p95_m": p95,
                    "length_ratio_to_shape": ratio,
                    "geometry_guided_repair": changed,
                    "unknown_path": bool(not len(path) and row.source_node != row.target_node),
                }
            )
        if len(audit_rows) % 500 < len(group):
            print("bus footprints", city, len(audit_rows), "of", len(pairs), flush=True)
    pointer = np.r_[0, np.cumsum([len(p) for p in physical_paths])].astype(np.int64)
    edges = np.concatenate(physical_paths).astype(np.int32)
    np.savez_compressed(dest / "bus_footprints.npz", pointer=pointer, edge=edges)
    pair_audit = pd.DataFrame(audit_rows).sort_values("leg_id")
    pairs = pairs.merge(pair_audit, on="leg_id", validate="one_to_one")
    pairs.to_csv(dest / "bus_legs.csv.gz", index=False)
    times.to_csv(dest / "events_with_legs.csv.gz", index=False)
    primary = origins.loc[origins.primary]
    audit = {
        "city": city,
        "reconstruction_seconds": time.perf_counter() - start_time,
        "origin_walk_snap_m_quantiles": primary.walk_snap_m.quantile([0.5, 0.9, 0.99, 1]).to_dict(),
        "origin_households_walk_snap_gt200m": int(
            primary.loc[primary.walk_snap_m > 200, "households"].sum()
        ),
        "stop_walk_snap_gt150m": int((stops.walk_snap_m > 150).sum()),
        "facilities_by_kind": facilities.kind.value_counts().to_dict(),
        "legs": len(pairs),
        "unknown_road_paths": int(pair_audit.unknown_path.sum()),
        "geometry_guided_repairs": int(pair_audit.geometry_guided_repair.sum()),
        "shape_p95_m_quantiles": pair_audit.shape_distance_p95_m.quantile(
            [0.5, 0.9, 0.99]
        ).to_dict(),
        "reference_shape_coverage": float(pair_audit.has_reference_shape.mean()),
        "limitations": [
            "Shortest/guided road reconstruction where actual bus shapes are missing.",
            "GP locations use public postcode centroids, not observed entrances.",
            "Unknown bus footprints are assumed unaffected in the optimistic primary case.",
            "Node snapping and mode defaults are model assumptions, not field validation.",
        ],
    }
    (dest / "bus_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit), flush=True)
    gc.collect()
