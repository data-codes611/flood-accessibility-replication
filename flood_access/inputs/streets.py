"""Shared OSM physical segments and EA risk exposure, built one city at a time."""

import gc
import json
import math
import re

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin

from flood_access import peak_mib
from flood_access.inputs.sources import CITIES, RAW, ROOT, TO_BNG

CAR = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
}
OTHER = {
    "footway",
    "path",
    "pedestrian",
    "cycleway",
    "steps",
    "bridleway",
    "track",
    "busway",
    "bus_guideway",
}
ALLOW = {"yes", "designated", "permissive", "destination", "customers"}
DENY = {"no", "private", "use_sidepath"}
BUILD_VERSION = "2026-12-12-b2"


def modes(tags):
    highway = tags["highway"]
    access = tags.get("access", "") not in {"no", "private"}
    car = highway in CAR and access
    if tags.get("motorcar", tags.get("motor_vehicle", tags.get("vehicle", ""))) in DENY:
        car = False
    if tags.get("motorcar", tags.get("motor_vehicle")) in ALLOW and highway in CAR:
        car = True
    walk = (
        highway
        not in {"motorway", "motorway_link", "trunk", "trunk_link", "bus_guideway", "busway"}
        and access
    )
    if tags.get("foot") in DENY:
        walk = False
    elif tags.get("foot") in ALLOW:
        walk = True
    cycle = (
        highway in CAR - {"motorway", "motorway_link", "trunk", "trunk_link"}
        or highway in {"cycleway", "path", "track", "bridleway"}
    ) and access
    if tags.get("vehicle") in DENY:
        cycle = False
    if tags.get("bicycle") in DENY:
        cycle = False
    elif tags.get("bicycle") in ALLOW:
        cycle = True
    bus = (highway in CAR | {"busway", "bus_guideway"}) and access
    if tags.get("motor_vehicle", tags.get("vehicle", "")) in DENY:
        bus = False
    if tags.get("bus", tags.get("psv", "")) in DENY:
        bus = False
    elif tags.get("bus", tags.get("psv", "")) in ALLOW:
        bus = True
    direction = {"yes": 1, "1": 1, "true": 1, "-1": -1}.get(tags.get("oneway", ""), 0)
    if not tags.get("oneway") and tags.get("junction") == "roundabout":
        direction = 1
    bus_direction = 0 if tags.get("oneway:bus", tags.get("oneway:psv")) == "no" else direction
    cycle_direction = 0 if tags.get("oneway:bicycle") == "no" else direction
    default = {
        "motorway": 60,
        "motorway_link": 40,
        "trunk": 40,
        "trunk_link": 30,
        "primary": 30,
        "secondary": 30,
        "tertiary": 30,
        "residential": 20,
        "living_street": 10,
        "service": 10,
    }.get(highway, 20)
    value = tags.get("maxspeed", "")
    match = re.search(r"^\d+(?:\.\d+)?", value)
    speed = float(match.group()) if match else default
    speed = speed / 3.6 if "km" in value.lower() else speed * 0.44704
    return walk, car, cycle, bus, direction, bus_direction, cycle_direction, max(speed, 1.0)


def build(city):
    dest = ROOT / "data" / "processed" / city
    if (dest / "street_audit.json").exists():
        print("cached streets", city, flush=True)
        return
    lat, lon = CITIES[city]
    cx, cy = TO_BNG.transform(lon, lat)
    data = json.loads((RAW / f"{city}_osm.json").read_text(encoding="utf-8"))
    assert "remark" not in data, data.get("remark")
    xy, original_nodes, attributes, asset_ids = [], {}, [], {}
    columns = {
        k: []
        for k in [
            "u",
            "v",
            "length",
            "asset",
            "walk",
            "car",
            "cycle",
            "bus",
            "direction",
            "bus_direction",
            "cycle_direction",
            "speed",
            "elevated",
        ]
    }
    ways = []
    omitted = {"unsupported_highway": 0, "no_public_mode": 0, "invalid_geometry": 0}

    def node(key, x, y):
        if key is not None and key in original_nodes:
            return original_nodes[key]
        index = len(xy)
        xy.append((x, y))
        if key is not None:
            original_nodes[key] = index
        return index

    for feature in data["elements"]:
        tags = feature.get("tags", {})
        if feature["type"] != "way" or "highway" not in tags:
            continue
        if tags["highway"] not in CAR | OTHER:
            omitted["unsupported_highway"] += 1
            continue
        flags = modes(tags)
        if not any(flags[:4]):
            omitted["no_public_mode"] += 1
            continue
        geometry = feature.get("geometry", [])
        refs = feature.get("nodes", [])
        if len(geometry) < 2 or len(geometry) != len(refs) or any(p is None for p in geometry):
            omitted["invalid_geometry"] += 1
            continue
        x, y = TO_BNG.transform([p["lon"] for p in geometry], [p["lat"] for p in geometry])
        way_index = len(ways)
        ways.append(
            {
                "way_id": feature["id"],
                "name": tags.get("name", ""),
                "highway": tags["highway"],
                "access": tags.get("access", ""),
            }
        )
        elevated = (
            tags.get("bridge", "no") != "no"
            or float(tags.get("layer", "0").split(";")[0] or "0") > 0
        )
        along = 0.0
        for i in range(len(refs) - 1):
            distance = math.hypot(x[i + 1] - x[i], y[i + 1] - y[i])
            if distance <= 0.01:
                continue
            pieces = math.ceil(distance / 25.0)
            previous = node(refs[i], x[i], y[i])
            for j in range(pieces):
                f0, f1 = j / pieces, (j + 1) / pieces
                x0, y0 = x[i] + f0 * (x[i + 1] - x[i]), y[i] + f0 * (y[i + 1] - y[i])
                x1, y1 = x[i] + f1 * (x[i + 1] - x[i]), y[i] + f1 * (y[i + 1] - y[i])
                u = previous
                v = node(refs[i + 1] if j == pieces - 1 else None, x1, y1)
                previous = v
                if abs((x0 + x1) / 2 - cx) > 8000 or abs((y0 + y1) / 2 - cy) > 8000:
                    continue
                key = (feature["id"], int((along + (j + 0.5) * distance / pieces) // 200))
                if key not in asset_ids:
                    asset_ids[key] = len(asset_ids)
                    attributes.append(
                        {
                            "asset": asset_ids[key],
                            "way_id": feature["id"],
                            "bin": key[1],
                            "name": tags.get("name", ""),
                            "highway": tags["highway"],
                            "way_index": way_index,
                        }
                    )
                values = [u, v, distance / pieces, asset_ids[key], *flags[:7], flags[7], elevated]
                for k, value in zip(columns, values):
                    columns[k].append(value)
            along += distance
    nodes = np.asarray(xy, np.float64)
    arrays = {}
    for key, values in columns.items():
        dtype = (
            np.bool_
            if key in ["walk", "car", "cycle", "bus", "elevated"]
            else (np.float32 if key in ["length", "speed"] else np.int32)
        )
        arrays[key] = np.asarray(values, dtype)
    assert len(arrays["u"]) > 1000 and arrays["length"].max() <= 25.001
    assert len(nodes) > 1000 and np.isfinite(nodes).all()
    used = np.unique(np.r_[arrays["u"], arrays["v"]])
    remap = np.full(len(nodes), -1, np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    arrays["u"], arrays["v"] = remap[arrays["u"]], remap[arrays["v"]]
    nodes = nodes[used]
    np.savez_compressed(dest / "streets.npz", xy=nodes, **arrays)
    pd.DataFrame(attributes).to_csv(dest / "assets.csv.gz", index=False)
    # Keep the original OSM POIs for an independent service-location sensitivity.
    pois = []
    for feature in data["elements"]:
        tags = feature.get("tags", {})
        if tags.get("amenity") not in {"doctors", "clinic", "hospital", "pharmacy"}:
            continue
        if "lon" in feature:
            x, y = TO_BNG.transform(feature["lon"], feature["lat"])
        elif feature.get("geometry"):
            coordinates = [p for p in feature["geometry"] if p]
            xx, yy = TO_BNG.transform(
                [p["lon"] for p in coordinates], [p["lat"] for p in coordinates]
            )
            point = shapely.centroid(shapely.linestrings(np.c_[xx, yy]))
            x, y = point.x, point.y
        elif feature.get("center"):
            x, y = TO_BNG.transform(feature["center"]["lon"], feature["center"]["lat"])
        else:
            continue
        if abs(x - cx) <= 8000 and abs(y - cy) <= 8000:
            pois.append(
                {
                    "osm_id": feature["id"],
                    "kind": tags["amenity"],
                    "name": tags.get("name", ""),
                    "x": x,
                    "y": y,
                    "speciality": tags.get("healthcare:speciality", ""),
                }
            )
    pd.DataFrame(pois).to_csv(dest / "osm_facilities.csv", index=False)
    audit = {
        "city": city,
        "nodes": len(nodes),
        "physical_segments": len(arrays["u"]),
        "public_length_km": float(arrays["length"].sum() / 1000),
        "assets": len(asset_ids),
        "omitted": omitted,
        "osm_version": data.get("osm3s"),
        "densification_max_m": 25,
        "osm_facilities": len(pois),
    }
    xy.clear()
    original_nodes.clear()
    del data, columns, attributes
    gc.collect()
    # Original 2 m product represented on a 2 m BNG analysis grid.
    transform = from_origin(cx - 8000, cy + 8000, 2, 2)
    steps = np.maximum(1, np.ceil(arrays["length"] / 2)).astype(np.int32)
    sample_edge = np.repeat(np.arange(len(steps), dtype=np.int32), steps)
    start = np.r_[0, np.cumsum(steps)[:-1]]
    fraction = (np.arange(len(sample_edge)) - np.repeat(start, steps) + 0.5) / np.repeat(
        steps, steps
    )
    positions = (
        nodes[arrays["u"][sample_edge]] * (1 - fraction[:, None])
        + nodes[arrays["v"][sample_edge]] * fraction[:, None]
    )
    column = np.clip(((positions[:, 0] - (cx - 8000)) / 2).astype(np.int32), 0, 7999)
    row = np.clip((((cy + 8000) - positions[:, 1]) / 2).astype(np.int32), 0, 7999)
    exposure = np.zeros((len(steps), 3, 3), np.float32)
    for d, depth in enumerate(["02", "03", "06"]):
        print("raster/exposure", city, depth, flush=True)
        frame = gpd.read_file(RAW / f"{city}_rofsw_{depth}.geojson").to_crs(27700)
        assert set(frame.risk_band.unique()) <= {"Low", "Medium", "High"}
        invalid = ~frame.geometry.is_valid
        if invalid.any():
            frame.loc[invalid, "geometry"] = frame.loc[invalid, "geometry"].make_valid()
        values = frame.risk_band.map({"Low": 1, "Medium": 2, "High": 3})
        order = np.argsort(values.values)
        risk = rasterize(
            ((frame.geometry.iloc[i], int(values.iloc[i])) for i in order),
            out_shape=(8000, 8000),
            transform=transform,
            fill=0,
            dtype="uint8",
        )
        with rasterio.open(
            dest / f"hazard_{depth}.tif",
            "w",
            driver="GTiff",
            height=8000,
            width=8000,
            count=1,
            dtype="uint8",
            crs="EPSG:27700",
            transform=transform,
            compress="deflate",
            tiled=True,
        ) as output:
            output.write(risk, 1)
        sampled = risk[row, column]
        for band in [1, 2, 3]:
            count = np.bincount(sample_edge, weights=(sampled >= band), minlength=len(steps))
            exposure[:, d, band - 1] = count * arrays["length"] / steps
        audit[f"depth_{depth}"] = {
            "source_features": len(frame),
            "geometry_repairs": int(invalid.sum()),
            "mapped_risk_area_km2": float((risk > 0).sum() * 4 / 1e6),
            "segments_ge4m_band2": int((exposure[:, d, 1] >= 4).sum()),
        }
        del frame, risk, sampled
        gc.collect()
    np.savez_compressed(dest / "exposure.npz", length_by_depth_band=exposure)
    audit["peak_process_memory_mib"] = peak_mib()
    (dest / "street_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit), flush=True)
