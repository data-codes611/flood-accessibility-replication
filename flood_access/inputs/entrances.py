"""Best-available mapped entrances, with explicit unresolved location fallbacks."""

import json
import re

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon

from scipy.spatial import cKDTree
from flood_access.inputs.sources import TO_BNG

STOPWORDS = {
    "the",
    "medical",
    "centre",
    "center",
    "practice",
    "surgery",
    "group",
    "health",
    "doctors",
    "hospital",
    "pharmacy",
    "ltd",
    "store",
    "supermarket",
    "bristol",
    "york",
    "leicester",
    "nottingham",
    "sheffield",
}


def snap(frame, net, mode):
    valid = np.flatnonzero(net[mode])
    nodes = np.unique(np.r_[net["u"][valid], net["v"][valid]])
    tree = cKDTree(net["xy"][nodes])
    # shortcut: densified node snapping approximates entrances; use explicit
    # entrance/edge splitting if snap sensitivity changes the substantive result.
    distance, index = tree.query(frame[["x", "y"]].values)
    frame[mode + "_node"], frame[mode + "_snap_m"] = nodes[index], distance
    return frame


def tokens(name):
    return set(re.findall(r"[a-z0-9]+", str(name).lower())) - STOPWORDS


def entrance_representation(model, raw):
    city = model["city"]
    fac = model["facilities"].copy()
    auxiliary = json.loads((raw / f"{city}_facility_geometry.json").read_text(encoding="utf-8"))
    nodes = json.loads((raw / f"{city}_entrance_nodes.json").read_text(encoding="utf-8"))["nodes"]
    public = [
        p
        for p in nodes
        if p["tags"].get("entrance") in {"main", "yes"}
        and p["tags"].get("access") not in {"private", "no"}
    ]
    if public:
        x, y = TO_BNG.transform([p["lon"] for p in public], [p["lat"] for p in public])
        public_points = shapely.points(np.c_[x, y])
    else:
        public_points = np.empty(0, object)
    areas = []
    for f in auxiliary["elements"]:
        if f["type"] != "way" or len(f.get("geometry", [])) < 4:
            continue
        xy = f["geometry"]
        if xy[0] != xy[-1]:
            continue
        x, y = TO_BNG.transform([p["lon"] for p in xy], [p["lat"] for p in xy])
        polygon = shapely.make_valid(Polygon(np.c_[x, y]))
        tags = f["tags"]
        if polygon.is_empty:
            continue
        kind = {
            "hospital": "hospital",
            "pharmacy": "pharmacy",
            "clinic": "gp",
            "doctors": "gp",
        }.get(tags.get("amenity"))
        if tags.get("shop") == "supermarket":
            kind = "grocery"
        matches = (
            np.flatnonzero(shapely.covers(polygon, public_points)) if len(public_points) else []
        )
        areas.append(
            {
                "id": str(f["id"]),
                "polygon": polygon,
                "kind": kind,
                "tokens": tokens(tags.get("name", "")),
                "entrances": [public[int(i)] for i in matches],
            }
        )
    rows = []
    audit = []
    for f in fac.itertuples(index=False):
        point = shapely.Point(f.x, f.y)
        kind = "gp" if f.kind in {"gp_nhs", "gp_osm"} else f.kind
        direct = [
            a
            for a in areas
            if a["id"] == str(f.source_id)
            and a["kind"] == kind
            and a["polygon"].distance(point) <= 200
        ]
        method = "OSM feature identifier"
        if not direct:
            # Conservative auxiliary match; identity is inferred and recorded, not surveyed.
            direct = [
                a
                for a in areas
                if a["kind"] == kind
                and tokens(f.name) & a["tokens"]
                and a["polygon"].distance(point) <= 100
            ]
            method = "same-class distinctive name and <=100m proximity (inferred identity)"
        area = direct[0] if len(direct) == 1 else None
        found = area["entrances"] if area is not None else []
        audit.append(
            {
                "city": city,
                "kind": f.kind,
                "source_id": f.source_id,
                "name": f.name,
                "matched_area": area["id"] if area is not None else "",
                "matching_method": method if area is not None else "unresolved",
                "matching_candidates": len(direct),
                "public_entrances": len(found),
                "fallback_to_original_point": not bool(found),
            }
        )
        if not found:
            rows.append(f._asdict())
            continue
        for p in found:
            x, y = TO_BNG.transform(p["lon"], p["lat"])
            row = f._asdict()
            row.update(
                {"source_id": str(f.source_id) + "_entrance_" + str(p["id"]), "x": x, "y": y}
            )
            rows.append(row)
    result = pd.DataFrame(rows)
    for mode in ["walk", "car"]:
        snap(result, model["net"], mode)
    assert set(result.kind) == set(fac.kind)
    audit = pd.DataFrame(audit)
    return result, audit
