"""Prepare all five cities from public sources or existing raw inputs."""

import json

import numpy as np
import osmium
import pandas as pd
import requests

from flood_access.inputs.connections import snap
from flood_access.inputs.health import nhs, rail_stations, repair_osm, save_json
from flood_access.inputs.sources import (
    CITIES,
    OGL,
    RAW,
    ROOT,
    bounds,
    county_extract,
)

COUNTIES = {
    "bristol": "bristol",
    "york": "north-yorkshire",
    "leicester": "leicestershire",
    "nottingham": "nottinghamshire",
    "sheffield": "south-yorkshire",
}
AMENITIES = {"hospital", "clinic", "doctors", "pharmacy"}


def county(city):
    name = county_extract(COUNTIES[city])
    if (RAW / f"{city}_entrance_nodes.json").exists():
        return
    w, s, e, n = bounds(city)
    new = not (RAW / f"{city}_osm.json").exists()
    features = []
    facilities = []
    entrances = []

    class Handler(osmium.SimpleHandler):
        def node(self, value):
            x, y = value.location.lon, value.location.lat
            if not (w <= x <= e and s <= y <= n):
                return
            tags = dict(value.tags)
            if tags.get("entrance"):
                entrances.append({"id": value.id, "lon": x, "lat": y, "tags": tags})
            if tags.get("amenity") in AMENITIES or tags.get("shop") == "supermarket":
                f = {"type": "node", "id": value.id, "lon": x, "lat": y, "tags": tags}
                facilities.append(f)
                if new:
                    features.append(f)

        def way(self, value):
            tags = dict(value.tags)
            poi = tags.get("amenity") in AMENITIES or tags.get("shop") == "supermarket"
            if not poi and not (new and tags.get("highway")):
                return
            xy = [(p.lon, p.lat) for p in value.nodes]
            if (
                not xy
                or max(p[0] for p in xy) < w
                or min(p[0] for p in xy) > e
                or max(p[1] for p in xy) < s
                or min(p[1] for p in xy) > n
            ):
                return
            f = {
                "type": "way",
                "id": value.id,
                "nodes": [p.ref for p in value.nodes],
                "geometry": [{"lon": x, "lat": y} for x, y in xy],
                "tags": tags,
            }
            if poi:
                facilities.append(f)
            if new:
                features.append(f)

    Handler().apply_file(str(RAW / name), locations=True, idx="flex_mem")
    with osmium.io.Reader(str(RAW / name)) as reader:
        timestamp = reader.header().get("osmosis_replication_timestamp")
    if new:
        assert sum("highway" in f.get("tags", {}) for f in features) > 1000
        save_json(
            f"{city}_osm.json",
            {
                "elements": features,
                "osm3s": {"timestamp_osm_base": timestamp},
                "derived_from": name,
            },
            name,
            "https://www.openstreetmap.org/copyright",
        )
    save_json(
        f"{city}_facility_geometry.json",
        {"elements": facilities, "snapshot": timestamp},
        name,
        "https://www.openstreetmap.org/copyright",
    )
    save_json(
        f"{city}_entrance_nodes.json",
        {"nodes": entrances, "snapshot": timestamp},
        name,
        "https://www.openstreetmap.org/copyright",
    )
    print(
        "OSM auxiliary",
        city,
        len(facilities),
        "facilities",
        len(entrances),
        "entrances",
        timestamp,
        flush=True,
    )


def groceries(city):
    path = RAW / f"{city}_fsa_supermarkets.json"
    if path.exists():
        return
    headers = {
        "x-api-version": "2",
        "Accept": "application/json",
        "User-Agent": "flood-accessibility/2.0 (academic planning study)",
    }
    lat, lon = CITIES[city]
    records = []
    page = 1
    while True:
        parameters = {
            "latitude": lat,
            "longitude": lon,
            "maxDistanceLimit": 8,
            "businessTypeId": 7840,
            "pageSize": 500,
            "pageNumber": page,
            "sortOptionKey": "distance",
        }
        response = requests.get(
            "https://api.ratings.food.gov.uk/Establishments",
            headers=headers,
            params=parameters,
            timeout=90,
        )
        response.raise_for_status()
        data = response.json()
        assert isinstance(data.get("establishments"), list), data
        records.extend(data["establishments"])
        save_json(f"{city}_fsa_page{page}.json", data, response.url, OGL)
        meta = data["meta"]
        if page >= int(meta["totalPages"]):
            break
        page += 1
    assert len(records) == int(meta["totalCount"])
    assert len({r["FHRSID"] for r in records}) == len(records)
    assert all(int(r["BusinessTypeID"]) == 7840 for r in records)
    save_json(
        path.name, records, "https://api.ratings.food.gov.uk/Establishments (retained pages)", OGL
    )
    print("FSA supermarket records", city, len(records), flush=True)


def attach_groceries(city):
    from flood_access.inputs.sources import TO_BNG

    d = ROOT / "data" / "processed" / city
    f = pd.read_csv(d / "facilities.csv")
    if f.kind.eq("grocery").any():
        return
    source = json.loads((RAW / f"{city}_fsa_supermarkets.json").read_text(encoding="utf-8"))
    rows = []
    missing = []
    for r in source:
        geo = r.get("geocode") or {}
        try:
            x, y = TO_BNG.transform(float(geo["longitude"]), float(geo["latitude"]))
        except (KeyError, ValueError, TypeError):
            missing.append(r["FHRSID"])
            continue
        cx, cy = TO_BNG.transform(CITIES[city][1], CITIES[city][0])
        if np.isfinite([x, y]).all() and abs(x - cx) <= 8000 and abs(y - cy) <= 8000:
            rows.append(
                {
                    "source_id": "FSA_" + str(r["FHRSID"]),
                    "name": r["BusinessName"],
                    "x": x,
                    "y": y,
                    "kind": "grocery",
                }
            )
    food = pd.DataFrame(rows)
    assert len(food) > 0, (city, missing)
    net = dict(np.load(d / "streets.npz"))
    for mode in ["walk", "car", "cycle"]:
        snap(food, net, mode)
    food = food.drop_duplicates(["x", "y"])
    pd.concat([f, food], ignore_index=True).to_csv(d / "facilities.csv", index=False)
    (d / "grocery_audit.json").write_text(
        json.dumps(
            {
                "city": city,
                "source_records": len(source),
                "unique_target_points": len(food),
                "missing_coordinates_fhrs_ids": missing,
                "classification": "FSA business type 7840 supermarkets/hypermarkets",
                "interpretation": "mapped physical food-retail locations; no stock/opening/capacity claim",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("attached food targets", city, len(food), flush=True)


def prepare_inputs():
    from flood_access.inputs.connections import build as buses
    from flood_access.inputs.sources import main as download_main
    from flood_access.inputs.streets import build as streets
    from flood_access.inputs.timetables import main as prepare

    (ROOT / "logs").mkdir(exist_ok=True)
    download_main()
    repair_osm()
    errors = []
    for city in CITIES:
        for task in [county, groceries]:
            try:
                task(city)
            except (
                OSError,
                ValueError,
                RuntimeError,
                AssertionError,
                requests.RequestException,
            ) as error:
                errors.append([city, task.__name__, repr(error)])
                print("SOURCE_TASK_ERROR", errors[-1], flush=True)
    nhs()
    rail_stations()
    assert not errors, errors
    prepare()
    for city in CITIES:
        streets(city)
        buses(city)
    for city in CITIES:
        attach_groceries(city)
    from flood_access.inputs.origins import refine

    refine()
