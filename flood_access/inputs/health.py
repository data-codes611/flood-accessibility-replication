"""Prepare active general practice and branch locations, rail stations and Leicester streets."""

import hashlib
import json
import re
import time
from datetime import UTC, datetime

import requests

from flood_access.inputs.sources import (
    OGL,
    RAW,
    bounds,
    county_extract,
    retrieve,
)


def save_json(name, data, url, licence):
    path = RAW / name
    content = json.dumps(data, ensure_ascii=False).encode("utf-8")
    path.write_bytes(content)
    receipt = {
        "url": url,
        "licence": licence,
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "acquired_utc": datetime.now(UTC).isoformat(),
    }
    path.with_suffix(path.suffix + ".source.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )


def repair_osm():
    city = "leicester"
    if (RAW / f"{city}_osm.json").exists():
        return
    import osmium

    w, s, e, n = bounds(city)
    name = county_extract("leicestershire")
    features = []
    amenities = {"hospital", "clinic", "doctors", "pharmacy"}

    class Handler(osmium.SimpleHandler):
        def node(self, value):
            if (
                value.tags.get("amenity") in amenities
                and w <= value.location.lon <= e
                and s <= value.location.lat <= n
            ):
                features.append(
                    {
                        "type": "node",
                        "id": value.id,
                        "lat": value.location.lat,
                        "lon": value.location.lon,
                        "tags": dict(value.tags),
                    }
                )

        def way(self, value):
            if not value.tags.get("highway") and value.tags.get("amenity") not in amenities:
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
            features.append(
                {
                    "type": "way",
                    "id": value.id,
                    "nodes": [p.ref for p in value.nodes],
                    "geometry": [{"lon": x, "lat": y} for x, y in xy],
                    "tags": dict(value.tags),
                }
            )

    handler = Handler()
    handler.apply_file(str(RAW / name), locations=True, idx="flex_mem")
    with osmium.io.Reader(str(RAW / name)) as reader:
        timestamp = reader.header().get("osmosis_replication_timestamp")
    assert sum("highway" in f.get("tags", {}) for f in features) > 1000
    save_json(
        f"{city}_osm.json",
        {"elements": features, "osm3s": {"timestamp_osm_base": timestamp}, "derived_from": name},
        name,
        "https://www.openstreetmap.org/copyright",
    )
    print("PBF subset", len(features), timestamp, flush=True)


def nhs():
    regional = []
    for kind, param, role in [
        ("gp", "NonPrimaryRoleId", "RO76"),
        ("branch", "PrimaryRoleId", "RO96"),
    ]:
        records = []
        offset = 0
        url = "https://directory.spineservices.nhs.uk/ORD/2-0-0/organisations"
        params = {param: role, "Status": "Active", "Limit": 1000}
        while url:
            path = RAW / f"nhs_{kind}_page{offset}.json"
            source = path.with_suffix(path.suffix + ".source.json")
            if path.exists():
                page = json.loads(path.read_text(encoding="utf-8"))
                info = json.loads(source.read_text(encoding="utf-8"))
                next_url, total = info["next_page"], info["total"]
            else:
                response = requests.get(url, params=params, timeout=60)
                response.raise_for_status()
                page = response.json()
                next_url, total = (
                    response.headers.get("Next-Page"),
                    int(response.headers["X-Total-Count"]),
                )
                save_json(path.name, page, response.url, OGL)
                info = json.loads(source.read_text(encoding="utf-8"))
                info.update({"next_page": next_url, "total": total})
                source.write_text(json.dumps(info, indent=2), encoding="utf-8")
            records.extend(page["Organisations"])
            print("NHS page", kind, offset, len(page["Organisations"]), flush=True)
            url, params = next_url, None
            offset += 1
            time.sleep(0.25)
        assert len({v["OrgId"] for v in records}) == len(records) == total, (
            "NHS pagination mismatch"
        )
        for v in records:
            if re.match(r"^(BS|YO|LE|NG|S)\d", v.get("PostCode", "")):
                regional.append({**v, "kind": kind})
    save_json("nhs_regional_active.json", regional, "NHS pages retained in raw/", OGL)
    postcodes = sorted({v["PostCode"] for v in regional if v.get("PostCode")})
    geocodes = {}
    for i in range(0, len(postcodes), 100):
        path = RAW / f"postcode_batch{i // 100}.json"
        if not path.exists():
            response = requests.post(
                "https://api.postcodes.io/postcodes",
                json={"postcodes": postcodes[i : i + 100]},
                timeout=60,
            )
            response.raise_for_status()
            save_json(
                path.name,
                response.json(),
                "https://api.postcodes.io/postcodes",
                "https://postcodes.io/about (upstream ONS/OS/Royal Mail attribution)",
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["status"] == 200
        for value in data["result"]:
            geocodes[value["query"]] = value["result"]
        print("postcode batch", i, flush=True)
    final = []
    for v in regional:
        geo = geocodes.get(v["PostCode"])
        if geo:
            final.append(
                {
                    **v,
                    "longitude": geo["longitude"],
                    "latitude": geo["latitude"],
                    "quality": geo.get("quality"),
                    "location_source": "postcode centroid",
                }
            )
    save_json(
        "nhs_regional_geocoded.json", final, "nhs_regional_active.json + postcode_batch*.json", OGL
    )
    print("NHS regional geocoded", len(final), "of", len(regional), flush=True)


def rail_stations():
    retrieve(
        "rail_stations.csv",
        "https://naptan.api.dft.gov.uk/v1/access-nodes",
        OGL,
        params={"atcoAreaCodes": "910", "dataFormat": "csv"},
    )
