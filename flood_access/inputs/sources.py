"""Retrieve the fixed public inputs; keep original bytes and source receipts."""

import hashlib
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

import requests
from pyproj import Transformer

from flood_access import RAW, ROOT

CITIES = {
    "bristol": (51.4545, -2.5879),
    "york": (53.9590, -1.0820),
    "leicester": (52.6369, -1.1398),
    "nottingham": (52.9548, -1.1581),
    "sheffield": (53.3811, -1.4701),
}
LAYERS = {
    "02": "d74d921a-1b7c-4784-a80d-b4c841defaef",
    "03": "7104d1dc-fd26-4be4-9aff-418bc8606235",
    "06": "188eec89-8812-4ac2-8fe7-0dd2667ae101",
}
OGL = "https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
TO_BNG = Transformer.from_crs(4326, 27700, always_xy=True)
TO_LL = Transformer.from_crs(27700, 4326, always_xy=True)


def bounds(city, halfwidth=8000):
    lat, lon = CITIES[city]
    x, y = TO_BNG.transform(lon, lat)
    west, south = TO_LL.transform(x - halfwidth, y - halfwidth)
    east, north = TO_LL.transform(x + halfwidth, y + halfwidth)
    return west, south, east, north


def retrieve(name, url, licence, *, params=None, polygon=None):
    path = RAW / name
    if path.exists():
        print("cached", name, path.stat().st_size, flush=True)
        return {"name": name, "cached": True}
    session = requests.Session()
    headers = {"User-Agent": "flood-accessibility/1.0"}
    if polygon is not None:
        # Follow the public page's same-origin anonymous download flow.
        page = "https://environment.data.gov.uk/explore/b5aaa28d-6eb9-460e-8d6f-43caa71fbe0e?download=true"
        session.get(page, timeout=45).raise_for_status()
        headers.update(
            {
                "Origin": "https://environment.data.gov.uk",
                "Referer": page,
                "Content-Type": "application/geo+json",
            }
        )
    print("retrieving", name, flush=True)
    response = session.request(
        "POST" if polygon is not None else "GET",
        url,
        params=params,
        json=polygon,
        headers=headers,
        timeout=(30, 240),
        stream=True,
    )
    response.raise_for_status()
    digest, size = hashlib.sha256(), 0
    part = path.with_suffix(path.suffix + ".part")
    with part.open("wb") as stream:
        for chunk in response.iter_content(1024 * 1024):
            size += len(chunk)
            if size > 800 * 1024**2:
                raise ValueError(f"{name}: larger than 800 MiB; subdivide source request")
            stream.write(chunk)
            digest.update(chunk)
    if name.endswith(".zip"):
        assert zipfile.is_zipfile(part), f"Not a ZIP: {name}"
    elif name.endswith(".osm.pbf"):
        import struct

        with part.open("rb") as stream:
            assert 0 < struct.unpack(">I", stream.read(4))[0] <= 65536, "Invalid PBF header"
    elif name.endswith(".csv"):
        with part.open("rb") as stream:
            header = stream.read(1000)
            assert b"," in header and not header.lstrip().startswith(b"<"), "Invalid CSV response"
    else:
        data = json.loads(part.read_text(encoding="utf-8"))
        assert "error" not in data, str(data.get("error"))
        assert "remark" not in data, str(data.get("remark"))
        if "features" in data:
            assert not data.get("exceededTransferLimit", False), "Paginate ArcGIS input"
            if isinstance(data.get("numberMatched"), int):
                assert data["numberMatched"] == len(data["features"]), (
                    "Truncated feature collection"
                )
    part.replace(path)
    receipt = {
        "name": name,
        "url": response.url,
        "licence": licence,
        "acquired_utc": datetime.now(UTC).isoformat(),
        "bytes": size,
        "sha256": digest.hexdigest(),
        "params": params,
        "area": polygon,
        "last_modified": response.headers.get("Last-Modified"),
    }
    path.with_suffix(path.suffix + ".source.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    print("saved", name, size, flush=True)
    return receipt


def county_extract(slug):
    name = slug + ".osm.pbf"
    remote = (
        f"https://download.geofabrik.de/europe/united-kingdom/england/{slug}/{slug}-261211.osm.pbf"
    )
    retrieve(name, remote, "https://www.openstreetmap.org/copyright")
    return name


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    (ROOT / "logs").mkdir(exist_ok=True)
    jobs = []
    base = "https://data.datalibrary.uk/transport/BODS-ARCHIVE/timetables/2026/12/10/"
    for region in ["south_west", "yorkshire", "east_midlands"]:
        name = f"itm_{region}_gtfs_20261210.zip"
        jobs.append((f"gtfs_{region}.zip", base + name, OGL, {}))
    jobs.append(
        (
            "vehicles.zip",
            "https://www.nomisweb.co.uk/output/census/2021/census2021-ts045.zip",
            OGL,
            {},
        )
    )
    for city in CITIES:
        west, south, east, north = bounds(city)
        polygon = {
            "type": "Polygon",
            "coordinates": [
                [[west, south], [east, south], [east, north], [west, north], [west, south]]
            ],
        }
        for depth, layer in LAYERS.items():
            jobs.append(
                (
                    f"{city}_rofsw_{depth}.geojson",
                    "https://environment.data.gov.uk/api/geospatial/query",
                    OGL,
                    {
                        "params": {"format": "application/geo+json", "layer": layer},
                        "polygon": polygon,
                    },
                )
            )
        service = "2021_LSOA_Population_Weighted_Centroid"
        url = f"https://services-eu1.arcgis.com/6BsumkdKnml1ntNV/arcgis/rest/services/{service}/FeatureServer/0/query"
        params = {
            "f": "geojson",
            "where": "1=1",
            "outFields": "CODE",
            "geometry": f"{west},{south},{east},{north}",
            "inSR": 4326,
            "geometryType": "esriGeometryEnvelope",
            "outSR": 4326,
            "returnGeometry": "true",
            "resultRecordCount": 2000,
        }
        jobs.append((f"{city}_lsoa_centroids.geojson", url, OGL, {"params": params}))
    results = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {
            pool.submit(retrieve, name, url, licence, **options): name
            for name, url, licence, options in jobs
        }
        for future in as_completed(futures):
            try:
                results.append(future.result())
            except (OSError, ValueError, AssertionError, requests.RequestException) as exc:
                results.append({"name": futures[future], "error": repr(exc)})
                print("SOURCE_ERROR", futures[future], repr(exc), flush=True)
    # The other two city networks come from the county extracts.
    for city in ("bristol", "york", "sheffield"):
        west, south, east, north = bounds(city)
        box = f"{south},{west},{north},{east}"
        query = f'[out:json][timeout:180];(way["highway"]({box});nwr["amenity"~"^(hospital|clinic|doctors|pharmacy)$"]({box}););out body geom;'
        try:
            results.append(
                retrieve(
                    f"{city}_osm.json",
                    "https://overpass-api.de/api/interpreter",
                    "https://www.openstreetmap.org/copyright",
                    params={"data": query},
                )
            )
        except (OSError, ValueError, AssertionError, requests.RequestException) as exc:
            results.append({"name": f"{city}_osm.json", "error": repr(exc)})
            print("SOURCE_ERROR", city, repr(exc), flush=True)
    (ROOT / "logs" / "acquisition_summary.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    if any("error" in item for item in results):
        raise RuntimeError("Missing required inputs. See logs/acquisition_summary.json and retry.")
