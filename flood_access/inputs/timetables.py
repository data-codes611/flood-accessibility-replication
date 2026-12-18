"""Stream regional GTFS into fixed city/date subsets, without unpacking GB feeds."""

import gc
import json
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd

from flood_access.inputs.sources import CITIES, RAW, ROOT, TO_BNG

DATES = ["2026-12-15", "2026-12-19"]
REGIONS = {
    "bristol": "south_west",
    "york": "yorkshire",
    "leicester": "east_midlands",
    "nottingham": "east_midlands",
    "sheffield": "yorkshire",
}


def read(z, name):
    with z.open(name) as stream:
        return pd.read_csv(stream, dtype=str, keep_default_na=False)


def active_services(calendar, exceptions, date):
    timestamp = pd.Timestamp(date)
    value = timestamp.strftime("%Y%m%d")
    day = timestamp.day_name().lower()
    active = set(
        calendar.loc[
            (calendar.start_date <= value) & (calendar.end_date >= value) & (calendar[day] == "1"),
            "service_id",
        ]
    )
    for row in exceptions.loc[exceptions.date == value].itertuples(index=False):
        if row.exception_type == "1":
            active.add(row.service_id)
        elif row.exception_type == "2":
            active.discard(row.service_id)
        else:
            raise ValueError("Unknown GTFS calendar exception")
    return active


def seconds(series):
    parts = series.str.split(":", expand=True).astype(np.int32)
    assert parts.shape[1] == 3
    assert ((parts[1] >= 0) & (parts[1] < 60) & (parts[2] >= 0) & (parts[2] < 60)).all()
    return (parts[0] * 3600 + parts[1] * 60 + parts[2]).astype(np.int32)


def main():
    with zipfile.ZipFile(RAW / "vehicles.zip") as z:
        census = pd.read_csv(z.open("census2021-ts045-lsoa.csv"))
    census = census.rename(
        columns={
            "geography code": "CODE",
            "Number of cars or vans: Total: All households": "households",
            "Number of cars or vans: No cars or vans in household": "no_car_households",
        }
    )
    assert census.CODE.is_unique
    assert ((census.no_car_households >= 0) & (census.no_car_households <= census.households)).all()
    for city, (lat, lon) in CITIES.items():
        dest = ROOT / "data" / "processed" / city
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / "subset_audit.json").exists():
            print("cached city subset", city, flush=True)
            continue
        centre_x, centre_y = TO_BNG.transform(lon, lat)
        origins = gpd.read_file(RAW / f"{city}_lsoa_centroids.geojson").to_crs(27700)
        origins["x"], origins["y"] = origins.geometry.x, origins.geometry.y
        origins = origins.merge(
            census[["CODE", "geography", "households", "no_car_households"]],
            on="CODE",
            how="left",
            validate="one_to_one",
        )
        assert origins.households.notna().all(), "Census/geography mismatch"
        origins["primary"] = ((origins.x - centre_x).abs() <= 5000) & (
            (origins.y - centre_y).abs() <= 5000
        )
        origins.drop(columns="geometry").to_csv(dest / "origins.csv", index=False)
        with zipfile.ZipFile(RAW / f"gtfs_{REGIONS[city]}.zip") as z:
            stops = read(z, "stops.txt")
            x, y = TO_BNG.transform(
                stops.stop_lon.astype(float).values, stops.stop_lat.astype(float).values
            )
            stops["x"], stops["y"] = x, y
            stops = stops.loc[
                ((stops.x - centre_x).abs() <= 8000) & ((stops.y - centre_y).abs() <= 8000)
            ].copy()
            assert stops.stop_id.is_unique
            stopids = set(stops.stop_id)
            stops.to_csv(dest / "stops.csv", index=False)
            calendar, exceptions = read(z, "calendar.txt"), read(z, "calendar_dates.txt")
            services = {date: active_services(calendar, exceptions, date) for date in DATES}
            trips, routes = read(z, "trips.txt"), read(z, "routes.txt")
            assert trips.trip_id.is_unique, "Duplicate trip IDs must be resolved before routing"
            route_types = pd.to_numeric(routes.route_type)
            bus_routes = set(
                routes.loc[(route_types == 3) | route_types.between(700, 799), "route_id"]
            )
            trips = trips.loc[
                trips.service_id.isin(set.union(*services.values()))
                & trips.route_id.isin(bus_routes)
            ].copy()
            for date, active in services.items():
                trips[date] = trips.service_id.isin(active)
            tripids = set(trips.trip_id)
            chunks = []
            total_rows = 0
            with z.open("stop_times.txt") as stream:
                for chunk in pd.read_csv(
                    stream, dtype=str, keep_default_na=False, chunksize=150000
                ):
                    total_rows += len(chunk)
                    subset = chunk.loc[
                        chunk.stop_id.isin(stopids) & chunk.trip_id.isin(tripids)
                    ].copy()
                    if len(subset):
                        chunks.append(subset)
            assert chunks, f"No local active scheduled buses: {city}"
            times = pd.concat(chunks, ignore_index=True)
            del chunks
            missing = (times.arrival_time == "") | (times.departure_time == "")
            assert not missing.any(), (
                f"{city}: missing stop times require explicit interpolation audit"
            )
            times["arr"], times["dep"] = seconds(times.arrival_time), seconds(times.departure_time)
            times["stop_sequence"] = pd.to_numeric(times.stop_sequence).astype(np.int32)
            times = times.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)
            assert not times.duplicated(["trip_id", "stop_sequence"]).any()
            assert (times.dep >= times.arr).all(), "Negative dwell"
            same = times.trip_id.eq(times.trip_id.shift())
            assert (times.loc[same, "arr"].values >= times.dep.shift().loc[same].values).all(), (
                "Time travels backwards"
            )
            trips = trips.loc[trips.trip_id.isin(set(times.trip_id))].copy()
            trips.to_csv(dest / "trips.csv.gz", index=False)
            times.to_csv(dest / "stop_times.csv.gz", index=False)
            shape_ids = set(trips.shape_id) - {""}
            shapes = []
            with z.open("shapes.txt") as stream:
                for chunk in pd.read_csv(stream, dtype={"shape_id": str}, chunksize=200000):
                    subset = chunk.loc[chunk.shape_id.isin(shape_ids)]
                    if len(subset):
                        shapes.append(subset)
            shape_table = pd.concat(shapes, ignore_index=True) if shapes else pd.DataFrame()
            shape_table.to_csv(dest / "shapes.csv.gz", index=False)
            feed = read(z, "feed_info.txt").to_dict("records")
        audit = {
            "city": city,
            "centre_bng": [centre_x, centre_y],
            "origins_all": len(origins),
            "origins_primary": int(origins.primary.sum()),
            "households_primary": int(origins.loc[origins.primary, "households"].sum()),
            "no_car_households_primary": int(
                origins.loc[origins.primary, "no_car_households"].sum()
            ),
            "stops": len(stops),
            "trips": len(trips),
            "local_stop_times": len(times),
            "regional_stop_time_rows_streamed": total_rows,
            "shape_points": len(shape_table),
            "trips_without_shape": int((trips.shape_id == "").sum()),
            "feed": feed,
            "dates": {date: int(trips[date].sum()) for date in DATES},
            "scope": "published scheduled local bus services; no inferred realised trips",
        }
        (dest / "subset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(json.dumps(audit), flush=True)
        del trips, times, shape_table, shapes, stops
        gc.collect()
