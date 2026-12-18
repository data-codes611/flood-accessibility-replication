"""Mass-controlled OA refinement using official exact-fit geography and Census counts."""

import json
import zipfile

import numpy as np
import pandas as pd

from flood_access.inputs.connections import snap
from flood_access.inputs.sources import CITIES, OGL, RAW, TO_BNG, retrieve
from flood_access.routing.multimodal import load_city

LOOKUP = "https://services1.arcgis.com/ESMARspQHYMw9BZ9/arcgis/rest/services/OA_LSOA_MSOA_EW_DEC_2021_LU_v3/FeatureServer/0/query"
CENTROIDS = "https://services-eu1.arcgis.com/6BsumkdKnml1ntNV/arcgis/rest/services/2021_OA_Population_Weighted_Centroid/FeatureServer/0/query"


def query_batches(city, kind, codes, field, url, fields, batch):
    features = []
    for i in range(0, len(codes), batch):
        where = field + " IN (" + ",".join("'" + v + "'" for v in codes[i : i + batch]) + ")"
        name = f"{city}_oa_{kind}_{i // batch}.json"
        params = {
            "f": "json" if kind == "lookup" else "geojson",
            "where": where,
            "outFields": fields,
            "returnGeometry": "false" if kind == "lookup" else "true",
            "outSR": 4326,
            "resultRecordCount": 1000,
        }
        retrieve(name, url, OGL, params=params)
        data = json.loads((RAW / name).read_text(encoding="utf-8"))
        assert not data.get("exceededTransferLimit", False)
        features.extend(data["features"])
    return features


def prepare_city(city, census):
    model = load_city(city)
    parents = model["origins"].loc[model["origins"].primary].copy()
    d = model["directory"]
    codes = parents.CODE.tolist()
    lookup = query_batches(city, "lookup", codes, "LSOA21CD", LOOKUP, "OA21CD,LSOA21CD", 50)
    relation = pd.DataFrame([f["attributes"] for f in lookup])
    assert relation.OA21CD.is_unique and set(relation.LSOA21CD) == set(codes)
    features = query_batches(
        city, "centroids", relation.OA21CD.tolist(), "CODE", CENTROIDS, "CODE", 50
    )
    records = []
    for feature in features:
        x, y = TO_BNG.transform(*feature["geometry"]["coordinates"])
        records.append({"CODE": feature["properties"]["CODE"], "x": x, "y": y})
    frame = pd.DataFrame(records)
    assert frame.CODE.is_unique and set(frame.CODE) == set(relation.OA21CD)
    frame = frame.merge(relation, left_on="CODE", right_on="OA21CD", validate="one_to_one").drop(
        columns="OA21CD"
    )
    frame = frame.merge(census, on="CODE", validate="one_to_one")
    assert len(frame) == len(relation)
    for mode in ["walk", "car", "cycle"]:
        snap(frame, model["net"], mode)
    within = np.max(abs(frame[["x", "y"]].values - model["centre"]), axis=1) <= 7900
    frame["supported"] = within & (frame.walk_snap_m <= 200) & (frame.car_snap_m <= 200)
    records = []
    frame["no_car_households"] = 0.0
    frame["households"] = 0.0
    frame["primary"] = False
    parents["paired"] = False
    for index, parent in parents.iterrows():
        mask = frame.LSOA21CD == parent.CODE
        child = frame.loc[mask]
        assert len(child) > 0
        raw_no = float(child.no_car_raw.sum())
        raw_has = float((child.households_raw - child.no_car_raw).sum())
        target_no = float(parent.no_car_households)
        target_has = float(parent.households - parent.no_car_households)
        positive = child.households_raw > 0
        supported = bool(
            child.loc[positive, "supported"].all()
            and parent.walk_snap_m <= 200
            and parent.car_snap_m <= 200
        )
        supported &= (raw_no > 0 or target_no == 0) and (raw_has > 0 or target_has == 0)
        scale_no = target_no / raw_no if raw_no > 0 else 0.0
        scale_has = target_has / raw_has if raw_has > 0 else 0.0
        nc = child.no_car_raw.values * scale_no
        hc = (child.households_raw - child.no_car_raw).values * scale_has
        frame.loc[mask, "no_car_households"] = nc
        frame.loc[mask, "households"] = nc + hc
        frame.loc[mask, "primary"] = supported & positive.values
        parents.loc[index, "paired"] = supported
        records.append(
            {
                "CODE": parent.CODE,
                "children": len(child),
                "paired_supported": supported,
                "lsoa_no_car": target_no,
                "oa_raw_no_car": raw_no,
                "no_car_scale": scale_no,
                "lsoa_households": float(parent.households),
                "oa_raw_households": float(child.households_raw.sum()),
                "has_car_scale": scale_has,
                "unsupported_positive_household_children": int((positive & ~child.supported).sum()),
            }
        )
        if supported:
            assert (
                abs(nc.sum() - target_no) < 1e-6 and abs((nc + hc).sum() - parent.households) < 1e-6
            )
    assert np.isfinite(frame[["no_car_households", "households"]]).all().all()
    assert (
        (frame.no_car_households >= 0) & (frame.no_car_households <= frame.households + 1e-8)
    ).all()
    frame.to_csv(d / "oa_origins.csv", index=False)
    pd.DataFrame(records).to_csv(d / "oa_parent_calibration.csv", index=False)
    parents["primary"] = parents.paired
    parents.to_csv(d / "paired_lsoa_origins.csv", index=False)
    fine = frame.loc[frame.primary]
    coarse = parents.loc[parents.primary]
    assert abs(fine.no_car_households.sum() - coarse.no_car_households.sum()) < 1e-5
    assert abs(fine.households.sum() - coarse.households.sum()) < 1e-5
    audit = {
        "city": city,
        "original_primary_lsoas": len(parents),
        "paired_lsoas": len(coarse),
        "fine_supported_oa_centroids": len(fine),
        "all_child_oa_centroids": len(frame),
        "paired_no_car_household_weight": float(fine.no_car_households.sum()),
        "excluded_original_no_car_weight": float(
            parents.loc[~parents.primary, "no_car_households"].sum()
        ),
        "max_absolute_raw_household_difference_by_parent": max(
            abs(r["oa_raw_households"] - r["lsoa_households"]) for r in records
        ),
        "calibration": "No-car and has-car category weights calibrated separately to the same official LSOA totals; raw OA counts retained. Not individual household locations.",
        "support": "Whole parents excluded from paired comparison if any populated child lacks a <=200m walk/car connector or lies beyond the 7.9km supported window.",
    }
    (d / "origin_refinement_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit), flush=True)


def refine():
    with zipfile.ZipFile(RAW / "vehicles.zip") as z:
        census = pd.read_csv(z.open("census2021-ts045-oa.csv"))
    census = census.rename(
        columns={
            "geography code": "CODE",
            "Number of cars or vans: Total: All households": "households_raw",
            "Number of cars or vans: No cars or vans in household": "no_car_raw",
        }
    )[["CODE", "households_raw", "no_car_raw"]]
    assert (
        census.CODE.is_unique
        and ((census.no_car_raw >= 0) & (census.no_car_raw <= census.households_raw)).all()
    )
    for city in CITIES:
        prepare_city(city, census)
