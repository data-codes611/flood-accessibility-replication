"""Attribute benefits to parent neighbourhoods and compare individual connections."""

import numpy as np
import pandas as pd

from flood_access import RESULTS
from flood_access.evaluation.common import CITY, OUT, city_data

SERVICES = ["GP", "Pharmacy", "Food", "Hospital"]

from flood_access import ROOT
from flood_access.routing.multimodal import cases


def origins():
    d = city_data("york")
    o = d["origins"]
    g = dict(np.load(RESULTS / "mechanisms" / "york_origin_gains.npz"))
    records = []
    for project, parent in [(44, "E01013396"), (100, "E01013369")]:
        ai = list(g["projects"]).index(project)
        gain = g["gains"][ai, 1, :3].mean(axis=0)
        selected = o.LSOA21CD.eq(parent).values
        ci = int(np.argmax(gain * (o.no_car_households.values * selected)[None, :])) // len(o)

        for level in ["lsoa", "oa"]:
            use = np.flatnonzero(selected & o.origin_level.eq(level).values)
            for index in use:
                point = o.iloc[index]
                records.append(
                    {
                        "project": project,
                        "parent": parent,
                        "case": cases({"centre": np.zeros(2)})[ci]["name"],
                        "level": level,
                        "origin": point.CODE,
                        "weight": point.no_car_households,
                        "gain_minutes": float(gain[ci, index]),
                        "x": point.x,
                        "y": point.y,
                    }
                )

    pd.DataFrame(records).to_csv(OUT / "local_origins.csv", index=False)


def facility_connections():
    folder = ROOT / "data" / "processed" / "leicester"
    sites = pd.read_csv(folder / "facilities.csv", dtype={"source_id": str})
    entries = pd.read_csv(folder / "facilities_entrances.csv", dtype={"source_id": str})
    source = "314688908"
    point = sites.loc[sites.source_id.eq(source)].assign(representation="Facility point")
    targets = entries.loc[entries.source_id.str.startswith(source + "_entrance_")].assign(
        representation="Mapped entries"
    )
    columns = ["representation", "source_id", "x", "y", "walk_node", "walk_snap_m"]
    pd.concat([point, targets])[columns].rename(columns={"walk_snap_m": "snap_m"}).to_csv(
        OUT / "facility_connections.csv", index=False
    )


def run():
    records = []
    mapping = []
    for city in CITY:
        d = city_data(city)
        o = d["origins"]
        g = dict(np.load(RESULTS / "mechanisms" / f"{city}_origin_gains.npz"))
        decisions = d["decisions"].query(
            "aggregate=='daily3' and weight=='no_car_households' and cap_seconds==3600 and budget_m==1000 and cost_convention=='risk_length' and objective=='OA_entrance'"
        )
        project = int(decisions.iloc[0].project)
        ai = list(g["projects"]).index(project)
        gain = g["gains"][ai, 1, :3].mean(axis=1)
        use = o.origin_level.eq("oa").values
        mass = o.no_car_households.values * use
        frame = pd.DataFrame((gain * mass).T, columns=SERVICES[:3])
        frame["parent"] = o.LSOA21CD.values
        grouped = frame.groupby("parent")[SERVICES[:3]].sum()
        grouped = grouped.loc[grouped.sum(axis=1) > 1e-8]
        grouped = grouped.loc[grouped.sum(axis=1).sort_values(ascending=False).index]
        keep = list(grouped.index[:5])
        matrix = grouped.loc[keep].T.values
        labels = [f"P{i + 1}" for i in range(len(keep))]
        for label, parent in zip(labels, keep):
            mapping.append({"city": city, "label": label, "parent": parent, "project": project})
        if len(grouped) > 5:
            matrix = np.c_[matrix, grouped.iloc[5:].sum(axis=0).values]
            labels.append("Other")
        total = matrix.sum()
        assert total > 0

        for (i, j), value in np.ndenumerate(matrix):
            if value <= 0:
                continue
            records.append(
                {
                    "city": city,
                    "project": project,
                    "service": SERVICES[i],
                    "parent_label": labels[j],
                    "weighted_window_minutes": value,
                    "share_of_three_service_sum": value / total,
                }
            )
        assert np.isclose(
            sum(r["weighted_window_minutes"] for r in records if r["city"] == city), total
        )
    pd.DataFrame(records).to_csv(OUT / "contributions.csv", index=False)
    pd.DataFrame(mapping).to_csv(OUT / "parent_mapping.csv", index=False)
    origins()
    facility_connections()
