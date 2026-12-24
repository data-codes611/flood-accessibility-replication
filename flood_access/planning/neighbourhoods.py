import numpy as np
import pandas as pd
from ..inputs.entrances import entrance_representation
from .cohort import load_paired, paired_weights
from .projects import SERVICES, projects, solve, window
from ..routing.services import cases, closures
from ..inputs.timetables import timetables


def trace(source, out, choices):
    city = "york"
    selected = choices.loc[
        (choices.scope == "daily3")
        & (choices.window == 60)
        & choices.objective.isin(["LSOA_entrance", "OA_entrance"])
    ]
    with timetables(source, city, out) as directory:
        model = load_paired(city, directory / "processed" / city)
        model["facilities"], _ = entrance_representation(model, directory / "raw")
    origins = model["origins"]
    weights = paired_weights(model)
    _, groups = projects(model)
    with np.load(out / f"{city}_values.npz") as cache:
        recorded = cache["values"]
    rows = []
    for site in selected.project.unique():
        if site < 0:
            continue
        edges = groups[site]
        for i, case in enumerate(cases(model)[:-1]):
            mask = closures(model, case)
            if not mask[edges].any():
                continue
            protected = mask.copy()
            protected[edges] = False
            for j, service in enumerate(SERVICES[:3]):
                before = solve(model, mask, service)["lc"]
                after = solve(model, protected, service)["lc"]
                gain = window(after, 3600) - window(before, 3600)
                assert gain.min(initial=0) > -1e-7
                np.testing.assert_allclose(
                    weights @ gain, recorded[site + 1, 1, j, i, 0, 1], atol=1e-7
                )
                parents = origins.loc[gain > 1e-7, "LSOA21CD"]
                keep = origins.LSOA21CD.isin(parents)
                if keep.any():
                    affected = origins.loc[
                        keep, ["LSOA21CD", "CODE", "origin_level", "no_car_households"]
                    ]
                    rows.append(
                        affected.assign(
                            project=site,
                            case=case["name"],
                            service=service,
                            reopened=mask[edges].sum(),
                            before_seconds=before[keep],
                            after_seconds=after[keep],
                            gain_minutes=gain[keep],
                        )
                    )
    pd.concat(rows, ignore_index=True).to_csv(out / "neighbourhoods.csv", index=False)
