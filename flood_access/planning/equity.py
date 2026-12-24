import numpy as np
import pandas as pd


def compare(choices, output):
    decisions = pd.concat(choices, ignore_index=True)
    assert len(decisions) == 210
    decisions.to_csv(output / "decisions.csv", index=False)
    ids = ["city", "scope", "window"]
    choices = decisions.pivot(index=ids, columns="objective", values="project")
    assert len(choices) == 30 and not choices.isna().any().any()
    origins = (choices.LSOA_point != choices.OA_point, choices.LSOA_entrance != choices.OA_entrance)
    doors = (choices.LSOA_point != choices.LSOA_entrance, choices.OA_point != choices.OA_entrance)
    switches = pd.DataFrame(dict(point=origins[0], entrance=origins[1], LSOA=doors[0], OA=doors[1]))
    switches.to_csv(output / "switches.csv")
    gains = decisions.pivot(index=ids, columns="objective", values="household_hours")
    reference = decisions[decisions.objective == "OA_entrance"].set_index(ids)
    effect = gains[["LSOA_point", "hazard", "car_OA_entrance", "robust_four"]].rsub(
        gains.OA_entrance, axis=0
    )
    group = ids[:2]
    summary = reference.groupby(level=group)[["households", "length"]].mean()
    summary = summary.join(gains.OA_entrance.unstack("window")).join(
        effect.groupby(level=group).mean()
    )
    assert np.isclose(summary.groupby(level="city").households.first().sum(), 205772)
    summary.to_csv(output / "departure_windows.csv")
    print("Changes in project choice", switches.sum().to_dict())
