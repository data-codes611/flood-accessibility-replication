"""Service-specific gains and project choices across planning settings."""

import numpy as np
import pandas as pd

from flood_access.evaluation.common import CITY, OUT, REPS, city_data

SERVICES = ["GP", "Pharmacy", "Food", "Hospital"]


def score(data, services=(0, 1, 2), scope="train"):
    case = np.arange(9) % 2 == 0 if scope == "train" else np.arange(9) % 2 == 1
    v = data["values"]
    columns = []
    for gi, wi in [(0, 0), (1, 0), (0, 3), (1, 3)]:
        columns.append(v[:, gi, :, :, 0, 1, wi][:, services, :][:, :, case].mean(axis=(1, 2)) * 60)
    result = np.stack(columns, axis=1)
    assert result.shape == (len(data["universe"]) + 1, 4) and np.all(result[0] == 0)
    return result


def run():
    pairs = []
    gaps = []
    records = []
    frequency = []
    flows = []
    for city in CITY:
        d = city_data(city)
        v = d["values"]
        t = d["universe"]
        for si in range(4):
            coarse = v[1:, 0, si, :, 0, 1, 0][:, ::2].mean(axis=1) * 60
            fine = v[1:, 1, si, :, 0, 1, 3][:, ::2].mean(axis=1) * 60
            valid = np.isfinite(coarse) & np.isfinite(fine)
            for project, a, b in zip(
                d["universe"].project.values[valid], coarse[valid], fine[valid]
            ):
                pairs.append(
                    {
                        "city": city,
                        "service": SERVICES[si],
                        "project": project,
                        "coarse_seconds": a,
                        "fine_seconds": b,
                    }
                )

        q = score(d)
        gaps.append(
            t[["project", "x", "y", "protected_length_m"]].assign(
                city=city,
                fine_gain_seconds=q[1:, 3],
                fine_minus_coarse_gain_seconds=q[1:, 3] - q[1:, 0],
            )
        )
        f = d["decisions"].query("aggregate=='daily3' and weight=='no_car_households'")
        f = f.loc[f.objective.isin(REPS)]
        assert len(f) == 108
        counts = (
            f.loc[f.project >= 0]
            .groupby("project")
            .objective.agg(selection_count="size", representations="nunique")
        )
        frequency.append(
            t[["project", "x", "y"]]
            .merge(counts, on="project")
            .assign(city=city, no_action_selections_city=int((f.project < 0).sum()))
        )
        paths = []
        for keys, g in f.groupby(["cap_seconds", "budget_m", "cost_convention"]):
            g = g.set_index("objective")
            base = int(g.loc["LSOA_point", "project"])
            states = []
            for rep, objective in zip(["CP", "CE", "FP", "FE"], REPS):
                row = g.loc[objective]
                gain = row["train_" + objective]
                state = 2 if gain <= 1e-8 else (0 if int(row.project) == base else 1)
                states.append(state)
                records.append(
                    {
                        "city": city,
                        "cap_seconds": keys[0],
                        "budget_m": keys[1],
                        "cost": keys[2],
                        "representation": rep,
                        "project": int(row.project),
                        "state": ["Original", "Changed", "Zero"][state],
                    }
                )
            paths.append(states)
        a = np.asarray(paths)
        assert a.shape == (27, 4)

        counts = np.array([np.bincount(col, minlength=3) for col in a.T])
        for col in range(3):
            transitions = np.zeros((3, 3), int)
            for p in a:
                transitions[p[col], p[col + 1]] += 1
            assert np.array_equal(transitions.sum(axis=1), counts[col])
            assert np.array_equal(transitions.sum(axis=0), counts[col + 1])

            for (left, right), n in np.ndenumerate(transitions):
                flows.append({"city": city, "stage": col, "from": left, "to": right, "count": n})
    pd.DataFrame(pairs).to_csv(OUT / "service_gains.csv", index=False)
    pd.concat(gaps).to_csv(OUT / "project_gains.csv", index=False)
    pd.concat(frequency).to_csv(OUT / "selection_frequency.csv", index=False)
    pd.DataFrame(records).to_csv(OUT / "decision_states.csv", index=False)
    pd.DataFrame(flows).to_csv(OUT / "transition_counts.csv", index=False)
