import numpy as np

from flood_access.evaluation.common import CAPS, CITY, SCOPES, comparison, save


def holdout_and_rules():
    effects = []
    rules = []
    corners = []
    for city in CITY:
        for scope in SCOPES:
            for cap in CAPS:
                d, train, held, lengths, valid, s = comparison(city, scope, cap)
                ci = int(s.loc["LSOA_point", "project"]) + 1
                fi = int(s.loc["OA_entrance", "project"]) + 1
                h = held[:, 3]
                oracle = float(h[valid].max())
                c = h[ci]
                f = h[fi]

                def rank(value, scores=h[valid]):
                    return 1 + int(np.sum(scores > value + 1e-08))

                effects.append(
                    {
                        "city": city.title(),
                        "scope": scope,
                        "window": cap // 60,
                        "coarse_length": lengths[ci],
                        "fine_length": lengths[fi],
                        "coarse_h": c * 60000,
                        "fine_h": f * 60000,
                        "difference": (f - c) * 60000,
                        "oracle": oracle * 60000,
                        "regret_f": max(0.0, oracle - f) * 60000,
                        "rank_c": rank(c),
                        "rank_f": rank(f),
                    }
                )
                assert oracle >= max(c, f) - 1e-08
                car = (
                    d["car_ties"]
                    .query(
                        "aggregate==@scope and weight=='no_car_households' and cap_seconds==@cap and budget_m==1000 and cost_convention=='risk_length' and epsilon_car_minutes==0"
                    )
                    .iloc[0]
                )
                assert car.feasible_count == len(valid)
                hi = int(s.loc["hazard", "project"]) + 1
                ri = int(s.loc["robust_four", "project"]) + 1
                car_i = int(s.loc["car_OA_entrance", "project"]) + 1
                assert (
                    car.near_best_count == 1
                    and abs(car.holdout_LC_min - car.holdout_LC_max) < 1e-08
                )
                assert abs(h[car_i] - car.holdout_LC_min) < 1e-08
                rules.append(
                    {
                        "city": city.title(),
                        "scope": scope,
                        "window": cap // 60,
                        "feasible": len(valid),
                        "hazard_length": lengths[hi],
                        "robust_length": lengths[ri],
                        "car_length": lengths[car_i],
                        "car_train": car.best_car_train_minutes * 60000,
                        "hazard_h": h[hi] * 60000,
                        "robust_h": h[ri] * 60000,
                        "car_h": h[car_i] * 60000,
                        "fine_h": f * 60000,
                    }
                )
                if cap == 3600:
                    for label, index in [("CP", ci), ("FE", fi)]:
                        record = {
                            "city": city.title(),
                            "scope": scope,
                            "selected_in": label,
                            "project": index - 1,
                            "length": lengths[index],
                        }
                        for j, rep in enumerate(["CP", "CE", "FP", "FE"]):
                            record["train_" + rep] = train[index, j] * 60000
                            record["held_" + rep] = held[index, j] * 60000
                        corners.append(record)
                    assert abs(f - c - s.loc["LSOA_point", "reference_holdout_gap_minutes"]) < 1e-08
    save(
        "heldout_consequences",
        effects,
        [
            "city",
            "scope",
            "window",
            "coarse_length",
            "fine_length",
            "coarse_h",
            "fine_h",
            "difference",
            "oracle",
            "regret_f",
            "rank_c",
            "rank_f",
        ],
        ["window", "rank_c", "rank_f"],
    )
    save(
        "planning_rules",
        rules,
        [
            "city",
            "scope",
            "window",
            "feasible",
            "hazard_length",
            "robust_length",
            "car_length",
            "car_train",
            "hazard_h",
            "robust_h",
            "car_h",
            "fine_h",
        ],
        ["window", "feasible"],
    )
    save(
        "four_corners",
        corners,
        [
            "city",
            "scope",
            "selected_in",
            "project",
            "length",
            "train_CP",
            "train_CE",
            "train_FP",
            "train_FE",
            "held_CP",
            "held_CE",
            "held_FP",
            "held_FE",
        ],
        ["project"],
    )
