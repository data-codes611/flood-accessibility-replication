from flood_access import ROOT
from flood_access.evaluation.common import (
    CITY,
    SCOPES,
    city_data,
    comparison,
    csv,
    save,
)


def costs_and_car_bounds():
    matched = csv(ROOT / "results/cost_scale/feasibility_matched_decisions.csv")
    rows = []
    carrows = []
    for city in CITY:
        d = city_data(city)
        for scope in SCOPES:
            _, _train, _held, _, _, primary = comparison(city, scope, 3600)
            fine_h = float(primary.loc["OA_entrance", "holdout_OA_entrance"]) * 60000
            for budget in [500, 1000, 2000]:
                m = matched.loc[
                    matched.city.eq(city)
                    & matched["aggregate"].eq(scope)
                    & matched.risk_budget_reference_m.eq(budget)
                    & matched.cost_convention.eq("whole_cell_length")
                ].set_index("representation")
                assert len(m) == 4
                z = d["decisions"]
                z = z.loc[
                    z["aggregate"].eq(scope)
                    & z.weight.eq("no_car_households")
                    & z.cap_seconds.eq(3600)
                    & z.budget_m.eq(budget)
                    & z.objective.eq("OA_entrance")
                ].set_index("cost_convention")
                rows.append(
                    {
                        "city": city.title(),
                        "scope": scope,
                        "budget": budget,
                        "risk_n": z.loc["risk_length", "feasible_count"],
                        "whole_n": z.loc["whole_cell_length", "feasible_count"],
                        "double_n": z.loc["walk_links_double_cost", "feasible_count"],
                        "whole_fixed_h": z.loc["whole_cell_length", "holdout_OA_entrance"] * 60000,
                        "whole_limit": m.loc["OA_entrance", "normalized_resource_limit_m"],
                        "matched_n": m.loc["OA_entrance", "actual_feasible_count"],
                        "matched_cp_h": m.loc["LSOA_point", "holdout_OA_entrance_gain_minutes"]
                        * 60000,
                        "matched_fe_h": m.loc["OA_entrance", "holdout_OA_entrance_gain_minutes"]
                        * 60000,
                    }
                )
            t = d["car_ties"]
            t = t.loc[
                t["aggregate"].eq(scope)
                & t.weight.eq("no_car_households")
                & t.cap_seconds.eq(3600)
                & t.budget_m.eq(1000)
                & t.cost_convention.eq("risk_length")
            ]
            assert len(t) == 5
            for row in t.itertuples():
                carrows.append(
                    {
                        "city": city.title(),
                        "scope": scope,
                        "epsilon": row.epsilon_car_minutes * 60000,
                        "n": row.near_best_count,
                        "car_best": row.best_car_train_minutes * 60000,
                        "train_min": row.train_LC_min * 60000,
                        "train_max": row.train_LC_max * 60000,
                        "held_min": row.holdout_LC_min * 60000,
                        "held_max": row.holdout_LC_max * 60000,
                        "fine_h": fine_h,
                    }
                )
    save(
        "cost_scales",
        rows,
        [
            "city",
            "scope",
            "budget",
            "risk_n",
            "whole_n",
            "double_n",
            "whole_fixed_h",
            "whole_limit",
            "matched_n",
            "matched_cp_h",
            "matched_fe_h",
        ],
        ["budget", "risk_n", "whole_n", "double_n", "matched_n"],
    )
    save(
        "car_near_optima",
        carrows,
        [
            "city",
            "scope",
            "epsilon",
            "n",
            "car_best",
            "train_min",
            "train_max",
            "held_min",
            "held_max",
            "fine_h",
        ],
        ["n"],
    )
