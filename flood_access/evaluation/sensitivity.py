from flood_access import ROOT
from flood_access.evaluation.common import CITY, city_data, csv, js, save


def support_and_sensitivity():
    support = []
    performance = []
    profiles = {}
    for city in CITY:
        a = js(ROOT / f"data/processed/{city}/origin_refinement_audit.json")
        b = js(ROOT / f"results/paired_scan/{city}_audit.json")
        c = js(ROOT / f"results/robustness/{city}_audit.json")
        o = city_data(city)["origins"]
        hh = o.loc[o.origin_level.eq("lsoa"), "households"].sum()
        support.append(
            {
                "city": city.title(),
                "original": a["original_primary_lsoas"],
                "paired": a["paired_lsoas"],
                "excluded": a["original_primary_lsoas"] - a["paired_lsoas"],
                "all_oa": a["all_child_oa_centroids"],
                "paired_oa": a["fine_supported_oa_centroids"],
                "households": hh,
                "retained_nc": a["paired_no_car_household_weight"],
                "excluded_nc": a["excluded_original_no_car_weight"],
                "excluded_pct": a["excluded_original_no_car_weight"]
                / (a["paired_no_car_household_weight"] + a["excluded_original_no_car_weight"])
                * 100,
            }
        )
        performance.append(
            {
                "city": city.title(),
                "projects": b["projects"],
                "evaluated": b["evaluated"],
                "calls": b["calls"],
                "scan_time": b["runtime_seconds"],
                "scan_peak": b["peak_memory_mib"],
                "fixed_projects": len(c["physical_projects"]),
                "stress_rows": c["rows"],
                "stress_time": c["runtime_seconds"],
                "stress_peak": c["peak_memory_mib"],
                "negative_states": c["negative_origin_gain_states"],
            }
        )
        main = (
            city_data(city)["decisions"]
            .query(
                "aggregate=='daily3' and weight=='no_car_households' and cap_seconds==3600 and budget_m==1000 and cost_convention=='risk_length' and objective=='OA_entrance'"
            )
            .iloc[0]
        )
        p = csv(ROOT / f"results/robustness/{city}_selected_project_profiles.csv")
        q = (
            p.loc[p.project.eq(main.project) & p.weight.eq("OA_no_car") & p.service.ne("hospital")]
            .groupby("profile")
            .gain_minutes.mean()
        )
        assert len(q) == 14
        profiles[city] = q
    save(
        "cohort_support",
        support,
        [
            "city",
            "original",
            "paired",
            "excluded",
            "all_oa",
            "paired_oa",
            "households",
            "retained_nc",
            "excluded_nc",
            "excluded_pct",
        ],
        [
            "original",
            "paired",
            "excluded",
            "all_oa",
            "paired_oa",
            "households",
            "retained_nc",
            "excluded_nc",
        ],
    )
    labels = {
        "primary": "Primary",
        "connectors_64_optimistic": "64-node optimistic",
        "midday_1230": "Midday",
        "evening_1730": "Evening",
        "saturday": "Saturday",
        "slow_walk_08": "Slow walking",
        "whole_trip_cancellation": "Whole-trip cancellation",
        "bus_detours": "Bus detours",
        "depth_02": "Depth 0.20 m",
        "depth_06": "Depth 0.60 m",
        "facility_unavailability": "Facility unavailable",
        "boundary_optimistic": "Boundary optimistic",
        "rail_optimistic": "Rail optimistic",
        "cycling_available_union": "Cycling union",
    }
    rows = []
    for name, label in labels.items():
        record = {"profile": label}
        for city, q in profiles.items():
            record[city + "_gain"] = q[name] * 60000
            record[city + "_retention"] = q[name] / q["primary"] * 100
        rows.append(record)
    save(
        "assumption_sensitivity",
        rows,
        [
            "profile",
            "bristol_gain",
            "york_gain",
            "leicester_gain",
            "nottingham_gain",
            "sheffield_gain",
            "bristol_retention",
            "york_retention",
            "leicester_retention",
            "nottingham_retention",
            "sheffield_retention",
        ],
        [],
    )
    p = csv(ROOT / "results/connector_sweep/york_access_links.csv")
    rows = []
    for k in [1, 2, 4, 8, 16, 64]:
        for side in ["both"] if k == 1 else ["origin", "facility", "both"]:
            record = {"side": side.title(), "k": k}
            for project, weight, prefix in [
                (44, "LSOA_no_car", "coarse"),
                (100, "OA_no_car", "fine"),
            ]:
                use = p.loc[
                    p.side.eq(side)
                    & p.k.eq(k)
                    & p.project.eq(project)
                    & p.weight.eq(weight)
                    & p.service.ne("hospital")
                ]
                base = p.loc[
                    p.side.eq("both")
                    & p.k.eq(1)
                    & p.project.eq(project)
                    & p.weight.eq(weight)
                    & p.service.ne("hospital")
                ]
                for train, label in [(True, "train"), (False, "held")]:
                    gain = use.loc[use.train.eq(train), "gain_minutes"].mean()
                    b = base.loc[base.train.eq(train), "gain_minutes"].mean()
                    assert b > 0
                    record[prefix + "_" + label] = gain * 60000
                    record[prefix + "_" + label + "_ret"] = gain / b * 100
            rows.append(record)
    save(
        "york_connections",
        rows,
        [
            "side",
            "k",
            "coarse_train",
            "coarse_held",
            "fine_train",
            "fine_held",
            "coarse_train_ret",
            "coarse_held_ret",
            "fine_train_ret",
            "fine_held_ret",
        ],
        ["k"],
    )
    save(
        "computation_audit",
        performance,
        [
            "city",
            "projects",
            "evaluated",
            "calls",
            "scan_time",
            "scan_peak",
            "fixed_projects",
            "stress_rows",
            "stress_time",
            "stress_peak",
            "negative_states",
        ],
        ["projects", "evaluated", "calls", "fixed_projects", "stress_rows", "negative_states"],
    )
