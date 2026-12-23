"""Rank by scale and check recurrence without adding later sites to the earlier lists."""
import numpy as np
import pandas as pd

from . import CITIES_WITH_BEIJING, INPUTS, OUTPUT


def table(city):
    return pd.read_csv(OUTPUT / (city + "_scores.csv"))


def shortlist(group, scale, number=5):
    order = group.sort_values(scale, ascending=False)
    return set(order.index[order[scale] >= order[scale].iloc[number - 1] - 1e-8])


def ranks(s, p):
    return (int((s > s[p] + 1e-8).sum() + 1), int((s >= s[p] - 1e-8).sum()))


def reweight():
    a = pd.read_csv(INPUTS / "weights.csv")
    out = a[["city", "aggregate", "cap_seconds"]].copy()
    for key in ("households", "no_car_households"):
        out[key + "_change"] = (a[key + "_LSOA_point"] != a[key + "_OA_point"]).astype(
            int
        )
    out["switch_weight"] = (
        a.households_OA_point != a.no_car_households_OA_point
    ).astype(int)
    assert len(out) == 30
    out.to_csv(OUTPUT / "weight_comparison.csv", index=False)
    print(out.iloc[:, 3:].sum().to_dict())


def run():
    reweight()
    sites = pd.read_csv(INPUTS / "sites.csv").set_index("site")
    screen = pd.read_csv(INPUTS / "screen.csv")
    districts = pd.read_csv(INPUTS / "districts.csv").set_index("site")
    matched = screen[screen.decision == "matched"]
    counts = matched.groupby(["site", "year"]).size().unstack(fill_value=0)
    assert set(counts.index) == set(sites.index) == set(districts.index)
    assert (districts.report == districts.osm).all()
    np.testing.assert_array_equal(
        counts.loc[sites.index].values, sites[counts.columns.astype(str)].values
    )
    assert (sites.prior == (sites["2023"] + sites["2024"] > 0)).all()
    assert (sites.later == (sites["2025"] > 0)).all()
    compare = []
    years = []
    paired = []
    for city in CITIES_WITH_BEIJING:
        x = table(city)
        assert (x.person_km >= 0).all() and np.allclose(
            x.person_km, x.detour_km + x.beyond_km + x.cut_km
        )
        for (attach, service, cap), t in x.groupby(["attachment", "service", "cap"]):
            full = t.pivot(index="site", columns="scale", values="person_km")
            m = full[sites.prior.reindex(full.index)] if city == "beijing" else full
            common = dict(city=city, attachment=attach, service=service, cap=cap)
            fine = m[100].idxmax()
            assert (m.max() > 0).all()
            mask = city == "beijing"
            for sc in (100, 500, 1000):
                p = m[sc].idxmax()
                winners = sorted(shortlist(m, sc, 1))
                assert ranks(m[100], fine) == (1, 1)
                low, high = m.loc[winners, 100].min(), m.loc[winners, 100].max()
                r0, r1 = ranks(m[sc], fine)
                top5 = shortlist(m, sc)
                ad = t[(t.scale == sc) & (t.site == p)].iloc[0]
                compare.append(
                    dict(
                        **common,
                        scale=sc,
                        n=len(m),
                        positive=int((m[sc] > 0).sum()),
                        winner=" ".join(map(str, winners)),
                        n_first=len(winners),
                        fine_winner=fine,
                        changed=int(fine not in winners),
                        fine_rank_low=r0,
                        fine_rank_high=r1,
                        shared_five=len(top5 & shortlist(m, 100)),
                        top_benefit=m.at[p, sc],
                        fine_min=low,
                        fine_max=high,
                        fine_best=m.at[fine, 100],
                        gap_percent=100 * (1 - high / m.at[fine, 100]),
                        gap_max=100 * (1 - low / m.at[fine, 100]),
                        cut_share=ad.cut_km / ad.person_km
                        if len(winners) == 1
                        else None,
                        shortlist_size=len(top5),
                        coarse_zero_for_fine_positive=int(
                            ((m[100] > 0) & (m[sc] == 0)).sum()
                        ),
                        fine_zero_for_coarse_positive=int(
                            ((m[100] == 0) & (m[sc] > 0)).sum()
                        ),
                        best_five=" ".join(
                            map(
                                str,
                                m.sort_values(sc, ascending=False)
                                .loc[lambda a: a.index.isin(top5)]
                                .index,
                            )
                        )
                    )
                )
                if mask:
                    later = set(sites.index[sites.later])
                    repeat = later & set(m.index)
                    for k in (1, 5):
                        ids = shortlist(m, sc, k)
                        overlap = ids & later
                        years.append(
                            dict(
                                **common,
                                scale=sc,
                                shortlist=k,
                                prior_n=len(m),
                                later_n=len(later),
                                repeat_n=len(repeat),
                                shared=len(overlap),
                                repeated_sites=" ".join(map(str, sorted(overlap))),
                                fine_score_of_hits=full.loc[list(overlap), 100].sum(),
                                fine_score_of_later=full.loc[list(later), 100].sum()
                            )
                        )
                    for site in full.index:
                        e = site in m.index
                        lo, hi = ranks(m[sc], site) if e else (None, None)
                        paired.append(
                            dict(
                                **common,
                                scale=sc,
                                road=sites.at[site, "road"],
                                site=site,
                                prior=e,
                                later=site in later,
                                score=full.at[site, sc],
                                rank_low=lo,
                                rank_high=hi
                            )
                        )
    for name, rows in [
        ("comparison", compare),
        ("temporal", years),
        ("beijing_ranks", paired),
    ]:
        pd.DataFrame(rows).to_csv(
            OUTPUT / (name + ".csv"), index=False, encoding="utf-8-sig"
        )
    df = pd.DataFrame(compare)
    assert len(df) == 216 and len(paired) == 792
    print(
        df.query('service=="health" and cap==10000 and scale==500')[
            [
                "city",
                "attachment",
                "n",
                "positive",
                "winner",
                "fine_winner",
                "fine_rank_low",
                "fine_rank_high",
                "shared_five",
                "gap_percent",
                "cut_share",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(df.groupby(["scale", "attachment"]).changed.sum())
    print(
        pd.DataFrame(years).query('service=="health" and cap==10000 and shortlist==5')[
            ["attachment", "scale", "shared", "repeated_sites"]
        ]
    )
