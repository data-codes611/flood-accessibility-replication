"""Select with coarse grids only and reappraise against one fine-grid objective."""
import pandas as pd

from . import CENTRES, OUTPUT
from .screen import rankset


def check():
    rows, groups = [], []
    for city in CENTRES:
        df = pd.read_csv(OUTPUT / (city + "_scores.csv.gz"))
        for (service, rule, cap), g in df.groupby(["destination", "rule", "cap"]):
            v = g.pivot(index="site", columns="shift", values="total")
            r = g.pivot(index="site", columns="shift", values="finite")
            coarse = v.drop(columns=-1)
            lists = [rankset(coarse[a], 5) for a in range(25)]
            count = pd.Series(
                [s for shortlist in lists for s in shortlist]
            ).value_counts()
            ranking = pd.DataFrame(
                {"count": count, "mean": coarse.mean(axis=1)}
            ).fillna(0)
            ranking = ranking.sort_values(["count", "mean"], ascending=False)
            assert ranking.iloc[4]["count"] > 0 and not ranking.iloc[4].equals(
                ranking.iloc[5]
            )
            pick = ranking.index[:5].tolist()
            target = rankset(v[-1], 1)
            assert len(target) == 1
            fine = next(iter(target))

            def gap(ids):
                return 100 * (1 - v.loc[list(ids), -1].max() / v.loc[fine, -1])

            group = [city, service, rule, cap]
            groups.append(
                group
                + [
                    fine,
                    1 + ranking.index.get_loc(fine),
                    int(fine in pick),
                    gap(pick),
                    len(set(pick) & rankset(v[-1], 5)),
                    *pick,
                ]
            )
            for a, t5 in enumerate(lists):
                total = coarse[a]
                f5 = rankset(r[a], 5)
                rank = 1 + int((total > total.loc[fine] + 1e-8).sum())
                last = int((total >= total.loc[fine] - 1e-8).sum())
                first = rankset(total, 1)
                three = rankset(total, 3)
                g1, g3, g5 = gap(first), gap(three), gap(t5)
                assert 0 <= g5 <= g3 <= g1 <= 100 and (fine not in t5 or g5 == 0)
                rows.append(
                    group
                    + [
                        a,
                        fine,
                        rank,
                        last,
                        len(t5),
                        int(fine in t5),
                        len(f5),
                        int(fine in f5),
                        len(first),
                        len(three),
                        int(fine in three),
                        g1,
                        g3,
                        g5,
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns="city destination rule cap shift fine_target rank_low rank_high total_n total_hit route_n route_hit first_n three_n three_hit gap1 gap3 gap5".split(),
    )
    picks = pd.DataFrame(
        groups,
        columns="city destination rule cap fine_target vote_rank vote_hit vote_gap shared pick1 pick2 pick3 pick4 pick5".split(),
    )
    assert len(df) == 1200 and len(picks) == 48
    df.to_csv(OUTPUT / "checks.csv", index=False)
    picks.to_csv(OUTPUT / "review.csv", index=False)
    print(df.groupby(["destination", "rule", "cap"])[["total_hit", "route_hit"]].sum())
