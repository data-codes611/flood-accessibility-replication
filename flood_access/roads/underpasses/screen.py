"""Summarise priority shifts, preserving positive ties at the fifth place."""
import numpy as np
import pandas as pd

from . import CENTRES, INPUTS, OUTPUT


def rankset(a, k):
    pos = a[a > 0]
    return set(pos.index[pos >= pos.nlargest(k).min() - 1e-8])


def run():
    rows = []
    details = []
    counts = []
    for city in CENTRES:
        a = pd.read_csv(OUTPUT / f"{city}_scores.csv.gz")
        info = pd.read_csv(INPUTS / f"{city}_sites.csv")
        cov = pd.read_csv(OUTPUT / f"{city}_coverage.csv").iloc[0]
        assert (
            len(a) == cov.sites * 312
            and not a.duplicated(["site", "destination", "rule", "shift", "cap"]).any()
        )
        assert (a.total >= 0).all() and np.allclose(
            a.total, a.finite + a.cut, rtol=1e-10, atol=1e-7
        )
        assert (a.lost <= a.affected + 1e-5).all()
        for (dst, cap, rule), d in a.groupby(["destination", "cap", "rule"]):
            for part in ("total", "finite"):
                m = d.pivot(index="site", columns="shift", values=part)
                primary = dst == "health" and cap == 10000 and rule == "nearest"
                first = rankset(m[-1], 1)
                lst = rankset(m[-1], 5)
                assert len(first) > 0
                hits = {s: 0 for s in m.index}
                wins = hits.copy()
                for shift in range(25):
                    v = m[shift]
                    lead = rankset(v, 1)
                    keep = rankset(v, 5)
                    overlap = len(keep & lst)
                    rows.append(
                        [
                            city,
                            dst,
                            cap,
                            rule,
                            part,
                            shift,
                            shift // 5 * 100,
                            shift % 5 * 100,
                            len(lst),
                            len(keep),
                            overlap,
                            len(first),
                            len(lead),
                            len(first & lead),
                            len(keep & first),
                            len(keep | lst),
                            int((v > 0).sum()),
                            int(((m[-1] > 0) & (v == 0)).sum()),
                        ]
                    )
                    for s in keep:
                        hits[s] += 1
                    for s in lead:
                        wins[s] += 1
                if primary:
                    for site in m.index:
                        r = info[info.site == site].iloc[0]
                        v = m.loc[site]
                        row = d[(d.site == site) & (d["shift"] == -1)].iloc[0]
                        details.append(
                            [
                                city,
                                site,
                                r.road,
                                r.lon,
                                r.lat,
                                part,
                                v[-1],
                                row.cut,
                                row.finite,
                                int((m[-1] > v[-1] + 1e-8).sum() + 1),
                                int((m[-1] >= v[-1] - 1e-8).sum()),
                                int(site in lst),
                                int(site in first),
                                hits[site],
                                wins[site],
                                v.loc[0:24].gt(0).sum(),
                                v.loc[0:24].min(),
                                v.loc[0:24].median(),
                                v.loc[0:24].max(),
                                row.affected,
                                row.lost,
                            ]
                        )
                    counts.append(
                        [
                            city,
                            part,
                            int((m[-1] > 0).sum()),
                            int((m[-1] == 0).sum()),
                            len(lst),
                            sum(x > 0 for x in hits.values()),
                            sum(x == 25 for x in hits.values()),
                            sum(x > 0 for x in wins.values()),
                        ]
                    )
    b = pd.DataFrame(
        rows,
        columns="city destination cap rule component shift row_m col_m fine_n coarse_n shared fine_top_n coarse_top_n same_leader leader_shortlisted union_n positive missing".split(),
    )
    h = pd.DataFrame(
        details,
        columns="city site road lon lat component at100 cut finite best_rank last_rank top5 leader times_selected times_first times_positive lowest median highest affected disconnected".split(),
    )
    z = pd.DataFrame(
        counts,
        columns="city component positive zero fine_n union_n always lead_union".split(),
    )
    b.to_csv(OUTPUT / "alignments.csv", index=False)
    h.to_csv(OUTPUT / "priorities.csv", index=False, encoding="utf-8-sig")
    z.to_csv(OUTPUT / "lists.csv", index=False)
    main = b[(b.destination == "health") & (b.cap == 10000) & (b.rule == "nearest")]
    print(
        main.groupby(["city", "component"])
        .agg(
            {
                "shared": ["min", "mean", "max"],
                "fine_n": "max",
                "coarse_n": ["min", "max"],
                "same_leader": "sum",
                "leader_shortlisted": "sum",
            }
        )
        .to_string()
    )
    print(z.to_string(index=False))
    print(
        h[h.leader == 1][
            [
                "city",
                "site",
                "component",
                "road",
                "at100",
                "times_selected",
                "times_first",
            ]
        ]
        .round(1)
        .to_string(index=False)
    )
    assert len(b) == 600 * len(CENTRES)
