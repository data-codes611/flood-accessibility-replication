import numpy as np
import pandas as pd

from ..inputs.roads import directories, projects
from ..inputs.sources import CITIES, MUNICIPALITIES
from .impacts import missing_benefits, retention, review_depth
from .ranking import benefits, candidates


def matrix(group, sites, metric):
    v = (
        group.pivot(index="site", columns="shift", values=metric)
        .loc[sites.index, range(-1, 25)]
        .to_numpy()
    )
    assert v.shape == (len(sites), 26) and np.isfinite(v).all() and (v >= 0).all()
    return v


def run(source, roads, output):
    root = directories(source)
    output.mkdir(parents=True, exist_ok=True)
    shifts = pd.read_csv(roads / "origins.csv")
    assert len(shifts) == 225 and not shifts.duplicated(["city", "shift"]).any()
    assert (shifts.groupby("city")["shift"].nunique() == 25).all()
    means = shifts.drop(columns="shift").groupby("city", sort=False).mean()
    means["pop"] = means["pop"] / 1000
    means.rename(columns={"pop": "population_thousands"}).to_csv(output / "distance_changes.csv")
    depths = []
    scenarios, site_frames, gaps, omissions, by_depth = [], [], [], [], []
    for city in (*CITIES, *MUNICIPALITIES):
        sites = projects(root, city)
        scores = pd.read_csv(roads / f"{city}_scores.csv.gz")
        assert len(scores) == 312 * len(sites)
        assert set(scores.site) == set(sites.index)
        assert np.allclose(scores.total, scores.finite + scores.cut)
        for (dest, rule, cap), group in scores.groupby(["destination", "rule", "cap"]):
            values = matrix(group, sites, "total")
            summary, path, hits, chosen = benefits(values, sites.index.to_numpy())
            for k, benefit in enumerate(path, 1):
                depths.append(
                    dict(
                        city=city,
                        facility=dest,
                        attachment=rule,
                        cap=cap,
                        k=k,
                        shortfall=100 * (1 - benefit / summary["optimum"]).mean(),
                        retention=100 * (benefit == summary["optimum"]).mean(),
                    )
                )
            region = "England" if city in CITIES else "China"
            scenarios.append(
                dict(city=city, region=region, dest=dest, rule=rule, km=cap // 1000, **summary)
            )
            if (dest, rule, cap) != ("health", "nearest", 10000):
                continue
            finite = matrix(group, sites, "finite")
            frame = candidates(
                city,
                sites,
                values,
                finite,
                matrix(group, sites, "cut"),
                matrix(group, sites, "affected")[:, 0],
                matrix(group, sites, "lost")[:, 0],
                hits,
                chosen,
            )
            site_frames.append(frame)
            gaps.extend(retention(city, values, finite, path[:20], hits))
            omissions.extend(missing_benefits(frame, values))
            by_depth.append(review_depth(city, path, summary["optimum"]))
    assert len(depths) == 3240
    settings = pd.DataFrame(scenarios)
    all_sites = pd.concat(site_frames, ignore_index=True)
    assert (len(all_sites), len(settings), len(gaps), len(omissions)) == (1618, 108, 4500, 18)
    assert (all_sites.groupby("city").byvote.sum() == 5).all()
    for name, df in {
        "settings": settings,
        "screening": pd.DataFrame(depths),
        "project": all_sites,
        "retention": pd.DataFrame(gaps),
        "zero": pd.DataFrame(omissions),
        "review": pd.DataFrame(by_depth),
    }.items():
        df.to_csv(output / f"{name}.csv", index=False)
    return settings
