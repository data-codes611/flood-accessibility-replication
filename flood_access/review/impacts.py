import numpy as np
from scipy.stats import rankdata
from .ranking import top


def missing_benefits(projects, values):
    fine, coarse = values[:, 0], values[:, 1:]
    last = projects.disconnected.to_numpy() > 0
    for name, group in (("Detours only", ~last), ("Any isolation", last)):
        include = group & (fine > 0)
        sites = projects.loc[include]
        reference = fine[include]
        missed = coarse[include] == 0
        assert len(reference) > 0
        yield dict(
            city=sites.city.iloc[0],
            type=name,
            sites=len(sites),
            metres=sites.metres.median(),
            people=sites.affected.median(),
            median=np.median(reference),
            ever=missed.any(axis=1).sum(),
            pairs=missed.sum(),
            rate=100 * missed.mean(),
            weighted=100 * (missed.mean(axis=1) @ reference) / reference.sum(),
        )


def review_depth(city, path, best):
    b1, b3, b5 = path[[0, 2, 4]].mean(axis=1)
    gain = path[4] - path[0]
    return dict(
        city=city,
        b1=b1,
        b3=b3,
        b5=b5,
        mean=gain.mean(),
        p90=np.quantile(gain, 0.9),
        max=gain.max(),
        gap1=100 * (best - b1) / best,
        gap5=100 * (best - b5) / best,
        reduced=100 * gain.mean() / (best - b1),
    )


def retention(city, values, finite, path, hits):
    fine, coarse = values[:, 0], values[:, 1:]
    preferred = top(fine, 1)
    shared = (hits & top(fine, 5)[:, None]).sum(axis=0)
    routes = (top(finite[:, 0], 5)[:, None] & top(finite[:, 1:], 5)).sum(axis=0)
    ranks = rankdata(-coarse, axis=0, method="min")[fine.argmax()]
    for k, benefit in enumerate(path, 1):
        included = top(coarse, k)
        for j, gap in enumerate(100 * (1 - benefit / fine.max())):
            positive = coarse[:, j] > 0
            yield dict(
                city=city,
                k=k,
                shift=j,
                loss=gap,
                n=included[:, j].sum(),
                hit=int((included[:, j] & preferred).any()),
                shared=shared[j],
                route=routes[j],
                positive=positive.sum(),
                active=(positive & (fine > 0)).sum(),
                zero=(~positive & (fine > 0)).sum(),
                emerge=(positive & (fine == 0)).sum(),
                best_rank=ranks[j],
            )
