import numpy as np
from scipy.stats import rankdata


def top(values, k):
    threshold = np.partition(values, -k, axis=0)[-k]
    return (values > 0) & (values >= threshold - 1e-8)


def nominations(scores, site_ids):
    # Ties at the cutoff qualify on each grid. The final review list has exactly five places.
    hits = top(scores, 5)
    assert (hits.sum(axis=0) >= 5).all()
    count = hits.sum(axis=1)
    means = scores.mean(axis=1)
    order = np.lexsort((site_ids, -means, -count))
    a, b = order[4:6]
    assert count[a] != count[b] or means[a] != means[b], "Unresolved tie at the review boundary"
    return hits, count, order


def benefits(values, site_ids):
    fine, coarse = values[:, 0], values[:, 1:]
    assert coarse.shape == (len(site_ids), 25)
    leader = fine.argmax()
    best = fine[leader]
    assert best > 0 and top(fine, 1).sum() == 1
    hits, count, order = nominations(coarse, site_ids)
    chosen = order[:5]
    assert count[chosen].min() > 0
    path = np.stack([np.max(fine[:, None] * top(coarse, k), axis=0) for k in range(1, 31)])
    assert (np.diff(path, axis=0) >= -1e-9).all()
    selected = chosen[np.argmax(fine[chosen])]
    union = (count > 0).sum()
    base = path[[0, 2, 4]].mean(axis=1)
    gaps = 100 * (best - base) / best
    score = fine[selected]
    shortfall = 100 * (best - score) / best
    assert 0 <= shortfall <= 100
    summary = dict(
        leader=site_ids[leader],
        optimum=best,
        best1=base[0],
        best3=base[1],
        best5=base[2],
        vote=score,
        short1=gaps[0],
        short3=gaps[1],
        short5=gaps[2],
        shortf=shortfall,
        pp=gaps[2] - shortfall,
        km_gain=score - base[2],
        saved_grid=best - base[2],
        saved_freq=best - score,
        union=union,
        once=(count == 1).sum(),
        n1=count[order[0]],
        n5=count[order[4]],
        margin=count[order[4]] - count[order[5]],
        share5=100 * count[chosen].sum() / hits.sum(),
        fewer=100 * (1 - 5 / union),
        position=np.flatnonzero(order == leader)[0] + 1,
        count=count[leader],
        replacement=site_ids[selected],
        slots=hits.sum(),
    )
    return summary, path, hits, chosen


def candidates(city, sites, values, finite, cut, affected, lost, hits, chosen):
    fine, coarse = values[:, 0], values[:, 1:]
    result = sites.copy()
    result["city"] = city
    result["total"] = fine
    result["detour"] = finite[:, 0]
    result["disconnected"] = cut[:, 0]
    result["affected"] = affected
    result["lost"] = lost
    result["rank"] = rankdata(-fine, method="min")
    result["fine5"] = top(fine, 5)
    result["leader"] = top(fine, 1)
    result["listed"] = hits.sum(axis=1)
    result["winner"] = top(coarse, 1).sum(axis=1)
    result["byvote"] = np.isin(np.arange(len(sites)), chosen)
    result["cutpct"] = 100 * cut[:, 0] / np.where(fine > 0, fine, 1)
    result["coarse"] = coarse[:, 0]
    result["high"] = coarse.max(axis=1)
    result["low"] = coarse.min(axis=1)
    result["median"] = np.median(coarse, axis=1)
    result["positive"] = (coarse > 0).sum(axis=1)
    result["top10"] = top(coarse, 10).sum(axis=1)
    return result.reset_index()
