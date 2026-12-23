"""Separate detours, excess distance and the loss of the last directed route."""
from time import perf_counter

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra

from ..network import connections, destinations, graph, load_city
from . import INPUTS, OUTPUT


def population(city, crs, snap, junction):
    p = np.load(INPUTS / (city + "_population.npz"))
    val = p["pop"]
    dx, _, left, _, dy, top = p["affine"][:6]
    assert dx == 100 and dy == -100
    u, v = np.where(val > 0)
    xy = np.c_[left + (v + 0.5) * dx, top + (u + 0.5) * dy]
    to = Transformer.from_crs("ESRI:54009", crs, always_xy=True)

    def points(a):
        return np.column_stack(to.transform(*a.T))

    dst, ix = snap(points(xy))
    keep = dst <= 500
    w = val[u, v]
    total = w.sum()
    u, v, xy, w = u[keep], v[keep], xy[keep], w[keep]
    result = {
        ("nearest", 100): (w, dst[keep], ix[keep]),
        ("junction", 100): (w, *junction(points(xy))),
    }
    for s in (5, 10):
        key, inv = np.unique(
            (u // s) * (val.shape[1] // s + 1) + v // s, return_inverse=True
        )
        weight = np.bincount(inv, weights=w)
        centre = np.vstack([np.bincount(inv, weights=b * w) / weight for b in xy.T]).T
        assert np.isclose(weight.sum(), w.sum(), rtol=1e-10)
        result["nearest", 100 * s] = (weight, *snap(points(centre)))
        result["junction", 100 * s] = (weight, *junction(points(centre)))
    return result, total


def calculate(city):
    start = perf_counter()
    n, acts, fac, crs = load_city(INPUTS / (city + ".npz"))
    mat, nodes, positions = graph(n)
    snap, junction = connections(n, nodes)
    pop, total = population(city, crs, snap, junction)
    fac["gap"], fac["node"] = snap(fac[["x", "y"]].values)
    fac = fac[fac.gap <= 500]
    print(
        city,
        len(nodes),
        len(acts),
        len(fac),
        len(pop["nearest", 100][0]),
        round(pop["nearest", 100][0].sum()),
        round(perf_counter() - start, 1),
        flush=True,
    )
    # Distances include fixed facility and resident access connectors.
    lossrows = []
    info = []
    for service in ("health", "hospital"):
        f = fac if service == "health" else fac[fac.kind == "hospital"]
        gap = f.groupby("node").gap.min()
        size = mat.shape[0]
        g = destinations(mat, gap)

        def route():
            return dijkstra(g, directed=True, indices=size)[:-1]

        base = route()
        for (attach, scale), (w, snapdist, ptr) in pop.items():
            info.append(
                dict(
                    city=city,
                    service=service,
                    attachment=attach,
                    scale=scale,
                    nodes=len(nodes),
                    origins=len(w),
                    facilities=len(f),
                    access_nodes=len(gap),
                    population=w.sum(),
                    raw_window_total=total,
                    snap_mean=np.average(snapdist, weights=w),
                    snap_max=np.max(snapdist),
                    reach10=w[base[ptr] + snapdist <= 10000].sum(),
                )
            )
        # Sort once. For each closure only recalculate homes at affected access nodes.
        idx = {}
        for scale, (w, sd, ptr) in pop.items():
            order = np.argsort(ptr)
            idx[scale] = (order, np.r_[0, np.bincount(ptr, minlength=size).cumsum()])
        for k, ids, cost in acts:
            sel = positions(ids)
            lengths = g.data[sel].copy()
            if len(sel):
                g.data[sel] = np.inf
                alt = route()
                g.data[sel] = lengths
                assert not (alt + 1e-6 < base).any()
                worse = np.flatnonzero(alt > base + 1e-6)
            else:
                alt = base
                worse = np.array([], dtype=int)
            for (attach, scale), (w, sd, ptr) in pop.items():
                order, offset = idx[attach, scale]
                good = worse[offset[worse + 1] > offset[worse]]
                affected = (
                    order[
                        np.concatenate(
                            [np.arange(offset[i], offset[i + 1]) for i in good]
                        )
                    ]
                    if len(good)
                    else np.empty(0, dtype=int)
                )
                wt = w[affected]
                d0 = base[ptr[affected]] + sd[affected]
                dj = alt[ptr[affected]] + sd[affected]
                for cap in (5000, 10000, 20000):
                    delta = np.minimum(dj, cap) - np.minimum(d0, cap)
                    benefit = wt @ delta / 1000
                    cut = ~np.isfinite(dj)
                    within = dj < cap
                    lost = ~within & ~cut
                    parts = [(wt[b] @ delta[b]) / 1000 for b in [within, lost, cut]]
                    assert np.isclose(sum(parts), benefit, atol=1e-7)
                    lossrows.append(
                        (
                            city,
                            service,
                            scale,
                            cap,
                            k,
                            cost,
                            len(ids),
                            len(sel),
                            benefit,
                            wt[delta > 1e-6].sum(),
                            wt[(d0 < cap) & (dj >= cap)].sum(),
                            (delta > 1e-6).sum(),
                            attach,
                            *parts,
                            wt[cut & (d0 < cap)].sum(),
                        )
                    )
        assert np.array_equal(g.data[: mat.nnz], mat.data)
        print(city, service, "elapsed", round(perf_counter() - start, 1), flush=True)
    pd.DataFrame(info).to_csv(OUTPUT / (city + "_access.csv"), index=False)
    result = pd.DataFrame(
        lossrows,
        columns="city service scale cap site project_m links arcs person_km affected reach_lost affected_origins attachment detour_km beyond_km cut_km disconnected".split(),
    )
    result.to_csv(OUTPUT / (city + "_scores.csv"), index=False)
    return result
