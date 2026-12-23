"""Evaluate the reference grid and all 25 alignments of the 500 m grid."""
from time import perf_counter

import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.sparse.csgraph import dijkstra

from ..network import connections, destinations, graph, load_city
from . import CENTRES, INPUTS, OUTPUT


def samples(city, crs, snap, junction):
    p = np.load(INPUTS / (city + "_population.npz"))
    _, _, lon, lat, epsg = CENTRES[city]
    assert crs == epsg
    np.testing.assert_allclose(
        p["centre"],
        Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat),
        atol=0.01,
        rtol=0,
    )
    a = p["pop"]
    u, v = np.nonzero(a > 0)
    w = a[u, v]
    xy = np.column_stack(
        [p["affine"][2] + (v + 0.5) * 100, p["affine"][5] - (u + 0.5) * 100]
    )
    tr = Transformer.from_crs("ESRI:54009", crs, always_xy=True)

    def project(x):
        return np.column_stack(tr.transform(*x.T))

    loc = project(xy)
    ds, node = snap(loc)
    ok = (ds <= 500) & (np.linalg.norm(loc - p["centre"], axis=1) <= 25000)
    u, v, w, xy, loc = u[ok], v[ok], w[ok], xy[ok], loc[ok]
    # The 500 m blocks include exactly the same retained 100 m residents at every grid alignment.
    pop = []

    def add(points, wt):
        for method in [snap, junction]:
            gap, ptr = method(points)
            pop.append((ptr, gap, wt))

    add(loc, w)
    for du in range(5):
        for dv in range(5):
            key = ((u + du) // 5) * (a.shape[1] + 10) + (v + dv) // 5
            _, inv = np.unique(key, return_inverse=True)
            sw = np.bincount(inv, weights=w)
            cent = np.column_stack([np.bincount(inv, weights=q * w) / sw for q in xy.T])
            assert abs(sw.sum() - w.sum()) < 1e-5
            add(project(cent), sw)
    sizes = [len(wt) for _, _, wt in pop]
    index, distance, weight = map(np.concatenate, zip(*pop))
    group = np.repeat(np.arange(len(pop)), sizes)
    order = np.argsort(index)
    return (
        index[order],
        distance[order],
        weight[order],
        group[order],
        float(w.sum()),
        sizes[0],
    )


def evaluate(city):
    start = perf_counter()
    n, acts, fac, crs = load_city(INPUTS / (city + ".npz"))
    mat, nodes, positions = graph(n)
    snap, junction = connections(n, nodes)
    idx, sd, wt, group, total, nhome = samples(city, crs, snap, junction)
    size = len(n["xy"])
    fac["gap"], fac["node"] = snap(fac[["x", "y"]].values)
    fac = fac[fac.gap <= 500]
    print(
        city,
        "population",
        round(total),
        "100m cells",
        nhome,
        "health",
        len(fac),
        "sites",
        len(acts),
        flush=True,
    )
    offset = np.r_[0, np.bincount(idx, minlength=size).cumsum()]
    records = []
    for service in ["health", "hospital"]:
        f = fac if service == "health" else fac[fac.kind == "hospital"]
        gap = f.groupby("node").gap.min()
        g = destinations(mat, gap)
        base, pred = dijkstra(g, directed=True, indices=size, return_predecessors=True)
        base = base[:-1]
        tested = False
        for k, ids, cost in acts:
            assert abs(n["length"][ids].sum() - cost) < 1e-6
            sel = positions(ids)
            row = np.searchsorted(mat.indptr, sel, side="right") - 1
            # If the chosen shortest-path forest survives, no distance can rise.
            needed = np.any(pred[mat.indices[sel]] == row)
            if needed or not tested:
                g.data[sel] = np.inf
                alt = dijkstra(g, directed=True, indices=size)[:-1]
                g.data[sel] = mat.data[sel]
                assert not (alt + 1e-6 < base).any()
                if not needed:
                    np.testing.assert_allclose(alt, base, atol=1e-6, rtol=0)
                    tested = True
                worse = np.flatnonzero(alt > base + 1e-6)
            else:
                worse = np.empty(0, dtype=int)
            demand = worse[offset[worse + 1] > offset[worse]]
            if len(demand):
                # Start and end offsets of the origins at each affected graph node.
                left = offset[demand]
                right = offset[demand + 1]
                ranges = right - left
                at = np.arange(ranges.sum()) + np.repeat(
                    left - (ranges.cumsum() - ranges), ranges
                )
                q = group[at]
                weights = wt[at]
                d0 = base[idx[at]] + sd[at]
                dj = alt[idx[at]] + sd[at]
            for cap in [5000, 10000, 20000]:
                if len(demand):
                    delta = (
                        weights * (np.minimum(dj, cap) - np.minimum(d0, cap)) / 1000.0
                    )

                    def grouped(x):
                        return np.bincount(q, weights=x, minlength=52)

                    loss = grouped(delta)
                    route = grouped(delta * np.isfinite(dj))
                    cut = grouped(delta * ~np.isfinite(dj))
                    affected = grouped(weights * (delta > 0))
                    isolated = grouped(weights * ((delta > 0) & ~np.isfinite(dj)))
                    assert np.allclose(route + cut, loss, atol=1e-8)
                else:
                    loss = route = cut = affected = isolated = np.zeros(52)
                for j in range(52):
                    alignment = j // 2 - 1
                    records.append(
                        [
                            k,
                            service,
                            cap,
                            ("nearest", "junction")[j % 2],
                            alignment,
                            loss[j],
                            route[j],
                            cut[j],
                            affected[j],
                            isolated[j],
                        ]
                    )
        print(city, service, round(perf_counter() - start, 2), "s", flush=True)
    assert len(records) == len(acts) * 312
    pd.DataFrame(
        records,
        columns="site destination cap rule shift total finite cut affected lost".split(),
    ).to_csv(OUTPUT / (city + "_scores.csv.gz"), index=False)
    pd.DataFrame(
        [
            [
                city,
                len(nodes),
                nhome,
                total,
                len(fac),
                sum(fac.kind == "hospital"),
                len(acts),
            ]
        ],
        columns="city nodes origins population health hospitals sites".split(),
    ).to_csv(OUTPUT / (city + "_coverage.csv"), index=False)
