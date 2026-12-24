from time import perf_counter
import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from ..inputs.sources import CITIES
from .network import connections, destinations, graph, load_city
from .population import samples, attach


def evaluate(folder, city, recorded=False):
    start = perf_counter()
    n, acts, fac, crs = load_city(folder / (city + ".npz"))
    mat, nodes, positions = graph(n)
    snap, junction = connections(n, nodes)
    size = len(n["xy"])
    fac["gap"], fac["node"] = snap(fac[["x", "y"]].values)
    fac = fac[fac.gap <= 500]
    records = []
    for service in ["health"] if recorded else ["health", "hospital"]:
        f = fac if service == "health" else fac[fac.kind == "hospital"]
        gap = f.groupby("node").gap.min()
        g = destinations(mat, gap)
        base, pred = dijkstra(g, directed=True, indices=size, return_predecessors=True)
        base = base[:-1]
        if service == "health":
            grids = samples(folder, city, crs, snap, recorded)
            idx, sd, wt, group, rows = attach(grids, snap, junction, n["xy"], base)
            moves = pd.DataFrame(
                rows, columns="shift fine coarse pop moved entry switch abs p90 over500 net".split()
            )
            moves.insert(0, "city", city)
            moves.insert(5, "facilities", len(fac))
            offset = np.r_[0, np.bincount(idx, minlength=size).cumsum()]
            count = 2 * (1 + len(moves))
            assert count == (4 if recorded else 52)
        tested = False
        for k, ids, cost in acts:
            if city in CITIES:
                # The protection budget also covers exposed footpaths.
                assert 0 < cost <= 1000 and n["length"][ids].sum() <= cost + 0.001
            else:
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
                at = np.arange(ranges.sum()) + np.repeat(left - (ranges.cumsum() - ranges), ranges)
                q = group[at]
                weights = wt[at]
                d0 = base[idx[at]] + sd[at]
                dj = alt[idx[at]] + sd[at]
            for cap in [10000] if recorded else [5000, 10000, 20000]:
                if len(demand):
                    delta = weights * (np.minimum(dj, cap) - np.minimum(d0, cap)) / 1000.0

                    def grouped(x):
                        return np.bincount(q, weights=x, minlength=count)

                    loss = grouped(delta)
                    route = grouped(delta * np.isfinite(dj))
                    cut = grouped(delta * ~np.isfinite(dj))
                    affected = grouped(weights * (delta > 0))
                    isolated = grouped(weights * ((delta > 0) & ~np.isfinite(dj)))
                    assert np.allclose(route + cut, loss, atol=1e-8)
                else:
                    loss = route = cut = affected = isolated = np.zeros(count)
                for j in range(count):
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
    assert len(records) == len(acts) * (4 if recorded else 312)
    df = pd.DataFrame(
        records, columns="site destination cap rule shift total finite cut affected lost".split()
    )
    assert (df.total >= 0).all() and np.allclose(df.total, df.finite + df.cut)
    return df, moves
