import json
import numpy as np
from pyproj import Transformer

from ..inputs.sources import CITIES, MUNICIPALITIES


def samples(folder, city, crs, snap, recorded=False):
    p = np.load(folder / (city + "_population.npz"))
    if city in CITIES:
        assert crs == 27700
    elif not recorded:
        centres = json.loads((folder / "centres.json").read_text(encoding="utf8"))
        _, _, lon, lat, epsg = centres[city]
        assert crs == epsg
        np.testing.assert_allclose(
            p["centre"],
            Transformer.from_crs(4326, crs, always_xy=True).transform(lon, lat),
            atol=0.01,
            rtol=0,
        )
    assert p["affine"][0] == 100 and p["affine"][4] == -100
    a = p["pop"]
    u, v = np.nonzero(a > 0)
    w = a[u, v]
    xy = np.column_stack([p["affine"][2] + (v + 0.5) * 100, p["affine"][5] - (u + 0.5) * 100])
    tr = Transformer.from_crs("ESRI:54009", crs, always_xy=True)

    def project(x):
        return np.column_stack(tr.transform(*x.T))

    loc = project(xy)
    ds, _ = snap(loc)
    ok = ds <= 500
    if city in MUNICIPALITIES and not recorded:
        ok &= np.linalg.norm(loc - p["centre"], axis=1) <= 25000
    u, v, w, xy, loc = u[ok], v[ok], w[ok], xy[ok], loc[ok]
    # The 500 m blocks include exactly the same retained 100 m residents at every grid alignment.
    yield loc, w, None

    for du in range(5):
        for dv in range(5):
            key = ((u + du) // 5) * (a.shape[1] + 10) + (v + dv) // 5
            _, inv = np.unique(key, return_inverse=True)
            sw = np.bincount(inv, weights=w)
            cent = np.column_stack([np.bincount(inv, weights=q * w) / sw for q in xy.T])
            assert abs(sw.sum() - w.sum()) < 1e-5
            yield project(cent), sw, inv
            if recorded:
                return


def movement(fine, coarse, inv, xy, base):
    loc, wt, ds, nodes = fine
    cent, sw, gap, ptr = coarse
    change = (gap + base[ptr])[inv] - (ds + base[nodes])
    ab = np.abs(change)
    assert np.isfinite(ab).all()

    def mean(x):
        return np.average(x, weights=wt)

    move = np.linalg.norm(cent[inv] - loc, axis=1)
    entry = np.linalg.norm(xy[ptr[inv]] - xy[nodes], axis=1)
    order = np.argsort(ab)
    p90 = ab[order[np.searchsorted(wt[order].cumsum(), 0.9 * wt.sum())]]
    return [
        len(wt),
        len(sw),
        wt.sum(),
        mean(move),
        mean(entry),
        100 * mean(ptr[inv] != nodes),
        mean(ab),
        p90,
        100 * mean(ab > 500),
        mean(change),
    ]


def attach(grids, snap, junction, xy, base):
    population = []
    shifts = []
    for shift, (points, wt, inv) in enumerate(grids, start=-1):
        gap, ptr = snap(points)
        population.append((ptr, gap, wt))
        distance, index = junction(points)
        population.append((index, distance, wt))
        if shift == -1:
            fine = points, wt, gap, ptr
        else:
            shifts.append([shift, *movement(fine, (points, wt, gap, ptr), inv, xy, base)])
    sizes = [len(wt) for _, _, wt in population]
    index, distance, weight = map(np.concatenate, zip(*population))
    group = np.repeat(np.arange(len(population)), sizes)
    order = np.argsort(index)
    return index[order], distance[order], weight[order], group[order], shifts
