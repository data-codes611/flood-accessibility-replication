"""Directed road graphs with parallel links and fixed access connections."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def load_city(path):
    with np.load(path, allow_pickle=False) as a:
        n = {k: a[k] for k in ("xy", "u", "v", "direction")}
        if "length" in a:
            n["length"] = a["length"]
        else:
            n["length"] = np.linalg.norm(n["xy"][n["u"]] - n["xy"][n["v"]], axis=1)
        fac = pd.DataFrame(a["health"], columns=["x", "y"])
        fac["kind"] = np.where(a["hospital"], "hospital", "other")
        groups = np.split(a["index"], a["offsets"][1:-1])
        return n, list(zip(a["site"], groups, a["cost"])), fac, int(a["crs"])


def graph(n):
    # Compute distances TO facilities on a graph in reverse direction.
    forward = np.flatnonzero((n["direction"] >= 0))
    backward = np.flatnonzero((n["direction"] <= 0))
    a = np.r_[n["v"][forward], n["u"][backward]]
    b = np.r_[n["u"][forward], n["v"][backward]]
    physical = np.r_[forward, backward]
    size = len(n["xy"])
    code = a.astype("int64") * size + b
    keys, idx, count = np.unique(code, return_index=True, return_counts=True)
    # Endpoints of parallel links coincide. Keep them usable while any link survives.
    mat = csr_matrix(
        (n["length"][physical[idx]].astype(float), (a[idx], b[idx])), shape=(size, size)
    )
    _, label = connected_components(mat, connection="strong")
    valid = np.flatnonzero(label == np.argmax(np.bincount(label)))

    def positions(ids):
        xx, yy = n["u"][ids], n["v"][ids]
        dr = n["direction"][ids]
        ab, ba = xx.astype("int64") * size + yy, yy.astype("int64") * size + xx
        closed, mult = np.unique(np.r_[ab[dr <= 0], ba[dr >= 0]], return_counts=True)
        loc = np.searchsorted(keys, closed)
        assert np.array_equal(keys[loc], closed)
        return loc[mult == count[loc]]

    assert mat.has_sorted_indices and mat.nnz == len(keys)
    return mat, valid, positions


def connections(n, nodes):
    tree = cKDTree(n["xy"][nodes])

    def snap(xy):
        ds, loc = tree.query(xy, workers=4)
        return ds, nodes[loc]

    # Change the origin attachment only, retaining the initial homes and destinations.
    deg = np.bincount(np.r_[n["u"], n["v"]], minlength=len(n["xy"]))
    junctions = nodes[deg[nodes] >= 3]
    jt = cKDTree(n["xy"][junctions])

    def junction(xy):
        ds, loc = jt.query(xy, workers=3)
        return ds, junctions[loc]

    return snap, junction


def destinations(mat, gap):
    # A virtual vertex connects to every eligible destination in the reversed graph.
    size = mat.shape[0]
    return csr_matrix(
        (
            np.r_[mat.data, gap.values],
            np.r_[mat.indices, gap.index.values].astype(np.int32),
            np.r_[mat.indptr, mat.nnz + len(gap)].astype(np.int32),
        ),
        shape=(size + 1, size + 1),
    )
