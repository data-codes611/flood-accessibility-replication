import numpy as np


def assigned_population(pred, node, w):
    size = len(pred) - 1
    # Sum population along paths in reverse topological order
    counts = np.bincount(node, weights=w, minlength=size + 1)
    # Equal-distance endpoints on zero-length links need an explicit topological order.
    a = np.flatnonzero(pred >= 0)
    degree = np.bincount(pred[a], minlength=size + 1)
    frontier = a[degree[a] == 0]
    while len(frontier):
        parent = pred[frontier]
        np.add.at(counts, parent, counts[frontier])
        np.add.at(degree, parent, -1)
        frontier = np.unique(parent[(degree[parent] == 0) & (parent != size)])
    assert np.isclose(counts[size], w.sum())
    selected = np.where((counts[:-1] > 0) & (pred[:-1] != size) & (pred[:-1] >= 0))[0]

    return selected, pred[selected], counts[selected]


def detour_origin(before, after, weight, expected):
    active = (after > before + 1e-6) & np.isfinite(after)
    gain = weight * (np.minimum(after, 10000) - np.minimum(before, 10000)) * active / 1000
    np.testing.assert_allclose(gain.sum(), expected, atol=1e-5)
    return gain.argmax()


def allowance_profile(before, after, weight, limits):
    mask = (after > before + 1e-6) & (before < limits[-1])
    gain = np.minimum(after[mask, None], limits) - np.minimum(before[mask, None], limits)
    return (weight[mask] @ gain) / 1000
