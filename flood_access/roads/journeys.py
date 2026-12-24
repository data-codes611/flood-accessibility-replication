import numpy as np
import pandas as pd
from scipy.sparse.csgraph import dijkstra
from ..inputs.roads import directories, network_path
from .network import connections, destinations, graph, load_city
from .population import samples
from .loads import assigned_population, detour_origin, allowance_profile


def connections_to_care(folder, city, projects, scores, output):
    network, actions, fac, crs = load_city(folder / f"{city}.npz")
    mat, nodes, positions = graph(network)
    snap, _ = connections(network, nodes)
    fac["gap"], fac["node"] = snap(fac[["x", "y"]].to_numpy())
    costs = fac.loc[fac.gap <= 500].groupby("node").gap.min()
    graph_to_care = destinations(mat, costs)
    size = len(network["xy"])
    base, parent = dijkstra(graph_to_care, indices=size, return_predecessors=True)
    grids = samples(folder, city, crs, snap)
    xy, w, _ = next(grids)
    coarse, sw, _ = next(grids)
    gap, node = snap(xy)
    coarse_gap, coarse_node = snap(coarse)
    before = base[node] + gap
    assert np.isfinite(before).all()
    start, end, population = assigned_population(parent, node, w)
    np.savez_compressed(output / f"{city}_loads.npz", start=start, end=end, population=population)
    candidates = projects.nsmallest(8, "rank")
    best = projects.loc[projects.detour.idxmax()]
    leader = candidates.iloc[0]
    edges = {site: ids for site, ids, _ in actions}
    limits = np.arange(0, 20001, 50)
    curves = {"metres": limits}
    for site in dict.fromkeys([*candidates.site, best.site]):
        sel = positions(edges[site])
        graph_to_care.data[sel] = np.inf
        changed = dijkstra(graph_to_care, indices=size)
        graph_to_care.data[sel] = mat.data[sel]
        after = changed[node] + gap
        if site == best.site:
            k = detour_origin(before, after, w, best.detour)
            detour = dict(city=city, site=site, origin=k, before_m=before[k], after_m=after[k])
        if site == leader.site:
            old = base[coarse_node] + coarse_gap
            new = changed[coarse_node] + coarse_gap
            coarse_gain = (np.minimum(new, 10000) - np.minimum(old, 10000)) * sw / 1000
            coarse_gain[new <= old + 1e-6] = 0
            np.testing.assert_allclose(coarse_gain.sum(), leader.coarse, atol=1e-5)
            np.savez_compressed(
                output / f"{city}_access.npz",
                xy=xy,
                weight=w,
                before=before,
                after=after,
                coarse=coarse,
                coarse_weight=sw,
                coarse_before=old,
                coarse_after=new,
            )
        if site in candidates.site.values:
            curves[str(site)] = allowance_profile(before, after, w, limits)
            expected = scores[scores.site == site].sort_values("cap").total
            np.testing.assert_allclose(curves[str(site)][[100, 200, 400]], expected, atol=1e-5)
    pd.DataFrame(curves).to_csv(output / f"{city}_curves.csv", index=False)
    return detour


def run(source, output):
    root = directories(source)
    results = output / "journeys"
    results.mkdir(parents=True, exist_ok=True)
    projects = pd.read_csv(output / "review" / "project.csv")
    detours = []
    for city, sites in projects.groupby("city", sort=False):
        scores = pd.read_csv(output / "roads" / f"{city}_scores.csv.gz")
        baseline = scores[
            (scores["shift"] == -1) & (scores.destination == "health") & (scores.rule == "nearest")
        ]
        detours.append(
            connections_to_care(network_path(root, city), city, sites, baseline, results)
        )
    pd.DataFrame(detours).to_csv(results / "detours.csv", index=False)
