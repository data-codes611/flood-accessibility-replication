"""Compare backward routing to explicit time-expanded graphs."""

import itertools

import networkx as nx
import numpy as np

from flood_access.routing.graph import csr, event_incoming, latest


def routing_check(seed):
    rng = np.random.default_rng(seed)
    n, horizon = 5, 35
    street = []
    for u, v in itertools.permutations(range(n), 2):
        if rng.random() < 0.25:
            street.append((u, v, int(rng.integers(1, 6))))
    if not street:
        street = [(0, 1, 2)]
    failed = rng.random(len(street)) < 0.2
    u, v, c = map(np.array, zip(*street))
    reverse = csr(n, v, u, c, np.arange(len(street)))
    nodes, arr, dep, start, offset, pick, drop, broken = [], [], [], [], [], [], [], []
    for trip in range(3):
        first = len(nodes)
        stops = rng.choice(n, 3, replace=False)
        times = np.cumsum(rng.integers(2, 7, size=3)) + int(rng.integers(0, 6))
        for k in range(3):
            nodes.append(stops[k])
            arr.append(times[k])
            dep.append(times[k] + 1)
            start.append(first)
            offset.append(int(rng.integers(0, 2)))
            pick.append(rng.random() > 0.15)
            drop.append(rng.random() > 0.15)
            broken.append(k < 2 and rng.random() < 0.2)
    nodes, start = np.array(nodes, np.int32), np.array(start, np.int32)
    arr, dep, offset = (np.array(x, np.float64) for x in (arr, dep, offset))
    pick, drop, broken = (np.array(x, np.bool_) for x in (pick, drop, broken))
    incoming = event_incoming(n, nodes)
    board = seed % 3
    labels = latest(
        *reverse,
        failed,
        np.array([n - 1], np.int32),
        np.array([0.0]),
        float(horizon),
        *incoming,
        nodes,
        arr,
        dep,
        offset,
        pick,
        drop,
        start,
        broken,
        float(board),
    )
    cutoff = float(seed % 20)
    pruned = latest(
        *reverse,
        failed,
        np.array([n - 1], np.int32),
        np.array([0.0]),
        float(horizon),
        *incoming,
        nodes,
        arr,
        dep,
        offset,
        pick,
        drop,
        start,
        broken,
        float(board),
        cutoff,
    )
    assert np.array_equal(labels >= cutoff, pruned >= cutoff), (seed, "pruned reachability")
    assert np.allclose(labels[labels >= cutoff], pruned[labels >= cutoff]), (seed, "pruned labels")
    # Independent forward time-expanded graph, with all legal within-trip rides.
    graph = nx.DiGraph()
    for node in range(n):
        for t in range(horizon + 1):
            graph.add_node((node, t))
            if t < horizon:
                graph.add_edge((node, t), (node, t + 1))
    for e, (u, v, cost) in enumerate(street):
        if not failed[e]:
            for t in range(horizon - cost + 1):
                graph.add_edge((u, t), (v, t + cost))
    for i in range(len(nodes)):
        if not pick[i]:
            continue
        t0 = int(dep[i] - offset[i] - board)
        if t0 < 0:
            continue
        for j in range(i + 1, len(nodes)):
            if start[j] != start[i]:
                break
            if broken[j - 1]:
                break
            t1 = int(arr[j] + offset[j])
            if drop[j] and t1 <= horizon and t1 >= t0:
                graph.add_edge((int(nodes[i]), t0), (int(nodes[j]), t1))
    reachable = nx.ancestors(graph, (n - 1, horizon)) | {(n - 1, horizon)}
    for node, t in graph:
        assert ((node, t) in reachable) == (labels[node] >= t - 1e-9), (seed, node, t, labels[node])
    return len(graph)


def run():
    for seed in range(120):
        routing_check(seed)
    print("Passed 120 temporal network checks")
