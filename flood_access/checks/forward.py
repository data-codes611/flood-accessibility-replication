"""Independent forward journeys check critical city labels from backward routing."""

import heapq
import json

import numpy as np
import pandas as pd
from numba import njit

from flood_access.inputs.entrances import entrance_representation
from flood_access.inputs.sources import ROOT
from flood_access.planning.cohort import load_paired
from flood_access.planning.projects import projects, solve
from flood_access.routing.graph import csr, event_incoming, street_csr
from flood_access.routing.multimodal import cases, closures, failed_bus_segments


@njit(cache=True)
def forward(
    pointer,
    head,
    cost,
    edge,
    closed,
    source,
    start,
    deadline,
    targets,
    offsets,
    ep,
    ei,
    node,
    arr,
    dep,
    off,
    pickup,
    dropoff,
    trip_end,
    broken,
    boarding,
):
    distance = np.full(len(pointer) - 1, np.inf)
    distance[source] = start
    target_cost = np.full(len(pointer) - 1, np.inf)
    for i in range(len(targets)):
        target_cost[targets[i]] = min(target_cost[targets[i]], offsets[i])
    queue = [(start, np.int64(source))]
    answer = np.inf
    while queue:
        value, u = heapq.heappop(queue)
        if value > distance[u] or value > deadline:
            continue
        answer = min(answer, value + target_cost[u])
        for arc in range(pointer[u], pointer[u + 1]):
            if closed[edge[arc]]:
                continue
            v = head[arc]
            candidate = value + cost[arc]
            if candidate < distance[v] and candidate <= deadline:
                distance[v] = candidate
                heapq.heappush(queue, (candidate, np.int64(v)))
        for index in range(ep[u], ep[u + 1]):
            event = ei[index]
            if not pickup[event] or value + off[event] + boarding > dep[event] + 1e-9:
                continue
            for j in range(event + 1, trip_end[event]):
                if broken[j - 1]:
                    break
                if dropoff[j]:
                    v = node[j]
                    candidate = arr[j] + off[j]
                    if candidate < distance[v] and candidate <= deadline:
                        distance[v] = candidate
                        heapq.heappush(queue, (candidate, np.int64(v)))
    return answer


def check():
    # A bus reaches node 2 at 120s; its failed second event forces the 240s walk.
    graph = csr(3, np.array([0, 1]), np.array([1, 2]), np.array([120.0, 120.0]), np.array([0, 1]))
    nodes = np.array([0, 2], np.int32)
    ep, ei = event_incoming(3, nodes)
    args = (
        *graph,
        np.zeros(2, np.bool_),
        0,
        0.0,
        300.0,
        np.array([2], np.int32),
        np.array([0.0]),
        ep,
        ei,
        nodes,
        np.array([60.0, 120.0]),
        np.array([60.0, 120.0]),
        np.zeros(2),
        np.ones(2, np.bool_),
        np.ones(2, np.bool_),
        np.array([2, 2], np.int32),
    )
    assert forward(*args, np.zeros(2, np.bool_), 0.0) == 120.0
    assert forward(*args, np.array([True, False]), 0.0) == 240.0


def run():
    check()
    city = "york"
    model = load_paired(city)
    o = model["origins"]
    _, groups = projects(model)
    point = model["facilities"].copy()
    entrance = entrance_representation(model)[0]
    records = []
    mechanism = np.load(ROOT / "results" / "mechanisms" / f"{city}_origin_gains.npz")
    graph = street_csr(model["net"], "walk", reverse=False)
    event = model["events"]["2026-12-15"]
    ep, ei = event_incoming(model["n"], event["node"])
    ends = np.r_[event["starts"][1:], len(event["node"])]
    trip_end = ends[event["group"]].astype(np.int32)
    for project in [44, 100]:
        ai = list(mechanism["projects"]).index(project)
        for gi, (geometry, facilities) in enumerate([("point", point), ("entrance", entrance)]):
            model["facilities"] = facilities
            gain = mechanism["gains"][ai, gi, :3].mean(axis=0)
            for level in ["lsoa", "oa"]:
                weighted = gain * o.no_car_households.values * (o.origin_level == level).values
                ci, oi = np.unravel_index(np.argmax(weighted), weighted.shape)
                if weighted[ci, oi] <= 1e-7:
                    continue
                for si, service in enumerate(["gp_nhs", "pharmacy", "grocery"]):
                    selected = facilities.loc[
                        (facilities.kind == service) & (facilities.walk_snap_m <= 200)
                    ]
                    for protection in [False, True]:
                        closed = closures(model, cases(model)[ci])
                        if protection:
                            closed[groups[project]] = False
                        lead = solve(model, closed, service)["lc"][oi]
                        broken, _ = failed_bus_segments(model, event, closed, "segment")
                        # Test the latest departure and a 0.05s later departure independently.
                        for delta in [0.0, 0.05]:
                            departure = 30600 - lead if np.isfinite(lead) else 25200.0
                            source = int(o.walk_node.iloc[oi])
                            start = departure + delta + o.walk_snap_m.iloc[oi] / 1.3
                            arrival = forward(
                                *graph,
                                closed,
                                source,
                                start,
                                30600.0,
                                selected.walk_node.values.astype(np.int32),
                                selected.walk_snap_m.values / 1.3,
                                ep,
                                ei,
                                event["node"],
                                event["arr"],
                                event["dep"],
                                event["offset_m"] / 1.3,
                                event["pickup"],
                                event["dropoff"],
                                trip_end,
                                broken,
                                60.0,
                            )
                            expected = np.isfinite(lead) and delta == 0.0
                            feasible = arrival <= 30600 + 1e-6
                            assert feasible == expected, (
                                project,
                                geometry,
                                level,
                                service,
                                protection,
                                lead,
                                delta,
                                arrival,
                            )
                            records.append(
                                {
                                    "city": city,
                                    "project": project,
                                    "geometry": geometry,
                                    "level": level,
                                    "origin": o.CODE.iloc[oi],
                                    "case": cases(model)[ci]["name"],
                                    "service": service,
                                    "protected": protection,
                                    "lead_seconds": float(lead),
                                    "departure_perturbation_seconds": delta,
                                    "forward_arrival_seconds": float(arrival),
                                    "expected_feasible": expected,
                                    "passed": True,
                                }
                            )
    out = ROOT / "results"
    pd.DataFrame(records).to_csv(out / "forward_city_checks.csv", index=False)
    (out / "forward_check_audit.json").write_text(
        json.dumps(
            {
                "toy_bus_and_failed_segment_pass": True,
                "critical_city_journey_checks": len(records),
                "all_passed": True,
                "scope": "Independent forward algorithm on fixed critical York origin/action states, not actual route observation.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("forward checks passed", len(records), flush=True)
