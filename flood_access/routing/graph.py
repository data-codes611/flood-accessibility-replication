"""CPU routing primitives for a fixed street graph and published bus events."""

import heapq

import numpy as np
from numba import njit


def csr(n, tail, head, cost, edge):
    """Keep parallel edges separate: summing duplicate CSR entries is incorrect."""
    tail, head = np.asarray(tail, np.int32), np.asarray(head, np.int32)
    order = np.argsort(tail, kind="stable")
    pointer = np.r_[0, np.cumsum(np.bincount(tail, minlength=n))].astype(np.int64)
    return (
        pointer,
        head[order],
        np.asarray(cost, np.float64)[order],
        np.asarray(edge, np.int32)[order],
    )


@njit(cache=True)
def shortest(pointer, head, cost, source, limit=np.inf):
    n = len(pointer) - 1
    distance = np.full(n, np.inf)
    predecessor = np.full(n, -1, np.int32)
    predecessor_arc = np.full(n, -1, np.int64)
    distance[source] = 0.0
    queue = [(0.0, np.int64(source))]
    while queue:
        value, node = heapq.heappop(queue)
        if value > distance[node] or value > limit:
            continue
        for arc in range(pointer[node], pointer[node + 1]):
            target = head[arc]
            candidate = value + cost[arc]
            if candidate < distance[target] and candidate <= limit:
                distance[target] = candidate
                predecessor[target] = node
                predecessor_arc[target] = arc
                heapq.heappush(queue, (candidate, np.int64(target)))
    return distance, predecessor, predecessor_arc


@njit(cache=True)
def latest(
    pointer,
    head,
    cost,
    edge,
    edge_failed,
    destination_nodes,
    destination_offsets,
    deadline,
    incoming_pointer,
    incoming_events,
    event_node,
    event_arrival,
    event_departure,
    event_offset,
    event_pickup,
    event_dropoff,
    event_start,
    segment_failed,
    boarding_allowance,
    earliest=-np.inf,
):
    """Latest street departure reaching any target by deadline, allowing bus transfers.

    Street arcs are reversed. Bus continuation scans earlier events of the same
    trip, so it pays boarding time once rather than once at every bus stop.
    """
    n = len(pointer) - 1
    label = np.full(n, -np.inf)
    processed_segment = np.zeros(len(event_node), np.bool_)
    settled = np.zeros(n, np.bool_)
    queue = [(-np.inf, np.int64(0))]
    queue.pop()
    for k in range(len(destination_nodes)):
        node = destination_nodes[k]
        if node < 0:
            continue
        value = deadline - destination_offsets[k]
        if value > label[node]:
            label[node] = value
            heapq.heappush(queue, (-value, np.int64(node)))
    while queue:
        negative, node = heapq.heappop(queue)
        value = -negative
        if value < earliest:
            break
        if value < label[node] or settled[node]:
            continue
        settled[node] = True
        for k in range(incoming_pointer[node], incoming_pointer[node + 1]):
            event = incoming_events[k]
            if not event_dropoff[event] or event_arrival[event] + event_offset[event] > value:
                continue
            previous = event - 1
            while previous >= event_start[event]:
                if segment_failed[previous] or processed_segment[previous]:
                    break
                processed_segment[previous] = True
                if event_pickup[previous]:
                    target = event_node[previous]
                    if target >= 0:
                        candidate = (
                            event_departure[previous] - event_offset[previous] - boarding_allowance
                        )
                        if candidate > label[target]:
                            label[target] = candidate
                            heapq.heappush(queue, (-candidate, np.int64(target)))
                previous -= 1
        for arc in range(pointer[node], pointer[node + 1]):
            if edge_failed[edge[arc]]:
                continue
            target = head[arc]
            candidate = value - cost[arc]
            if candidate > label[target]:
                label[target] = candidate
                heapq.heappush(queue, (-candidate, np.int64(target)))
    return label


def no_events(n):
    return (
        np.zeros(n + 1, np.int64),
        np.empty(0, np.int32),
        np.empty(0, np.int32),
        np.empty(0, np.float64),
        np.empty(0, np.float64),
        np.empty(0, np.float64),
        np.empty(0, np.bool_),
        np.empty(0, np.bool_),
        np.empty(0, np.int32),
        np.empty(0, np.bool_),
    )


def event_incoming(n, nodes):
    valid = np.flatnonzero(nodes >= 0).astype(np.int32)
    order = valid[np.argsort(nodes[valid], kind="stable")]
    pointer = np.r_[0, np.cumsum(np.bincount(nodes[valid], minlength=n))].astype(np.int64)
    return pointer, order


def street_csr(net, mode, reverse=False, walk_speed=1.3, car_factor=0.6, cycle_speed=15 / 3.6):
    index = np.flatnonzero(net[mode])
    direction = (
        np.zeros(len(index), np.int32)
        if mode == "walk"
        else net[{"car": "direction", "cycle": "cycle_direction", "bus": "bus_direction"}[mode]][
            index
        ]
    )
    forward, backward = index[direction >= 0], index[direction <= 0]
    tail = np.r_[net["u"][forward], net["v"][backward]]
    head = np.r_[net["v"][forward], net["u"][backward]]
    edge = np.r_[forward, backward].astype(np.int32)
    weight = net["length"][edge].astype(float)
    if mode == "walk":
        weight /= walk_speed
    elif mode == "car":
        weight /= net["speed"][edge] * car_factor
    elif mode == "cycle":
        weight /= cycle_speed
    if reverse:
        tail, head = head, tail
    return csr(len(net["xy"]), tail, head, weight, edge)
