import numpy as np
from .services import failed_bus_segments
from .graph import latest, no_events


def route(
    model,
    closed,
    *,
    departure,
    budget,
    service,
    walk_speed=1.30,
    car_factor=0.60,
    parking=120.0,
    boarding=60.0,
    facility_snap_limit=200.0,
):
    assert len(closed) == len(model["net"]["u"]) and walk_speed > 0 and car_factor > 0
    facilities = model["facilities"].loc[model["facilities"].kind == service]
    assert len(facilities), f"No target facilities: {model['city']}/{service}"
    origins = model["origins"]
    deadline = departure + budget
    base = model["walk"]
    walking = (base[0], base[1], base[2] * 1.3 / walk_speed, base[3])
    valid = facilities.walk_snap_m <= facility_snap_limit
    destination = facilities.loc[valid, "walk_node"].values.astype(np.int32)
    offsets = facilities.loc[valid, "walk_snap_m"].values / walk_speed
    origin_nodes = origins.walk_node.values[:, None]
    origin_offsets = origins.walk_snap_m.values[:, None] / walk_speed
    event = model["event"]
    broken = failed_bus_segments(model, event, closed)
    label = latest(
        *walking,
        closed,
        destination,
        offsets,
        float(deadline),
        *event["incoming"],
        event["node"],
        event["arr"],
        event["dep"],
        event["offset_m"] / walk_speed,
        event["pickup"],
        event["dropoff"],
        event["first"],
        broken,
        float(boarding),
        float(departure),
    )
    car = model["car"]
    valid = facilities.car_snap_m <= facility_snap_limit
    car_destination = facilities.loc[valid, "car_node"].values.astype(np.int32)
    car_offsets = facilities.loc[valid, "car_snap_m"].values / walk_speed + parking
    car_origin_nodes = origins.car_node.values[:, None]
    car_origin_offsets = origins.car_snap_m.values[:, None] / walk_speed
    car_label = latest(
        car[0],
        car[1],
        car[2] * 0.6 / car_factor,
        car[3],
        closed,
        car_destination,
        car_offsets,
        float(deadline),
        *no_events(model["n"]),
        0.0,
        float(departure),
    )
    time_l = np.min(deadline - label[origin_nodes] + origin_offsets, axis=1)
    time_c = np.min(deadline - car_label[car_origin_nodes] + car_origin_offsets, axis=1)
    return {"lc": time_l, "car": time_c}
