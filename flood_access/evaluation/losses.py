"""Baseline loss distributions and paired neighbourhood exposure."""

import numpy as np
import pandas as pd

from flood_access import RESULTS
from flood_access.evaluation.common import CITY, OUT, city_data
from flood_access.planning.projects import window

SERVICES = ["GP", "Pharmacy", "Food", "Hospital"]


def weights(data, level="oa"):
    o = data["origins"]
    result = o.no_car_households.values * o.origin_level.eq(level).values
    return result / result.sum()


def losses(data):
    b = data["baseline"]
    return np.maximum(0, window(b["free"][1], 3600)[:, None, :, :] - window(b["initial"][1], 3600))


def weighted_quantiles(x, w, quantiles):
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    p = np.cumsum(w) / w.sum()
    return np.interp(quantiles, p, x)


def parent_losses(data, loss):
    o = data["origins"]
    loss = loss[:3].mean(axis=(0, 1))
    point = o.copy()
    point["loss_minutes"] = loss
    coarse = point.loc[point.origin_level.eq("lsoa")].copy().set_index("CODE")
    fine = point.loc[point.origin_level.eq("oa")].copy()
    fine["weighted_loss"] = fine.loss_minutes * fine.no_car_households
    grouped = fine.groupby("LSOA21CD")[["no_car_households", "households", "weighted_loss"]].sum()
    assert np.allclose(grouped.no_car_households, coarse.loc[grouped.index, "no_car_households"])
    metrics = coarse[["households", "no_car_households", "loss_minutes"]].rename(
        columns={"loss_minutes": "coarse_loss"}
    )
    metrics["fine_loss"] = grouped.weighted_loss / grouped.no_car_households.replace(0, np.nan)
    metrics["no_car_share"] = metrics.no_car_households / metrics.households * 100
    metrics["gap_minutes"] = metrics.fine_loss - metrics.coarse_loss
    metrics["absolute_gap"] = metrics.gap_minutes.abs()

    return metrics


def run():
    exceedance = []
    records = []
    parents = []
    grid = np.linspace(0, 60, 601)
    for city in CITY:
        d = city_data(city)
        with np.load(RESULTS / "paired_scan" / f"{city}_baselines.npz") as baselines:
            a = losses({"baseline": baselines})[:, :, 0, :]
        assert a.shape[-1] == len(d["origins"])
        parents.append(parent_losses(d, a).assign(city=city))
        for level in ["lsoa", "oa"]:
            sample = a[:3].ravel()
            mass = np.broadcast_to(weights(d, level), (3, 9, len(d["origins"]))).ravel() / 27
            order = np.argsort(sample)
            x = sample[order]
            w = mass[order]
            cumulative = np.r_[0, np.cumsum(w)]
            survival = (1 - cumulative[np.searchsorted(x, grid, side="right")]) * 1000
            survival = np.maximum(survival, 0)
            assert np.all(np.diff(survival) <= 1e-7)
            exceedance.extend(
                {"city": city, "origin_level": level, "loss_minutes": x, "exceedance_per_1000": y}
                for x, y in zip(grid, survival)
            )

        w0 = weights(d)
        for si, service in enumerate(SERVICES):
            x = a[si].ravel()
            w = np.broadcast_to(w0, (9, len(w0))).ravel() / 9
            use = (x > 1e-7) & (w > 0)
            positive = w[use].sum()
            xp = x[use]
            wp = w[use]
            assert len(np.unique(xp)) >= 2 and positive > 0
            quartiles = weighted_quantiles(xp, wp, [0.25, 0.5, 0.75])
            records.append(
                {
                    "city": city,
                    "service": service,
                    "positive_weight": positive,
                    "zero_weight": 1 - positive,
                    "positive_states": int(use.sum()),
                    "q25_minutes": quartiles[0],
                    "median_minutes": quartiles[1],
                    "q75_minutes": quartiles[2],
                }
            )

    frame = (
        pd.concat(parents)
        .rename_axis("parent")
        .reset_index()
        .dropna(subset=["absolute_gap", "no_car_share"])
    )
    threshold = frame.loc[frame.absolute_gap > 1e-7, "absolute_gap"].median()
    assert threshold > 0
    frame["share_class"] = np.digitize(frame.no_car_share, [25, 50])
    frame["gap_class"] = np.where(
        frame.absolute_gap <= 1e-7, 0, np.where(frame.absolute_gap <= threshold, 1, 2)
    )
    frame.to_csv(OUT / "neighbourhoods.csv", index=False)
    pd.DataFrame(exceedance).to_csv(OUT / "exceedance.csv", index=False)
    pd.DataFrame(records).to_csv(OUT / "loss_quantiles.csv", index=False)
