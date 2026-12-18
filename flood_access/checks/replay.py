"""Recompute selected project gains directly from each city network."""

import json

import numpy as np
import pandas as pd

from flood_access.inputs.entrances import entrance_representation
from flood_access.inputs.sources import CITIES, ROOT
from flood_access.planning.cohort import load_paired, paired_weights
from flood_access.planning.projects import SERVICES, projects, solve, window
from flood_access.routing.multimodal import cases, closures


def run():
    checks = []
    for city in CITIES:
        model = load_paired(city)
        weights = paired_weights(model)
        point = model["facilities"].copy()
        entrance = entrance_representation(model)[0]
        _, groups = projects(model)
        source = ROOT / "results" / "paired_scan"
        values = np.load(source / f"{city}_values.npz")["values"]
        decisions = pd.read_csv(ROOT / "results" / "paired_summary" / f"{city}_decisions.csv")
        chosen = decisions.query(
            "aggregate=='daily3' and weight=='no_car_households' and cap_seconds==3600 and budget_m==1000 and cost_convention=='risk_length' and objective in ['LSOA_point','OA_entrance']"
        )
        max_error = 0.0
        count = 0
        for project in sorted(set(chosen.project) - {-1}):
            q = values[project + 1, :, :, :, 0, 1, :][..., [0, 3]]
            ci = int(np.argmax(q.max(axis=(0, 1, 3))))
            closed = closures(model, cases(model)[ci])
            fixed = closed.copy()
            fixed[groups[project]] = False
            for gi, facilities in enumerate([point, entrance]):
                model["facilities"] = facilities
                for si, service in enumerate(SERVICES):
                    before = solve(model, closed, service)
                    after = solve(model, fixed, service)
                    for mi, key in enumerate(["lc", "car"]):
                        reproduced = weights @ (
                            window(after[key], 3600) - window(before[key], 3600)
                        )
                        expected = values[project + 1, gi, si, ci, mi, 1, :]
                        error = float(abs(reproduced - expected).max())
                        max_error = max(max_error, error)
                        assert error < 1e-7, (city, project, ci, service, key, error)
                        count += len(expected)
        checks.append(
            {
                "city": city,
                "weighted_means_reconstructed": count,
                "max_absolute_error_minutes": max_error,
            }
        )
        print("gain replay", city, count, max_error, flush=True)
    (ROOT / "results" / "replay.json").write_text(
        json.dumps({"checks": checks, "all_passed": True}, indent=2), encoding="utf-8"
    )
