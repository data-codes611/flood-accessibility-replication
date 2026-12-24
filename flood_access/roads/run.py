import pandas as pd

from ..inputs.roads import directories, network_path, projects
from ..inputs.sources import CITIES, MUNICIPALITIES
from .closures import evaluate
from .history import rank


def run(source, output):
    output.mkdir(parents=True, exist_ok=True)
    root = directories(source)
    origins = []
    for city in (*CITIES, *MUNICIPALITIES):
        scores, moves = evaluate(network_path(root, city), city)
        assert set(scores.site) == set(projects(root, city).index)
        scores.to_csv(output / f"{city}_scores.csv.gz", index=False)
        origins.append(moves)
    shifts = pd.concat(origins, ignore_index=True)
    assert len(shifts) == 225
    shifts.to_csv(output / "origins.csv", index=False)
    rank(root / "health" / "inputs").to_csv(output / "history.csv", index=False)
