import pandas as pd
from .sources import CITIES, MUNICIPALITIES


def directories(root):
    archive = root / "atlas" / "work" / "roads"
    return archive if archive.is_dir() else root


def network_path(root, city):
    return root / ("health" if city in CITIES else "underpasses") / "inputs"


def projects(root, city):
    if city in MUNICIPALITIES:
        frame = pd.read_csv(network_path(root, city) / f"{city}_sites.csv")
        frame = frame.loc[frame.status == "included"]
    else:
        frame = pd.read_csv(root / "review" / "inputs" / f"{city}_sites.csv")
        frame = frame.loc[frame.protected_length_m <= 1000].rename(
            columns={"project": "site", "protected_length_m": "metres"}
        )
    return frame.set_index("site", verify_integrity=True).sort_index()[["x", "y", "metres"]]
