import pandas as pd
from .closures import evaluate


def rank(folder):
    scores, _ = evaluate(folder, "beijing", recorded=True)
    sites = pd.read_csv(folder / "sites.csv")
    assert len(sites) == 22 and sites.prior.sum() == 21 and sites.later.sum() == 4
    history = scores.loc[scores.rule == "nearest", ["site", "shift", "total"]].merge(
        sites[["site", "road", "prior", "later"]], on="site", validate="many_to_one"
    )
    history["scale"] = history.pop("shift").map({-1: 100, 0: 500})
    for method in ("min", "max"):
        history[method + "_rank"] = (
            history.total.where(history.prior)
            .groupby(history.scale)
            .rank(method=method, ascending=False)
        )
    assert len(history) == 2 * len(sites)
    return history.sort_values(["scale", "min_rank", "site"])
