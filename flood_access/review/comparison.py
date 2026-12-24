import pandas as pd


def comparison(settings, output):
    breadth = settings.groupby(["city", "rule"], sort=False).agg(
        minimum=("union", "min"),
        mean=("union", "mean"),
        maximum=("union", "max"),
        once=("once", "mean"),
        first=("n1", "mean"),
        fifth=("n5", "mean"),
        covered=("share5", "mean"),
        reduction=("fewer", "mean"),
    )
    breadth.to_csv(output / "nominations.csv")

    rows = []
    for region, block in settings.groupby("region", sort=False):
        for dest in ("health", "hospital", "pooled"):
            group = block if dest == "pooled" else block.loc[block.dest == dest]
            means = group[["short5", "shortf", "pp", "saved_grid", "saved_freq", "km_gain"]].mean()
            change = group.pp
            rows.append(
                dict(
                    region=region,
                    dest=dest,
                    cases=len(group),
                    **means.to_dict(),
                    lower=(change > 1e-7).sum(),
                    equal=(change.abs() <= 1e-7).sum(),
                    higher=(change < -1e-7).sum()
                )
            )
    summary = pd.DataFrame(rows)
    assert (summary[["lower", "equal", "higher"]].sum(axis=1) == summary.cases).all()
    summary.to_csv(output / "shortfall.csv", index=False)
    print(summary.loc[summary.dest == "pooled"].to_string(index=False))
