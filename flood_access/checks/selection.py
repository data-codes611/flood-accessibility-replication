"""Verify the published cross-representation comparisons on the original inputs."""

import numpy as np
import pandas as pd

from flood_access.evaluation.common import CAPS, CITY, OUT, REPS, SCOPES, comparison


def run():
    T4 = pd.read_csv(OUT / "heldout_consequences.csv").set_index(["city", "scope", "window"])
    rows = []
    for city in CITY:
        for scope in SCOPES:
            for cap in CAPS:
                _data, train, held, _length, valid, saved = comparison(city, scope, cap)
                chosen = saved.loc[REPS, "project"].to_numpy(int) + 1
                assert np.array_equal(chosen, valid[train[valid].argmax(axis=0)])
                assert (saved.loc[REPS, "tie_count"] == 1).all()
                a, b = chosen[0], chosen[3]
                row = T4.loc[(city.title(), scope, cap // 60)]
                assert np.allclose(
                    held[[a, b], 3] * 60000, [row.coarse_h, row.fine_h], atol=1e-7, rtol=0
                )
                rows.append(
                    [
                        city.title(),
                        3 if scope == "daily3" else 4,
                        cap // 60,
                        *list(chosen - 1),
                        *list(held[a] * 60),
                        *list(held[b] * 60),
                        *list((held[b] - held[a]) * 60),
                        *list((held[chosen[2]] - held[a]) * 60),
                    ]
                )
    df = pd.DataFrame(
        rows,
        columns=["city", "service_count", "cap_minutes"]
        + [s + "_project" for s in ["CP", "CE", "FP", "FE"]]
        + [
            s + "_" + x + "_seconds"
            for s in ["CP", "FE", "FE_minus_CP", "FP_minus_CP"]
            for x in ["CP", "CE", "FP", "FE"]
        ],
    )
    assert len(df) == 30
    p = df.iloc[:, 3:7].to_numpy()
    d = df.iloc[:, 15:19].to_numpy()
    assert (p[:, 0] != p[:, 2]).sum() == (p[:, 1] != p[:, 3]).sum() == 24
    assert (p[:, 0] != p[:, 1]).sum() == 0 and (p[:, 2] != p[:, 3]).sum() == 2
    assert set(df.loc[p[:, 2] != p[:, 3], "service_count"]) == {4}
    assert (d > 0).sum(axis=0).tolist() == [3, 3, 24, 24]
    assert (d < 0).sum(axis=0).tolist() == [18, 18, 0, 0]
    assert (d == 0).sum(axis=0).tolist() == [9, 9, 6, 6]
    assert ((d[:, 0] * d[:, 3]) < 0).sum() == 18
    assert np.all(np.sign(d[:, 0]) == np.sign(d[:, 1])) and np.all(
        np.sign(d[:, 2]) == np.sign(d[:, 3])
    )
    assert ((p[:, 0] != p[:, 3]) == (d[:, 3] > 0)).all()
    assert np.array_equal(np.sign(df.iloc[:, 19:23].to_numpy()), np.sign(d))
    df["origin_change"] = np.where(p[:, 0] != p[:, 2], True, False)
    df["rank_reversal"] = np.where(d[:, 0] * d[:, 3] < 0, True, False)
    df.to_csv(OUT / "selections.csv", index=False, encoding="utf-8-sig", float_format="%.9f")
    print("Selection and four-reference checks passed using all 30 settings.")
