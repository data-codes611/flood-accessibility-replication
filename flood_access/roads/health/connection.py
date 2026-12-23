"""Compare total benefits with the benefits for origins retaining a route."""
import pandas as pd

from . import CITIES_WITH_BEIJING, INPUTS, OUTPUT
from .summarise import shortlist, table


def rerank():
    rows = []
    sites = pd.read_csv(INPUTS / "sites.csv")
    for city in CITIES_WITH_BEIJING:
        x = table(city)
        if city == "beijing":
            x = x[x.site.isin(sites[sites.prior].site)]
        for (attach, service, cap), t in x.groupby(["attachment", "service", "cap"]):
            for score in ("all", "finite"):
                value = t.person_km if score == "all" else t.detour_km + t.beyond_km
                m = t.assign(loss=value).pivot(
                    index="site", columns="scale", values="loss"
                )
                for sc in (500, 1000):
                    a = shortlist(m, 100)
                    b = shortlist(m, sc)
                    z = shortlist(m, 100, 1)
                    y = shortlist(m, sc, 1)
                    rows.append(
                        [
                            city,
                            attach,
                            service,
                            cap,
                            score,
                            sc,
                            len(a),
                            len(b),
                            len(a & b),
                            len(z & y) == 0,
                            " ".join(map(str, sorted(a))),
                            " ".join(map(str, sorted(b))),
                        ]
                    )
    r = pd.DataFrame(
        rows,
        columns="city attachment service cap score scale fine_n coarse_n shared changed fine_list coarse_list".split(),
    )
    primary = r.query('cap==10000 and service=="health" and scale==500')
    assert primary.fine_n.eq(5).all() and primary.coarse_n.eq(5).all()
    print(primary.groupby(["attachment", "score"])[["shared", "changed"]].sum())
    print(primary.pivot(index="city", columns=["attachment", "score"], values="shared"))
    assert len(r) == 288
    r.to_csv(OUTPUT / "connection.csv", index=False)
