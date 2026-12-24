from argparse import ArgumentParser
from pathlib import Path


def roads(data, output):
    from .roads.run import run

    run(data, output / "roads")


def review(data, output):
    from .review.run import run
    from .review.comparison import comparison

    stats = run(data, output / "roads", output / "review")
    comparison(stats, output / "review")


def journeys(data, output):
    from .roads.journeys import run

    run(data, output)


def transit(data, output):
    from .inputs.sources import CITIES
    from .inputs.timetables import timetables
    from .planning.scan import run

    folder = output / "transit"
    folder.mkdir(parents=True, exist_ok=True)
    for city in CITIES:
        with timetables(data, city, folder) as source:
            run(city, source, folder)


def select(data, output):
    from .inputs.sources import CITIES
    from .planning.selection import select as evaluate
    from .planning.equity import compare

    from .planning.neighbourhoods import trace

    folder = output / "transit"
    choices = {city: evaluate(city, folder) for city in CITIES}
    compare(choices.values(), folder)
    trace(data, folder, choices["york"])


def main():
    steps = {fn.__name__: fn for fn in [roads, review, journeys, transit, select]}
    parser = ArgumentParser()
    parser.add_argument("stage", choices=["all", "test", *steps], nargs="?", default="all")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep scientific checks enabled.")
    if args.stage == "test":
        from .checks.routing import run

        run()
        return
    for fn in steps.values() if args.stage == "all" else [steps[args.stage]]:
        fn(args.data, args.output)


if __name__ == "__main__":
    main()
