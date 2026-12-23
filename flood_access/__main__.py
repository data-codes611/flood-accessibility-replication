"""Run the model from the repository root."""

import argparse

from flood_access.inputs.sources import CITIES


def prepare():
    from flood_access.inputs.facilities import prepare_inputs

    prepare_inputs()


def scan():
    from flood_access.planning import scan

    for city in CITIES:
        scan.run(city)


def select():
    from flood_access.planning import selection

    for city in CITIES:
        selection.run(city)


def stress():
    from flood_access.planning import benefits
    from flood_access.sensitivity import budgets, connectors, profiles

    for city in CITIES:
        benefits.run(city)
        profiles.run(city)
    connectors.run("york")
    budgets.run()


def summarize():
    from flood_access.evaluation import (
        allocation,
        choices,
        coverage,
        losses,
        resources,
        sensitivity,
        stability,
    )

    coverage.facilities()
    coverage.population()
    coverage.connectors()
    choices.holdout_and_rules()
    sensitivity.support_and_sensitivity()
    resources.costs_and_car_bounds()
    losses.run()
    stability.run()
    allocation.run()


def verify():
    from flood_access.checks import forward, replay, selection

    selection.run()
    forward.run()
    replay.run()


def roads():
    from flood_access.roads import health, underpasses

    health.run()
    underpasses.run()


def test():
    from flood_access.checks import routing

    routing.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = [prepare, scan, select, stress, summarize, verify, roads]
    commands = {step.__name__: step for step in [test, *stages]}
    parser.add_argument("stage", choices=["all", *commands])
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to keep scientific checks enabled.")
    for step in stages if args.stage == "all" else [commands[args.stage]]:
        print(f"Running {step.__name__}", flush=True)
        step()
