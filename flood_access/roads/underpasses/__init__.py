"""Single-crossing closures and the review of candidate sites across grid alignments."""
import json
from pathlib import Path

from flood_access import RESULTS

INPUTS = Path(__file__).resolve().parent / "inputs"
OUTPUT = RESULTS / "underpasses"
CENTRES = json.loads((INPUTS / "centres.json").read_text(encoding="utf8"))


def run():
    from . import stress, screen, decision

    OUTPUT.mkdir(exist_ok=True, parents=True)
    for city in CENTRES:
        stress.evaluate(city)
    screen.run()
    decision.check()
