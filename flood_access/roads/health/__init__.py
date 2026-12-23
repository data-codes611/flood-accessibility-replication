"""Compare the English projects with railway crossings in Beijing.

English actions use Environment Agency RoFSW data under the Open Government Licence.
Beijing screening records index the emergency management statistical bulletins:
https://yjglj.beijing.gov.cn/attach/0/633d8568777c45da8a1bc3d037dbf7cf.pdf#page=91
https://yjglj.beijing.gov.cn/attach/0/e1a17029b5954d109ce81b2ca2d1b109.pdf#page=70
https://yjglj.beijing.gov.cn/attach/0/00290596f85f446395c6d7e41edfa7bf.pdf#page=57
"""
from pathlib import Path

from flood_access import RESULTS
from flood_access.inputs.sources import CITIES

INPUTS = Path(__file__).resolve().parent / "inputs"
OUTPUT = RESULTS / "health"
CITIES_WITH_BEIJING = (*CITIES, "beijing")


def run():
    from . import compare, connection, summarise

    OUTPUT.mkdir(exist_ok=True, parents=True)
    for city in CITIES_WITH_BEIJING:
        compare.calculate(city)
    summarise.run()
    connection.rerank()
