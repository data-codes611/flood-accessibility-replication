from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from .sources import CITIES

PROCESSED = (
    "streets.npz",
    "exposure.npz",
    "facilities.csv",
    "oa_origins.csv",
    "paired_lsoa_origins.csv",
    "events_with_legs.csv.gz",
    "trips.csv.gz",
    "stops_attached.csv",
    "bus_footprints.npz",
    "bus_audit.json",
)


def inputs(city):
    if city not in CITIES:
        raise ValueError(city)
    return [Path("processed") / city / p for p in PROCESSED] + [
        Path("raw") / f"{city}_{k}.json" for k in ("facility_geometry", "entrance_nodes")
    ]


@contextmanager
def timetables(source, city, output):
    files = inputs(city)
    if (source / files[0]).is_file():
        yield source
        return
    archive = source / "archive" / "research.zip"
    with TemporaryDirectory(dir=output) as tmp:
        # Only open the city's model inputs. Never load stored decisions or model outputs.
        with ZipFile(archive) as data:
            suffix = "data/processed/" + city + "/paired_lsoa_origins.csv"
            (prefix,) = [p[: -len(suffix)] + "data/" for p in data.namelist() if p.endswith(suffix)]
            for f in files:
                item = data.getinfo(prefix + f.as_posix())
                if item.file_size > 256 * 1024**2:
                    raise ValueError(f"Unexpected input size for {f}")
                dest = Path(tmp) / f
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(data.read(item))
        yield Path(tmp)
