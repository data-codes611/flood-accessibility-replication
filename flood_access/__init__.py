"""Street flood protection and access to essential services."""

from pathlib import Path

ROOT = Path.cwd()
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"


def peak_mib():
    import sys

    if sys.platform == "win32":
        import psutil

        return psutil.Process().memory_info().peak_wset / 1024**2
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024**2 if sys.platform == "darwin" else 1024)
