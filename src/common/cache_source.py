"""Tells whether cached token windows were made from the data file as it is now (Phases 4 and 5)."""

from pathlib import Path

import numpy as np


def file_state(path) -> str:
    """Name, size and time of the last change of a file; a cache saves this as `source`."""
    stat = Path(path).stat()
    return f"{Path(path).name} {stat.st_size} {stat.st_mtime_ns}"


def made_from(cache, path) -> bool:
    """Whether the .npz cache was made from the file at `path`, as it is now."""
    with np.load(cache) as saved:
        return "source" in saved.files and str(saved["source"]) == file_state(path)
