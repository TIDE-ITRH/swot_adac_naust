from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

def run(cfg: dict[str, Any]) -> Path: ...
def load_mooring(
    site: dict[str, Any],
    settings: dict[str, Any],
    start: np.datetime64,
    end: np.datetime64,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]: ...
