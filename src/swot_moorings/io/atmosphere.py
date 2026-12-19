"""Prelude atmospheric pressure CSV adapter (sea-level notebook cell 9)."""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from swot_moorings.provenance import record_processing
from swot_moorings.validation import validate_time


def read_barometric_pressure(
    path: Path,
    *,
    header: int = 2,
    time_column: str = "UTC",
    variable: str = "BarometricPressure/mbar_10min_Mean",
    units: str = "mbar",
) -> xr.Dataset:
    """Read atmospheric observations without resampling or duplicate removal.

    Parameters
    ----------
    path : pathlib.Path
        CSV file.
    header : int
        Zero-based header row, default 2.
    time_column, variable : str
        Timestamp and pressure columns.
    units : str
        Explicit units, mbar or hPa; no implicit conversion.

    Returns
    -------
    xarray.Dataset
        Pair(time) in mbar. Naive dates mean UTC; offset dates convert to UTC.
    """
    if units not in {"mbar", "hPa"}:
        raise ValueError("Atmospheric pressure units must be mbar or hPa")
    frame = pd.read_csv(path, header=header)
    time = (
        pd.to_datetime(frame[time_column], utc=True, errors="raise")
        .dt.tz_localize(None)
        .to_numpy()
    )
    pressure = np.asarray(pd.to_numeric(frame[variable], errors="raise"), dtype=float)
    ds = xr.Dataset(
        {"Pair": ("time", pressure, {"units": "mbar"})},
        coords={"time": time},
        attrs={
            "source_file": str(path.resolve()),
            "time_convention": "Naive timestamps interpreted as UTC; offsets converted to UTC",
        },
    )
    ds.time.attrs["timezone"] = "UTC"
    validate_time(ds.time)
    return record_processing(
        ds,
        "calc_sealevel_mooring.ipynb cell 9",
        {
            "header": header,
            "time_column": time_column,
            "variable": variable,
            "units": units,
            "qc": "none",
        },
    )
