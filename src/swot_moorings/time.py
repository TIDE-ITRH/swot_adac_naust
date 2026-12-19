"""time helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import numpy as np
import xarray as xr

from swot_moorings.coordinates import geographic_mask


def observation_time(ds: xr.Dataset, settings: dict[str, Any]) -> np.datetime64:
    """Read the configured time index or explicit UTC time (cells 11, 13).

    The default index [100, 100] retains the notebook's choice; this is not
    a nearest-mooring lookup despite the original cell 13 comment.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    np.datetime64
        Result of the operation described above, preserving source ordering.
    """
    if settings.get("time_utc"):
        stamp = datetime.fromisoformat(str(settings["time_utc"]))
        if stamp.tzinfo is not None:
            stamp = stamp.astimezone(UTC).replace(tzinfo=None)
        value = np.datetime64(stamp)
    else:
        index = tuple(settings["time_index"])
        if len(index) != ds.time.ndim:
            raise ValueError("swot.time_index must match the time variable dimensions")
        try:
            value = np.datetime64(ds.time.values[index])
        except IndexError as error:
            raise ValueError(
                "swot.time_index is outside the geographic subset"
            ) from error
    if np.isnat(value):
        raise ValueError("SWOT observation time is NaT")
    return value


def utc_time(value: Any) -> np.datetime64:
    """Normalize explicit offsets to UTC; interpret naive times as UTC.

    Parameters
    ----------
    value : Any
        ISO timestamp; naive values mean UTC and explicit offsets are converted.

    Returns
    -------
    np.datetime64
        Result of the operation described above, preserving source ordering.
    """
    stamp = datetime.fromisoformat(str(value))
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone(UTC).replace(tzinfo=None)
    return np.datetime64(stamp)


def swot_observation_time(ds: xr.Dataset, settings: dict[str, Any]) -> np.datetime64:
    """Select version-D first matching column time or legacy subset index (cell 5).

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    np.datetime64
        Result of the operation described above, preserving source ordering.
    """
    if settings["version"] == "L2_versionD":
        if ds.longitude.ndim != 2 or ds.time.ndim != 1:
            raise ValueError("L2_versionD requires 2D geolocation and 1D time")
        column_dim = ds.longitude.dims[1]
        column = settings["time_column"]
        if not 0 <= column < ds.sizes[column_dim]:
            raise ValueError("swot.time_column is outside the swath")
        column_ds = ds.isel({column_dim: column})
        mask = geographic_mask(
            column_ds, settings["area"], settings["latitude_padding"]
        )
        selected = ds.time.where(mask, drop=True)
        if not selected.size:
            raise ValueError("No times within the area at swot.time_column")
        value = np.datetime64(selected.values[0])
    else:
        index = tuple(settings["time_index"])
        if len(index) != ds.time.ndim:
            raise ValueError("swot.time_index must match the time dimensions")
        try:
            value = np.datetime64(ds.time.values[index])
        except IndexError as error:
            raise ValueError(
                "swot.time_index is outside the geographic subset"
            ) from error
    if np.isnat(value):
        raise ValueError("Selected SWOT time is NaT")
    return value


def time_window(
    observed: np.datetime64, settings: dict[str, Any]
) -> tuple[np.datetime64, np.datetime64, np.datetime64]:
    """Derive the default ±6-hour window or use explicit UTC bounds (cell 6).

    Parameters
    ----------
    observed : np.datetime64
        Selected UTC observation time.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    tuple[np.datetime64, np.datetime64, np.datetime64]
        Result of the operation described above, preserving source ordering.
    """
    marker = settings.get("swot_time", observed)
    half_width = np.timedelta64(int(settings["half_width_hours"] * 3600), "s")
    return (
        settings.get("start", marker - half_width),
        settings.get("end", marker + half_width),
        marker,
    )
