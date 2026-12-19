"""Explicit schema checks for the Phase 2 generation contracts."""

import numpy as np
import xarray as xr


def validate_time(time: xr.DataArray) -> None:
    """Require nonempty, unique, increasing UTC-compatible datetime coordinates.

    Parameters
    ----------
    time : xarray.DataArray
        One-dimensional time coordinate. Naive values are interpreted as UTC.
    """
    values = time.values
    if time.dims != ("time",) or not values.size or values.dtype.kind != "M":
        raise ValueError("time must be a nonempty one-dimensional datetime coordinate")
    if np.any(np.isnat(values)) or np.any(np.diff(values) <= np.timedelta64(0, "ns")):
        raise ValueError("time must be finite, unique and strictly increasing")
    if time.attrs.get("timezone", "UTC") not in ("UTC", "utc"):
        raise ValueError("time timezone must be UTC")


def require_units(
    value: xr.DataArray, accepted: set[str], assumed: str | None = None
) -> None:
    """Validate units without converting or silently overriding metadata.

    Parameters
    ----------
    value : xarray.DataArray
        Input field.
    accepted : set of str
        Unit spellings supported without conversion.
    assumed : str, optional
        Explicit unit assumption used only when source units are missing.
    """
    units = value.attrs.get("units") or assumed
    if units not in accepted:
        raise ValueError(
            f"{value.name}: expected units in {sorted(accepted)}, got {units!r}"
        )


def site_coordinates(ds: xr.Dataset) -> tuple[float, float]:
    """Validate and return scalar nominal site coordinates.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset containing lon_nom and lat_nom.

    Returns
    -------
    tuple of float
        Longitude (-180..180) and latitude (-90..90), in degrees.
    """
    for key in ("lon_nom", "lat_nom"):
        if key not in ds or ds[key].ndim != 0:
            raise ValueError(f"Require scalar {key} or explicit configured coordinates")
    lon, lat = float(ds.lon_nom), float(ds.lat_nom)
    if not (
        np.isfinite(lon)
        and np.isfinite(lat)
        and -180 <= lon <= 180
        and -90 <= lat <= 90
    ):
        raise ValueError("Invalid nominal site coordinates")
    return lon, lat
