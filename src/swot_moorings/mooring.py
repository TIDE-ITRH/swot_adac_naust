"""mooring helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from swot_moorings.filtering import filt, smooth_depth
from swot_moorings.provenance import record_processing


def filter_comparison_mooring(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Filter full records before slicing, preserving cell 10 NaN handling.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    xr.Dataset
        New result dataset with source conventions preserved.
    """
    out = ds.copy(deep=True)
    for name in ("eta_steric", "eta_b", "eta"):
        if name not in out:
            continue
        value = ds[name]
        if name == "eta_b":
            value = value.fillna(0) - ds["eta_tide_fes"].isel(lon=0)
        if value.dims[-1] != "time":
            raise ValueError(f"{name} must have time as its last dimension")
        out[name].data = filt(
            value, settings["period"], settings["dt"], order=settings["order"]
        )
    out.attrs["history"] = (
        str(ds.attrs.get("history", "")) + "\nHigh-pass filtered; source cell 10"
    )
    return record_processing(out, "Mooring processing settings", settings)


def filter_combined_mooring(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """High-pass full steric and detided bottom records before slicing (cell 10).

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    xr.Dataset
        New result dataset with source conventions preserved.
    """
    out = ds.copy(deep=True)
    for name in ("eta_steric", "eta_b"):
        if name not in ds:
            continue
        values = ds[name]
        if name == "eta_b":
            values = values.fillna(0) - ds.eta_tide_fes.isel(lon=0)
        if values.dims != ("time",):
            raise ValueError(f"{name} must be a one-dimensional time series")
        out[name].data = filt(
            values, settings["period"], settings["dt"], order=settings["order"]
        )
    out.attrs["history"] = (
        str(ds.attrs.get("history", ""))
        + "\nHigh-pass steric and detided bottom height; cell 10"
    )
    return record_processing(out, "Mooring processing settings", settings)


def smooth_uvw(ds: xr.Dataset, varname: str = "w", nsmooth: int = 5) -> xr.DataArray:
    """Zero-fill NaNs and convolve in depth with zero padding (cell 20).

    Unlike the notebook, this function does not mutate the input array.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    varname : str
        Velocity component to smooth, without modifying the input.
    nsmooth : int
        Depth-bin count for the zero-padded normalized boxcar.

    Returns
    -------
    xr.DataArray
        Computed field on the original or explicitly selected coordinates.
    """
    if ds[varname].dims != ("prof_z_nom", "time"):
        raise ValueError(f"{varname} must have dimensions (prof_z_nom, time)")
    return ds[varname].copy(data=smooth_depth(ds[varname].values, nsmooth))


def prepare_velocity(
    ds: xr.Dataset,
    settings: dict[str, Any],
    start: np.datetime64,
    end: np.datetime64,
    nsmooth: int,
) -> xr.Dataset:
    """Filter u/v over full records, slice, then smooth u/v/w (cells 21, 34).

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.
    start : np.datetime64
        Inclusive window start in UTC.
    end : np.datetime64
        Inclusive window end in UTC.
    nsmooth : int
        Depth-bin count for the zero-padded normalized boxcar.

    Returns
    -------
    xr.Dataset
        New result dataset with source conventions preserved.
    """
    out = ds.copy(deep=True)
    for name in ("u", "v"):
        if out[name].dims != ("prof_z_nom", "time"):
            raise ValueError(f"{name} must have dimensions (prof_z_nom, time)")
        out[name].data = filt(
            out[name].fillna(0),
            settings["period"],
            settings["dt"],
            order=settings["order"],
        )
    out = out.sel(time=slice(start, end))
    if out.sizes["time"] < 3:
        raise ValueError(
            "At least three velocity times are required within the comparison interval"
        )
    result = xr.Dataset(
        {name: smooth_uvw(out, name, nsmooth) for name in ("u", "v", "w")},
        attrs=ds.attrs,
    )
    return record_processing(
        result,
        "Velocity filtering and depth smoothing; comparison cells 20–21, 34",
        dict(settings, nsmooth=nsmooth),
    )


def raw_velocity_diagnostics(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Filter raw velocity/IMU channels for exploratory cells 28–33.

    Range selection uses nearest neighbor. Acceleration integration is a
    simple cumulative sum with the configured constant sampling interval.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    xr.Dataset
        New result dataset with source conventions preserved.
    """
    out = xr.Dataset(coords={"time": ds.time})
    for direction, component in [("E", "x"), ("N", "y")]:
        acceleration = filt(
            ds.accel.sel(dirIMU=direction),
            settings["band_periods"],
            settings["dt"],
            btype="band",
            order=settings["order"],
        )
        velocity = ds.vel.sel(dir=direction).sel(
            range=settings["range"], method="nearest"
        )
        out[f"accel_{component}"] = ("time", acceleration)
        out[f"velocity_{component}"] = (
            "time",
            filt(
                velocity,
                settings["cutoff"],
                settings["dt"],
                btype="low",
                order=settings["order"],
            ),
        )
        out[f"integrated_accel_{component}"] = (
            "time",
            np.cumsum(acceleration * settings["dt"]),
        )
    out.attrs.update(ds.attrs)
    out.attrs["history"] = (
        str(ds.attrs.get("history", "")) + "\nRaw IMU diagnostics; source cells 28–33"
    )
    return record_processing(out, "Mooring processing settings", settings)


def smooth_w(ds: xr.Dataset, nsmooth: int = 5) -> xr.DataArray:
    """Zero-fill NaNs and boxcar-smooth depth without mutating input (cell 9).

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    nsmooth : int
        Depth-bin count for the zero-padded normalized boxcar.

    Returns
    -------
    xr.DataArray
        Computed field on the original or explicitly selected coordinates.
    """
    if ds.w.ndim != 2 or ds.w.dims[-1] != "time":
        raise ValueError("w must have dimensions (depth, time)")
    return ds.w.copy(data=smooth_depth(ds.w.values, nsmooth))
