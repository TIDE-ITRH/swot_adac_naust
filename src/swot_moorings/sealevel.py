"""Pressure alignment and v3 sea level from calc_sealevel_mooring cells 5–19."""

import numpy as np
import xarray as xr

from swot_moorings.provenance import record_processing
from swot_moorings.steric import SIGN_CONVENTION
from swot_moorings.validation import require_units, validate_time


def prepare_bottom_pressure(
    pressure: xr.DataArray,
    time: xr.DataArray,
    *,
    start: np.datetime64,
    end: np.datetime64,
    stride: int = 16,
    frequency: str = "60s",
) -> xr.DataArray:
    """Stride original BPR, window, resample, then interpolate (cells 5–7).

    Parameters
    ----------
    pressure : xarray.DataArray
        Complete BPR_Pressure(time) in dbar.
    time : xarray.DataArray
        Existing steric UTC grid.
    start, end : numpy.datetime64
        Inclusive BPR window applied after striding.
    stride : int
        Original-record sample stride, without anti-alias filtering.
    frequency : str
        Resampling frequency; start_day origin, left labels and closure.

    Returns
    -------
    xarray.DataArray
        Pressure on target times; empty bins/out-of-range values remain NaN.
    """
    validate_time(pressure.time)
    validate_time(time)
    if pressure.dims != ("time",) or type(stride) is not int or stride < 1:
        raise ValueError(
            "Require one-dimensional pressure and a positive integer stride"
        )
    require_units(pressure, {"dbar"})
    selected = pressure.isel(time=slice(None, None, stride)).sel(time=slice(start, end))
    if not selected.size:
        raise ValueError("BPR window contains no strided samples")
    averaged = selected.resample(
        time=frequency, origin="start_day", closed="left", label="left"
    ).mean()
    return averaged.interp(time=time.values)


def interpolate_air_pressure(
    pressure: xr.DataArray, time: xr.DataArray
) -> xr.DataArray:
    """Interpolate original atmospheric samples directly (cell 10).

    Parameters
    ----------
    pressure : xarray.DataArray
        Pair(time) in mbar.
    time : xarray.DataArray
        Target steric time coordinate.

    Returns
    -------
    xarray.DataArray
        Aligned pressure, with no resampling or extrapolation.
    """
    validate_time(pressure.time)
    validate_time(time)
    if pressure.dims != ("time",):
        raise ValueError("Pair must be one-dimensional")
    require_units(pressure, {"mbar", "hPa"})
    return pressure.interp(time=time.values)


def pressure_height_components(
    bottom: xr.DataArray,
    atmosphere: xr.DataArray,
    steric: xr.DataArray,
    *,
    rho0: float = 1024,
    gravity: float = 9.81,
) -> xr.Dataset:
    """Demean aligned pressures and assemble pressure-domain arithmetic (cell 11).

    Parameters
    ----------
    bottom, atmosphere, steric : xarray.DataArray
        Exactly aligned time series, in dbar, mbar and metres respectively.
    rho0, gravity : float
        Reference density (kg m-3) and gravity (m s-2).

    Returns
    -------
    xarray.Dataset
        eta, eta_b, eta_a and eta_steric in metres.
    """
    if not np.isfinite([rho0, gravity]).all() or min(rho0, gravity) <= 0:
        raise ValueError("rho0 and gravity must be finite and positive")
    for field, units in (
        (bottom, {"dbar"}),
        (atmosphere, {"mbar", "hPa"}),
        (steric, {"m"}),
    ):
        if field.dims != ("time",):
            raise ValueError("All pressure/steric components must be one-dimensional")
        validate_time(field.time)
        require_units(field, units)
    bottom, atmosphere, steric = xr.align(bottom, atmosphere, steric, join="exact")
    # Remove scalar site metadata from arithmetic, retaining it in the assembly.
    bottom, atmosphere, steric = [
        v.reset_coords(drop=True) for v in (bottom, atmosphere, steric)
    ]
    pb = (bottom - bottom.mean()) * 10000.0
    pa = (atmosphere - atmosphere.mean()) * 100.0
    ps = gravity * rho0 * steric
    cff = np.power(gravity * rho0, -1.0)
    result = xr.Dataset(
        {
            "eta": cff * (pb - pa - ps),
            "eta_b": pb * cff,
            "eta_a": pa * cff,
            "eta_steric": ps * cff,
        }
    )
    for key in result:
        result[key].attrs = {
            "units": "m",
            "long_name": str(key) + " sea-level component",
        }
    result.eta.attrs["comments"] = "eta = eta_b - eta_a - eta_steric"
    return record_processing(
        result,
        "calc_sealevel_mooring.ipynb cells 11, 18–19",
        {
            "rho0": rho0,
            "gravity": gravity,
            "dbar_to_Pa": 10000,
            "mbar_to_Pa": 100,
            "metadata_correction": "removed erroneous second division by rho0*g",
            "demeaning": "aligned record; skip NaNs",
        },
    )


def assemble_sealevel(
    steric: xr.Dataset,
    bottom: xr.DataArray,
    atmosphere: xr.DataArray,
    *,
    sign_convention: str | None = None,
    rho0: float = 1024,
    gravity: float = 9.81,
) -> xr.Dataset:
    """Validate v4 identity and retain steric provenance (cells 11, 18–19).

    Parameters
    ----------
    steric : xarray.Dataset
        v4 steric product with eta_steric(time).
    bottom, atmosphere : xarray.DataArray
        Aligned pressure series.
    sign_convention : str, optional
        Explicit v4 assumption required only for legacy files lacking identity.
    rho0, gravity : float
        Physical constants as in pressure_height_components.

    Returns
    -------
    xarray.Dataset
        Components with scalar site coordinates; tides attached separately.
    """
    from swot_moorings.validation import site_coordinates

    recorded = steric.attrs.get("steric_sign_convention")
    if (
        recorded is not None
        and sign_convention is not None
        and recorded != sign_convention
    ):
        raise ValueError("Configured sign convention conflicts with steric metadata")
    if (recorded or sign_convention) != SIGN_CONVENTION:
        raise ValueError(
            "Require explicit v4 steric sign convention; filenames are insufficient"
        )
    lon, lat = site_coordinates(steric)
    result = pressure_height_components(
        bottom, atmosphere, steric.eta_steric, rho0=rho0, gravity=gravity
    )
    new_history = result.attrs["history"]
    result.attrs = {
        **steric.attrs,
        "product_version": "v3",
        "steric_sign_convention": SIGN_CONVENTION,
        "history": str(steric.attrs.get("history", "")) + new_history,
    }
    result = result.assign_coords(lon_nom=lon, lat_nom=lat)
    result.time.attrs["timezone"] = "UTC"
    return record_processing(
        result, "Sea-level assembly", {"legacy_sign_assumption": sign_convention}
    )
