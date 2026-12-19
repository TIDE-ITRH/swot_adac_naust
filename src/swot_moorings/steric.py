"""Production v4 steric calculation from calc_steric_height_moorings cells 9–19."""

from collections.abc import Callable
from importlib.metadata import version
from typing import Any

import numpy as np
import xarray as xr

from swot_moorings.provenance import record_processing
from swot_moorings.validation import validate_time

SIGN_CONVENTION = "v4_positive_density_anomaly_integral"


def _temperature_contract(temperature: xr.DataArray) -> None:
    if temperature.dims != ("z_nom", "time"):
        raise ValueError(
            "Temperature must have dimensions (z_nom, time), in that order"
        )
    validate_time(temperature.time)
    z = temperature.z_nom.values
    if z.size < 2 or not np.all(np.isfinite(z)) or np.any(np.diff(z) <= 0):
        raise ValueError(
            "z_nom must contain at least two finite increasing positive-up depths"
        )


def fill_temperature_depth(temperature: xr.DataArray) -> xr.DataArray:
    """Linearly fill/extrapolate in depth only (cell 9).

    Parameters
    ----------
    temperature : xarray.DataArray
        Temperature on increasing positive-up (z_nom, time).

    Returns
    -------
    xarray.DataArray
        Filled temperature; profiles with insufficient data retain NaNs.
    """
    _temperature_contract(temperature)
    return temperature.interpolate_na(
        "z_nom", method="linear", fill_value="extrapolate"
    )


def linear_density_anomaly(
    temperature: xr.DataArray, *, alpha: float = -2e-4, rho0: float = 1024
) -> xr.DataArray:
    """Compute the linear diagnostic and then zero-fill NaNs (cells 10–11).

    Parameters
    ----------
    temperature : xarray.DataArray
        Depth-filled temperature (z_nom, time).
    alpha, rho0 : float
        Expansion coefficient (K-1) and reference density (kg m-3).

    Returns
    -------
    xarray.DataArray
        Density anomaly in kg m-3.
    """
    _temperature_contract(temperature)
    return (alpha * (temperature - temperature.mean("time")) * rho0).fillna(0)


def potential_density_anomaly(
    temperature: xr.DataArray,
    *,
    salinity: float = 34.6,
    rho0: float = 1024,
    reference_pressure: float = 0,
    density_function: Callable[..., Any] | None = None,
) -> xr.Dataset:
    """Evaluate GSW, fill density NaNs before demeaning (cell 12).

    Parameters
    ----------
    temperature : xarray.DataArray
        In-situ temperature in degrees Celsius on (z_nom, time).
    salinity : float
        Constant salinity passed directly as GSW Absolute Salinity (g kg-1).
    rho0 : float
        Density replacing missing EOS results, in kg m-3.
    reference_pressure : float
        GSW reference pressure in dbar.
    density_function : callable, optional
        Test adapter with the gsw.pot_rho_t_exact signature.

    Returns
    -------
    xarray.Dataset
        Density, its time mean and anomaly. Pressure is exactly -z_nom in
        dbar by notebook assumption, without depth-to-pressure conversion.
    """
    _temperature_contract(temperature)
    if density_function is None:
        import gsw

        density_function = gsw.pot_rho_t_exact
    values = density_function(
        salinity,
        temperature.values,
        -temperature.z_nom.values[:, None],
        reference_pressure,
    )
    rho = temperature.copy(data=np.asarray(values)).fillna(rho0)
    background = rho.mean("time")
    return xr.Dataset(
        {"rho": rho, "rho_background": background, "rho_pr": rho - background}
    )


def layer_thickness(
    depth: xr.DataArray, *, z_bot: float, z_top: float = 0
) -> xr.DataArray:
    """Construct midpoint interfaces in source order (cell 13).

    Parameters
    ----------
    depth : xarray.DataArray
        Increasing positive-up z_nom coordinate, in metres.
    z_bot, z_top : float
        Bottom and top interfaces, in metres.

    Returns
    -------
    xarray.DataArray
        Positive layer thicknesses summing to z_top - z_bot.
    """
    z = depth.values
    if (
        depth.dims != ("z_nom",)
        or not z.size
        or not np.all(np.isfinite(z))
        or np.any(np.diff(z) <= 0)
    ):
        raise ValueError("Depth must be finite and strictly increasing on z_nom")
    if (
        not np.isfinite([z_bot, z_top]).all()
        or not z_bot < z_top
        or z[0] < z_bot
        or z[-1] > z_top
    ):
        raise ValueError("Sensor depths must lie within ordered bottom/top bounds")
    dz = np.diff(np.r_[z_bot, (z[:-1] + z[1:]) / 2, z_top])
    return xr.DataArray(dz, dims="z_nom", coords={"z_nom": depth}, attrs={"units": "m"})


def integrate_steric_height(
    anomaly: xr.DataArray, thickness: xr.DataArray, *, rho0: float = 1024
) -> xr.DataArray:
    """Integrate with the notebook's positive sign (cell 14).

    Parameters
    ----------
    anomaly : xarray.DataArray
        Density anomaly (z_nom, time), in kg m-3.
    thickness : xarray.DataArray
        Matching layer thicknesses in metres.
    rho0 : float
        Reference density in kg m-3.

    Returns
    -------
    xarray.DataArray
        Steric height in metres; xarray's skip-NaN sum is explicit.
    """
    if not np.isfinite(rho0) or rho0 <= 0:
        raise ValueError("rho0 must be finite and positive")
    anomaly, thickness = xr.align(anomaly, thickness, join="exact")
    result = (anomaly / rho0 * thickness).sum("z_nom", skipna=True)
    result.attrs = {
        "units": "m",
        "long_name": "steric height",
        "sign_convention": SIGN_CONVENTION,
    }
    return result


def compute_steric_height(
    ds: xr.Dataset,
    *,
    z_bot: float = -254,
    z_top: float = 0,
    rho0: float = 1024,
    salinity: float = 34.6,
    reference_pressure: float = 0,
    alpha: float = -2e-4,
    diagnostics: bool = False,
) -> xr.Dataset:
    """Compose the v4 production calculation (cells 9–16).

    Parameters
    ----------
    ds : xarray.Dataset
        Validated Temperature(z_nom,time) and optional site coordinates.
    z_bot, z_top, rho0, salinity, reference_pressure, alpha : float
        Explicit notebook constants, with units documented in primitives.
    diagnostics : bool
        Include filled temperature, density, thickness and method comparison.

    Returns
    -------
    xarray.Dataset
        eta_steric, rho_pr and rho_background with input provenance preserved.
    """
    temperature = fill_temperature_depth(ds.Temperature)
    density = potential_density_anomaly(
        temperature, salinity=salinity, rho0=rho0, reference_pressure=reference_pressure
    )
    dz = layer_thickness(ds.z_nom, z_bot=z_bot, z_top=z_top)
    result = density[["rho_pr", "rho_background"]].copy()
    result["eta_steric"] = integrate_steric_height(density.rho_pr, dz, rho0=rho0)
    for key in ("lon_nom", "lat_nom"):
        if key in ds:
            result = result.assign_coords({key: ds[key]})
    for key in ("rho_pr", "rho_background"):
        result[key].attrs = {"units": "kg m-3"}
    result.z_nom.attrs = {**ds.z_nom.attrs, "units": "m", "positive": "up"}
    result.time.attrs["timezone"] = "UTC"
    result.attrs = {
        **ds.attrs,
        "steric_sign_convention": SIGN_CONVENTION,
        "product_version": "v4",
        "gsw_version": version("gsw"),
    }
    if diagnostics:
        result["Temperature_filled"] = temperature
        result["rho"] = density.rho
        result["layer_thickness"] = dz
        result = xr.merge(
            [
                result,
                compare_steric_methods(
                    temperature, density, dz, z_bot=z_bot, rho0=rho0, alpha=alpha
                ),
            ],
            compat="no_conflicts",
            join="exact",
        )
    return record_processing(
        result,
        "calc_steric_height_moorings.ipynb cells 9–16",
        {
            "z_bot": z_bot,
            "z_top": z_top,
            "rho0": rho0,
            "salinity": salinity,
            "reference_pressure": reference_pressure,
            "linear_diagnostic_alpha": alpha,
            "eos": "gsw.pot_rho_t_exact",
            "pressure": "-z_nom used directly as dbar",
            "density_nan_policy": "rho0 before time mean",
            "integration_sign": "positive",
            "temperature_fill": "linear depth interpolation/extrapolation; no time filling",
            "incidental_name_coordinate": "omitted",
            "diagnostics": diagnostics,
        },
    )


def compare_steric_methods(
    temperature: xr.DataArray,
    density: xr.Dataset,
    thickness: xr.DataArray,
    *,
    z_bot: float,
    rho0: float = 1024,
    alpha: float = -2e-4,
    gravity: float = 9.81,
) -> xr.Dataset:
    """Calculate optional methods 1–4 without changing production (cells 18–19).

    Parameters
    ----------
    temperature : xarray.DataArray
        Filled temperature.
    density : xarray.Dataset
        Output of potential_density_anomaly.
    thickness : xarray.DataArray
        Ordered layer thicknesses.
    z_bot, rho0, alpha, gravity : float
        Notebook constants; method 4 uses H=-z_bot even if z_top differs.

    Returns
    -------
    xarray.Dataset
        Four metre-valued methods; method 2 is demeaned for comparison.
    """
    if z_bot >= 0:
        raise ValueError("Method 4 requires z_bot < 0")
    method2 = integrate_steric_height(density.rho - rho0, thickness, rho0=rho0)
    b = gravity * (1 - density.rho / rho0)
    result = xr.Dataset(
        {
            "method1": integrate_steric_height(
                linear_density_anomaly(temperature, alpha=alpha, rho0=rho0),
                thickness,
                rho0=rho0,
            ),
            "method2": method2 - method2.mean("time"),
            "method3": integrate_steric_height(density.rho_pr, thickness, rho0=rho0),
            "method4": ((b * -thickness).cumsum("z_nom") * thickness).sum("z_nom")
            / (gravity * -z_bot),
        }
    )
    for field in result.data_vars:
        result[field].attrs = {
            "units": "m",
            "long_name": str(field) + " diagnostic steric estimate",
        }
    return result
