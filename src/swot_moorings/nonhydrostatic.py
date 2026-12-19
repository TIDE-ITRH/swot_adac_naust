"""nonhydrostatic helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr

from swot_moorings.provenance import record_processing


def vertical_acceleration_terms(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Calculate depth-resolved vertical acceleration (source cells 22, 24).

    Depth remains positive upward and is not sorted before integration.
    The notebook's label slice selects through -10 m by default.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    xr.Dataset
        Local, horizontal-advection, vertical-advection and summed acceleration
        in m s-2 on the selected positive-up depth grid. Input is not mutated.
    """
    subset = ds.sel(prof_z_nom=slice(None, settings["depth_limit"]))
    if subset.sizes["prof_z_nom"] < 2:
        raise ValueError("Depth slice must contain at least two levels")
    w = subset.w
    dw_dt = w.differentiate("time", datetime_unit="s")
    dw_dz = w.differentiate("prof_z_nom")
    velocity = subset.u + 1j * subset.v
    u_r = np.abs(velocity) * np.cos(
        np.angle(velocity) + np.radians(settings["rotation"])
    )
    result = xr.Dataset(
        {
            "dw_dt": dw_dt,
            "u_dw_dx": -u_r / settings["speed"] * dw_dt,
            "w_dw_dz": w * dw_dz,
        },
        attrs=ds.attrs,
    )
    result["total"] = result.dw_dt + result.u_dw_dx + result.w_dw_dz
    for variable in result.data_vars.values():
        variable.attrs["units"] = "m s-2"
    return record_processing(
        result, "Vertical acceleration; comparison cells 22, 24", settings
    )


def nonhydrostatic_height(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Integrate vertical acceleration terms with original signs (cells 22, 24).

    Parameters
    ----------
    ds : xarray.Dataset
        Prepared u/v/w on (prof_z_nom, time), with positive-up depth in metres.
    settings : dict
        Depth limit, wave speed, rotation and gravity from the comparison config.

    Returns
    -------
    xarray.Dataset
        Three pressure-head contributions and their sum in metres. Integration
        preserves source depth ordering; input is not mutated.
    """
    acceleration = vertical_acceleration_terms(ds, settings)
    terms = dict(
        zip(
            ("eta_nh_1", "eta_nh_2", "eta_nh_3"),
            (acceleration.dw_dt, acceleration.u_dw_dx, acceleration.w_dw_dz),
            strict=True,
        )
    )
    result = xr.Dataset(
        {
            name: -term.integrate("prof_z_nom") / settings["gravity"]
            for name, term in terms.items()
        }
    )
    result["eta_nh"] = result.eta_nh_1 + result.eta_nh_2 + result.eta_nh_3
    result.attrs.update(ds.attrs)
    result.attrs["history"] = (
        str(ds.attrs.get("history", ""))
        + "\nNonhydrostatic height; source cells 22, 24"
    )
    for variable in result.data_vars.values():
        variable.attrs["units"] = "m"
    return record_processing(
        result, "Nonhydrostatic settings; comparison cells 22, 24", settings
    )


def momentum_height(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Reproduce exploratory momentum integration, including lower-bin u (cells 36–37).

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

    def rotated(depth: float) -> xr.DataArray:
        velocity = ds.u.sel(prof_z_nom=depth, method="nearest") + 1j * ds.v.sel(
            prof_z_nom=depth, method="nearest"
        )
        return np.abs(velocity) * np.cos(
            np.angle(velocity) + np.radians(settings["rotation"])
        )

    u = rotated(settings["depth"])
    u2 = rotated(settings["depth"] - settings["dz"])
    vertical = (
        ds.w.sel(prof_z_nom=settings["depth"], method="nearest")
        * (u - u2)
        / settings["dz"]
    )
    seconds = (ds.time.values - ds.time.values[0]) / np.timedelta64(1, "s")
    dt = seconds[1] - seconds[0]
    dudt = np.gradient(u, dt)
    advective = dudt - u2 / settings["speed"] * dudt
    scale = settings["speed"] / settings["gravity"] * dt
    result = xr.Dataset(
        {
            name: xr.DataArray(
                scale * np.cumsum(values), dims="time", coords={"time": ds.time}
            )
            for name, values in [
                ("eta_1", dudt),
                ("eta_2", advective),
                ("eta_m", advective + vertical),
            ]
        }
    )

    result.attrs.update(ds.attrs)
    for variable in result.data_vars.values():
        variable.attrs["units"] = "m"
    return record_processing(
        result, "Exploratory momentum height; comparison cells 36–37", settings
    )
