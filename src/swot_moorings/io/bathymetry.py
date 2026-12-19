"""Bathymetry reader extracted from both GRL script run functions."""

from pathlib import Path

import xarray as xr


def read_bathymetry(path: Path, xlims: list[float], ylims: list[float]) -> xr.Dataset:
    """Read the existing X/Y/topo product within geographic bounds.

    Parameters
    ----------
    path : Path
        NetCDF product with X(nx), Y(ny) and topo(ny, nx).
    xlims, ylims : list of float
        Longitude and latitude limits in degrees, preserving source ordering.

    Returns
    -------
    xarray.Dataset
        Loaded subset with geographic nx/ny coordinates and unchanged topo sign.
    """
    with xr.open_dataset(path) as source:
        result = (
            source.assign_coords(nx=source.X, ny=source.Y)
            .sel(nx=slice(*xlims), ny=slice(*ylims))
            .load()
        )
    result.attrs.update(
        source_file=str(path.resolve()),
        history=str(result.attrs.get("history", ""))
        + "\nSelected bathymetry bounds; source X/Y coordinates and topo sign preserved",
    )
    return result
