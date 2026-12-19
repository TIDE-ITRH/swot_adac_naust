"""interpolation helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from scipy.interpolate import griddata
from sfoda.utils.barycentric import BarycentricInterp
from sfoda.utils.myproj import MyProj

from swot_moorings.coordinates import (
    compute_cumulative_distance_np,
    find_new_point,
    gen_line_coords,
)


def interp_expert_to_unsmoothed(
    expert_lon: NDArray,
    expert_lat: NDArray,
    expert_var: NDArray,
    longitude: NDArray,
    latitude: NDArray,
) -> NDArray:
    """Linearly interpolate corrections (cell 6; NOTEBOOKS/utils.py:132).

    Longitude centering and NaN propagation follow the original helper.
    Copies prevent modification of caller-owned geolocation arrays.

    Parameters
    ----------
    expert_lon : NDArray
        Expert longitude in degrees east.
    expert_lat : NDArray
        Expert latitude in degrees north.
    expert_var : NDArray
        Expert correction values, preserving the source mask and units.
    longitude : NDArray
        Target longitude in degrees east.
    latitude : NDArray
        Target latitude in degrees north.

    Returns
    -------
    NDArray
        Calculated array with the source algorithm and axis conventions.
    """
    mask = ~np.ma.getmaskarray(expert_var)
    lon = np.asarray(expert_lon[mask]).copy()
    lat = np.asarray(expert_lat[mask])
    values = np.asarray(expert_var[mask])
    center = np.median(lon)
    lon -= center
    return griddata(
        (lon, lat),
        values,
        (longitude - center, latitude),
        method="linear",
        fill_value=np.nan,
    )


def interp_swot_line(
    zvar: xr.DataArray, lon0: float, lat0: float, dist: float, dirn: float, dx: float
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Interpolate using sfoda's original unmasked barycentric behavior (cell 9).

    Parameters
    ----------
    zvar : xr.DataArray
        Explicit argument for the operation described above.
    lon0 : float
        Transect origin longitude in degrees east.
    lat0 : float
        Transect origin latitude in degrees north.
    dist : float
        Transect length in metres.
    dirn : float
        Compass bearing in degrees.
    dx : float
        Increasing projected-x sample spacing in metres, not along-line spacing.

    Returns
    -------
    tuple[NDArray, NDArray, NDArray, NDArray]
        Result of the operation described above, preserving source ordering.
    """
    projection = MyProj("merc")
    x0, y0 = projection(lon0, lat0)
    x1, y1 = find_new_point(x0, y0, dist, dirn)
    x, y = gen_line_coords(x0, x1, y0, y1, dx)
    valid = ~np.isnan(zvar.values)
    xg, yg = projection(zvar.longitude.values[valid], zvar.latitude.values[valid])
    interpolator = BarycentricInterp(np.column_stack((xg, yg)), np.column_stack((x, y)))
    return (
        interpolator(zvar.values[valid]),
        x,
        y,
        compute_cumulative_distance_np(np.column_stack((x, y))),
    )
