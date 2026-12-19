"""coordinates helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from scipy.interpolate import interp1d


def subset_comparison(ds: xr.Dataset, area: list[float]) -> xr.Dataset:
    """Return the strict geographic subset from source cells 5–6.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    area : list[float]
        Strict west, south, east, north bounds in geographic degrees.

    Returns
    -------
    xr.Dataset
        New result dataset with source conventions preserved.
    """
    selection = (
        (ds.longitude > area[0])
        & (ds.longitude < area[2])
        & (ds.latitude > area[1])
        & (ds.latitude < area[3])
    )
    selection = selection.compute()
    indices = {
        dim: np.flatnonzero(
            selection.any(dim=[d for d in selection.dims if d != dim]).values
        )
        for dim in selection.dims
    }
    if any(index.size == 0 for index in indices.values()):
        raise ValueError("No SWOT samples within swot.area")
    subset = ds.isel(indices)
    result = subset.where(selection.isel(indices))
    # Version D stores one time per along-track line, not per swath pixel.
    if "time" in subset and subset.time.ndim == 1:
        result["time"] = subset.time
    return result


def subset_combined(
    ds: xr.Dataset, area: list[float], padding: float = 0.05
) -> xr.Dataset:
    """Return a nonmutating geographic subset (cells 4–5).

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    area : list[float]
        Strict west, south, east, north bounds in geographic degrees.
    padding : float
        Additional latitude margin in degrees on each side of the bounds.

    Returns
    -------
    xr.Dataset
        New result dataset with source conventions preserved.
    """
    mask = geographic_mask(ds, area, padding)
    indices = {
        dim: np.flatnonzero(mask.any(dim=[d for d in mask.dims if d != dim]).values)
        for dim in mask.dims
    }
    if any(index.size == 0 for index in indices.values()):
        raise ValueError("No SWOT samples in the configured area")
    # Subset lazy file-backed arrays before where() materializes their values.
    subset = ds.isel(indices)
    result = subset.where(mask.isel(indices))
    # Preserve the native along-track time coordinate exposed by the reader.
    # Observation-time selection still happens on the original swath for version D.
    if "time" in subset and subset.time.ndim == 1:
        result["time"] = subset.time
    return result


def geographic_mask(
    ds: xr.Dataset, area: list[float], padding: float = 0.05
) -> xr.DataArray:
    """Select strict bounds with latitude padding from source cell 5.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    area : list[float]
        Strict west, south, east, north bounds in geographic degrees.
    padding : float
        Additional latitude margin in degrees on each side of the bounds.

    Returns
    -------
    xr.DataArray
        Computed field on the original or explicitly selected coordinates.
    """
    return (
        (ds.longitude > area[0])
        & (ds.longitude < area[2])
        & (ds.latitude > area[1] - padding)
        & (ds.latitude < area[3] + padding)
    ).compute()


def find_new_point(
    x: float, y: float, distance: float, bearing: float
) -> tuple[float, float]:
    """Return the projected endpoint for a compass bearing (cell 9).

    Parameters
    ----------
    x : float
        Projected coordinates in metres, or kernel input coordinates as described above.
    y : float
        Projected northing coordinates in metres.
    distance : float
        Projected distance in metres.
    bearing : float
        Compass bearing in degrees.

    Returns
    -------
    tuple[float, float]
        Result of the operation described above, preserving source ordering.
    """
    angle = np.radians((90 - bearing) % 360)
    return x + distance * np.cos(angle), y + distance * np.sin(angle)


def gen_line_coords(
    x0: float, x1: float, y0: float, y1: float, dx: float
) -> tuple[NDArray, NDArray]:
    """Sample increasing projected x, excluding its endpoint (cell 9).

    dx is x spacing, not along-line distance. Vertical lines are unsupported
    by the original algorithm and now fail explicitly.

    Parameters
    ----------
    x0 : float
        First projected easting in metres.
    x1 : float
        Second projected easting in metres.
    y0 : float
        First projected northing in metres.
    y1 : float
        Second projected northing in metres.
    dx : float
        Increasing projected-x sample spacing in metres, not along-line spacing.

    Returns
    -------
    tuple[NDArray, NDArray]
        Result of the operation described above, preserving source ordering.
    """
    if dx <= 0 or np.isclose(x0, x1, rtol=0, atol=1e-8):
        raise ValueError(
            "Transects require positive dx and nonvertical projected endpoints"
        )
    x = np.arange(min(x0, x1), max(x0, x1), dx)
    if len(x) < 2:
        raise ValueError("Transect requires at least two samples; reduce dx")
    return x, interp1d([x0, x1], [y0, y1])(x)


def compute_cumulative_distance_np(coords: NDArray) -> NDArray:
    """Return cumulative Euclidean distance in projected metres (cell 9).

    Parameters
    ----------
    coords : NDArray
        Sample coordinates in projected metres, shaped (sample, 2).

    Returns
    -------
    NDArray
        Calculated array with the source algorithm and axis conventions.
    """
    return np.insert(np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1)), 0, 0)
