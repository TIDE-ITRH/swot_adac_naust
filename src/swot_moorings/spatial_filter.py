"""spatial_filter helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import NDArray

from swot_moorings.provenance import record_processing


def isomatern32(distance: NDArray, length: float) -> NDArray:
    """Evaluate the Matérn 3/2 base covariance from cell 8.

    Parameters
    ----------
    distance : NDArray
        Projected distance in metres.
    length : float
        Covariance length scale in the same coordinate units as distance.

    Returns
    -------
    NDArray
        Calculated array with the source algorithm and axis conventions.
    """
    scaled = np.sqrt(3 * distance * distance) / length
    return (1 + scaled) * np.exp(-scaled)


def isokernel_2d_gptide(x: NDArray, xpr: NDArray, params: list[float]) -> NDArray:
    """Isotropic latitude/longitude covariance with GPtide's transposed input (cell 8).

    Parameters
    ----------
    x : NDArray
        Projected coordinates in metres, or kernel input coordinates as described above.
    xpr : NDArray
        Transposed prediction coordinates following the GPtide convention.
    params : list[float]
        Covariance amplitude and coordinate-degree length scale(s), in original order.

    Returns
    -------
    NDArray
        Calculated array with the source algorithm and axis conventions.
    """
    amplitude, length = params
    dy = x[:, 1, None] - xpr.T[:, 1, None].T
    dx = x[:, 0, None] - xpr.T[:, 0, None].T
    return amplitude**2 * isomatern32(np.sqrt(dx * dx + dy * dy), length)


def kernel_2d_gptide(x: NDArray, xpr: NDArray, params: list[float]) -> NDArray:
    """Preserve the unused separable Matérn kernel from cell 8.

    Parameters
    ----------
    x : NDArray
        Projected coordinates in metres, or kernel input coordinates as described above.
    xpr : NDArray
        Transposed prediction coordinates following the GPtide convention.
    params : list[float]
        Covariance amplitude and coordinate-degree length scale(s), in original order.

    Returns
    -------
    NDArray
        Calculated array with the source algorithm and axis conventions.
    """
    amplitude, lx, ly = params
    return (
        amplitude**2
        * isomatern32(x[:, 1, None] - xpr.T[:, 1, None].T, ly)
        * isomatern32(x[:, 0, None] - xpr.T[:, 0, None].T, lx)
    )


def spatial_highpass(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Optionally subtract the sampled GP background (cell 11).

    Sampling is sorted, with replacement, using the SSH non-NaN mask for
    both variables. Length scale is in coordinate degrees, not metres.
    The default disabled branch requires no GP dependency or random sampling.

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
    if not settings["enabled"]:
        return ds.copy(deep=True)
    try:
        GPtideDask = import_module("gptide.gpdask").GPtideDask
    except ImportError as error:
        raise ValueError("Spatial filtering requires: uv sync --extra gp") from error
    valid = ~np.isnan(ds.ssha.values.ravel())
    if not valid.any():
        raise ValueError("No valid SSH observations for spatial filtering")
    grid = np.column_stack((ds.latitude.values.ravel(), ds.longitude.values.ravel()))
    rng = np.random.RandomState(settings.get("seed"))
    indices = np.sort(rng.randint(0, valid.sum(), size=settings["samples"]))
    gp = GPtideDask(
        grid[valid][indices],
        grid,
        settings["noise"],
        isokernel_2d_gptide,
        [settings["amplitude"], settings["length_scale"]],
        chunksize=settings["chunksize"],
    )
    result = ds.copy(deep=True)
    for name in ("sigma", "ssha"):
        values = ds[name].values.ravel()[valid][indices]
        background = gp(values[:, None]).compute().reshape(ds[name].shape)
        result[name] = ds[name] - background
    result.attrs["history"] = (
        str(ds.attrs.get("history", ""))
        + "\nSubtracted sampled isotropic Matern32 GP background; cell 11"
    )
    return record_processing(
        result, "GP background settings; combined cell 11", settings
    )
