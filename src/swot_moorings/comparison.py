"""Shared comparison preparation without plotting or output side effects.

Extracted from workflows.compare_swot_mooring.run. Scientific provenance:
NOTEBOOKS/compare_swot_mooring_ssh_grl.ipynb cells 5–6, 10–13, 20–25;
see docs/swot_mooring_provenance.md for individual helper attribution.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import xarray as xr
from numpy.typing import NDArray

from swot_moorings.collocation import (
    align_bottom_sensor,
    build_transects,
    transect_times,
)
from swot_moorings.io.bathymetry import read_bathymetry
from swot_moorings.io.mooring import read_mooring
from swot_moorings.io.swot import read_comparison_swot
from swot_moorings.mooring import filter_comparison_mooring, prepare_velocity
from swot_moorings.nonhydrostatic import nonhydrostatic_height
from swot_moorings.time import observation_time


@dataclass(frozen=True)
class ComparisonData:
    """Materialized comparison inputs on their separate native grids.

    Attributes
    ----------
    swot, eta, velocity, nh, bathymetry : xarray.Dataset
        Corrected SWOT, filtered/aligned sea level, prepared velocity,
        nonhydrostatic terms and bathymetry, retaining processing attributes.
    lines : list of tuple
        Sampled SSHA, projected x/y and cumulative distance for each transect.
    times : numpy.ndarray
        Mapped UTC times, in the original descending sample order.
    configuration : dict
        Independent copy of the preparation configuration for provenance.
    """

    swot: xr.Dataset
    lines: list[tuple[NDArray, NDArray, NDArray, NDArray]]
    times: NDArray
    eta: xr.Dataset
    velocity: xr.Dataset
    nh: xr.Dataset
    bathymetry: xr.Dataset
    configuration: dict[str, Any]


def prepare_comparison(cfg: dict[str, Any]) -> ComparisonData:
    """Prepare the static and interactive comparison using identical science.

    Parameters
    ----------
    cfg : dict
        Validated comparison configuration with resolved input paths.

    Returns
    -------
    ComparisonData
        Loaded datasets and transects; no files or figures are written.
        Input configuration is not mutated. Times are timezone-naive UTC.
    """
    ds = read_comparison_swot(cfg)
    lines = build_transects(ds.ssha, cfg["transects"])
    times = transect_times(
        lines[-1][3], observation_time(ds, cfg["swot"]), cfg["transects"]["speed"]
    )
    start, end = times[-1], times[0]
    eta = filter_comparison_mooring(
        read_mooring(cfg["inputs"]["mooring"]), cfg["filter"]
    )
    mooring = cfg.get("mooring", {})
    alignment = cfg.get("alignment", {"enabled": False})
    eta = align_bottom_sensor(
        eta,
        mooring.get("name", ""),
        **alignment,
    ).sel(time=slice(start, end))
    if eta.sizes["time"] == 0:
        raise ValueError("No mooring samples within the SWOT travel-time interval")
    velocity = prepare_velocity(
        read_mooring(cfg["inputs"]["velocity"]),
        cfg["filter"],
        start,
        end,
        cfg["nonhydrostatic"]["nsmooth"],
    )
    nh = nonhydrostatic_height(velocity, cfg["nonhydrostatic"])
    bathymetry = read_bathymetry(
        cfg["inputs"]["bathymetry"], cfg["plot"]["xlims"], cfg["plot"]["ylims"]
    )
    return ComparisonData(
        ds, lines, times, eta, velocity, nh, bathymetry, deepcopy(cfg)
    )
