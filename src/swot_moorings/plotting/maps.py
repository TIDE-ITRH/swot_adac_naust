"""plotting.maps helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from matplotlib.axes import Axes


def plot_sites_comparison(ax: Axes, sites: dict[str, Any], text: bool = True) -> None:
    """Draw configurable mooring locations (cell 2).

    Parameters
    ----------
    ax : Axes
        Destination axes, modified in place by plotting.
    sites : dict[str, Any]
        Mooring locations, labels and workflow-specific display settings.
    text : bool
        Whether to draw site labels.

    Returns
    -------
    None
        Updates the supplied plotting axes in place.
    """
    for name, (lon, lat) in sites.items():
        ax.plot(lon, lat, "bo", markeredgecolor="k")
        if text:
            ax.text(lon, lat + 0.01, name)


def plot_swot_basemap_comparison(
    ax: Axes, bathymetry: xr.Dataset, settings: dict[str, Any]
) -> None:
    """Draw original positive-depth contours and site labels (cell 2).

    Parameters
    ----------
    ax : Axes
        Destination axes, modified in place by plotting.
    bathymetry : xr.Dataset
        Bathymetry product with X, Y and topo; source sign is preserved.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    None
        Updates the supplied plotting axes in place.
    """
    xlims, ylims = settings["xlims"], settings["ylims"]
    ds = bathymetry.assign_coords(nx=bathymetry.X, ny=bathymetry.Y).sel(
        nx=slice(*xlims), ny=slice(*ylims)
    )
    contours = ax.contour(
        ds.X, ds.Y, -ds.topo, settings["bathy_contours"], colors="k", linewidths=0.5
    )
    ax.clabel(contours, fontsize=9)
    plot_sites_comparison(ax, settings["sites"])
    ax.set(
        xlim=xlims,
        ylim=ylims,
        aspect="equal",
        xlabel=r"Longitude [$^{\circ}$E]",
        ylabel=r"Latitude [$^{\circ}$N]",
    )


def plot_sites_combined(
    ax: Axes, sites: dict[str, Any], text: bool = True, **kwargs: Any
) -> None:
    """Plot configurable mooring positions and labels (cell 9).

    Parameters
    ----------
    ax : Axes
        Destination axes, modified in place by plotting.
    sites : dict[str, Any]
        Mooring locations, labels and workflow-specific display settings.
    text : bool
        Whether to draw site labels.
    kwargs : Any
        Additional arguments passed to plotting calls.

    Returns
    -------
    None
        Updates the supplied plotting axes in place.
    """
    for name, site in sites.items():
        ax.plot(
            site["longitude"],
            site["latitude"],
            "o",
            markerfacecolor=site["color"],
            markeredgecolor="k",
            **kwargs,
        )
        if text:
            ax.text(site["longitude"], site["latitude"] + 0.01, name, **kwargs)


def plot_swot_basemap_combined(
    ax: Axes, bathymetry: xr.Dataset, cfg: dict[str, Any]
) -> None:
    """Draw positive-depth bathymetry contours and sites (cell 9).

    Parameters
    ----------
    ax : Axes
        Destination axes, modified in place by plotting.
    bathymetry : xr.Dataset
        Bathymetry product with X, Y and topo; source sign is preserved.
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    None
        Updates the supplied plotting axes in place.
    """
    contours = ax.contour(
        bathymetry.X,
        bathymetry.Y,
        -bathymetry.topo,
        cfg["plot"]["bathy_contours"],
        colors="k",
        linewidths=0.5,
    )
    ax.clabel(contours, fontsize=9)
    ax.contour(
        bathymetry.X,
        bathymetry.Y,
        -bathymetry.topo,
        np.arange(0, 500, 20),
        colors="0.4",
        linewidths=0.2,
    )
    plot_sites_combined(ax, cfg["sites"])
    area = cfg["swot"]["area"]
    ax.set(
        xlim=(area[0], area[2]),
        ylim=(area[1], area[3]),
        aspect="equal",
        xlabel=r"Longitude [$^{\circ}$E]",
        ylabel=r"Latitude [$^{\circ}$N]",
    )
