"""plotting.combined helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from typing import Any

import cartopy.crs as ccrs
import cmocean  # noqa: F401 -- registers the original colormaps
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from swot_moorings.plotting.maps import plot_sites_combined, plot_swot_basemap_combined
from swot_moorings.plotting.mooring import annotate_mooring_times, plot_mooring_filt


def make_figure(
    swot: xr.Dataset,
    moorings: dict[str, tuple[xr.Dataset, xr.Dataset, xr.Dataset]],
    bathymetry: xr.Dataset,
    marker: np.datetime64,
    cfg: dict[str, Any],
) -> Figure:
    """Render the SSH map, backscatter zoom, locator and mooring panels (cells 10, 13).

    Parameters
    ----------
    swot : xr.Dataset
        Normalized SWOT dataset with ssha, sigma and geographic coordinates.
    moorings : dict[str, tuple[xr.Dataset, xr.Dataset, xr.Dataset]]
        Per-site sea-level, velocity and temperature datasets, on their native grids.
    bathymetry : xr.Dataset
        Bathymetry product with X, Y and topo; source sign is preserved.
    marker : np.datetime64
        UTC SWOT timestamp drawn on the mooring panels.
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    Figure
        Constructed figure; saving and closing are the caller's responsibility.
    """
    settings = cfg["plot"]
    fig = plt.figure(figsize=settings["figsize"])
    left, right, bottom, top = 0.085, 0.92, 0.12, 0.96
    gap = 0.04
    width, height = fig.get_size_inches()
    west, south, east, north = cfg["swot"]["area"]
    map_width = height * (top - bottom) * (east - west) / (north - south)
    time_width = width * (right - left) / (1 + gap / 2) - map_width
    grid = fig.add_gridspec(
        4,
        2,
        width_ratios=(map_width, time_width),
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        hspace=0.04,
        wspace=gap,
    )
    ax_map = fig.add_subplot(grid[:, 0])
    geo = ccrs.PlateCarree()
    projection = ccrs.Orthographic(*settings["projection_center"])
    ax_sigma = GeoAxes(fig, settings["sigma_position"], projection=projection)
    fig.add_axes(ax_sigma)
    sigma_limits = np.asarray(settings["sigma_limits"]) + settings["sigma_offset"]
    swot.sigma.plot.pcolormesh(
        ax=ax_sigma,
        x="longitude",
        y="latitude",
        transform=geo,
        cmap="cmo.gray_r",
        vmin=sigma_limits[0],
        vmax=sigma_limits[1],
        cbar_kwargs={
            "shrink": 0.3,
            "pad": 0.02,
            "orientation": "horizontal",
            "label": r"$\sigma_0$",
            "ticks": sigma_limits,
        },
    )
    xlims, ylims = settings["xlims"], settings["ylims"]
    ax_sigma.set_extent([*xlims, *ylims], crs=geo)
    plot_sites_combined(ax_sigma, cfg["sites"], text=False, transform=geo)
    ssh_mesh = swot.ssha.plot.pcolormesh(
        ax=ax_map,
        x="longitude",
        y="latitude",
        cmap="RdBu_r",
        vmin=settings["ssha_limits"][0],
        vmax=settings["ssha_limits"][1],
        add_colorbar=False,
    )
    colorbar = fig.colorbar(
        ssh_mesh,
        cax=ax_map.inset_axes((0.53, 0.1, 0.40, 0.035)),
        orientation="horizontal",
        ticks=[-0.25, 0, 0.25],
    )
    colorbar.set_label("SSHA [m]", fontsize=8)
    colorbar.ax.tick_params(labelsize=8)
    ax_map.plot(
        [xlims[0], xlims[1], xlims[1], xlims[0], xlims[0]],
        [ylims[0], ylims[0], ylims[1], ylims[1], ylims[0]],
        color="yellow",
        lw=1.4,
    )
    plot_swot_basemap_combined(ax_map, bathymetry, cfg)
    ax_map.xaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    title = swot.attrs["observation_time"][:19].replace("T", "\n")
    # ax_map.set_title(title)
    box = {
        "boxstyle": "square,pad=0.2",
        "facecolor": "wheat",
        "edgecolor": "orange",
        "linewidth": 1.5,
        "alpha": 0.7,
    }
    ax_map.text(
        settings["annotation_position"][0],
        settings["annotation_position"][1],
        f"(a)\nCycle {cfg['swot']['cycle']}\n{title}",
        fontsize=10,
        bbox=box,
    )
    ax_sigma.text(0.8, 0.9, "(b)", transform=ax_sigma.transAxes, fontsize=10, bbox=box)
    if settings["locator"]:
        locator = GeoAxes(fig, settings["locator_position"], projection=projection)
        fig.add_axes(locator)
        locator.gridlines(lw=0.4, ls=":")
        if settings["coastlines"]:
            locator.coastlines(resolution=settings["coastline_resolution"], lw=0.5)
        locator.stock_img()
        locator.plot(
            cfg["swot"]["area"][0], cfg["swot"]["area"][1], "rs", ms=1, transform=geo
        )
    axes = [fig.add_subplot(grid[i, 1]) for i in range(4)]
    artist = None
    for i, name in enumerate(settings["site_order"], 1):
        artist = plot_mooring_filt(
            *moorings[name], axes[0], axes[i], name, cfg["sites"][name], cfg
        )
        axes[i].vlines(
            marker, *settings["depth_limits"], color="0.5", ls="--", lw=1.5, alpha=0.5
        )
        axes[i].text(0.05, 0.05, f"({chr(99 + i)}) {name}", transform=axes[i].transAxes)
        annotate_mooring_times(axes[i], cfg["sites"][name].get("arrow_times", []))
        if i < 3:
            axes[i].tick_params(labelbottom=False)
    axes[0].legend(fontsize=8, loc="upper right", ncols=3)
    axes[0].set_ylabel("SSHA [m]")
    axes[0].vlines(marker, -0.4, 0.6, color="0.5", ls="--", lw=1.5, alpha=0.5)
    axes[0].text(0.05, 0.05, "(c)", transform=axes[0].transAxes)
    assert artist is not None
    colorbar = fig.colorbar(
        artist,
        orientation="horizontal",
        cax=axes[3].inset_axes((0.3, 0.18, 0.25, 0.07)),
    )
    colorbar.set_ticks(settings["w_limits"])
    colorbar.ax.set_title("w [m/s]", fontsize=8, family="serif")
    for label in axes[3].get_xticklabels():
        label.set_rotation(17)
        label.set_horizontalalignment("right")
    for ax in axes:
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
    return fig
