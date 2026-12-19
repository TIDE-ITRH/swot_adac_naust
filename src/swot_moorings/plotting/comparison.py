"""plotting.comparison helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from math import isfinite
from typing import Any

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sfoda.utils.myproj import MyProj

from swot_moorings.filtering import swot_like_eta
from swot_moorings.plotting.maps import plot_swot_basemap_comparison


def plot_comparison(
    ssha: xr.DataArray,
    lines: list,
    times: NDArray,
    eta: xr.Dataset,
    bathymetry: xr.Dataset,
    settings: dict[str, Any],
    nh: xr.Dataset | None = None,
    *,
    wave_speed: float | None = None,
) -> Figure:
    """Render the hydrostatic or nonhydrostatic comparison (cells 18, 25).

    Parameters
    ----------
    ssha : xr.DataArray
        Sea-surface height anomaly in metres with geographic coordinates.
    lines : list
        Transects containing sampled values, projected x/y and cumulative distance.
    times : NDArray
        UTC timestamps for plotting or annotating observations.
    eta : xr.Dataset
        Filtered mooring sea-level fields on the selected time grid.
    bathymetry : xr.Dataset
        Bathymetry product with X, Y and topo; source sign is preserved.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.
        Optional panel_b_ylim and panel_c_ylim specify increasing vertical
        display limits in metres (including offsets); omit for autoscaling.
    nh : xr.Dataset | None
        Nonhydrostatic height terms in metres; None selects the hydrostatic plot.

    wave_speed : float, optional
        SWOT distance-to-time wave speed in m/s. When supplied, panel (b) also
        shows total eta boxcar-averaged over 500 / wave_speed seconds.

    Returns
    -------
    Figure
        Constructed figure; saving and closing are the caller's responsibility.
    """
    for key in ("panel_b_ylim", "panel_c_ylim"):
        limits = settings.get(key)
        if limits is not None and (
            len(limits) != 2
            or not all(isfinite(value) for value in limits)
            or limits[0] >= limits[1]
        ):
            raise ValueError(
                f"{key} must contain two finite, increasing limits in metres"
            )
    fig = plt.figure(figsize=settings.get("comparison_figsize", (12, 5)))
    # Allocate the map's physical width from its geographic aspect so its
    # equal-aspect axes fill the same height as the two time panels together.
    width, height = fig.get_size_inches()
    # Reserve space for latitude and right-side labels at the workflow font size.
    left, right, bottom, top = 0.09, 0.90, 0.13, 0.97
    gap = 0.04
    map_width = (
        height
        * (top - bottom)
        * (
            (settings["xlims"][1] - settings["xlims"][0])
            / (settings["ylims"][1] - settings["ylims"][0])
        )
    )
    time_width = width * (right - left) / (1 + gap / 2) - map_width
    if time_width <= 0:
        plt.close(fig)
        raise ValueError(
            "comparison_figsize must be wider for the configured map extent"
        )
    grid = fig.add_gridspec(
        2,
        2,
        width_ratios=(map_width, time_width),
        left=left,
        right=right,
        bottom=bottom,
        top=top,
        wspace=gap,
        hspace=0.07,
    )
    map_ax = fig.add_subplot(grid[:, 0])
    ax = fig.add_subplot(grid[0, 1])
    terms_ax = fig.add_subplot(grid[1, 1], sharex=ax)
    mesh = ssha.plot.pcolormesh(
        ax=map_ax,
        x="longitude",
        y="latitude",
        cmap="RdBu_r",
        vmin=settings["ssha_limits"][0],
        vmax=settings["ssha_limits"][1],
        add_colorbar=False,
    )
    colorbar = fig.colorbar(
        mesh,
        cax=map_ax.inset_axes((0.12, 0.16, 0.38, 0.04)),
        orientation="horizontal",
        ticks=[-0.2, 0.2],
    )
    colorbar.ax.tick_params(labelsize=8)
    colorbar.set_label("SSHA [m]", fontsize=8)
    projection = MyProj("merc")
    for _, x, y, _ in lines:
        lon, lat = projection.to_ll(x, y)
        map_ax.plot(lon, lat, ".", c="0.5", ms=0.5)
    plot_swot_basemap_comparison(map_ax, bathymetry, settings)
    prefix = "hydro" if nh is None else "nonhydro"
    offset = settings[f"{prefix}_offset"]
    handles = []
    for values, _, _, _ in lines:
        (handle,) = ax.plot(
            times,
            values + offset,
            color="0.5" if nh is None else "0.1",
            ls="-" if nh is None else ":",
            marker=None if nh is None else ".",
            ms=2,
            lw=0.5 if nh is None else 1,
            alpha=0.5,
        )
        offset += settings[f"{prefix}_increment"]
    handles.append(handle)
    labels = [r"$\eta_{SWOT}$"]
    total_hydro = eta.eta_b - eta.eta_steric
    total = (
        total_hydro
        if nh is None
        else total_hydro + nh.eta_nh.interp(time=total_hydro.time)
    )
    total_nh = total - total_hydro
    handles.extend(total.plot(ax=ax, lw=1.5))
    labels.append(r"$\eta'_h$" if nh is None else r"$\eta'$")
    if wave_speed is not None:
        averaged = swot_like_eta(total, wave_speed)
        handles.extend(
            ax.plot(
                averaged.time.values,
                averaged.values,
                lw=1.4,
                ls="--",
                color="tab:purple",
            )
        )
        labels.append(r"$\eta_{500m}$")
    ax.legend(handles, labels, loc="upper right")
    term_handles = []
    term_labels = []
    for values, label in [
        (total_nh + settings.get("hydrostatic_offset", offset), r"$\eta'_{nh}$"),
        (eta.eta_b + settings.get("bottom_pressure_offset", offset), r"$\eta'_b$"),
        (-eta.eta_steric + settings.get("steric_offset", offset), r"$\eta'_s$"),
    ]:
        term_handles.extend(
            values.plot(ax=terms_ax, ls="-" if nh is None else "--", lw=0.8)
        )
        term_labels.append(label)
    terms_ax.legend(term_handles, term_labels, loc="upper right", ncol=3)
    for panel in (ax, terms_ax):
        panel.set(xlim=(times[-1], times[0]), xlabel="", ylabel="SSHA [m]", title="")
        panel.yaxis.tick_right()
        panel.yaxis.set_label_position("right")
        panel.grid(True, ls=":")
        if nh is not None:
            panel.minorticks_on()
    # Apply after all xarray plotting calls so their autoscaling cannot override
    # the independently configured display ranges.
    for panel, key in ((ax, "panel_b_ylim"), (terms_ax, "panel_c_ylim")):
        if settings.get(key) is not None:
            panel.set_ylim(*settings[key])
    ax.tick_params(axis="x", labelbottom=False)
    terms_ax.tick_params(axis="x", rotation=17)
    for panel, label in ((map_ax, "(a)"), (ax, "(b)"), (terms_ax, "(c)")):
        panel.text(0.025, 0.96, label, va="top", transform=panel.transAxes)
    map_ax.set_anchor("E")
    return fig
