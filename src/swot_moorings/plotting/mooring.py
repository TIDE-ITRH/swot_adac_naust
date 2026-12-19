"""plotting.mooring helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from typing import Any

import matplotlib.dates as mdates
import xarray as xr
from matplotlib.axes import Axes

from swot_moorings.mooring import smooth_w
from swot_moorings.time import utc_time


def plot_mooring_filt(
    eta: xr.Dataset,
    velocity: xr.Dataset,
    temperature: xr.Dataset,
    ax_eta: Axes,
    ax_depth: Axes,
    name: str,
    site: dict[str, Any],
    cfg: dict[str, Any],
) -> Any:
    """Plot filtered heights, temperature contours and smoothed w (cell 10).

    Parameters
    ----------
    eta : xr.Dataset
        Filtered mooring sea-level fields on the selected time grid.
    velocity : xr.Dataset
        Explicit argument for the operation described above.
    temperature : xr.Dataset
        Explicit argument for the operation described above.
    ax_eta : Axes
        Explicit argument for the operation described above.
    ax_depth : Axes
        Explicit argument for the operation described above.
    name : str
        Explicit argument for the operation described above.
    site : dict[str, Any]
        Mooring input paths and site-specific configuration.
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    Any
        Result of the operation described above, preserving source ordering.
    """
    if "eta_steric" in eta:
        (eta.eta_steric + site["offset"]).plot.line(
            ax=ax_eta,
            c=site["color"],
            ls="-",
            lw=0.5,
            label=rf"$\eta_s^\prime$ {name}",
        )
    temperature[cfg["plot"]["temperature_variable"]].plot.contour(
        ax=ax_depth,
        levels=cfg["plot"]["temperature_levels"],
        colors="k",
        linewidths=0.5,
    )
    artist = smooth_w(velocity, cfg["filter"]["nsmooth"]).plot.pcolormesh(
        ax=ax_depth,
        cmap="PuOr",
        vmin=cfg["plot"]["w_limits"][0],
        vmax=cfg["plot"]["w_limits"][1],
        add_colorbar=False,
    )
    ax_eta.set(
        xlabel="",
        title="",
        ylim=cfg["plot"]["eta_limits"],
        xlim=(eta.time.values[0], eta.time.values[-1]),
    )
    ax_eta.tick_params(labelbottom=False)
    ax_eta.grid(True, ls=":")
    ax_depth.set(
        xlabel="", title="", ylabel="Depth [m]", ylim=cfg["plot"]["depth_limits"]
    )
    return artist


def annotate_mooring_times(ax: Axes, times: list[Any]) -> None:
    """Draw downward arrows inside the panel top at selected UTC times.

    Naive timestamps are interpreted as UTC. Times outside the visible
    interval are omitted without changing the axis limits.

    Parameters
    ----------
    ax : Axes
        Destination axes, modified in place by plotting.
    times : list[Any]
        UTC timestamps for plotting or annotating observations.

    Returns
    -------
    None
        Updates the supplied plotting axes in place.
    """
    left, right = sorted(ax.get_xlim())
    for time in times:
        x = float(mdates.date2num(utc_time(time)))
        if left <= x <= right:
            ax.annotate(
                "",
                xy=(x, 0.84),
                xytext=(x, 0.99),
                xycoords=("data", "axes fraction"),
                textcoords=("data", "axes fraction"),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": "black",
                    "lw": 2.5,
                    "mutation_scale": 20,
                },
                zorder=10,
            )
