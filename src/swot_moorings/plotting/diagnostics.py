"""Diagnostic figures from comparison notebook cells 7, 11, 22, 28–37.

Rendering only: workflows own saving, display and file lifetimes.
"""

from typing import Any

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.figure import Figure
from sfoda.utils.myproj import MyProj


def plot_nonhydrostatic_diagnostics(
    nh: xr.Dataset,
    velocity: xr.Dataset,
    acceleration: xr.Dataset,
    temperature: xr.Dataset,
    settings: dict[str, Any] | None = None,
) -> Figure:
    """Plot pressure head, vertical velocity and summed acceleration with isotherms.

    Parameters
    ----------
    nh : xarray.Dataset
        Depth-integrated eta_nh_1/2/3 and eta_nh in metres.
    velocity : xarray.Dataset
        Prepared w(prof_z_nom, time) in m/s; already smoothed by the workflow.
    acceleration : xarray.Dataset
        Depth-resolved total vertical acceleration in m/s².
    temperature : xarray.Dataset
        Temperature in degrees Celsius on its native positive-up depth/UTC grid.
        No resampling, extrapolation or smoothing is applied to contours.
    settings : dict, optional
        Figure size, w_limits, acceleration_limits, depth_limits,
        temperature_variable and temperature_levels. Depth dimension is inferred
        from the temperature field, or supplied as temperature_depth.

    Returns
    -------
    matplotlib.figure.Figure
        Three shared-time panels with inset colour bars. Caller owns saving.
    """
    settings = settings or {}
    variable = settings.get("temperature_variable", "Temperature")
    temp = temperature[variable]
    depth_dims = [dim for dim in temp.dims if dim != "time"]
    if "time" not in temp.dims or len(depth_dims) != 1:
        raise ValueError(
            "Diagnostic temperature must have one depth dimension and time"
        )
    depth = settings.get("temperature_depth", depth_dims[0])
    if depth != depth_dims[0] or temp.sizes[depth] < 2 or temp.sizes["time"] < 2:
        raise ValueError("Diagnostic isotherms require at least two depths and times")
    if (
        temp.time.values[-1] < velocity.time.values[0]
        or temp.time.values[0] > velocity.time.values[-1]
    ):
        raise ValueError("Diagnostic temperature does not overlap the velocity window")
    levels = np.asarray(
        settings.get("temperature_levels", np.arange(8, 32, 2)), dtype=float
    )
    if (
        levels.ndim != 1
        or not levels.size
        or not np.isfinite(levels).all()
        or np.any(np.diff(levels) <= 0)
    ):
        raise ValueError("temperature_levels must be finite and strictly increasing")
    limits = [
        settings.get("w_limits", [-0.1, 0.1]),
        settings.get("acceleration_limits", [-1e-3, 1e-3]),
    ]
    for bounds in limits:
        if len(bounds) != 2 or not np.isfinite(bounds).all() or bounds[0] >= bounds[1]:
            raise ValueError("Diagnostic colour limits must be finite increasing pairs")
    depth_limits = settings.get("depth_limits", [float(velocity.prof_z_nom.min()), 0.0])
    fig, axes = plt.subplots(3, figsize=settings.get("figsize", [10, 7]), sharex=True)
    for name, label in [
        ("eta_nh_1", r"$\partial w / \partial t$"),
        ("eta_nh_2", r"$u \partial w / \partial x$"),
        ("eta_nh_3", r"$w \partial w / \partial z$"),
        ("eta_nh", "Total"),
    ]:
        nh[name].plot.line(
            ax=axes[0],
            x="time",
            label=label,
            lw=1.4 if name == "eta_nh" else 0.8,
            color="k" if name == "eta_nh" else None,
        )
    axes[0].set_ylabel("Pressure head [m]")
    axes[0].legend(loc="upper right", fontsize=8, ncol=2)
    axes[0].grid(True, ls=":")
    for ax, field, cmap, bounds, label in zip(
        axes[1:],
        [velocity.w, acceleration.total],
        ["PuOr", "RdBu"],
        limits,
        [r"$w$ [m s$^{-1}$]", r"$Dw/Dt$ [m s$^{-2}$]"],
        strict=True,
    ):
        mesh = field.plot.pcolormesh(
            ax=ax,
            x="time",
            y="prof_z_nom",
            cmap=cmap,
            vmin=bounds[0],
            vmax=bounds[1],
            add_colorbar=False,
        )
        temp.plot.contour(
            ax=ax,
            x="time",
            y=depth,
            levels=levels,
            colors="k",
            linewidths=0.5,
            zorder=3,
        )
        colorbar = fig.colorbar(
            mesh, cax=ax.inset_axes([0.06, 0.24, 0.25, 0.035]), orientation="horizontal"
        )
        colorbar.set_label(label, fontsize=8)
        colorbar.ax.tick_params(labelsize=8)
        ax.set(ylabel="Depth [m]", ylim=depth_limits)
    for ax, label in zip(
        axes,
        [
            "(a) Nonhydrostatic pressure terms",
            "(b) Vertical velocity",
            "(c) Summed vertical acceleration",
        ],
        strict=True,
    ):
        ax.set(
            title="",
            xlabel="",
            xlim=(velocity.time.values[0], velocity.time.values[-1]),
        )
        ax.text(
            0.02,
            0.92,
            label,
            transform=ax.transAxes,
            va="top",
            fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75},
        )
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)
    locator = mdates.AutoDateLocator()
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axes[-1].set_xlabel("Time [UTC]")
    fig.tight_layout(h_pad=0.5)
    return fig


def plot_overview(
    ds: xr.Dataset, ssha: xr.DataArray, title: str, cfg: dict[str, Any]
) -> Figure:
    """Render overview using the original diagnostic settings.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    ssha : xr.DataArray
        Sea-surface height anomaly in metres with geographic coordinates.
    title : str
        Displayed timestamp, distinct from observation time for legacy comparison L2.
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    Figure
        Constructed figure; saving and closing are the caller's responsibility.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, values, limits, cmap in [
        (axes[0], ssha, [-0.35, 0.35], "RdBu_r"),
        (
            axes[1],
            ds["sig0_karin_2" if cfg["swot"]["version"] != "L3" else "sigma0"],
            [20, 60],
            "bone_r",
        ),
    ]:
        values.plot.pcolormesh(
            ax=ax,
            x="longitude",
            y="latitude",
            cmap=cmap,
            vmin=limits[0],
            vmax=limits[1],
            cbar_kwargs={"shrink": 0.3},
        )
        area = cfg["swot"]["area"]
        ax.set(xlim=(area[0], area[2]), ylim=(area[1], area[3]), aspect="equal")
    axes[0].set_title(title)
    fig.tight_layout()
    return fig


def plot_nonhydrostatic_terms(nh: xr.Dataset) -> Figure:
    """Render nonhydrostatic terms using the original diagnostic settings.

    Parameters
    ----------
    nh : xr.Dataset
        Nonhydrostatic height terms in metres; None selects the hydrostatic plot.

    Returns
    -------
    Figure
        Constructed figure; saving and closing are the caller's responsibility.
    """
    fig, ax = plt.subplots()
    for name in nh:
        nh[str(name)].plot.line(ax=ax, label=name)
    ax.legend()
    return fig


def plot_transects(ssha: xr.DataArray, lines: list, cfg: dict[str, Any]) -> Figure:
    """Render transects using the original diagnostic settings.

    Parameters
    ----------
    ssha : xr.DataArray
        Sea-surface height anomaly in metres with geographic coordinates.
    lines : list
        Transects containing sampled values, projected x/y and cumulative distance.
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    Figure
        Constructed figure; saving and closing are the caller's responsibility.
    """
    fig, axes = plt.subplots(2)
    ssha.plot.pcolormesh(
        ax=axes[0], x="longitude", y="latitude", cmap="RdBu_r", vmin=-0.3, vmax=0.3
    )
    projection = MyProj("merc")
    for i, (values, x, y, distance) in enumerate(lines):
        axes[0].plot(*projection.to_ll(x, y), ".", c="0.5", ms=0.5)
        axes[1].plot(
            distance, values + cfg["plot"]["hydro_offset"] + i * 0.02, "0.5", lw=0.5
        )
    axes[1].plot(lines[-1][3], np.array([line[0] for line in lines]).mean(axis=0), "k:")
    return fig


def plot_momentum(eta: xr.Dataset, momentum: xr.Dataset) -> Figure:
    """Render momentum using the original diagnostic settings.

    Parameters
    ----------
    eta : xr.Dataset
        Filtered mooring sea-level fields on the selected time grid.
    momentum : xr.Dataset
        Exploratory momentum-derived height terms in metres.

    Returns
    -------
    Figure
        Constructed figure; saving and closing are the caller's responsibility.
    """
    fig, ax = plt.subplots()
    (eta.eta_b - eta.eta_steric).plot(ax=ax, label="hydrostatic")
    for name in momentum:
        momentum[str(name)].plot.line(ax=ax, label=name)
    ax.legend()
    return fig


def plot_raw_velocity(diagnostics: xr.Dataset) -> Figure:
    """Render raw velocity using the original diagnostic settings.

    Parameters
    ----------
    diagnostics : xr.Dataset
        Prepared raw velocity and IMU diagnostics.

    Returns
    -------
    Figure
        Constructed figure; saving and closing are the caller's responsibility.
    """
    fig, axes = plt.subplots(3, figsize=(10, 7))
    for ax, prefix in zip(axes, ["accel", "velocity", "integrated_accel"], strict=True):
        for component in ("x", "y"):
            diagnostics[f"{prefix}_{component}"].plot.line(ax=ax, label=component)
        ax.legend()
    fig.tight_layout()
    return fig
