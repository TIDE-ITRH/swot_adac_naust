"""Plot SWOT maps and three moorings from a TOML configuration.

Extracted from NOTEBOOKS/plot_swot_and_mooring_grl.ipynb, cells 1–13.
Cell references count all JSON cells starting at one. See scripts/README.md.
"""

from __future__ import annotations

import argparse
import tomllib
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import cartopy.crs as ccrs
import cmocean  # noqa: F401 -- registers the notebook colormap
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy.mpl.geoaxes import GeoAxes
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy.signal import convolve2d

if __package__:
    from .compare_swot_mooring_ssh_grl import (
        filt,
        interp_expert_to_unsmoothed,
        resolve_swot_file,
    )
else:
    from compare_swot_mooring_ssh_grl import (
        filt,
        interp_expert_to_unsmoothed,
        resolve_swot_file,
    )


def utc_time(value: Any) -> np.datetime64:
    """Normalize explicit offsets to UTC; interpret naive times as UTC."""
    stamp = datetime.fromisoformat(str(value))
    if stamp.tzinfo is not None:
        stamp = stamp.astimezone(UTC).replace(tzinfo=None)
    return np.datetime64(stamp)


def load_config(path: Path) -> dict[str, Any]:
    """Read and validate configuration, resolving paths beside the TOML file.

    Parameters
    ----------
    path : Path
        TOML file containing inputs, swot, window, filter, spatial_filter,
        plot, sites, and output tables.

    Returns
    -------
    dict
        Settings with absolute paths and normalized UTC window overrides.
    """
    print(f"Loading configuration: {path}", flush=True)
    with path.open("rb") as stream:
        cfg = tomllib.load(stream)
    for name in (
        "inputs",
        "swot",
        "window",
        "filter",
        "spatial_filter",
        "plot",
        "sites",
        "output",
    ):
        if name not in cfg:
            raise ValueError(f"Missing TOML section [{name}]")
    base = path.resolve().parent
    for key in ("swot", "bathymetry"):
        if key not in cfg["inputs"]:
            raise ValueError(f"Missing inputs.{key}")
    for key, value in cfg["inputs"].items():
        cfg["inputs"][key] = (base / Path(value).expanduser()).resolve()
    for name in cfg["plot"]["site_order"]:
        site = cfg["sites"][name]
        for key in ("eta", "velocity", "temperature"):
            site[key] = (base / Path(site[key]).expanduser()).resolve()
    cfg["output"]["directory"] = (
        base / Path(cfg["output"]["directory"]).expanduser()
    ).resolve()
    swot = cfg["swot"]
    if swot["version"] not in ("L2", "L2_versionD", "L3"):
        raise ValueError("swot.version must be L2, L2_versionD, or L3")
    if swot["version"] == "L2" and "expert" not in cfg["inputs"]:
        raise ValueError("L2 requires inputs.expert")
    west, south, east, north = swot["area"]
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("swot.area must be [west, south, east, north]")
    if swot["latitude_padding"] < 0:
        raise ValueError("swot.latitude_padding must be nonnegative")
    if len(cfg["plot"]["site_order"]) != 3 or len(set(cfg["plot"]["site_order"])) != 3:
        raise ValueError("The figure requires three distinct sites in plot.site_order")
    for key in ("start", "end", "swot_time"):
        if key in cfg["window"]:
            cfg["window"][key] = utc_time(cfg["window"][key])
    if ("start" in cfg["window"]) != ("end" in cfg["window"]):
        raise ValueError("Provide window.start and window.end together, or omit both")
    if "start" in cfg["window"] and cfg["window"]["start"] >= cfg["window"]["end"]:
        raise ValueError("window.start must precede window.end")
    for section, keys in {
        "filter": ("period", "dt", "order", "nsmooth"),
        "spatial_filter": (
            "samples",
            "amplitude",
            "length_scale",
            "noise",
            "chunksize",
        ),
        "window": ("half_width_hours",),
        "output": ("dpi",),
    }.items():
        for key in keys:
            if not np.isfinite(cfg[section][key]) or cfg[section][key] <= 0:
                raise ValueError(f"{section}.{key} must be finite and positive")
    for section, key in [
        ("filter", "order"),
        ("filter", "nsmooth"),
        ("spatial_filter", "samples"),
        ("spatial_filter", "chunksize"),
    ]:
        if type(cfg[section][key]) is not int:
            raise ValueError(f"{section}.{key} must be an integer")
    if cfg["filter"]["period"] <= 2 * cfg["filter"]["dt"]:
        raise ValueError("filter.period must exceed twice filter.dt")
    if (
        cfg["spatial_filter"]["enabled"]
        and cfg["spatial_filter"]["samples"] % cfg["spatial_filter"]["chunksize"]
    ):
        raise ValueError("spatial_filter.samples must be divisible by chunksize")
    return cfg


def geographic_mask(
    ds: xr.Dataset, area: list[float], padding: float = 0.05
) -> xr.DataArray:
    """Select strict bounds with latitude padding from source cell 5."""
    return (
        (ds.longitude > area[0])
        & (ds.longitude < area[2])
        & (ds.latitude > area[1] - padding)
        & (ds.latitude < area[3] + padding)
    ).compute()


def subsample_ds(
    ds: xr.Dataset, area: list[float], padding: float = 0.05
) -> xr.Dataset:
    """Return a nonmutating geographic subset (cells 4–5)."""
    mask = geographic_mask(ds, area, padding)
    indices = {
        dim: np.flatnonzero(mask.any(dim=[d for d in mask.dims if d != dim]).values)
        for dim in mask.dims
    }
    if any(index.size == 0 for index in indices.values()):
        raise ValueError("No SWOT samples in the configured area")
    # Subset lazy file-backed arrays before where() materializes their values.
    result = ds.isel(indices).where(mask.isel(indices))
    return result


def swot_observation_time(ds: xr.Dataset, settings: dict[str, Any]) -> np.datetime64:
    """Select version-D first matching column time or legacy subset index (cell 5)."""
    if settings["version"] == "L2_versionD":
        if ds.longitude.ndim != 2 or ds.time.ndim != 1:
            raise ValueError("L2_versionD requires 2D geolocation and 1D time")
        column_dim = ds.longitude.dims[1]
        column = settings["time_column"]
        if not 0 <= column < ds.sizes[column_dim]:
            raise ValueError("swot.time_column is outside the swath")
        column_ds = ds.isel({column_dim: column})
        mask = geographic_mask(
            column_ds, settings["area"], settings["latitude_padding"]
        )
        selected = ds.time.where(mask, drop=True)
        if not selected.size:
            raise ValueError("No times within the area at swot.time_column")
        value = np.datetime64(selected.values[0])
    else:
        index = tuple(settings["time_index"])
        if len(index) != ds.time.ndim:
            raise ValueError("swot.time_index must match the time dimensions")
        try:
            value = np.datetime64(ds.time.values[index])
        except IndexError as error:
            raise ValueError(
                "swot.time_index is outside the geographic subset"
            ) from error
    if np.isnat(value):
        raise ValueError("Selected SWOT time is NaT")
    return value


def load_swot(cfg: dict[str, Any]) -> xr.Dataset:
    """Read SWOT into standard ssha/sigma variables, preserving product-specific formulas.

    Notes
    -----
    Source cells 4–5. Legacy L2 deliberately uses the configured variable
    (originally ssha_karin_2), even though it then subtracts MSS and tides.
    Version D adds only crossover. L3 uses ssha_unfiltered unchanged.
    """
    settings = cfg["swot"]
    version = settings["version"]
    group = settings["group"] if version != "L3" else None
    swot_path = resolve_swot_file(cfg["inputs"]["swot"], settings)
    print(f"Loading SWOT data: {swot_path} (group={group})", flush=True)
    with xr.open_dataset(swot_path, group=group) as source:
        print(f"Opened SWOT file: {dict(source.sizes)}", flush=True)
        if version == "L2_versionD":
            print("Selecting SWOT observation time...", flush=True)
            observed = swot_observation_time(source, settings)
        variables = ["longitude", "latitude", "time"]
        if version == "L3":
            variables.extend(
                [settings["l3_ssh_variable"], settings["l3_sigma_variable"]]
            )
        else:
            variables.extend([settings["ssh_variable"], settings["sigma_variable"]])
            variables.append(
                "height_cor_xover"
                if version == "L2_versionD"
                else "mean_sea_surface_cnescls"
            )
        print(
            "Selecting SWOT geographic subset and loading required variables...",
            flush=True,
        )
        ds = subsample_ds(
            source[variables],
            settings["area"],
            settings["latitude_padding"] if version != "L3" else 0,
        ).load()
        print(f"Loaded SWOT subset: {dict(ds.sizes)}", flush=True)
    if version != "L2_versionD":
        observed = swot_observation_time(ds, settings)
    sigma = ds[
        settings["sigma_variable"] if version != "L3" else settings["l3_sigma_variable"]
    ]
    if version == "L3":
        ssha = ds[settings["l3_ssh_variable"]].copy(deep=True)
        formula = settings["l3_ssh_variable"]
    elif version == "L2_versionD":
        ssha = ds[settings["ssh_variable"]] + ds["height_cor_xover"]
        formula = f"{settings['ssh_variable']} + height_cor_xover"
    else:
        print(f"Loading SWOT expert data: {cfg['inputs']['expert']}", flush=True)
        with xr.open_dataset(cfg["inputs"]["expert"]) as source:
            expert = subsample_ds(
                source, settings["area"], settings["latitude_padding"]
            ).load()
        ssha = ds[settings["ssh_variable"]].copy(deep=True)
        for name, sign in [
            ("height_cor_xover", 1),
            ("solid_earth_tide", -1),
            ("ocean_tide_fes", -1),
            ("internal_tide_hret", -1),
            ("pole_tide", -1),
            ("dac", -1),
        ]:
            correction = interp_expert_to_unsmoothed(
                expert.longitude.values,
                expert.latitude.values,
                expert[name].values,
                ds.longitude.values,
                ds.latitude.values,
            )
            ssha = ssha + sign * correction
            if name == "height_cor_xover":
                ssha = ssha - ds["mean_sea_surface_cnescls"]
        formula = f"{settings['ssh_variable']} + crossover - MSS - solid/ocean/internal/pole tides - DAC"
    result = xr.Dataset(
        {"ssha": ssha, "sigma": sigma},
        coords={"longitude": ds.longitude, "latitude": ds.latitude},
        attrs=ds.attrs,
    )
    result.attrs.update(
        observation_time=str(observed),
        source_file=str(swot_path),
        history=str(ds.attrs.get("history", ""))
        + "\nplot_swot_and_mooring_grl cell 5: "
        + formula,
    )
    result.ssha.attrs["units"] = "m"
    return result


def time_window(
    observed: np.datetime64, settings: dict[str, Any]
) -> tuple[np.datetime64, np.datetime64, np.datetime64]:
    """Derive the default ±6-hour window or use explicit UTC bounds (cell 6)."""
    marker = settings.get("swot_time", observed)
    half_width = np.timedelta64(int(settings["half_width_hours"] * 3600), "s")
    return (
        settings.get("start", marker - half_width),
        settings.get("end", marker + half_width),
        marker,
    )


def isomatern32(distance: NDArray, length: float) -> NDArray:
    """Evaluate the Matérn 3/2 base covariance from cell 8."""
    scaled = np.sqrt(3 * distance * distance) / length
    return (1 + scaled) * np.exp(-scaled)


def isokernel_2d_gptide(x: NDArray, xpr: NDArray, params: list[float]) -> NDArray:
    """Isotropic latitude/longitude covariance with GPtide's transposed input (cell 8)."""
    amplitude, length = params
    dy = x[:, 1, None] - xpr.T[:, 1, None].T
    dx = x[:, 0, None] - xpr.T[:, 0, None].T
    return amplitude**2 * isomatern32(np.sqrt(dx * dx + dy * dy), length)


def kernel_2d_gptide(x: NDArray, xpr: NDArray, params: list[float]) -> NDArray:
    """Preserve the unused separable Matérn kernel from cell 8."""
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
    return result


def filter_mooring(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """High-pass full steric and detided bottom records before slicing (cell 10)."""
    out = ds.copy(deep=True)
    for name in ("eta_steric", "eta_b"):
        if name not in ds:
            continue
        values = ds[name]
        if name == "eta_b":
            values = values.fillna(0) - ds.eta_tide_fes.isel(lon=0)
        if values.dims != ("time",):
            raise ValueError(f"{name} must be a one-dimensional time series")
        out[name].data = filt(
            values, settings["period"], settings["dt"], order=settings["order"]
        )
    out.attrs["history"] = (
        str(ds.attrs.get("history", ""))
        + "\nHigh-pass steric and detided bottom height; cell 10"
    )
    return out


def smooth_w(ds: xr.Dataset, nsmooth: int = 5) -> xr.DataArray:
    """Zero-fill NaNs and boxcar-smooth depth without mutating input (cell 9)."""
    if ds.w.ndim != 2 or ds.w.dims[-1] != "time":
        raise ValueError("w must have dimensions (depth, time)")
    values = ds.w.values.copy()
    values[np.isnan(values)] = 0
    return ds.w.copy(
        data=convolve2d(values, np.ones((nsmooth, 1)) / nsmooth, mode="same")
    )


def load_mooring(
    site: dict[str, Any],
    settings: dict[str, Any],
    start: np.datetime64,
    end: np.datetime64,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """Load filtered sea level and windowed velocity/temperature (cells 7, 10)."""
    print(f"Loading mooring sea-level data: {site['eta']}", flush=True)
    with xr.open_dataset(site["eta"]) as source:
        eta = filter_mooring(source.load(), settings).sel(time=slice(start, end))
    data = []
    for key in ("velocity", "temperature"):
        print(f"Loading mooring {key} data: {site[key]}", flush=True)
        with xr.open_dataset(site[key]) as source:
            data.append(source.sel(time=slice(start, end)).load())
    if any(ds.sizes.get("time", 0) < 2 for ds in [eta, *data]):
        raise ValueError(
            "Each mooring input needs at least two samples within the window"
        )
    return eta, data[0], data[1]


def plot_sites(
    ax: Axes, sites: dict[str, Any], text: bool = True, **kwargs: Any
) -> None:
    """Plot configurable mooring positions and labels (cell 9)."""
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


def plot_swot_basemap(ax: Axes, bathymetry: xr.Dataset, cfg: dict[str, Any]) -> None:
    """Draw positive-depth bathymetry contours and sites (cell 9)."""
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
    plot_sites(ax, cfg["sites"])
    area = cfg["swot"]["area"]
    ax.set(
        xlim=(area[0], area[2]),
        ylim=(area[1], area[3]),
        aspect="equal",
        xlabel=r"Longitude [$^{\circ}$E]",
        ylabel=r"Latitude [$^{\circ}$N]",
    )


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
    """Plot filtered heights, temperature contours and smoothed w (cell 10)."""
    for variable, style, label in [
        ("eta_steric", "-", r"$\eta_s^\prime$"),
        ("eta_b", "--", r"$\eta_b^\prime$"),
    ]:
        if variable in eta:
            (eta[variable] + site["offset"]).plot.line(
                ax=ax_eta, c=site["color"], ls=style, lw=0.5, label=f"{label} {name}"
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


def make_figure(
    swot: xr.Dataset,
    moorings: dict[str, tuple[xr.Dataset, xr.Dataset, xr.Dataset]],
    bathymetry: xr.Dataset,
    marker: np.datetime64,
    cfg: dict[str, Any],
) -> Figure:
    """Render the SSH map, backscatter zoom, locator and mooring panels (cells 10, 13)."""
    settings = cfg["plot"]
    fig = plt.figure(figsize=settings["figsize"])
    grid = fig.add_gridspec(4, 2)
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
    plot_sites(ax_sigma, cfg["sites"], text=False, transform=geo)
    swot.ssha.plot.pcolormesh(
        ax=ax_map,
        x="longitude",
        y="latitude",
        cmap="RdBu_r",
        vmin=settings["ssha_limits"][0],
        vmax=settings["ssha_limits"][1],
        cbar_kwargs={
            "shrink": 0.3,
            "pad": -0.12,
            "orientation": "horizontal",
            "label": "SSHA [m]",
            "ticks": [-0.25, 0, 0.25],
        },
    )
    ax_map.plot(
        [xlims[0], xlims[1], xlims[1], xlims[0], xlims[0]],
        [ylims[0], ylims[0], ylims[1], ylims[1], ylims[0]],
        color="yellow",
        lw=1.4,
    )
    plot_swot_basemap(ax_map, bathymetry, cfg)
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
    axes[0].legend(fontsize=8, loc=(0.01, 0.9), ncols=3)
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
    fig.subplots_adjust(hspace=0.05, wspace=0.2, bottom=0.18)
    return fig


def run(cfg: dict[str, Any]) -> Path:
    """Read data and save the combined figure without writing source datasets."""
    plt.rcParams.update(
        {"font.size": 10, "axes.labelsize": "small", "pcolor.shading": "auto"}
    )
    swot = load_swot(cfg)
    start, end, marker = time_window(
        np.datetime64(swot.attrs["observation_time"]), cfg["window"]
    )
    swot = spatial_highpass(swot, cfg["spatial_filter"])
    moorings = {
        name: load_mooring(cfg["sites"][name], cfg["filter"], start, end)
        for name in cfg["plot"]["site_order"]
    }
    area = cfg["swot"]["area"]
    print(f"Loading bathymetry: {cfg['inputs']['bathymetry']}", flush=True)
    with xr.open_dataset(cfg["inputs"]["bathymetry"]) as source:
        bathymetry = (
            source.assign_coords(nx=source.X, ny=source.Y)
            .sel(nx=slice(area[0], area[2]), ny=slice(area[1], area[3]))
            .load()
        )
    print("Creating figure...", flush=True)
    fig = make_figure(swot, moorings, bathymetry, marker, cfg)
    directory = cfg["output"]["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    version = cfg["swot"]["version"]
    variable = (
        cfg["swot"]["ssh_variable"]
        if version != "L3"
        else cfg["swot"]["l3_ssh_variable"]
    )
    filename = f"swot_{version}_{variable}_w_all_mooring_w_eta_{start}_{end}.png"
    path = directory / filename

    print(f"Saving figure: {path}", flush=True)
    fig.savefig(path, dpi=cfg["output"]["dpi"])
    print(f"Saved figure: {path}", flush=True)
    if cfg["output"]["show"]:
        plt.show()

    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    """Run the standalone TOML CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="TOML configuration file")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if not cfg["output"]["show"]:
            plt.switch_backend("Agg")
        run(cfg)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
