"""Compare SWOT and mooring SSH using a TOML configuration.

Source: NOTEBOOKS/compare_swot_mooring_ssh_grl.ipynb (1-based JSON cells).
See scripts/README.md for provenance, scientific assumptions and usage.
"""

from __future__ import annotations

import argparse
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import NDArray
from scipy import signal
from scipy.interpolate import griddata, interp1d
from sfoda.utils.barycentric import BarycentricInterp
from sfoda.utils.myproj import MyProj


def load_config(path: Path) -> dict[str, Any]:
    """Load TOML and resolve file paths relative to its directory.

    Parameters
    ----------
    path : Path
        Configuration file; naive observation timestamps are interpreted as UTC.

    Returns
    -------
    dict
        Validated settings, with absolute input and output paths.
    """
    with path.open("rb") as stream:
        cfg = tomllib.load(stream)
    for section in (
        "inputs",
        "swot",
        "transects",
        "filter",
        "nonhydrostatic",
        "plot",
        "output",
    ):
        if section not in cfg:
            raise ValueError(f"Missing TOML section [{section}]")
    for key in ("swot", "mooring", "velocity", "bathymetry"):
        if key not in cfg["inputs"]:
            raise ValueError(f"Missing inputs.{key}")
    for key, value in cfg["inputs"].items():
        p = Path(value).expanduser()
        cfg["inputs"][key] = (path.resolve().parent / p).resolve()
    p = Path(cfg["output"]["directory"]).expanduser()
    cfg["output"]["directory"] = (path.resolve().parent / p).resolve()
    if cfg["swot"]["version"] not in ("L2", "L2_versionD", "L3"):
        raise ValueError("swot.version must be L2, L2_versionD, or L3")
    if cfg["swot"]["version"] == "L2" and "expert" not in cfg["inputs"]:
        raise ValueError("L2 requires inputs.expert")
    west, south, east, north = cfg["swot"]["area"]
    if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
        raise ValueError("swot.area must be [west, south, east, north] in degrees")
    for section, keys in {
        "transects": ("origin_distance", "origin_dx", "distance", "dx", "speed"),
        "filter": ("period", "dt", "order"),
        "nonhydrostatic": ("speed", "gravity", "nsmooth"),
    }.items():
        for key in keys:
            if not np.isfinite(cfg[section][key]) or cfg[section][key] <= 0:
                raise ValueError(f"{section}.{key} must be finite and positive")
    if cfg["filter"]["period"] <= 2 * cfg["filter"]["dt"]:
        raise ValueError("filter.period must exceed twice filter.dt")
    for section, key in [("filter", "order"), ("nonhydrostatic", "nsmooth")]:
        if type(cfg[section][key]) is not int:
            raise ValueError(f"{section}.{key} must be an integer")
    if cfg.get("momentum", {}).get("enabled", False):
        for key in ("speed", "dz", "gravity"):
            if cfg["momentum"][key] <= 0:
                raise ValueError(f"momentum.{key} must be positive")
    if cfg.get("raw_velocity", {}).get("enabled", False):
        if "raw_velocity" not in cfg["inputs"]:
            raise ValueError("Raw velocity diagnostics require inputs.raw_velocity")
        raw = cfg["raw_velocity"]
        if not (raw["band_periods"][0] > raw["band_periods"][1] > 2 * raw["dt"] > 0):
            raise ValueError(
                "raw_velocity.band_periods must be descending and exceed twice dt"
            )
        if raw["cutoff"] <= 2 * raw["dt"]:
            raise ValueError("raw_velocity.cutoff must exceed twice dt")
    return cfg


def subsample_ds(ds: xr.Dataset, area: list[float]) -> xr.Dataset:
    """Return the strict geographic subset from source cells 5–6."""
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


def corrected_ssha(ds: xr.Dataset, expert: xr.Dataset) -> xr.DataArray:
    """Apply the exact L2 correction signs from cell 6 without QC filtering."""
    result = ds["ssh_karin_2"] - ds["mean_sea_surface_cnescls"]
    for name, sign in [
        ("height_cor_xover", 1),
        ("ocean_tide_fes", -1),
        ("solid_earth_tide", -1),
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
        result = result + sign * correction
    result.name = "ssha"
    result.attrs.update(
        units="m",
        source="notebook cell 6",
        history="SSH + crossover - MSS - ocean/solid/internal/pole tides - DAC",
    )
    return result


def resolve_swot_file(path: Path, settings: dict[str, Any]) -> Path:
    """Resolve a filename pattern using three-digit cycle and pass numbers.

    Exact paths remain supported. Patterns must match exactly one file in
    their parent directory; timestamps and product revisions are not ranked.
    """
    values = {
        key: f"{int(settings[key]):03d}"
        for key in ("cycle", "satpass")
        if "{" + key + "}" in path.name
    }
    pattern = path.name.format(**values)
    if not any(char in pattern for char in "*?["):
        return path.with_name(pattern)
    matches = sorted(p for p in path.parent.glob(pattern) if p.is_file())
    if not matches:
        raise FileNotFoundError(f"No SWOT file matches {path.parent / pattern}")
    if len(matches) > 1:
        raise ValueError(
            f"Multiple SWOT files match {path.parent / pattern}: "
            + ", ".join(p.name for p in matches)
        )
    return matches[0]


def load_swot(cfg: dict[str, Any]) -> tuple[xr.Dataset, xr.DataArray, str]:
    """Load a selected swath and corrections, closing source files (cells 5–6).

    Version D uses ssha_karin_2 + height_cor_xover, matching the version-D
    convention in plot_swot_and_mooring_grl (its source notebook cell 5).
    No Expert corrections or additional MSS/tide subtraction are applied.
    """
    settings = cfg["swot"]
    group = settings.get("group", "left") if settings["version"] != "L3" else None
    swot_path = resolve_swot_file(cfg["inputs"]["swot"], settings)
    print(f"Loading SWOT data: {swot_path} (group={group})", flush=True)
    with xr.open_dataset(swot_path, group=group) as source:
        if settings["version"] == "L2_versionD":
            source = source[
                [
                    "longitude",
                    "latitude",
                    "time",
                    "ssha_karin_2",
                    "height_cor_xover",
                    "sig0_karin_2",
                ]
            ]
        ds = subsample_ds(source, settings["area"]).load()
    ds.attrs["source_file"] = str(swot_path)
    if settings["version"] == "L2_versionD":
        ssha = (ds["ssha_karin_2"] + ds["height_cor_xover"]).rename("ssha")
        history = (
            str(ds.attrs.get("history", ""))
            + "\nVersion D: ssha_karin_2 + height_cor_xover"
        )
        ds.attrs["history"] = history
        ssha.attrs.update(
            units="m", source_file=ds.attrs["source_file"], history=history
        )
        return ds, ssha, str(observation_time(ds, settings))
    if settings["version"] == "L2":
        with xr.open_dataset(cfg["inputs"]["expert"]) as source:
            expert = subsample_ds(source, settings["area"]).load()
        return ds, corrected_ssha(ds, expert), str(expert.attrs["time_coverage_start"])
    return ds, ds["ssha_unfiltered"], str(observation_time(ds, settings))


def observation_time(ds: xr.Dataset, settings: dict[str, Any]) -> np.datetime64:
    """Read the configured time index or explicit UTC time (cells 11, 13).

    The default index [100, 100] retains the notebook's choice; this is not
    a nearest-mooring lookup despite the original cell 13 comment.
    """
    if settings.get("time_utc"):
        stamp = datetime.fromisoformat(str(settings["time_utc"]))
        if stamp.tzinfo is not None:
            stamp = stamp.astimezone(UTC).replace(tzinfo=None)
        value = np.datetime64(stamp)
    else:
        index = tuple(settings["time_index"])
        if len(index) != ds.time.ndim:
            raise ValueError("swot.time_index must match the time variable dimensions")
        try:
            value = np.datetime64(ds.time.values[index])
        except IndexError as error:
            raise ValueError(
                "swot.time_index is outside the geographic subset"
            ) from error
    if np.isnat(value):
        raise ValueError("SWOT observation time is NaT")
    return value


def filt(
    values: Any, period: Any, dt: float, *, btype: str = "high", order: int = 8
) -> NDArray:
    """Butterworth SOS forward/backward filter along time (utils.py:100–119)."""
    wn = 2 * dt / np.asarray(period)
    sos = signal.butter(order, wn, btype=btype, output="sos")
    return signal.sosfiltfilt(sos, values, axis=-1)


def filter_mooring(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Filter full records before slicing, preserving cell 10 NaN handling."""
    out = ds.copy(deep=True)
    for name in ("eta_steric", "eta_b", "eta"):
        if name not in out:
            continue
        value = ds[name]
        if name == "eta_b":
            value = value.fillna(0) - ds["eta_tide_fes"].isel(lon=0)
        if value.dims[-1] != "time":
            raise ValueError(f"{name} must have time as its last dimension")
        out[name].data = filt(
            value, settings["period"], settings["dt"], order=settings["order"]
        )
    out.attrs["history"] = (
        str(ds.attrs.get("history", "")) + "\nHigh-pass filtered; source cell 10"
    )
    return out


def align_bottom_sensor(
    ds: xr.Dataset,
    site: str,
    speed: float,
    origin_bearing: float,
    sensor_east_offset: float = 200.0,
) -> xr.Dataset:
    """Align S245 eta_b with the mooring, returning a nonmutating copy.

    Parameters
    ----------
    ds : xr.Dataset
        Filtered record with eta_b(time), using UTC timestamps.
    site : str
        Mooring name. Only S245 is shifted.
    speed : float
        Positive wave speed in m/s.
    origin_bearing : float
        Compass degrees; propagation bearing is this minus 90.
    sensor_east_offset : float
        Sensor position east of the mooring in metres; zero disables alignment.

    Returns
    -------
    xr.Dataset
        eta_b timestamps shifted by offset/eastward_speed, then linearly
        interpolated onto the original grid. Unsupported edges become NaN.
        Other variables are unchanged.
    """
    out = ds.copy(deep=True)
    if site != "S245" or sensor_east_offset == 0:
        return out
    if (
        not np.all(np.isfinite([speed, origin_bearing, sensor_east_offset]))
        or speed <= 0
    ):
        raise ValueError(
            "Bottom-sensor alignment requires finite values and positive speed"
        )
    eastward_speed = speed * np.sin(np.deg2rad(origin_bearing - 90.0))
    if np.isclose(eastward_speed, 0.0, atol=1e-12):
        raise ValueError(
            "Cannot align S245 bottom sensor with zero eastward wave speed"
        )
    shift_seconds = sensor_east_offset / eastward_speed
    shift = np.timedelta64(round(float(shift_seconds) * 1e9), "ns")
    shifted = ds.eta_b.assign_coords(time=ds.time + shift)
    out["eta_b"] = shifted.interp(time=ds.time)
    message = (
        f"S245 eta_b sensor alignment: east offset={sensor_east_offset:g} m; "
        f"propagation bearing={(origin_bearing - 90) % 360:g} compass degrees; "
        f"eastward speed={eastward_speed:g} m/s; timestamp shift={shift_seconds:g} s; "
        "linear interpolation without extrapolation after filtering"
    )
    out.eta_b.attrs.update(ds.eta_b.attrs)
    out.eta_b.attrs.update(
        time_shift_seconds=shift_seconds,
        history=str(ds.eta_b.attrs.get("history", "")) + "\n" + message,
    )
    out.attrs["history"] = str(ds.attrs.get("history", "")) + "\n" + message
    print(message, flush=True)
    return out


def find_new_point(
    x: float, y: float, distance: float, bearing: float
) -> tuple[float, float]:
    """Return the projected endpoint for a compass bearing (cell 9)."""
    angle = np.radians((90 - bearing) % 360)
    return x + distance * np.cos(angle), y + distance * np.sin(angle)


def gen_line_coords(
    x0: float, x1: float, y0: float, y1: float, dx: float
) -> tuple[NDArray, NDArray]:
    """Sample increasing projected x, excluding its endpoint (cell 9).

    dx is x spacing, not along-line distance. Vertical lines are unsupported
    by the original algorithm and now fail explicitly.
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
    """Return cumulative Euclidean distance in projected metres (cell 9)."""
    return np.insert(np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1)), 0, 0)


def interp_swot_line(
    zvar: xr.DataArray, lon0: float, lat0: float, dist: float, dirn: float, dx: float
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Interpolate using sfoda's original unmasked barycentric behavior (cell 9)."""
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


def build_transects(
    ssha: xr.DataArray, settings: dict[str, Any]
) -> list[tuple[NDArray, NDArray, NDArray, NDArray]]:
    """Generate parallel transects using the origin line in cell 11."""
    projection = MyProj("merc")
    x0, y0 = projection(settings["longitude"], settings["latitude"])
    x1, y1 = find_new_point(
        x0, y0, settings["origin_distance"], settings["origin_bearing"]
    )
    x, y = gen_line_coords(x0, x1, y0, y1, settings["origin_dx"])
    lon, lat = projection.to_ll(x, y)
    lines = [
        interp_swot_line(
            ssha, lo, la, settings["distance"], settings["bearing"], settings["dx"]
        )
        for lo, la in zip(lon, lat, strict=True)
    ]
    if len({len(line[0]) for line in lines}) != 1:
        raise ValueError("Transect lengths differ; adjust geometry or spacing")
    return lines


def transect_times(distance: NDArray, time: np.datetime64, speed: float) -> NDArray:
    """Reverse distances and truncate travel time to whole seconds (cell 13)."""
    if speed <= 0:
        raise ValueError("Wave speed must be positive")
    return time + (distance[::-1] / speed).astype("timedelta64[s]")


def smooth_uvw(ds: xr.Dataset, varname: str = "w", nsmooth: int = 5) -> xr.DataArray:
    """Zero-fill NaNs and convolve in depth with zero padding (cell 20).

    Unlike the notebook, this function does not mutate the input array.
    """
    if ds[varname].dims != ("prof_z_nom", "time"):
        raise ValueError(f"{varname} must have dimensions (prof_z_nom, time)")
    values = ds[varname].values.copy()
    values[np.isnan(values)] = 0
    result = signal.convolve2d(values, np.ones((nsmooth, 1)) / nsmooth, mode="same")
    return ds[varname].copy(data=result)


def prepare_velocity(
    ds: xr.Dataset,
    settings: dict[str, Any],
    start: np.datetime64,
    end: np.datetime64,
    nsmooth: int,
) -> xr.Dataset:
    """Filter u/v over full records, slice, then smooth u/v/w (cells 21, 34)."""
    out = ds.copy(deep=True)
    for name in ("u", "v"):
        if out[name].dims != ("prof_z_nom", "time"):
            raise ValueError(f"{name} must have dimensions (prof_z_nom, time)")
        out[name].data = filt(
            out[name].fillna(0),
            settings["period"],
            settings["dt"],
            order=settings["order"],
        )
    out = out.sel(time=slice(start, end))
    if out.sizes["time"] < 3:
        raise ValueError(
            "At least three velocity times are required within the comparison interval"
        )
    return xr.Dataset(
        {name: smooth_uvw(out, name, nsmooth) for name in ("u", "v", "w")},
        attrs=ds.attrs,
    )


def nonhydrostatic_height(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Integrate vertical acceleration terms with original signs (cells 22, 24).

    Depth remains positive upward and is not sorted before integration.
    The notebook's label slice selects through -10 m by default.
    """
    subset = ds.sel(prof_z_nom=slice(None, settings["depth_limit"]))
    if subset.sizes["prof_z_nom"] < 2:
        raise ValueError("Depth slice must contain at least two levels")
    w = subset.w
    dw_dt = w.differentiate("time", datetime_unit="s")
    dw_dz = w.differentiate("prof_z_nom")
    velocity = subset.u + 1j * subset.v
    u_r = np.abs(velocity) * np.cos(
        np.angle(velocity) + np.radians(settings["rotation"])
    )
    terms = {
        "eta_nh_1": dw_dt,
        "eta_nh_2": -u_r / settings["speed"] * dw_dt,
        "eta_nh_3": w * dw_dz,
    }
    result = xr.Dataset(
        {
            name: -term.integrate("prof_z_nom") / settings["gravity"]
            for name, term in terms.items()
        }
    )
    result["eta_nh"] = result.eta_nh_1 + result.eta_nh_2 + result.eta_nh_3
    result.attrs.update(ds.attrs)
    result.attrs["history"] = (
        str(ds.attrs.get("history", ""))
        + "\nNonhydrostatic height; source cells 22, 24"
    )
    for variable in result.data_vars.values():
        variable.attrs["units"] = "m"
    return result


def momentum_height(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Reproduce exploratory momentum integration, including lower-bin u (cells 36–37)."""

    def rotated(depth: float) -> xr.DataArray:
        velocity = ds.u.sel(prof_z_nom=depth, method="nearest") + 1j * ds.v.sel(
            prof_z_nom=depth, method="nearest"
        )
        return np.abs(velocity) * np.cos(
            np.angle(velocity) + np.radians(settings["rotation"])
        )

    u = rotated(settings["depth"])
    u2 = rotated(settings["depth"] - settings["dz"])
    vertical = (
        ds.w.sel(prof_z_nom=settings["depth"], method="nearest")
        * (u - u2)
        / settings["dz"]
    )
    seconds = (ds.time.values - ds.time.values[0]) / np.timedelta64(1, "s")
    dt = seconds[1] - seconds[0]
    dudt = np.gradient(u, dt)
    advective = dudt - u2 / settings["speed"] * dudt
    scale = settings["speed"] / settings["gravity"] * dt
    return xr.Dataset(
        {
            name: xr.DataArray(
                scale * np.cumsum(values), dims="time", coords={"time": ds.time}
            )
            for name, values in [
                ("eta_1", dudt),
                ("eta_2", advective),
                ("eta_m", advective + vertical),
            ]
        }
    )


def raw_velocity_diagnostics(ds: xr.Dataset, settings: dict[str, Any]) -> xr.Dataset:
    """Filter raw velocity/IMU channels for exploratory cells 28–33.

    Range selection uses nearest neighbor. Acceleration integration is a
    simple cumulative sum with the configured constant sampling interval.
    """
    out = xr.Dataset(coords={"time": ds.time})
    for direction, component in [("E", "x"), ("N", "y")]:
        acceleration = filt(
            ds.accel.sel(dirIMU=direction),
            settings["band_periods"],
            settings["dt"],
            btype="band",
            order=settings["order"],
        )
        velocity = ds.vel.sel(dir=direction).sel(
            range=settings["range"], method="nearest"
        )
        out[f"accel_{component}"] = ("time", acceleration)
        out[f"velocity_{component}"] = (
            "time",
            filt(
                velocity,
                settings["cutoff"],
                settings["dt"],
                btype="low",
                order=settings["order"],
            ),
        )
        out[f"integrated_accel_{component}"] = (
            "time",
            np.cumsum(acceleration * settings["dt"]),
        )
    out.attrs.update(ds.attrs)
    out.attrs["history"] = (
        str(ds.attrs.get("history", "")) + "\nRaw IMU diagnostics; source cells 28–33"
    )
    return out


def plot_sites(ax: Axes, sites: dict[str, Any], text: bool = True) -> None:
    """Draw configurable mooring locations (cell 2)."""
    for name, (lon, lat) in sites.items():
        ax.plot(lon, lat, "bo", markeredgecolor="k")
        if text:
            ax.text(lon, lat + 0.01, name)


def plot_swot_basemap(
    ax: Axes, bathymetry: xr.Dataset, settings: dict[str, Any]
) -> None:
    """Draw original positive-depth contours and site labels (cell 2)."""
    xlims, ylims = settings["xlims"], settings["ylims"]
    ds = bathymetry.assign_coords(nx=bathymetry.X, ny=bathymetry.Y).sel(
        nx=slice(*xlims), ny=slice(*ylims)
    )
    contours = ax.contour(
        ds.X, ds.Y, -ds.topo, settings["bathy_contours"], colors="k", linewidths=0.5
    )
    ax.clabel(contours, fontsize=9)
    plot_sites(ax, settings["sites"])
    ax.set(
        xlim=xlims,
        ylim=ylims,
        aspect="equal",
        xlabel=r"Longitude [$^{\circ}$E]",
        ylabel=r"Latitude [$^{\circ}$N]",
    )


def plot_comparison(
    ssha: xr.DataArray,
    lines: list,
    times: NDArray,
    eta: xr.Dataset,
    bathymetry: xr.Dataset,
    settings: dict[str, Any],
    nh: xr.Dataset | None = None,
) -> Figure:
    """Render the hydrostatic or nonhydrostatic comparison (cells 18, 25)."""
    fig = plt.figure(figsize=(10, 3))
    grid = fig.add_gridspec(1, 3)
    map_ax = fig.add_subplot(grid[0, 0])
    ax = fig.add_subplot(grid[0, 1:])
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
    plot_swot_basemap(map_ax, bathymetry, settings)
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
    hydro = eta.eta_b - eta.eta_steric
    if nh is not None:
        total = hydro + nh.eta_nh.interp(time=hydro.time)
        handles.extend(total.plot(ax=ax, lw=1.5))
        labels.append(r"$\eta'$")
    for values, label in [
        (hydro, r"$\eta'_h$"),
        (eta.eta_b, r"$\eta'_b$"),
        (-eta.eta_steric, r"$-\eta'_s$"),
    ]:
        handles.extend(values.plot(ax=ax, ls="-" if nh is None else "--", lw=0.5))
        labels.append(label)
    ax.set(xlim=(times[-1], times[0]), xlabel="", ylabel="SSHA [m]", title="")
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.legend(handles, labels, loc="upper right")
    ax.tick_params(axis="x", rotation=17)
    ax.grid(True, ls=":")
    if nh is not None:
        ax.minorticks_on()
        map_ax.text(0.05, 0.9, "(a)", transform=map_ax.transAxes)
        ax.text(0.05, 0.9, "(b)", transform=ax.transAxes)
    map_ax.set_anchor("E")
    fig.tight_layout(w_pad=0)
    fig.subplots_adjust(wspace=0)
    return fig


def run(cfg: dict[str, Any]) -> list[Path]:
    """Run the comparison and save figures under the configured output directory."""
    plt.rcParams.update({"font.size": 12, "axes.labelsize": "small"})
    ds, ssha, title = load_swot(cfg)
    lines = build_transects(ssha, cfg["transects"])
    times = transect_times(
        lines[-1][3], observation_time(ds, cfg["swot"]), cfg["transects"]["speed"]
    )
    start, end = times[-1], times[0]
    with xr.open_dataset(cfg["inputs"]["mooring"]) as source:
        eta = filter_mooring(source.load(), cfg["filter"])
    mooring = cfg.get("mooring", {})
    eta = align_bottom_sensor(
        eta,
        mooring.get("name", ""),
        cfg["transects"]["speed"],
        cfg["transects"]["origin_bearing"],
        mooring.get("sensor_east_offset", 200.0),
    ).sel(time=slice(start, end))
    if eta.sizes["time"] == 0:
        raise ValueError("No mooring samples within the SWOT travel-time interval")
    with xr.open_dataset(cfg["inputs"]["velocity"]) as source:
        velocity = prepare_velocity(
            source.load(), cfg["filter"], start, end, cfg["nonhydrostatic"]["nsmooth"]
        )
    nh = nonhydrostatic_height(velocity, cfg["nonhydrostatic"])
    with xr.open_dataset(cfg["inputs"]["bathymetry"]) as source:
        bathymetry = (
            source.assign_coords(nx=source.X, ny=source.Y)
            .sel(nx=slice(*cfg["plot"]["xlims"]), ny=slice(*cfg["plot"]["ylims"]))
            .load()
        )
    directory = cfg["output"]["directory"]
    directory.mkdir(parents=True, exist_ok=True)
    paths = []

    def save(fig: Figure, name: str) -> None:
        path = directory / name
        fig.savefig(path, dpi=cfg["output"]["dpi"])
        paths.append(path)
        if not cfg["output"].get("show", False):
            plt.close(fig)

    stamp = "_".join(
        str(t.astype("datetime64[s]")).replace(":", "") for t in (start, end)
    )
    for correction, name in [
        (None, f"SWOT_mooring_ssha_hydrostatic_{stamp}.png"),
        (nh, f"SWOT_mooring_ssha_comparison_{stamp}_highpass_v2.png"),
    ]:
        save(
            plot_comparison(
                ssha, lines, times, eta, bathymetry, cfg["plot"], correction
            ),
            name,
        )
    if cfg["output"].get("diagnostics", True):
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
        save(fig, "swot_overview.png")
        fig, ax = plt.subplots()
        for name in nh:
            nh[str(name)].plot.line(ax=ax, label=name)
        ax.legend()
        save(fig, "nonhydrostatic_terms.png")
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
        axes[1].plot(
            lines[-1][3], np.array([line[0] for line in lines]).mean(axis=0), "k:"
        )
        save(fig, "transects.png")
    if cfg.get("momentum", {}).get("enabled", False):
        momentum = momentum_height(velocity, cfg["momentum"])
        fig, ax = plt.subplots()
        (eta.eta_b - eta.eta_steric).plot(ax=ax, label="hydrostatic")
        for name in momentum:
            momentum[str(name)].plot.line(ax=ax, label=name)
        ax.legend()
        save(fig, "momentum_height.png")
    if cfg.get("raw_velocity", {}).get("enabled", False):
        with xr.open_dataset(cfg["inputs"]["raw_velocity"]) as source:
            raw = source.sel(time=slice(start, end)).load()
        diagnostics = raw_velocity_diagnostics(raw, cfg["raw_velocity"])
        fig, axes = plt.subplots(3, figsize=(10, 7))
        for ax, prefix in zip(
            axes, ["accel", "velocity", "integrated_accel"], strict=True
        ):
            for component in ("x", "y"):
                diagnostics[f"{prefix}_{component}"].plot.line(ax=ax, label=component)
            ax.legend()
        fig.tight_layout()
        save(fig, "raw_velocity_diagnostics.png")
    if cfg["output"].get("show", False):
        plt.show()
    return paths


def main(argv: list[str] | None = None) -> int:
    """Parse the TOML CLI and execute the workflow."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="TOML configuration file")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if not cfg["output"].get("show", False):
            plt.switch_backend("Agg")
        for path in run(cfg):
            print(path)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
