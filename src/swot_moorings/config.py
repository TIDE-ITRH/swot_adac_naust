"""config helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

import hashlib
import tomllib
from pathlib import Path
from typing import Any

import numpy as np

from swot_moorings.time import utc_time


def load_comparison_config(path: Path) -> dict[str, Any]:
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
    alignment = cfg.get("alignment", {})
    if "sensor_east_offset" in cfg.get("mooring", {}):
        raise ValueError(
            "Replace mooring.sensor_east_offset with explicit [alignment] settings"
        )
    if alignment.get("enabled", False):
        from swot_moorings.collocation import (
            STATION_COORDINATES,
            calculate_propagation_delay,
        )

        stations = alignment.get("stations", STATION_COORDINATES)
        reference = alignment.get("reference_station", "S245")
        sensor = alignment.get("sensor_station", "L245")
        if reference not in stations or sensor not in stations:
            raise ValueError(
                "alignment stations must contain reference and sensor coordinates"
            )
        calculate_propagation_delay(
            stations[reference],
            stations[sensor],
            alignment.get("speed", 1.1),
            alignment.get("bearing", 135.0),
            projection=alignment.get("projection", "EPSG:32751"),
        )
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
    text = path.read_text()
    cfg["_configuration_source"] = {
        "path": str(path.resolve()),
        "toml": text,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    return cfg


def load_combined_config(path: Path) -> dict[str, Any]:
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
    alignment = cfg.get("alignment", {})
    if "sensor_east_offset" in cfg.get("mooring", {}):
        raise ValueError(
            "Replace mooring.sensor_east_offset with explicit [alignment] settings"
        )
    if alignment.get("enabled", False):
        from swot_moorings.collocation import (
            STATION_COORDINATES,
            calculate_propagation_delay,
        )

        stations = alignment.get("stations", STATION_COORDINATES)
        reference = alignment.get("reference_station", "S245")
        sensor = alignment.get("sensor_station", "L245")
        if reference not in stations or sensor not in stations:
            raise ValueError(
                "alignment stations must contain reference and sensor coordinates"
            )
        calculate_propagation_delay(
            stations[reference],
            stations[sensor],
            alignment.get("speed", 1.1),
            alignment.get("bearing", 135.0),
            projection=alignment.get("projection", "EPSG:32751"),
        )
    if cfg["filter"]["period"] <= 2 * cfg["filter"]["dt"]:
        raise ValueError("filter.period must exceed twice filter.dt")
    if (
        cfg["spatial_filter"]["enabled"]
        and cfg["spatial_filter"]["samples"] % cfg["spatial_filter"]["chunksize"]
    ):
        raise ValueError("spatial_filter.samples must be divisible by chunksize")
    text = path.read_text()
    cfg["_configuration_source"] = {
        "path": str(path.resolve()),
        "toml": text,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    return cfg


def _load_generation_config(path: Path, kind: str) -> dict[str, Any]:
    from swot_moorings.steric import SIGN_CONVENTION

    text = path.read_text()
    cfg = tomllib.loads(text)
    base = path.resolve().parent
    required = (
        ("temperature",)
        if kind == "steric"
        else ("steric", "bottom_pressure", "atmosphere")
    )
    for section in ("inputs", "window", "output", "site"):
        if section not in cfg:
            raise ValueError(f"Missing TOML section [{section}]")
    for name in required:
        if name not in cfg["inputs"]:
            raise ValueError(f"Missing inputs.{name}")
    for name, value in cfg["inputs"].items():
        cfg["inputs"][name] = (base / Path(value).expanduser()).resolve()
    if not cfg["site"].get("name"):
        raise ValueError("site.name is required")
    for name in ("start", "end"):
        cfg["window"][name] = utc_time(cfg["window"][name])
    if cfg["window"]["start"] >= cfg["window"]["end"]:
        raise ValueError("window.start must precede window.end")
    output = cfg["output"]
    for name in ("netcdf", "manifest", "figures"):
        if name == "figures" and name not in output:
            continue
        output[name] = (base / Path(output[name]).expanduser()).resolve()
    output.setdefault("overwrite", False)
    if type(output["overwrite"]) is not bool:
        raise ValueError("output.overwrite must be boolean")
    diagnostics = cfg.setdefault("diagnostics", {})
    diagnostics.setdefault("enabled", False)
    if type(diagnostics["enabled"]) is not bool:
        raise ValueError("diagnostics.enabled must be boolean")
    if diagnostics["enabled"] and "figures" not in output:
        raise ValueError("Diagnostics require output.figures")
    physics = cfg.setdefault("physics", {})
    defaults = {"rho0": 1024.0}
    if kind == "steric":
        defaults.update(
            z_bot=-254.0, z_top=0.0, salinity=34.6, reference_pressure=0.0, alpha=-2e-4
        )
        policies = {
            "eos": "gsw.pot_rho_t_exact",
            "density_nan_policy": "rho0_before_mean",
            "temperature_fill": "linear_depth_extrapolate",
            "sign_convention": SIGN_CONVENTION,
        }
    else:
        defaults.update(gravity=9.81)
        policies = {"demean": "aligned_skipna", "pressure_nan_policy": "preserve"}
    for name, value in defaults.items():
        physics.setdefault(name, value)
        if not np.isfinite(physics[name]):
            raise ValueError(f"physics.{name} must be finite")
    for name, value in policies.items():
        physics.setdefault(name, value)
        if physics[name] != value:
            raise ValueError(f"Only physics.{name}={value!r} is supported")
    if physics["rho0"] <= 0:
        raise ValueError("physics.rho0 must be positive")
    if kind == "steric":
        if physics["z_bot"] >= physics["z_top"] or physics["salinity"] < 0:
            raise ValueError("Invalid depth bounds or salinity")
        cfg.setdefault("reader", {})
    else:
        if physics["gravity"] <= 0:
            raise ValueError("gravity must be positive")
        bpr = cfg.setdefault("bottom_pressure", {})
        bpr.setdefault("stride", 16)
        bpr.setdefault("frequency", "60s")
        if type(bpr["stride"]) is not int or bpr["stride"] < 1:
            raise ValueError("bottom_pressure.stride must be a positive integer")
        cfg.setdefault("atmosphere", {})
        tide = cfg.get("tides", {})
        if tide.get("mode") == "precomputed":
            if "tide" not in cfg["inputs"]:
                raise ValueError("Precomputed tides require inputs.tide")
        elif tide.get("mode") == "fes":
            if (
                not tide.get("model")
                or not tide.get("model_files")
                or type(tide.get("minor")) is not bool
            ):
                raise ValueError(
                    "FES requires model, model_files and explicit boolean minor"
                )
            tide["model_files"] = [
                (base / Path(p).expanduser()).resolve() for p in tide["model_files"]
            ]
            if "delta_file" in tide:
                tide["delta_file"] = (
                    base / Path(tide["delta_file"]).expanduser()
                ).resolve()
            if tide.get("method", "linear") not in {"linear", "nearest"}:
                raise ValueError("FES method must be linear or nearest")
        else:
            raise ValueError("tides.mode must be precomputed or fes")
    cfg["_configuration_source"] = {
        "path": str(path.resolve()),
        "toml": text,
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    return cfg


def load_steric_config(path: Path) -> dict[str, Any]:
    """Load a v4 steric generation configuration.

    Parameters
    ----------
    path : pathlib.Path
        TOML with inputs, site, window, output and optional physics/reader tables.

    Returns
    -------
    dict
        Validated settings; file paths are relative to the TOML directory.
    """
    return _load_generation_config(path, "steric")


def load_sealevel_config(path: Path) -> dict[str, Any]:
    """Load a v3 sea-level generation configuration.

    Parameters
    ----------
    path : pathlib.Path
        TOML including explicit precomputed or local FES tide source.

    Returns
    -------
    dict
        Validated settings with UTC windows and resolved file paths.
    """
    return _load_generation_config(path, "sealevel")
