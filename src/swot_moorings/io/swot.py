"""io.swot helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import xarray as xr

from swot_moorings.coordinates import subset_combined, subset_comparison
from swot_moorings.swot import corrected_combined_ssha, corrected_ssha
from swot_moorings.time import observation_time, swot_observation_time


def read_comparison_swot(cfg: dict[str, Any]) -> xr.Dataset:
    """Load a selected swath and corrections, closing source files (cells 5–6).

    Version D uses ssha_karin_2 + height_cor_xover, matching the version-D
    convention in plot_swot_and_mooring_grl (its source notebook cell 5).
    No Expert corrections or additional MSS/tide subtraction are applied.

    Parameters
    ----------
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    xr.Dataset
        New result dataset with source conventions preserved.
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
        ds = subset_comparison(source, settings["area"]).load()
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
        return _normalize(ds, ssha, settings, str(observation_time(ds, settings)))
    if settings["version"] == "L2":
        with xr.open_dataset(cfg["inputs"]["expert"]) as source:
            expert = subset_comparison(source, settings["area"]).load()
        return _normalize(
            ds,
            corrected_ssha(ds, expert),
            settings,
            str(expert.attrs["time_coverage_start"]),
            cfg["inputs"]["expert"],
        )
    return _normalize(
        ds, ds["ssha_unfiltered"], settings, str(observation_time(ds, settings))
    )


def read_combined_swot(cfg: dict[str, Any]) -> xr.Dataset:
    """Read SWOT into standard ssha/sigma variables, preserving product-specific formulas.

    Notes
    -----
    Source cells 4–5. Legacy L2 deliberately uses the configured variable
    (originally ssha_karin_2), even though it then subtracts MSS and tides.
    Version D adds only crossover. L3 uses ssha_unfiltered unchanged.

    Parameters
    ----------
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    xr.Dataset
        New result dataset with source conventions preserved.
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
        ds = subset_combined(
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
            expert = subset_combined(
                source, settings["area"], settings["latitude_padding"]
            ).load()
        ssha = corrected_combined_ssha(ds, expert, settings["ssh_variable"])
        formula = f"{settings['ssh_variable']} + crossover - MSS - solid/ocean/internal/pole tides - DAC"
    result = xr.Dataset(
        {"ssha": ssha, "sigma": sigma},
        coords={"longitude": ds.longitude, "latitude": ds.latitude, "time": ds.time},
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
    result.attrs.update(
        product=version,
        correction_formula=formula,
        time_convention="UTC; timezone-naive source timestamps interpreted as UTC",
    )
    if version == "L2":
        result.attrs["expert_source_file"] = str(cfg["inputs"]["expert"])
    return result


def resolve_swot_file(path: Path, settings: dict[str, Any]) -> Path:
    """Resolve a filename pattern using three-digit cycle and pass numbers.

    Exact paths remain supported. Patterns must match exactly one file in
    their parent directory; timestamps and product revisions are not ranked.

    Parameters
    ----------
    path : Path
        Input file path; raw data are opened read-only.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    Path
        Path to the generated artifact or resolved input file.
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


def _normalize(
    ds: xr.Dataset,
    ssha: xr.DataArray,
    settings: dict[str, Any],
    title: str,
    expert_path: Path | None = None,
) -> xr.Dataset:
    """Keep comparison fields while providing the common reader contract."""
    result = ds.copy(deep=True)
    result["ssha"] = ssha
    result["sigma"] = ds["sigma0" if settings["version"] == "L3" else "sig0_karin_2"]
    result = result.set_coords(["longitude", "latitude", "time"])
    formula = {
        "L2": "ssh_karin_2 - mean_sea_surface_cnescls + height_cor_xover - ocean_tide_fes - solid_earth_tide - internal_tide_hret - pole_tide - dac",
        "L2_versionD": "ssha_karin_2 + height_cor_xover",
        "L3": "ssha_unfiltered",
    }[settings["version"]]
    result.attrs.update(
        observation_time=str(observation_time(ds, settings)),
        title_time=title,
        product=settings["version"],
        correction_formula=formula,
        time_convention="UTC; timezone-naive source timestamps interpreted as UTC",
        history=str(ds.attrs.get("history", ""))
        + "\nNormalized SWOT fields: "
        + formula,
    )
    if expert_path is not None:
        result.attrs["expert_source_file"] = str(expert_path)
    result.ssha.attrs.update(units="m", source_file=ds.attrs["source_file"])
    return result
