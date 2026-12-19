"""Generate v3 sea level from calc_sealevel_mooring notebook cells 3–20."""

from pathlib import Path
from typing import Any

import xarray as xr

from swot_moorings.io.atmosphere import read_barometric_pressure
from swot_moorings.io.mooring import read_bottom_pressure, read_mooring
from swot_moorings.output import atomic_write, validate_outputs, write_product
from swot_moorings.provenance import record_processing, write_generation_manifest
from swot_moorings.sealevel import (
    assemble_sealevel,
    interpolate_air_pressure,
    prepare_bottom_pressure,
)
from swot_moorings.tides import attach_tide, predict_fes_tide
from swot_moorings.validation import site_coordinates


def run(cfg: dict[str, Any]) -> xr.Dataset:
    """Compose pressure alignment, v4 components and explicit tide source.

    Parameters
    ----------
    cfg : dict
        Settings returned by load_sealevel_config.

    Returns
    -------
    xarray.Dataset
        Written v3 product with exact single-site tide alignment.
    """
    output, tide_cfg = cfg["output"], cfg["tides"]
    diagnostics = cfg["diagnostics"]["enabled"]
    figure_paths = (
        [
            output["figures"] / name
            for name in ("sealevel_components.png", "sealevel_detided.png")
        ]
        if diagnostics
        else []
    )
    artifacts = [output["netcdf"], *figure_paths]
    inputs = (
        list(cfg["inputs"].values())
        + list(tide_cfg.get("model_files", []))
        + [Path(cfg["_configuration_source"]["path"])]
    )
    if "delta_file" in tide_cfg:
        inputs.append(tide_cfg["delta_file"])
    validate_outputs(
        [*artifacts, output["manifest"]], inputs, overwrite=output["overwrite"]
    )
    steric = read_mooring(cfg["inputs"]["steric"])
    bpr_cfg = cfg["bottom_pressure"]
    bottom = read_bottom_pressure(
        cfg["inputs"]["bottom_pressure"],
        **{key: bpr_cfg[key] for key in ("variable", "units") if key in bpr_cfg},
    )
    air = read_barometric_pressure(cfg["inputs"]["atmosphere"], **cfg["atmosphere"])
    aligned_bottom = prepare_bottom_pressure(
        bottom.BPR_Pressure,
        steric.time,
        **cfg["window"],
        stride=bpr_cfg["stride"],
        frequency=bpr_cfg["frequency"],
    )
    aligned_air = interpolate_air_pressure(air.Pair, steric.time)
    result = assemble_sealevel(
        steric,
        aligned_bottom,
        aligned_air,
        rho0=cfg["physics"]["rho0"],
        gravity=cfg["physics"]["gravity"],
        sign_convention=cfg.get("steric", {}).get("sign_convention"),
    )
    if tide_cfg["mode"] == "precomputed":
        tide = read_mooring(cfg["inputs"]["tide"])
    else:
        lon, lat = site_coordinates(steric)
        tide = predict_fes_tide(
            tide_cfg["model_files"],
            lon,
            lat,
            steric.time,
            model=tide_cfg["model"],
            minor=tide_cfg["minor"],
            method=tide_cfg.get("method", "linear"),
            delta_file=tide_cfg.get("delta_file"),
        )
    result = attach_tide(result, tide, variable=tide_cfg.get("variable", "z_tide"))
    for variable, source in (("eta_b", bottom), ("eta_a", air), ("eta_steric", steric)):
        result[variable].attrs["raw_data"] = source.attrs["source_file"]
    result.attrs["site"] = cfg["site"]["name"]
    result = record_processing(
        result,
        "Sea-level generation workflow; notebook cells 3–20",
        {
            "window": cfg["window"],
            "bottom_pressure": bpr_cfg,
            "resample_origin": "start_day",
            "resample_closed": "left",
            "resample_label": "left",
            "site": cfg["site"],
            "physics": cfg["physics"],
            "source_notebook_sha256": "33333bd2228617e60e041c626a238d3381750e73a4384d6652f56056662c4626",
        },
    )
    write_product(result, output["netcdf"], overwrite=output["overwrite"])
    if diagnostics:
        import matplotlib.pyplot as plt

        from swot_moorings.plotting.sealevel import (
            plot_detided_components,
            plot_sealevel_components,
        )

        for make, path in zip(
            (plot_sealevel_components, plot_detided_components),
            figure_paths,
            strict=True,
        ):
            fig = make(result)
            try:
                atomic_write(
                    path,
                    lambda p, fig=fig: fig.savefig(p, dpi=150),
                    overwrite=output["overwrite"],
                )
            finally:
                plt.close(fig)
    atomic_write(
        output["manifest"],
        lambda p: write_generation_manifest(
            p,
            cfg,
            {
                "steric": steric,
                "bottom_pressure": bottom,
                "atmosphere": air,
                "tide": tide,
            },
            result,
            artifacts,
            Path(__file__),
        ),
        overwrite=output["overwrite"],
    )
    return result
