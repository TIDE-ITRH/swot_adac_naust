"""Generate the v4 steric product from the active notebook cells 4–16, 18–19."""

from pathlib import Path
from typing import Any

import xarray as xr

from swot_moorings.io.mooring import read_stacked_temperature
from swot_moorings.output import atomic_write, validate_outputs, write_product
from swot_moorings.provenance import record_processing, write_generation_manifest
from swot_moorings.steric import compute_steric_height


def run(cfg: dict[str, Any]) -> xr.Dataset:
    """Run validated configuration and write NetCDF, manifest and optional figures.

    Parameters
    ----------
    cfg : dict
        Settings returned by load_steric_config.

    Returns
    -------
    xarray.Dataset
        Generated steric product; input files are never modified.
    """
    output = cfg["output"]
    diagnostics = cfg["diagnostics"]["enabled"]
    figure_paths = (
        [
            output["figures"] / name
            for name in ("steric_diagnostics.png", "steric_methods.png")
        ]
        if diagnostics
        else []
    )
    artifacts = [output["netcdf"], *figure_paths]
    inputs = list(cfg["inputs"].values()) + [Path(cfg["_configuration_source"]["path"])]
    validate_outputs(
        [*artifacts, output["manifest"]], inputs, overwrite=output["overwrite"]
    )
    source = read_stacked_temperature(
        cfg["inputs"]["temperature"],
        **cfg["window"],
        **cfg["reader"],
        **{
            key: cfg["site"][key]
            for key in ("longitude", "latitude")
            if key in cfg["site"]
        },
    )
    constants = {
        key: cfg["physics"][key]
        for key in ("z_bot", "z_top", "rho0", "salinity", "reference_pressure", "alpha")
    }
    result = compute_steric_height(source, **constants, diagnostics=diagnostics)
    result.attrs["site"] = cfg["site"]["name"]
    result = record_processing(
        result,
        "Steric generation workflow; notebook cells 4–16",
        {
            "window": cfg["window"],
            "physics": cfg["physics"],
            "source_notebook_sha256": "161555daea250bc150058dbffc21c0980c7f85e5e76cba7097e8daf4209aeccc",
        },
    )
    write_product(result, output["netcdf"], overwrite=output["overwrite"])
    if diagnostics:
        import matplotlib.pyplot as plt

        from swot_moorings.plotting.steric import (
            plot_steric_diagnostics,
            plot_steric_methods,
        )

        for make, path in zip(
            (
                lambda: plot_steric_diagnostics(source, result),
                lambda: plot_steric_methods(result),
            ),
            figure_paths,
            strict=True,
        ):
            fig = make()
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
            p, cfg, {"temperature": source}, result, artifacts, Path(__file__)
        ),
        overwrite=output["overwrite"],
    )
    return result
