"""workflows.plot_swot_and_mooring helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from swot_moorings.io.bathymetry import read_bathymetry
from swot_moorings.io.mooring import read_mooring
from swot_moorings.io.swot import read_combined_swot
from swot_moorings.mooring import filter_combined_mooring
from swot_moorings.plotting.combined import make_figure
from swot_moorings.provenance import write_run_manifest
from swot_moorings.spatial_filter import spatial_highpass
from swot_moorings.time import time_window


def run(cfg: dict[str, Any]) -> Path:
    """Read data and save the combined figure without writing source datasets.

    Parameters
    ----------
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    Path
        Path to the generated artifact or resolved input file.
    """
    with plt.rc_context():
        plt.rcParams.update(
            {"font.size": 10, "axes.labelsize": "small", "pcolor.shading": "auto"}
        )
        swot = read_combined_swot(cfg)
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
        bathymetry = read_bathymetry(
            cfg["inputs"]["bathymetry"], [area[0], area[2]], [area[1], area[3]]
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
        write_run_manifest(path.with_suffix(".json"), cfg, swot, [path], Path(__file__))
        return path


def load_mooring(
    site: dict[str, Any],
    settings: dict[str, Any],
    start: np.datetime64,
    end: np.datetime64,
) -> tuple[xr.Dataset, xr.Dataset, xr.Dataset]:
    """Load filtered sea level and windowed velocity/temperature (cells 7, 10).

    Parameters
    ----------
    site : dict[str, Any]
        Mooring input paths and site-specific configuration.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.
    start : np.datetime64
        Inclusive window start in UTC.
    end : np.datetime64
        Inclusive window end in UTC.

    Returns
    -------
    tuple[xr.Dataset, xr.Dataset, xr.Dataset]
        Result of the operation described above, preserving source ordering.
    """
    print(f"Loading mooring sea-level data: {site['eta']}", flush=True)
    eta = filter_combined_mooring(read_mooring(site["eta"]), settings).sel(
        time=slice(start, end)
    )
    data = []
    for key in ("velocity", "temperature"):
        print(f"Loading mooring {key} data: {site[key]}", flush=True)
        data.append(read_mooring(site[key], start, end))
    if any(ds.sizes.get("time", 0) < 2 for ds in [eta, *data]):
        raise ValueError(
            "Each mooring input needs at least two samples within the window"
        )
    return eta, data[0], data[1]
