"""workflows.compare_swot_mooring helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from swot_moorings.comparison import prepare_comparison
from swot_moorings.io.mooring import read_mooring
from swot_moorings.mooring import raw_velocity_diagnostics
from swot_moorings.nonhydrostatic import momentum_height, vertical_acceleration_terms
from swot_moorings.plotting.comparison import plot_comparison
from swot_moorings.plotting.diagnostics import (
    plot_momentum,
    plot_nonhydrostatic_diagnostics,
    plot_nonhydrostatic_terms,
    plot_overview,
    plot_raw_velocity,
    plot_transects,
)
from swot_moorings.provenance import write_run_manifest


def run(cfg: dict[str, Any]) -> list[Path]:
    """Run the comparison and save figures under the configured output directory.

    Parameters
    ----------
    cfg : dict[str, Any]
        Validated workflow configuration; input paths resolve relative to its TOML file.

    Returns
    -------
    list[Path]
        Result of the operation described above, preserving source ordering.
    """
    with plt.rc_context():
        plt.rcParams.update({"font.size": 12, "axes.labelsize": "small"})
        data = prepare_comparison(cfg)
        ds = data.swot
        ssha, title = ds.ssha, str(ds.attrs["title_time"])
        lines, times = data.lines, data.times
        start, end = times[-1], times[0]
        eta, velocity, nh = data.eta, data.velocity, data.nh
        bathymetry = data.bathymetry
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
                    ssha,
                    lines,
                    times,
                    eta,
                    bathymetry,
                    cfg["plot"],
                    correction,
                    wave_speed=cfg["transects"]["speed"],
                ),
                name,
            )
        if cfg["output"].get("diagnostics", True):
            save(plot_overview(ds, ssha, title, cfg), "swot_overview.png")
            save(plot_nonhydrostatic_terms(nh), "nonhydrostatic_terms.png")
            if "temperature" in cfg["inputs"]:
                temperature = read_mooring(cfg["inputs"]["temperature"], start, end)
                save(
                    plot_nonhydrostatic_diagnostics(
                        nh,
                        velocity,
                        vertical_acceleration_terms(velocity, cfg["nonhydrostatic"]),
                        temperature,
                        cfg["plot"].get("nonhydrostatic_diagnostics", {}),
                    ),
                    f"acceleration_terms_{stamp}_highpass.png",
                )
            save(plot_transects(ssha, lines, cfg), "transects.png")
        if cfg.get("momentum", {}).get("enabled", False):
            momentum = momentum_height(velocity, cfg["momentum"])
            save(plot_momentum(eta, momentum), "momentum_height.png")
        if cfg.get("raw_velocity", {}).get("enabled", False):
            raw = read_mooring(cfg["inputs"]["raw_velocity"], start, end)
            diagnostics = raw_velocity_diagnostics(raw, cfg["raw_velocity"])
            save(plot_raw_velocity(diagnostics), "raw_velocity_diagnostics.png")
        if cfg["output"].get("show", False):
            plt.show()
        write_run_manifest(
            directory / f"comparison_{stamp}.json", cfg, ds, paths, Path(__file__)
        )
        return paths
