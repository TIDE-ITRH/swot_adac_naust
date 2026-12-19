"""Demonstrate geometry and plotting with explicitly synthetic wave observations.

Run from the repository: uv run python examples/wave_alignment_synthetic.py
Writes only derived demonstration files under outputs/wave_alignment/.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from swot_moorings.collocation import align_wave_observations
from swot_moorings.plotting.alignment import plot_wave_alignment


def main() -> None:
    """Save a synthetic before/after comparison and the calculated geometry."""
    time = np.datetime64("2023-04-28T00:00:00", "ns") + np.arange(241) * np.timedelta64(
        10, "s"
    )
    depth = np.linspace(-245, -5, 25)
    phase = (np.arange(241) * 10 - 1200) / 150
    crest = 1 / np.cosh(phase) ** 2
    mode = np.sin(np.pi * (depth + 245) / 245)
    reference = xr.Dataset(
        {
            "u": (("depth", "time"), 0.3 * mode[:, None] * crest, {"units": "m/s"}),
            "w": (
                ("depth", "time"),
                0.05 * mode[:, None] * crest * np.tanh(phase),
                {"units": "m/s"},
            ),
            "displacement": ("time", -20 * crest, {"units": "m"}),
        },
        coords={"time": time, "depth": depth},
        attrs={"source": "Synthetic planar-wave demonstration; not observations"},
    )
    # The synthetic delay is imposed from geometry; it is never fitted to data.
    delay = -align_wave_observations(reference, "L245").attrs["time_shift_seconds"]
    station = reference.assign_coords(
        time=time + np.timedelta64(round(delay * 1e9), "ns")
    )
    aligned = align_wave_observations(station, "L245")
    figure = plot_wave_alignment(
        reference, station, aligned, fields=("u", "w", "displacement")
    )
    figure.suptitle(
        "SYNTHETIC demonstration — L245 shift −188.507714 s; not observational validation"
    )
    directory = Path("outputs/wave_alignment")
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / "synthetic_before_after.png", dpi=150)
    plt.close(figure)
    (directory / "geometry.json").write_text(json.dumps(aligned.attrs, indent=2) + "\n")
    print(json.dumps(aligned.attrs, indent=2))


if __name__ == "__main__":
    main()
