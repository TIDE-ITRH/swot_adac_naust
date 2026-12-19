"""Synthetic Figure 1/2 layout and steric-only panel-c checks."""

from itertools import pairwise
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr

from swot_moorings.config import load_combined_config
from swot_moorings.plotting.combined import make_figure


@pytest.mark.parametrize("name", ["figure1", "figure2"])
def test_combined_layout(name, tmp_path, monkeypatch):
    monkeypatch.setitem(plt.rcParams, "font.size", 12)
    cfg = load_combined_config(
        Path(__file__).resolve().parents[1] / f"config/{name}.toml"
    )
    cfg["plot"].update(coastlines=False)
    west, south, east, north = cfg["swot"]["area"]
    lon, lat = np.meshgrid(np.linspace(west, east, 12), np.linspace(south, north, 12))
    swot = xr.Dataset(
        {
            "ssha": (("y", "x"), np.sin(lon * 100) * 0.1),
            "sigma": (("y", "x"), 20 + 10 * np.cos(lat * 100)),
        },
        coords={"longitude": (("y", "x"), lon), "latitude": (("y", "x"), lat)},
        attrs={"observation_time": "2023-04-28T10:44:22Z"},
    )
    time = np.datetime64("2023-04-28T00:00") + np.arange(40) * np.timedelta64(20, "m")
    depth = np.linspace(-310, 0, 10)
    eta = xr.Dataset(
        {
            "eta_steric": ("time", 0.02 * np.sin(np.arange(40) / 4)),
            "eta_b": ("time", np.ones(40) * 100),
        },
        coords={"time": time},
    )
    velocity = xr.Dataset(
        {
            "w": (
                ("depth", "time"),
                np.broadcast_to(0.02 * np.cos(np.arange(40) / 4), (10, 40)),
            )
        },
        coords={"depth": depth, "time": time},
    )
    temperature = xr.Dataset(
        {
            "Temperature": (
                ("depth", "time"),
                np.broadcast_to(np.linspace(8, 30, 10)[:, None], (10, 40)),
            )
        },
        coords=velocity.coords,
    )
    bathy = xr.Dataset(
        {
            "X": ("nx", lon[0]),
            "Y": ("ny", lat[:, 0]),
            "topo": (("ny", "nx"), -np.linspace(100, 500, 144).reshape(12, 12)),
        }
    )
    original = eta.copy(deep=True)
    fig = make_figure(
        swot,
        {site: (eta, velocity, temperature) for site in cfg["sites"]},
        bathy,
        time[20],
        cfg,
    )
    try:
        fig.canvas.draw()
        panels = fig.axes[-4:]
        assert len(panels[0].lines) == 3
        for line, site in zip(panels[0].lines, cfg["plot"]["site_order"], strict=True):
            np.testing.assert_allclose(
                line.get_ydata(), eta.eta_steric + cfg["sites"][site]["offset"]
            )
        assert all(
            "eta_b" not in text.get_text()
            for text in panels[0].get_legend().get_texts()
        )
        assert 0 < panels[0].get_position().x0 - fig.axes[0].get_position().x1 < 0.03
        for upper, lower in pairwise(panels):
            assert 0 < upper.get_position().y0 - lower.get_position().y1 < 0.015
        for ax in [fig.axes[0], *panels]:
            for text in [ax.yaxis.label, *ax.get_yticklabels()]:
                bounds = text.get_window_extent()
                assert bounds.x0 > 0
                assert bounds.x1 < fig.bbox.x1
        xr.testing.assert_identical(eta, original)
        fig.savefig(tmp_path / f"{name}_layout.png", dpi=120)
    finally:
        plt.close(fig)
