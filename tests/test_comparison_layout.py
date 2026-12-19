"""Synthetic checks for the Figure 3/4 panel split and unchanged plot values."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from sfoda.utils.myproj import MyProj

from swot_moorings.config import load_comparison_config
from swot_moorings.filtering import swot_like_eta
from swot_moorings.plotting.comparison import plot_comparison


@pytest.mark.parametrize("fixed_limits", [False, True])
@pytest.mark.parametrize("figure", ["figure3", "figure4"])
@pytest.mark.parametrize("with_nh", [False, True])
def test_comparison_panels(figure, with_nh, fixed_limits, tmp_path, monkeypatch):
    monkeypatch.setitem(plt.rcParams, "font.size", 12)
    monkeypatch.setitem(plt.rcParams, "axes.labelsize", "small")
    cfg = load_comparison_config(
        Path(__file__).resolve().parents[1] / f"config/{figure}.toml"
    )
    settings = cfg["plot"]
    if not fixed_limits:
        settings.pop("panel_b_ylim")
        settings.pop("panel_c_ylim")
    lon = np.linspace(*settings["xlims"], 12)
    lat = np.linspace(*settings["ylims"], 10)
    xx, yy = np.meshgrid(lon, lat)
    values = np.sin(np.linspace(0, 2 * np.pi, 12)) * 0.1
    ssha = xr.DataArray(
        np.tile(values, (10, 1)),
        dims=("y", "x"),
        coords={"longitude": (("y", "x"), xx), "latitude": (("y", "x"), yy)},
    )
    bathy = xr.Dataset(
        {
            "X": ("nx", lon),
            "Y": ("ny", lat),
            "topo": (("ny", "nx"), -np.linspace(100, 500, 120).reshape(10, 12)),
        }
    )
    time = np.datetime64("2023-04-28T01:00") + np.arange(12) * np.timedelta64(60, "s")
    eta = xr.Dataset(
        {"eta_b": ("time", values), "eta_steric": ("time", values / 3)},
        coords={"time": time},
    )
    nh = (
        xr.Dataset({"eta_nh": ("time", values / 5)}, coords={"time": time})
        if with_nh
        else None
    )
    x, y = MyProj("merc")(lon, np.full(12, lat.mean()))
    lines = [(values, x, y, np.arange(12) * 60)]
    original = eta.copy(deep=True)
    fig = plot_comparison(
        ssha,
        lines,
        time[::-1],
        eta,
        bathy,
        settings,
        nh,
        wave_speed=cfg["transects"]["speed"],
    )
    try:
        fig.canvas.draw()
        map_ax, total_ax, terms_ax = fig.axes[:3]
        for panel in (map_ax, total_ax, terms_ax):
            # Labels and tick text must fit even with ordinary savefig cropping.
            for text in [panel.yaxis.label, *panel.get_yticklabels()]:
                bounds = text.get_window_extent()
                assert bounds.x0 > fig.bbox.x0 + 5
                assert bounds.x1 < fig.bbox.x1 - 5
        if fixed_limits:
            assert total_ax.get_ylim() == tuple(settings["panel_b_ylim"])
            assert terms_ax.get_ylim() == tuple(settings["panel_c_ylim"])
        else:
            assert total_ax.get_autoscaley_on()
            assert terms_ax.get_autoscaley_on()
        assert len(total_ax.lines) == 3
        assert len(terms_ax.lines) == 3
        hydro = eta.eta_b - eta.eta_steric
        total = hydro if nh is None else hydro + nh.eta_nh
        np.testing.assert_allclose(total_ax.lines[1].get_ydata(), total)
        np.testing.assert_allclose(
            total_ax.lines[2].get_ydata(),
            swot_like_eta(total, cfg["transects"]["speed"]),
            equal_nan=True,
        )
        assert "SWOT-like" in total_ax.get_legend().get_texts()[-1].get_text()
        for line, expected in zip(
            terms_ax.lines,
            (
                (total - hydro) + settings["hydrostatic_offset"],
                eta.eta_b + settings["bottom_pressure_offset"],
                -eta.eta_steric + settings["steric_offset"],
            ),
            strict=True,
        ):
            np.testing.assert_allclose(line.get_ydata(), expected)
        assert total_ax.get_xlim() == terms_ax.get_xlim()
        assert map_ax.get_position().y0 == pytest.approx(terms_ax.get_position().y0)
        assert map_ax.get_position().y1 == pytest.approx(total_ax.get_position().y1)
        assert total_ax.get_position().y0 - terms_ax.get_position().y1 < 0.04
        assert [ax.texts[-1].get_text() for ax in (map_ax, total_ax, terms_ax)] == [
            "(a)",
            "(b)",
            "(c)",
        ]
        xr.testing.assert_identical(eta, original)
        fig.savefig(tmp_path / f"{figure}_{with_nh}_layout.png", dpi=150)
    finally:
        plt.close(fig)
