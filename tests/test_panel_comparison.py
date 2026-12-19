"""Scientific parity and interaction contracts using only synthetic data."""

import json
from copy import deepcopy
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from sfoda.utils.myproj import MyProj

pn = pytest.importorskip("panel")
from bokeh.core.validation import check_integrity
from bokeh.document import Document
from bokeh.models import ColumnDataSource, HoverTool, LinearColorMapper

from swot_moorings.collocation import transect_times
from swot_moorings.comparison import ComparisonData
from swot_moorings.plotting.comparison import plot_comparison
from swot_moorings.plotting.panel_comparison import (
    _cell_source,
    _mooring_source,
    _transect_sources,
    build_comparison_viewer,
)


@pytest.fixture
def comparison():
    lon, lat = np.meshgrid(np.linspace(122.8, 123.2, 5), np.linspace(-14.4, -14, 4))
    lon = lon + 0.01 * (lat + 14.2) ** 2
    lat = lat + 0.02 * (lon - 123) ** 2
    height = np.linspace(-0.2, 0.2, 20).reshape(4, 5)
    height[1, 2] = np.nan
    observed = np.datetime64("2023-04-28T00:00:00.123456789", "ns")
    swot = xr.Dataset(
        {"ssha": (("row", "col"), height)},
        coords={
            "longitude": (("row", "col"), lon),
            "latitude": (("row", "col"), lat),
            "time": ("row", observed + np.arange(4) * np.timedelta64(1, "s")),
        },
        attrs={
            "product": "synthetic",
            "observation_time": str(observed),
            "history": "test provenance",
        },
    )
    projection = MyProj("merc")
    lines = []
    for i in range(2):
        x, y = projection(lon[i], lat[i])
        distance = np.arange(5) * 60.5
        values = np.linspace(-0.1, 0.1, 5) + i * 0.05
        if i == 0:
            values[2] = np.nan
        lines.append((values, x, y, distance))
    times = transect_times(distance, observed, 1.1)
    time = observed + np.arange(9) * np.timedelta64(25, "s")
    eta = xr.Dataset(
        {
            "eta_b": ("time", np.linspace(0.03, 0.1, 9)),
            "eta_steric": ("time", np.linspace(0.02, 0.05, 9)),
        },
        coords={"time": time},
        attrs={"history": "filtered"},
    )
    nh = xr.Dataset(
        {"eta_nh": ("time", [0.02, 0.01, 0.04])}, coords={"time": time[[1, 4, 7]]}
    )
    bathy = xr.Dataset(
        {
            "X": ("nx", np.linspace(122.7, 123.3, 7)),
            "Y": ("ny", np.linspace(-14.5, -13.9, 7)),
            "topo": (("ny", "nx"), -np.linspace(100, 500, 49).reshape(7, 7)),
        }
    )
    settings = {
        "xlims": [122.8, 123.2],
        "ylims": [-14.4, -14],
        "ssha_limits": [-0.25, 0.25],
        "bathy_contours": [200, 300, 400],
        "sites": {"Test": [123.0, -14.2]},
        "nonhydro_offset": 0.1,
        "nonhydro_increment": 0.02,
    }
    data = ComparisonData(
        swot,
        lines,
        times,
        eta,
        xr.Dataset(),
        nh,
        bathy,
        {"transects": {"speed": 1.1}, "plot": deepcopy(settings)},
    )
    return data, settings


@pytest.mark.parametrize(
    "offsets",
    [
        {},
        {
            "hydrostatic_offset": 0.1,
            "bottom_pressure_offset": -0.2,
            "steric_offset": 0.3,
        },
    ],
)
def test_source_values_match_matplotlib_and_preserve_inputs(comparison, offsets):
    data, settings = comparison
    settings.update(offsets)
    original = deepcopy(data)
    original_settings = deepcopy(settings)
    static = plot_comparison(
        data.swot.ssha,
        data.lines,
        data.times,
        data.eta,
        data.bathymetry,
        settings,
        data.nh,
    )
    try:
        axis = static.axes[1]
        sources = _transect_sources(data, settings)
        for i, source in enumerate(sources):
            np.testing.assert_allclose(
                source.data["displayed_ssha"],
                np.asarray(axis.lines[i].get_ydata()),
                equal_nan=True,
            )
            np.testing.assert_array_equal(
                source.data["time"], axis.lines[i].get_xdata()
            )
            np.testing.assert_allclose(
                source.data["ssha"], data.lines[i][0], equal_nan=True
            )
            np.testing.assert_array_equal(source.data["distance"], data.lines[i][3])
            np.testing.assert_array_equal(
                source.data["mapping_distance"], data.lines[-1][3][::-1]
            )
            np.testing.assert_array_equal(source.data["sample_id"], np.arange(5))
        mooring = _mooring_source(data, settings)
        for i, name in enumerate(
            ("total", "hydro", "bottom", "negative_steric"), start=2
        ):
            np.testing.assert_allclose(
                mooring.data[f"displayed_{name}"],
                np.asarray(
                    (
                        axis.lines[2] if i == 2 else static.axes[2].lines[i - 3]
                    ).get_ydata()
                ),
                equal_nan=True,
            )
        assert np.isnan(np.asarray(mooring.data["total"])[[0, -1]]).all()
        assert np.isfinite(mooring.data["hydro"]).all()
        build_comparison_viewer(data, settings)
        for name in ("swot", "eta", "velocity", "nh", "bathymetry"):
            xr.testing.assert_identical(getattr(data, name), getattr(original, name))
        for actual, expected in zip(data.lines, original.lines, strict=True):
            for a, b in zip(actual, expected, strict=True):
                np.testing.assert_array_equal(a, b)
        assert settings == original_settings
    finally:
        plt.close(static)


def test_curved_cell_geometry_matches_static_mesh_and_observation_times(comparison):
    data, settings = comparison
    fig, ax = plt.subplots()
    try:
        mesh = data.swot.ssha.plot.pcolormesh(x="longitude", y="latitude", ax=ax)
        corners = mesh.get_coordinates()
        source = _cell_source(data.swot, settings)
        for k, (i, j) in enumerate(
            zip(source.data["grid_i"], source.data["grid_j"], strict=True)
        ):
            expected = corners[[i, i, i + 1, i + 1], [j, j + 1, j + 1, j]]
            np.testing.assert_allclose(
                source.data["xs"][k], expected[:, 0], rtol=0, atol=1e-13
            )
            np.testing.assert_allclose(
                source.data["ys"][k], expected[:, 1], rtol=0, atol=1e-13
            )
            assert str(source.data["observation_time"][k]).endswith("123456789Z")
        assert "missing" in source.data["height_text"]
        assert source.tags[0]["invalid_geometry_cells"] == 0
        # Cropping retains any intersecting cell, even with its center outside.
        cropped = _cell_source(data.swot, dict(settings, xlims=[122.94, 122.96]))
        assert len(cropped.data["xs"]) > 0
        assert np.any(np.asarray(cropped.data["longitude"]) < 122.94)
        broken = data.swot.copy(deep=True)
        broken.longitude.values[0, 0] = np.nan
        invalid = _cell_source(broken, settings)
        assert invalid.tags[0]["invalid_geometry_cells"] > 0
        assert np.isfinite(invalid.data["xs"]).all()
    finally:
        plt.close(fig)


def test_viewer_models_interactions_and_independent_instances(comparison):
    data, settings = comparison
    viewer: Any = build_comparison_viewer(data, settings)
    plots = viewer[1].object
    map_plot, time_plot = plots.children
    selector = viewer[0][0]
    mode = viewer[0][1][1]
    map_hover = plots.select_one({"name": "map_transect_hover"})
    time_hover = plots.select_one({"name": "time_transect_hover"})
    assert len(time_hover.renderers) == 2
    assert map_hover.renderers == []
    selector.value = 1
    assert mode.value == "Transects"
    assert len(time_hover.renderers) == len(map_hover.renderers) == 1
    assert plots.select_one({"name": "cell_hover"}).renderers == []
    assert time_hover.renderers[0].data_source is map_hover.renderers[0].data_source
    time_hover.renderers[0].data_source.selected.indices = [2]
    assert map_hover.renderers[0].data_source.selected.indices == [2]
    selector.value = -1
    assert len(time_hover.renderers) == 2
    mode.value = "Sites"
    assert len(plots.select_one({"name": "site_hover"}).renderers) == 1
    assert map_hover.renderers == []
    for hover in plots.select({"type": HoverTool}):
        assert isinstance(hover.renderers, list)
        if "@time" in hover.formatters:
            assert hover.formatters["@time"] == "datetime"
    assert time_plot.legend[0].click_policy == "hide"
    assert time_plot.x_range.start == data.times[-1]
    assert time_plot.x_range.end == data.times[0]
    assert map_plot.x_range is not time_plot.x_range
    mapper = plots.select_one({"type": LinearColorMapper})
    assert (mapper.low, mapper.high) == tuple(settings["ssha_limits"])
    assert mapper.palette[0] == "#053061" and mapper.palette[-1] == "#67001f"
    # Same positive-depth levels and contour paths as the static basemap.
    contour = plots.select_one({"name": "bathymetry"})
    assert len(contour.data_source.data["xs"]) == 3
    second: Any = build_comparison_viewer(data, settings)
    sources = list(plots.select({"type": ColumnDataSource}))
    assert not set(sources) & set(second[1].object.select({"type": ColumnDataSource}))
    assert second[0][0].value == -1
    doc = Document()
    root = viewer.get_root(doc)
    doc.add_root(root)
    assert not check_integrity(list(root.references())).error
    serialized = doc.to_json(deferred=False)
    assert "swot_cells" in json.dumps(serialized)
    assert "test provenance" in json.dumps(serialized)


def test_viewer_rejects_unsupported_dimensions(comparison):
    data, settings = comparison
    with pytest.raises(ValueError, match="increasing"):
        build_comparison_viewer(data, dict(settings, xlims=[123, 122]))
    with pytest.raises(ValueError, match="two-dimensional"):
        _cell_source(data.swot.isel(row=0), settings)
