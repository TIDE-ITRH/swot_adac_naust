"""Contracts introduced by the module migration; all input data are synthetic."""

import importlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from swot_moorings.io.bathymetry import read_bathymetry
from swot_moorings.io.mooring import read_mooring
from swot_moorings.mooring import filter_combined_mooring, filter_comparison_mooring
from swot_moorings.provenance import write_run_manifest
from swot_moorings.time import observation_time, swot_observation_time


def test_numerical_imports_are_independent_of_plotting_and_gp(tmp_path):
    code = """
import importlib
import sys
for name in ('config', 'time', 'coordinates', 'filtering', 'interpolation',
             'swot', 'mooring', 'collocation', 'nonhydrostatic', 'spatial_filter',
             'io.swot', 'io.mooring', 'io.bathymetry', 'io.atmosphere',
             'steric', 'sealevel', 'tides', 'validation', 'output', 'comparison'):
    importlib.import_module('swot_moorings.' + name)
assert not any(name in sys.modules for name in ('matplotlib.pyplot', 'cartopy', 'gptide', 'panel', 'bokeh'))
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True)


def test_filter_policies_remain_distinct():
    values = np.sin(np.arange(400) / 5)
    ds = xr.Dataset({"eta": ("time", values), "eta_steric": ("time", values)})
    settings = {"period": 14400, "dt": 60, "order": 8}
    comparison = filter_comparison_mooring(ds, settings)
    combined = filter_combined_mooring(ds, settings)
    np.testing.assert_allclose(comparison.eta, comparison.eta_steric)
    xr.testing.assert_identical(combined.eta, ds.eta)
    assert not np.array_equal(comparison.eta.values, ds.eta.values)
    multi = ds.expand_dims(sensor=[0, 1])
    assert filter_comparison_mooring(multi, settings).eta.dims == ("sensor", "time")
    with pytest.raises(ValueError, match="one-dimensional"):
        filter_combined_mooring(multi, settings)


def test_distinct_observation_times_and_utc_override():
    times = np.array(["2023-04-28T00:00", "2023-04-28T00:01"], dtype="datetime64[s]")
    ds = xr.Dataset(
        coords={
            "time": ("row", times),
            "longitude": (("row", "col"), [[123, 123], [123, 123]]),
            "latitude": (("row", "col"), [[-14.44, -14.44], [-14.2, -14.2]]),
        }
    )
    settings = {
        "version": "L2_versionD",
        "area": [122, -14.4, 124, -14],
        "latitude_padding": 0.05,
        "time_column": 1,
        "time_index": [1],
    }
    assert swot_observation_time(ds, settings) == times[0]
    assert observation_time(ds, settings) == times[1]
    assert (
        observation_time(ds, dict(settings, time_utc="2023-04-28T08:00+08:00"))
        == times[0]
    )


def test_mooring_reader_materializes_and_preserves_source(tmp_path):
    time = np.datetime64("2023-04-28") + np.arange(4) * np.timedelta64(60, "s")
    original = xr.Dataset(
        {"eta_b": ("time", [1.0, 2.0, 3.0, 4.0])},
        coords={"time": time},
        attrs={"history": "original"},
    )
    path = tmp_path / "mooring.nc"
    original.to_netcdf(path)
    before = path.read_bytes()
    result = read_mooring(path, time[1], time[2])
    assert isinstance(result, xr.Dataset)
    assert result.eta_b.values.tolist() == [2, 3]
    assert result.attrs["history"].startswith("original")
    assert result.attrs["source_file"] == str(path)
    assert path.read_bytes() == before
    path.unlink()
    assert result.eta_b.sum().item() == 5


def test_bathymetry_reader_preserves_sign_and_order(tmp_path):
    ds = xr.Dataset(
        {
            "X": ("nx", [122.0, 123.0, 124.0]),
            "Y": ("ny", [-15.0, -14.0]),
            "topo": (("ny", "nx"), -np.arange(6).reshape(2, 3)),
        }
    )
    path = tmp_path / "bathymetry.nc"
    ds.to_netcdf(path)
    result = read_bathymetry(path, [123, 124], [-15, -14])
    np.testing.assert_array_equal(result.topo, ds.topo[:, 1:])
    np.testing.assert_array_equal(result.nx, [123, 124])
    path.unlink()
    assert result.topo.values[0, 0] == -1


def test_manifest_records_effective_settings_without_mutation(tmp_path):
    workflow = importlib.import_module("swot_moorings.workflows.compare_swot_mooring")
    assert workflow.__file__ is not None
    cfg = {
        "inputs": {"swot": tmp_path / "unread_large_file.nc"},
        "spatial_filter": {"enabled": True, "seed": 42},
    }
    ds = xr.Dataset(
        attrs={"source_file": "resolved.nc", "observation_time": "2023-04-28"}
    )
    original = ds.copy(deep=True)
    path = write_run_manifest(
        tmp_path / "run.json", cfg, ds, [], Path(workflow.__file__)
    )
    record = json.loads(path.read_text())
    assert record["gp_seed"] == 42
    assert record["effective_configuration"]["inputs"]["swot"].endswith(
        "unread_large_file.nc"
    )
    assert record["swot_provenance"]["source_file"] == "resolved.nc"
    assert "workflows/compare_swot_mooring.py" in record["source_sha256"]
    assert record["dependencies"]["numpy"] == np.__version__
    xr.testing.assert_identical(ds, original)
    assert isinstance(cfg["inputs"]["swot"], Path)
