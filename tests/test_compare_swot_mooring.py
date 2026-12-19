"""Synthetic regression tests; no archived observations are used."""

import json
from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from scipy import signal

from swot_moorings.collocation import (
    STATION_COORDINATES,
    align_bottom_sensor,
    calculate_propagation_delay,
    transect_times,
)
from swot_moorings.comparison import prepare_comparison
from swot_moorings.config import load_comparison_config
from swot_moorings.coordinates import compute_cumulative_distance_np, gen_line_coords
from swot_moorings.io.swot import read_comparison_swot
from swot_moorings.mooring import (
    filter_comparison_mooring,
    raw_velocity_diagnostics,
    smooth_uvw,
)
from swot_moorings.nonhydrostatic import momentum_height, nonhydrostatic_height
from swot_moorings.swot import corrected_ssha
from swot_moorings.time import observation_time
from swot_moorings.workflows.compare_swot_mooring import run  # pyright: ignore[reportMissingModuleSource]

ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_comparison_config(ROOT / "config/figure3.toml")


def test_correction_signs_and_input_immutability():
    lon, lat = np.meshgrid([122.0, 123.0, 124.0], [-15.0, -14.0, -13.0])
    dims = ("row", "col")
    ds = xr.Dataset(
        {
            "ssh_karin_2": (dims, np.full((3, 3), 30.0)),
            "mean_sea_surface_cnescls": (dims, np.full((3, 3), 10.0)),
        },
        coords={"longitude": (dims, lon), "latitude": (dims, lat)},
    )
    expert = xr.Dataset(coords=ds.coords)
    for i, name in enumerate(
        [
            "height_cor_xover",
            "ocean_tide_fes",
            "solid_earth_tide",
            "internal_tide_hret",
            "pole_tide",
            "dac",
        ],
        1,
    ):
        expert[name] = (dims, np.full((3, 3), float(i)))
    original = expert.copy(deep=True)
    np.testing.assert_allclose(
        corrected_ssha(ds, expert), 30 - 10 + 1 - 2 - 3 - 4 - 5 - 6
    )
    xr.testing.assert_identical(expert, original)


def test_filter_matches_notebook_and_does_not_mutate():
    t = np.arange(400) * 60
    tide = np.sin(t / 10000)
    steric = 0.1 * np.sin(t / 300)
    bottom = tide + 0.2 * np.cos(t / 300)
    bottom[20] = np.nan
    ds = xr.Dataset(
        {
            "eta_steric": ("time", steric),
            "eta_b": ("time", bottom),
            "eta_tide_fes": (("lon", "time"), tide[None, :]),
        }
    )
    original = ds.copy(deep=True)
    result = filter_comparison_mooring(ds, config()["filter"])
    sos = signal.butter(8, 2 * 60 / 14400, "high", output="sos")
    np.testing.assert_allclose(
        result.eta_b, signal.sosfiltfilt(sos, np.nan_to_num(bottom) - tide)
    )
    np.testing.assert_allclose(result.eta_steric, signal.sosfiltfilt(sos, steric))
    xr.testing.assert_identical(ds, original)


@pytest.mark.parametrize("bearing", [45.0, 135.0])
def test_bottom_sensor_alignment_sign_and_interpolation(bearing):
    seconds = np.arange(20) * 60.0
    time = np.datetime64("2023-04-28T00:00") + seconds.astype("timedelta64[s]")
    ds = xr.Dataset(
        {"eta_b": ("time", seconds), "eta_steric": ("time", seconds * 2)},
        coords={"time": time},
    )
    original = ds.copy(deep=True)
    shifted = align_bottom_sensor(ds, "S245", 1.1, bearing)
    delay = calculate_propagation_delay(
        STATION_COORDINATES["S245"], STATION_COORDINATES["L245"], 1.1, bearing
    )
    expected = seconds + delay
    expected[(expected < seconds[0]) | (expected > seconds[-1])] = np.nan
    np.testing.assert_allclose(shifted.eta_b, expected, atol=1e-8)
    assert shifted.eta_b.attrs["time_shift_seconds"] == pytest.approx(-delay)
    if bearing == 45.0:
        # Advancing an increasing signal makes its value at the original time larger.
        assert shifted.eta_b.values[0] > ds.eta_b.values[0]
    xr.testing.assert_identical(shifted.eta_steric, ds.eta_steric)
    xr.testing.assert_identical(ds, original)
    for site in ["W310", "N280"]:
        xr.testing.assert_identical(align_bottom_sensor(ds, site, 1.1, bearing), ds)
    xr.testing.assert_identical(
        align_bottom_sensor(ds, "S245", 1.1, bearing, enabled=False), ds
    )


def test_geometry_and_time_conventions():
    x, y = gen_line_coords(3.0, 0.0, 0.0, 4.0, 1.0)
    np.testing.assert_allclose(x, [0, 1, 2])
    np.testing.assert_allclose(y, [4, 8 / 3, 4 / 3])
    distance = compute_cumulative_distance_np(np.column_stack((x, y)))
    np.testing.assert_allclose(distance, [0, 5 / 3, 10 / 3])
    time = np.datetime64("2023-04-28T00:00:00")
    np.testing.assert_array_equal(
        transect_times(distance, time, 1.1),
        time + np.array([3, 1, 0], dtype="timedelta64[s]"),
    )
    with pytest.raises(ValueError, match="nonvertical"):
        gen_line_coords(0, 0, 0, 10, 1)


def velocity_dataset():
    times = np.datetime64("2023-04-28T00:00:00") + np.arange(400) * np.timedelta64(
        60, "s"
    )
    depth = np.array([-30.0, -20.0, -10.0, -2.0])
    t = np.arange(400) * 60.0
    return xr.Dataset(
        {
            "u": (
                ("prof_z_nom", "time"),
                np.broadcast_to(0.2 * np.sin(t / 300), (4, 400)).copy(),
            ),
            "v": (("prof_z_nom", "time"), np.zeros((4, 400))),
            "w": (("prof_z_nom", "time"), np.broadcast_to(t * 1e-6, (4, 400)).copy()),
        },
        coords={"prof_z_nom": depth, "time": times},
    )


def test_smoothing_immutability_and_analytic_vertical_acceleration():
    ds = velocity_dataset()
    ds.w.values[0, 0] = np.nan
    original = ds.copy(deep=True)
    smoothed = smooth_uvw(ds, nsmooth=3)
    expected = signal.convolve2d(
        np.nan_to_num(ds.w.values), np.ones((3, 1)) / 3, mode="same"
    )
    np.testing.assert_allclose(smoothed, expected)
    xr.testing.assert_identical(ds, original)
    ds = velocity_dataset()
    ds["u"][:] = 0
    nh = nonhydrostatic_height(ds, config()["nonhydrostatic"])
    np.testing.assert_allclose(nh.eta_nh_1, -20e-6 / 9.81, atol=1e-15)
    np.testing.assert_allclose(nh.eta_nh_2, 0, atol=1e-15)
    np.testing.assert_allclose(nh.eta_nh_3, 0, atol=1e-15)


def test_config_paths_and_invalid_inputs(tmp_path):
    cfg = config()
    assert cfg["output"]["directory"] == ROOT / "FIGURES/revision1"
    source = (ROOT / "config/figure3.toml").read_text()
    path = tmp_path / "bad.toml"
    path.write_text(
        source.replace(f"speed = {cfg['alignment']['speed']}", "speed = -1.0")
    )
    with pytest.raises(ValueError, match="speed"):
        load_comparison_config(path)
    ds = xr.Dataset(coords={"time": ("time", [np.datetime64("2023-01-01")])})
    with pytest.raises(ValueError, match="dimensions"):
        observation_time(ds, {"time_index": [100, 100]})


@pytest.mark.parametrize("version", ["L2", "L2_versionD", "L3"])
def test_synthetic_end_to_end(tmp_path, version):
    cfg = config()
    cfg["swot"].update(
        version=version, area=[122.8, -14.4, 123.2, -14.0], time_index=[2, 2]
    )
    cfg["transects"].update(
        origin_distance=1000.0, origin_dx=300.0, distance=2000.0, dx=200.0, speed=1.1
    )
    cfg["nonhydrostatic"]["nsmooth"] = 3
    cfg["momentum"]["enabled"] = True
    cfg["output"].update(directory=tmp_path / "figures", dpi=25, diagnostics=True)
    velocity = velocity_dataset()
    temperature = xr.Dataset(
        {
            "Temperature": (
                ("z_nom", "time"),
                np.broadcast_to(
                    np.array([10.0, 16.0, 22.0, 28.0])[:, None], (4, 400)
                ).copy(),
            )
        },
        coords={"z_nom": velocity.prof_z_nom.values, "time": velocity.time},
    )
    lon, lat = np.meshgrid(
        np.linspace(122.81, 123.19, 12), np.linspace(-14.39, -14.01, 12)
    )
    dims = ("row", "col")
    ssha = 0.02 * np.sin(lon * 100)
    swot = xr.Dataset(
        {
            "ssh_karin_2": (dims, ssha + 10),
            "mean_sea_surface_cnescls": (dims, np.full(lon.shape, 10.0)),
            "sig0_karin_2": (dims, np.full(lon.shape, 40.0)),
            "ssha_unfiltered": (dims, ssha),
            "sigma0": (dims, np.full(lon.shape, 40.0)),
            "time": (dims, np.full(lon.shape, velocity.time.values[100])),
        },
        coords={"longitude": (dims, lon), "latitude": (dims, lat)},
    )
    if version == "L2_versionD":
        cfg["swot"]["time_index"] = [2]
        swot["time"] = ("row", np.full(12, velocity.time.values[100]))
        swot["ssha_karin_2"] = (dims, ssha - 0.1)
        swot["height_cor_xover"] = (dims, np.full(lon.shape, 0.1))
    expert = xr.Dataset(
        coords=swot.coords, attrs={"time_coverage_start": "2023-04-28T01:39:00Z"}
    )
    for name in [
        "height_cor_xover",
        "ocean_tide_fes",
        "solid_earth_tide",
        "internal_tide_hret",
        "pole_tide",
        "dac",
    ]:
        expert[name] = (dims, np.zeros(lon.shape))
    eta = xr.Dataset(
        {
            "eta_steric": ("time", np.sin(np.arange(400) / 5) * 0.01),
            "eta_b": ("time", np.cos(np.arange(400) / 5) * 0.01),
            "eta_tide_fes": (("lon", "time"), np.zeros((1, 400))),
        },
        coords={"time": velocity.time},
    )
    bathy = xr.Dataset(
        {
            "topo": (("ny", "nx"), -np.linspace(100, 500, 144).reshape(12, 12)),
            "X": ("nx", lon[0]),
            "Y": ("ny", lat[:, 0]),
        }
    )
    for name, dataset in [
        ("swot", swot),
        ("expert", expert),
        ("mooring", eta),
        ("velocity", velocity),
        ("temperature", temperature),
        ("bathymetry", bathy),
    ]:
        path = tmp_path / f"{name}.nc"
        dataset.to_netcdf(
            path, group="left" if name == "swot" and version != "L3" else None
        )
        cfg["inputs"][name] = path
    if version == "L2_versionD":
        del cfg["inputs"]["expert"]
        granule = tmp_path / "SWOT_504_021_date.nc"
        cfg["inputs"]["swot"].rename(granule)
        cfg["inputs"]["swot"] = tmp_path / "SWOT_{cycle}_{satpass}_*.nc"
        loaded = read_comparison_swot(cfg)
        corrected = loaded.ssha
        assert loaded.time.dims == ("row",)
        np.testing.assert_allclose(corrected, ssha, atol=1e-15)
        assert "ssha_karin_2 + height_cor_xover" in corrected.attrs["history"]
        assert corrected.attrs["source_file"] == str(granule)
        with xr.open_dataset(granule, group="left") as original:
            xr.testing.assert_identical(original, swot)
    loaded = read_comparison_swot(cfg)
    assert isinstance(loaded, xr.Dataset)
    assert {"ssha", "sigma"}.issubset(loaded.data_vars)
    assert "time" in loaded.coords
    assert loaded.attrs["product"] == version
    assert np.datetime64(loaded.attrs["observation_time"]) == velocity.time.values[100]
    if version == "L2":
        assert loaded.attrs["title_time"] == "2023-04-28T01:39:00Z"
        assert loaded.attrs["expert_source_file"] == str(cfg["inputs"]["expert"])
    original_cfg = deepcopy(cfg)
    prepared = prepare_comparison(cfg)
    assert cfg == original_cfg
    assert prepared.configuration == cfg
    assert prepared.configuration is not cfg
    assert not cfg["output"]["directory"].exists()
    xr.testing.assert_identical(prepared.swot, loaded)
    expected_eta = align_bottom_sensor(
        filter_comparison_mooring(eta, cfg["filter"]),
        cfg.get("mooring", {}).get("name", ""),
        **cfg["alignment"],
    ).sel(time=slice(prepared.times[-1], prepared.times[0]))
    np.testing.assert_allclose(prepared.eta.eta_b, expected_eta.eta_b, equal_nan=True)
    np.testing.assert_allclose(
        prepared.eta.eta_steric, expected_eta.eta_steric, equal_nan=True
    )
    np.testing.assert_array_equal(
        prepared.times,
        transect_times(
            prepared.lines[-1][3],
            observation_time(loaded, cfg["swot"]),
            cfg["transects"]["speed"],
        ),
    )
    font_size = plt.rcParams["font.size"]
    if version == "L3":
        # Legacy configurations without temperature keep their original diagnostics.
        del cfg["inputs"]["temperature"]
    paths = run(cfg)
    assert plt.rcParams["font.size"] == font_size
    manifests = list(cfg["output"]["directory"].glob("*.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    expected_count = 6 if version == "L3" else 7
    assert len(manifest["outputs"]) == expected_count
    assert manifest["swot_provenance"]["product"] == version
    assert manifest["configuration_source"]["toml"]
    assert len(paths) == expected_count
    assert any(path.name.startswith("acceleration_terms_") for path in paths) == (
        version != "L3"
    )
    assert all(path.stat().st_size > 100 for path in paths)
    if version == "L2_versionD":
        cfg["output"]["diagnostics"] = False
        cfg["momentum"]["enabled"] = False
        cfg["inputs"]["temperature"] = tmp_path / "missing_temperature.nc"
        assert len(run(cfg)) == 2  # Disabled diagnostics do not open temperature.


def test_momentum_constant_acceleration():
    ds = velocity_dataset()
    seconds = np.arange(400) * 60.0
    ds["u"][:] = seconds * 1e-6
    ds["w"][:] = 0
    settings = {
        "speed": 0.85,
        "rotation": 0.0,
        "depth": -12.0,
        "dz": 2.0,
        "gravity": 9.81,
    }
    result = momentum_height(ds, settings)
    expected = 0.85 / 9.81 * np.cumsum(np.full(400, 1e-6) * 60)
    np.testing.assert_allclose(result.eta_1, expected)
    np.testing.assert_allclose(result.eta_m, result.eta_2)


def test_raw_velocity_diagnostics():
    t = np.arange(800) * 3.0
    acceleration = np.stack([np.sin(t / 60), np.cos(t / 60)])
    ds = xr.Dataset(
        {
            "accel": (("dirIMU", "time"), acceleration),
            "vel": (("dir", "range", "time"), acceleration[:, None, :]),
        },
        coords={"dirIMU": ["E", "N"], "dir": ["E", "N"], "range": [230.0], "time": t},
    )
    result = raw_velocity_diagnostics(ds, config()["raw_velocity"])
    sos = signal.butter(8, [6 / 1800, 6 / 150], "band", output="sos")
    expected = signal.sosfiltfilt(sos, acceleration[0])
    np.testing.assert_allclose(result.accel_x, expected)
    np.testing.assert_allclose(result.integrated_accel_x, np.cumsum(expected * 3))


def test_cli_help_and_missing_config(tmp_path):
    import subprocess
    import sys

    script = ROOT / "scripts/compare_swot_mooring_ssh_grl.py"
    help_result = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert help_result.returncode == 0
    assert "TOML configuration file" in help_result.stdout
    missing = subprocess.run(
        [sys.executable, str(script), "/nonexistent/config.toml"],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert missing.returncode == 2
    assert "error:" in missing.stderr
    assert "Traceback" not in missing.stderr
