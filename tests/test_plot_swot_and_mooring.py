"""Offline, synthetic regression tests for the combined SWOT/mooring figure."""

import json
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.text import Annotation
from scipy import signal

from swot_moorings.config import load_combined_config
from swot_moorings.coordinates import geographic_mask, subset_combined
from swot_moorings.io.swot import read_combined_swot, resolve_swot_file
from swot_moorings.mooring import filter_combined_mooring, smooth_w
from swot_moorings.plotting.mooring import annotate_mooring_times
from swot_moorings.spatial_filter import (
    isokernel_2d_gptide,
    kernel_2d_gptide,
    spatial_highpass,
)
from swot_moorings.time import swot_observation_time, time_window, utc_time
from swot_moorings.workflows.plot_swot_and_mooring import run  # pyright: ignore[reportMissingModuleSource]

ROOT = Path(__file__).resolve().parents[1]


def config():
    return load_combined_config(ROOT / "config/figure1.toml")


def test_resolve_swot_file(tmp_path):
    pattern = tmp_path / "SWOT_L2_LR_SSH_Unsmoothed_{cycle}_{satpass}_*.nc"
    settings = {"cycle": 504, "satpass": "21"}
    with pytest.raises(FileNotFoundError, match="No SWOT file"):
        resolve_swot_file(pattern, settings)
    expected = tmp_path / "SWOT_L2_LR_SSH_Unsmoothed_504_021_date_PGD0_01.nc"
    expected.touch()
    (tmp_path / "SWOT_L2_LR_SSH_Unsmoothed_505_021_date_PGD0_01.nc").touch()
    (tmp_path / "SWOT_L2_LR_SSH_Unsmoothed_504_022_date_PGD0_01.nc").touch()
    assert resolve_swot_file(pattern, settings) == expected
    assert resolve_swot_file(expected, settings) == expected
    assert resolve_swot_file(expected, {}) == expected
    (tmp_path / "SWOT_L2_LR_SSH_Unsmoothed_504_021_other_PGD0_01.nc").touch()
    with pytest.raises(ValueError, match="Multiple SWOT files"):
        resolve_swot_file(pattern, settings)


def write_swot(tmp_path, version):
    cfg = config()
    cfg["swot"].update(version=version, time_index=[0, 0])
    shape = (12, 12)
    lon, lat = np.meshgrid(
        np.linspace(122.51, 123.19, 12), np.linspace(-14.39, -13.61, 12)
    )
    dims = ("row", "col")
    t0 = np.datetime64("2023-05-20T01:40:00")
    time_values = t0 + np.arange(12) * np.timedelta64(1, "s")
    time = (
        ("row", time_values)
        if version == "L2_versionD"
        else (dims, np.broadcast_to(time_values[:, None], shape))
    )
    ds = xr.Dataset(
        {
            "ssha_karin_2": (dims, np.full(shape, 30.0)),
            "ssha_unfiltered": (dims, np.full(shape, 9.0)),
            "mean_sea_surface_cnescls": (dims, np.full(shape, 10.0)),
            "height_cor_xover": (dims, np.ones(shape)),
            "sig0_karin_2": (dims, np.full(shape, 15.0)),
            "sigma0": (dims, np.full(shape, 12.0)),
            "time": time,
        },
        coords={"longitude": (dims, lon), "latitude": (dims, lat)},
        attrs={"source": "synthetic"},
    )
    path = tmp_path / "swot.nc"
    ds.to_netcdf(path, group="left" if version != "L3" else None)
    cfg["inputs"]["swot"] = path
    expert = xr.Dataset(coords=ds.coords)
    for i, name in enumerate(
        [
            "height_cor_xover",
            "solid_earth_tide",
            "ocean_tide_fes",
            "internal_tide_hret",
            "pole_tide",
            "dac",
        ],
        1,
    ):
        expert[name] = (dims, np.full(shape, float(i)))
    expert_path = tmp_path / "expert.nc"
    expert.to_netcdf(expert_path)
    cfg["inputs"]["expert"] = expert_path
    return cfg, ds


@pytest.mark.parametrize(
    "version,expected,sigma", [("L2_versionD", 31, 15), ("L2", 1, 15), ("L3", 9, 12)]
)
def test_product_formulas_and_time(tmp_path, version, expected, sigma):
    cfg, original = write_swot(tmp_path, version)
    result = read_combined_swot(cfg)
    np.testing.assert_allclose(result.ssha, expected)
    np.testing.assert_allclose(result.sigma, sigma)
    assert np.datetime64(result.attrs["observation_time"]) == np.datetime64(
        "2023-05-20T01:40:00"
    )
    assert result.attrs["source"] == "synthetic"
    assert "time" in result.coords
    assert result.time.dims == original.time.dims
    assert result.attrs["product"] == version
    if version == "L2":
        assert result.attrs["expert_source_file"] == str(cfg["inputs"]["expert"])
    assert "cell 5" in result.attrs["history"]
    with xr.open_dataset(
        cfg["inputs"]["swot"], group="left" if version != "L3" else None
    ) as reopened:
        xr.testing.assert_identical(reopened, original)


def test_subset_matches_original_masking():
    ds = xr.Dataset(
        {"value": (("row", "col"), np.arange(12).reshape(3, 4))},
        coords={
            "longitude": (("row", "col"), [[0, 1, 2, 3], [0, 2, 1, 3], [0, 1, 2, 3]]),
            "latitude": (
                ("row", "col"),
                np.broadcast_to(np.arange(3)[:, None], (3, 4)),
            ),
        },
    )
    area = [0.5, -0.5, 1.5, 1.5]
    expected = ds.where(geographic_mask(ds, area, 0), drop=True)
    xr.testing.assert_identical(subset_combined(ds, area, 0), expected)


def test_padding_time_column_and_utc():
    ds = xr.Dataset(
        coords={
            "longitude": (
                ("row", "col"),
                [[123.0, 123.0], [123.0, 123.0], [123.0, 123.0]],
            ),
            "latitude": (
                ("row", "col"),
                [[-14.44, -14.44], [-14.2, -14.2], [-14.0, -14.0]],
            ),
        },
        data_vars={
            "time": (
                "row",
                np.array(
                    ["2023-05-20T00:00", "2023-05-20T00:01", "2023-05-20T00:02"],
                    dtype="datetime64[s]",
                ),
            )
        },
    )
    settings = config()["swot"]
    settings["time_column"] = 1
    assert subset_combined(ds, settings["area"]).sizes["row"] == 3
    assert subset_combined(ds, settings["area"], 0).sizes["row"] == 2
    assert swot_observation_time(ds, settings) == ds.time.values[0]
    settings["time_column"] = 2
    with pytest.raises(ValueError, match="time_column"):
        swot_observation_time(ds, settings)
    assert utc_time("2023-05-20T10:00:00+08:00") == np.datetime64("2023-05-20T02:00:00")
    start, end, marker = time_window(ds.time.values[0], {"half_width_hours": 6})
    assert end - start == np.timedelta64(12, "h")
    assert marker == ds.time.values[0]


def test_filter_and_smoothing_preserve_inputs():
    t = np.arange(400) * 60.0
    ds = xr.Dataset(
        {
            "eta_steric": ("time", np.sin(t / 300)),
            "eta_b": ("time", np.cos(t / 300)),
            "eta": ("time", np.sin(t / 1000)),
            "eta_tide_fes": (("lon", "time"), np.sin(t[None, :] / 10000)),
        }
    )
    ds.eta_b.values[10] = np.nan
    original = ds.copy(deep=True)
    result = filter_combined_mooring(ds, config()["filter"])
    sos = signal.butter(8, 2 * 60 / 14400, "high", output="sos")
    np.testing.assert_allclose(
        result.eta_b,
        signal.sosfiltfilt(
            sos, np.nan_to_num(ds.eta_b.values) - ds.eta_tide_fes.values[0]
        ),
    )
    xr.testing.assert_identical(result.eta, original.eta)
    xr.testing.assert_identical(ds, original)
    velocity = xr.Dataset(
        {"w": (("depth", "time"), [[1.0, np.nan], [2.0, 3.0], [3.0, 4.0]])}
    )
    original = velocity.copy(deep=True)
    np.testing.assert_allclose(
        smooth_w(velocity, 3),
        signal.convolve2d(np.nan_to_num(velocity.w), np.ones((3, 1)) / 3, mode="same"),
    )
    xr.testing.assert_identical(velocity, original)


def test_kernels_and_disabled_spatial_filter():
    points = np.array([[0.0, 0.0], [0.0, 1.0]])
    iso = isokernel_2d_gptide(points, points.T, [2.0, 3.0])
    expected = 4 * (1 + np.sqrt(3) / 3) * np.exp(-np.sqrt(3) / 3)
    np.testing.assert_allclose(np.diag(iso), 4)
    np.testing.assert_allclose(iso[0, 1], expected)
    np.testing.assert_allclose(kernel_2d_gptide(points, points.T, [2.0, 3.0, 3.0]), iso)
    ds = xr.Dataset({"ssha": ("x", [1.0, 2.0])})
    result = spatial_highpass(ds, {"enabled": False})
    result.ssha.values[0] = 5
    assert ds.ssha.values[0] == 1


def test_optional_gp_matches_dense_posterior():
    pytest.importorskip("gptide")
    lon, lat = np.meshgrid(np.linspace(122.0, 123.0, 3), np.linspace(-15.0, -14.0, 3))
    ds = xr.Dataset(
        {
            "ssha": (("y", "x"), np.arange(9).reshape(3, 3) / 100),
            "sigma": (("y", "x"), np.arange(9).reshape(3, 3) / 10),
        },
        coords={"longitude": (("y", "x"), lon), "latitude": (("y", "x"), lat)},
    )
    original = ds.copy(deep=True)
    settings = dict(
        config()["spatial_filter"], enabled=True, samples=4, chunksize=2, seed=42
    )
    result = spatial_highpass(ds, settings)
    xr.testing.assert_identical(result, spatial_highpass(ds, settings))
    points = np.column_stack((lat.ravel(), lon.ravel()))
    idx = np.sort(np.random.RandomState(42).randint(0, 9, size=4))
    params = [settings["amplitude"], settings["length_scale"]]
    covariance = isokernel_2d_gptide(points[idx], points[idx].T, params)
    # GPtideDask adds fixed 1e-7 diagonal regularization.
    covariance += np.eye(4) * (settings["noise"] ** 2 + 1e-7)
    cross = isokernel_2d_gptide(points, points[idx].T, params)
    for name in ("ssha", "sigma"):
        values = ds[name].values.ravel()
        expected = values - cross @ np.linalg.solve(covariance, values[idx])
        np.testing.assert_allclose(result[name], expected.reshape(3, 3), atol=1e-10)
    xr.testing.assert_identical(ds, original)


@pytest.mark.parametrize("version", ["L2_versionD", "L2", "L3"])
def test_end_to_end_figure(tmp_path, version):
    cfg, swot = write_swot(tmp_path, version)
    cfg["output"].update(directory=tmp_path / "outputs", dpi=25)
    cfg["plot"].update(coastlines=False)
    cfg["window"] = {"half_width_hours": 0.25}
    for site in cfg["sites"].values():
        site["arrow_times"] = ["2023-05-20T01:40:00Z"]
    time = np.datetime64("2023-05-20T00:00:00") + np.arange(400) * np.timedelta64(
        60, "s"
    )
    depth = [-300.0, -200.0, -100.0, -10.0]
    eta = xr.Dataset(
        {
            "eta_steric": ("time", np.sin(np.arange(400) / 5) * 0.01),
            "eta_b": ("time", np.cos(np.arange(400) / 5) * 0.01),
            "eta_tide_fes": (("lon", "time"), np.zeros((1, 400))),
        },
        coords={"time": time},
    )
    velocity = xr.Dataset(
        {
            "w": (
                ("depth", "time"),
                np.broadcast_to(np.sin(np.arange(400) / 10) * 0.02, (4, 400)),
            )
        },
        coords={"depth": depth, "time": time},
    )
    temperature = xr.Dataset(
        {
            "Temperature": (
                ("depth", "time"),
                np.broadcast_to(np.array([10, 15, 20, 25])[:, None], (4, 400)),
            )
        },
        coords=velocity.coords,
    )
    for name, dataset in [
        ("eta", eta),
        ("velocity", velocity),
        ("temperature", temperature),
    ]:
        path = tmp_path / f"{name}.nc"
        dataset.to_netcdf(path)
        for site in cfg["sites"].values():
            site[name] = path
    bathy = xr.Dataset(
        {
            "X": ("nx", swot.longitude.values[0]),
            "Y": ("ny", swot.latitude.values[:, 0]),
            "topo": (("ny", "nx"), -np.linspace(90, 510, 144).reshape(12, 12)),
        }
    )
    cfg["inputs"]["bathymetry"] = tmp_path / "bathymetry.nc"
    bathy.to_netcdf(cfg["inputs"]["bathymetry"])
    font_size = plt.rcParams["font.size"]
    output = run(cfg)
    assert plt.rcParams["font.size"] == font_size
    manifest = json.loads(output.with_suffix(".json").read_text())
    assert manifest["outputs"] == [str(output)]
    assert manifest["swot_provenance"]["product"] == version
    assert output.stat().st_size > 1000
    assert output.name.startswith(f"swot_{version}_")
    assert plt.get_fignums() == []
    if version == "L2_versionD":
        # Run the retained CLI with real synthetic inputs from outside the checkout.
        lines = []

        def table(values, prefix=""):
            if prefix:
                lines.append(f"[{prefix}]")
            for key, value in values.items():
                if not isinstance(value, dict):
                    lines.append(f"{key} = {json.dumps(value, default=str)}")
            for key, value in values.items():
                if isinstance(value, dict) and not key.startswith("_"):
                    table(value, f"{prefix}.{key}" if prefix else key)

        table({key: value for key, value in cfg.items() if not key.startswith("_")})
        cli_config = tmp_path / "synthetic.toml"
        cli_config.write_text("\n".join(lines))
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/plot_swot_and_mooring_grl.py"),
                str(cli_config),
            ],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        manifest = json.loads(output.with_suffix(".json").read_text())
        assert manifest["configuration_source"]["path"] == str(cli_config)


def test_annotation_times_preserve_limits_and_normalize_utc():
    fig, ax = plt.subplots()
    ax.set_xlim(
        float(mdates.date2num(np.datetime64("2023-04-28T09:00"))),
        float(mdates.date2num(np.datetime64("2023-04-28T12:00"))),
    )
    limits = ax.get_xlim(), ax.get_ylim()
    annotate_mooring_times(
        ax,
        ["2023-04-28T10:00:00Z", "2023-04-28T19:00:00+08:00", "2023-04-29T10:00:00Z"],
    )
    assert len(ax.texts) == 2
    np.testing.assert_allclose(
        [text.xy[0] for text in ax.texts if isinstance(text, Annotation)],
        mdates.date2num(
            [np.datetime64("2023-04-28T10:00"), np.datetime64("2023-04-28T11:00")]
        ),
    )
    assert (ax.get_xlim(), ax.get_ylim()) == limits
    fig.canvas.draw()
    plt.close(fig)


def test_config_and_cli(tmp_path):
    cfg = config()
    assert cfg["swot"]["version"] == "L2_versionD"
    assert cfg["output"]["directory"] == ROOT / "FIGURES/revision1"
    source = (ROOT / "config/figure1.toml").read_text()
    bad = tmp_path / "bad.toml"
    bad.write_text(source.replace("dt = 60.0", "dt = 10000.0"))
    with pytest.raises(ValueError, match="period"):
        load_combined_config(bad)
    script = ROOT / "scripts/plot_swot_and_mooring_grl.py"
    result = subprocess.run(
        [sys.executable, str(script), "--help"],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "TOML configuration file" in result.stdout
    result = subprocess.run(
        [sys.executable, str(script), str(bad)],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "period" in result.stderr
    assert "Traceback" not in result.stderr
