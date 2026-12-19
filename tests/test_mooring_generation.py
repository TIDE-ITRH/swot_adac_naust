"""Synthetic end-to-end generation, reader, CLI and output-protection contracts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from swot_moorings.config import load_sealevel_config, load_steric_config
from swot_moorings.io.atmosphere import read_barometric_pressure
from swot_moorings.io.mooring import (
    read_bottom_pressure,
    read_mooring,
    read_stacked_temperature,
)
from swot_moorings.mooring import filter_combined_mooring, filter_comparison_mooring
from swot_moorings.output import atomic_write, validate_outputs
from swot_moorings.workflows.calc_sealevel import run as run_sealevel  # pyright: ignore[reportMissingModuleSource]
from swot_moorings.workflows.calc_steric_height import run as run_steric  # pyright: ignore[reportMissingModuleSource]

REPOSITORY = Path(__file__).resolve().parents[1]


@pytest.fixture
def generation_inputs(tmp_path):
    raw = tmp_path / "data/raw"
    raw.mkdir(parents=True)
    config = tmp_path / "config"
    config.mkdir()
    count = 400
    time = np.datetime64("2023-04-22") + np.arange(count) * np.timedelta64(60, "s")
    temperature = 12 + np.arange(3)[:, None] + np.sin(np.arange(count)[None, :] / 10)
    ds = xr.Dataset(
        {"Temperature": (("z_nom", "time"), temperature, {"units": "degree_Celsius"})},
        coords={
            "time": time,
            "z_nom": [-100.0, -70.0, -10.0],
            "lon_nom": 123.0,
            "lat_nom": -14.0,
        },
        attrs={"history": "synthetic source", "instrument": "test stack"},
    )
    ds.z_nom.attrs = {"units": "m", "positive": "up"}
    ds.to_netcdf(raw / "temperature.nc")
    btime = np.datetime64("2023-04-22") + np.arange(count * 60) * np.timedelta64(1, "s")
    xr.Dataset(
        {
            "BPR_Pressure": (
                "time",
                100 + np.sin(np.arange(btime.size) / 400),
                {"units": "dbar"},
            )
        },
        coords={"time": btime},
        attrs={"instrument_serial": "synthetic-bpr", "history": "original BPR"},
    ).to_netcdf(raw / "bottom.nc")
    lines = [
        "metadata line 1",
        "metadata line 2",
        "UTC,BarometricPressure/mbar_10min_Mean",
    ]
    lines.extend(f"{t},{1000 + i / 100}" for i, t in enumerate(time))
    (raw / "air.csv").write_text("\n".join(lines) + "\n")
    xr.Dataset(
        {"z_tide": ("time", 0.1 * np.cos(np.arange(count) / 8), {"units": "m"})},
        coords={"time": time, "lon_nom": 123.0, "lat_nom": -14.0},
        attrs={
            "model": "synthetic-precomputed",
            "history": "synthetic tide provenance",
        },
    ).to_netcdf(raw / "tide.nc")
    common = """
[site]
name = "synthetic"
[window]
start = "2023-04-22T00:00:00Z"
end = "2023-04-22T06:39:00Z"
[diagnostics]
enabled = false
"""
    steric = config / "steric.toml"
    steric.write_text(
        """[inputs]
temperature = "../data/raw/temperature.nc"
[physics]
z_bot = -120.0
[output]
netcdf = "../data/processed/steric.nc"
manifest = "../outputs/steric/run.json"
figures = "../outputs/steric"
"""
        + common
    )
    sealevel = config / "sealevel.toml"
    sealevel.write_text(
        """[inputs]
steric = "../data/processed/steric.nc"
bottom_pressure = "../data/raw/bottom.nc"
atmosphere = "../data/raw/air.csv"
tide = "../data/raw/tide.nc"
[tides]
mode = "precomputed"
[output]
netcdf = "../data/processed/sealevel.nc"
manifest = "../outputs/sealevel/run.json"
figures = "../outputs/sealevel"
"""
        + common
    )
    return steric, sealevel, raw


def test_complete_generation_roundtrip_manifest_and_filters(generation_inputs):
    steric_path, sea_path, raw = generation_inputs
    before = {p: p.read_bytes() for p in raw.iterdir()}
    scfg = load_steric_config(steric_path)
    assert scfg["inputs"]["temperature"] == raw / "temperature.nc"
    assert scfg["window"]["start"] == np.datetime64("2023-04-22")
    steric = run_steric(scfg)
    cfg = load_sealevel_config(sea_path)
    product = run_sealevel(cfg)
    reread = read_mooring(cfg["output"]["netcdf"])
    assert product.eta_tide_fes.dims == ("lon", "time")
    for field in ("eta", "eta_a", "eta_b", "eta_steric"):
        assert product[field].dims == ("time",)
        assert product[field].attrs["units"] == "m"
        xr.testing.assert_allclose(product[field], reread[field])
    np.testing.assert_allclose(
        product.eta, product.eta_b - product.eta_a - product.eta_steric
    )
    np.testing.assert_allclose(product.eta_steric, steric.eta_steric)
    settings = {"period": 14400, "dt": 60, "order": 8}
    for filter_function in (filter_combined_mooring, filter_comparison_mooring):
        filtered = filter_function(reread, settings)
        assert filtered.eta_b.dims == ("time",)
        assert np.isfinite(filtered.eta_b).all()
        assert np.isfinite(filtered.eta_steric).all()
    manifest = json.loads(cfg["output"]["manifest"].read_text())
    assert manifest["schema_version"] == 2
    assert "swot_provenance" not in manifest
    assert set(manifest["input_provenance"]) == {
        "steric",
        "bottom_pressure",
        "atmosphere",
        "tide",
    }
    assert (
        manifest["input_provenance"]["bottom_pressure"]["instrument_serial"]
        == "synthetic-bpr"
    )
    assert (
        "synthetic-precomputed" in manifest["processing_provenance"]["tide_provenance"]
    )
    assert all(manifest["dependencies"][name] for name in ("gsw", "pytmd", "timescale"))
    assert "workflows/calc_sealevel.py" in manifest["source_sha256"]
    assert "synthetic source" in product.attrs["history"]
    assert all(p.read_bytes() == contents for p, contents in before.items())
    with pytest.raises(ValueError, match="exists"):
        run_sealevel(cfg)
    cfg["output"]["overwrite"] = True
    xr.testing.assert_allclose(run_sealevel(cfg), product)


def test_cli_runs_from_outside_checkout_and_diagnostics(generation_inputs, tmp_path):
    steric, sea, _ = generation_inputs
    for path in (steric, sea):
        path.write_text(path.read_text().replace("enabled = false", "enabled = true"))
    outside = tmp_path / "outside"
    outside.mkdir()
    for script, config in (
        ("calc_steric_height_moorings.py", steric),
        ("calc_sealevel_mooring.py", sea),
    ):
        command = [sys.executable, str(REPOSITORY / "scripts" / script), str(config)]
        result = subprocess.run(
            command,
            cwd=outside,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        repeat = subprocess.run(
            command,
            cwd=outside,
            text=True,
            capture_output=True,
            timeout=60,
            check=False,
        )
        assert repeat.returncode == 2 and "Output exists" in repeat.stderr
    figures = list((tmp_path / "outputs").rglob("*.png"))
    assert len(figures) == 4
    assert all(p.stat().st_size > 1000 for p in figures)


def test_reader_units_site_time_and_file_closure(generation_inputs):
    _, _, raw = generation_inputs
    path = raw / "temperature.nc"
    original_bytes = path.read_bytes()
    ds = read_stacked_temperature(path)
    assert ds.attrs["history"].startswith("synthetic source")
    assert path.read_bytes() == original_bytes
    path.unlink()
    assert np.isfinite(ds.Temperature.values).all()
    missing = ds.drop_vars(["lon_nom", "lat_nom"])
    missing.to_netcdf(path)
    with pytest.raises(ValueError, match="lon_nom"):
        read_stacked_temperature(path)
    supplied = read_stacked_temperature(path, longitude=123, latitude=-14)
    assert float(supplied.lon_nom) == 123
    path.unlink()
    bad = ds.copy(deep=True)
    bad.Temperature.attrs["units"] = "K"
    bad.to_netcdf(path)
    with pytest.raises(ValueError, match="units"):
        read_stacked_temperature(path, temperature_units="degree_Celsius")
    path.unlink()
    bad = ds.copy(deep=True)
    bad.Temperature.attrs.pop("units")
    bad.to_netcdf(path)
    read_stacked_temperature(path, temperature_units="degree_Celsius")
    with pytest.raises(ValueError, match="units"):
        read_stacked_temperature(path)
    bottom = read_bottom_pressure(raw / "bottom.nc")
    assert bottom.sizes["time"] == 24000
    assert "original record" in bottom.attrs["history"]
    for indices in ([0, 0, 1], [2, 1, 0]):
        duplicate = raw / "duplicate.nc"
        bottom.isel(time=indices).to_netcdf(duplicate)
        with pytest.raises(ValueError, match="increasing"):
            read_bottom_pressure(duplicate)
        duplicate.unlink()
    unknown = bottom.copy(deep=True)
    unknown.BPR_Pressure.attrs["units"] = "Pa"
    unknown.to_netcdf(raw / "wrong_units.nc")
    with pytest.raises(ValueError, match="units"):
        read_bottom_pressure(raw / "wrong_units.nc", units="dbar")


def test_csv_header_offsets_duplicates_and_missing_values(tmp_path):
    path = tmp_path / "air.csv"

    def write(times):
        path.write_text(
            "first\nsecond\nUTC,BarometricPressure/mbar_10min_Mean\n"
            + "\n".join(
                f"{t},{value}" for t, value in zip(times, [1000, "", 1002], strict=True)
            )
        )

    write(
        [
            "2023-04-22T08:00:00+08:00",
            "2023-04-22T08:01:00+08:00",
            "2023-04-22T08:02:00+08:00",
        ]
    )
    result = read_barometric_pressure(path)
    assert result.time.values[0] == np.datetime64("2023-04-22")
    assert np.isnan(result.Pair.values[1])
    assert result.Pair.attrs["units"] == "mbar"
    write(["2023-04-22T00:00:00"] * 3)
    with pytest.raises(ValueError, match="increasing"):
        read_barometric_pressure(path)
    with pytest.raises(ValueError, match="units"):
        read_barometric_pressure(path, units="Pa")


def test_output_protection_and_atomic_failure(tmp_path):
    raw = tmp_path / "data/raw/source.nc"
    raw.parent.mkdir(parents=True)
    raw.write_bytes(b"immutable")
    derived = tmp_path / "data/processed/out.nc"
    derived.parent.mkdir(parents=True)
    validate_outputs([derived], [raw])
    with pytest.raises(ValueError, match="never data/raw"):
        validate_outputs([raw], [raw], overwrite=True)
    with pytest.raises(ValueError, match="distinct"):
        validate_outputs([derived, derived], [raw])
    alias = derived.parent / "alias.nc"
    os.link(raw, alias)
    with pytest.raises(ValueError, match="aliases"):
        validate_outputs([alias], [raw], overwrite=True)
    symlink = derived.parent / "link.nc"
    symlink.symlink_to(raw)
    with pytest.raises(ValueError):
        validate_outputs([symlink], [raw], overwrite=True)

    def fail(path):
        path.write_bytes(b"partial")
        raise RuntimeError("synthetic writer failure")

    with pytest.raises(RuntimeError):
        atomic_write(derived, fail)
    assert not derived.exists()
    assert not list(derived.parent.glob(".generation-*"))
    atomic_write(derived, lambda p: p.write_bytes(b"complete"))
    with pytest.raises(FileExistsError):
        atomic_write(derived, lambda p: p.write_bytes(b"replacement"))
    assert derived.read_bytes() == b"complete"
    assert raw.read_bytes() == b"immutable"


def test_configuration_rejects_changed_policies_and_missing_tide_settings(
    generation_inputs,
):
    steric, sea, _ = generation_inputs
    steric.write_text(
        steric.read_text().replace("z_bot = -120.0", 'z_bot = -120.0\neos = "unknown"')
    )
    with pytest.raises(ValueError, match="eos"):
        load_steric_config(steric)
    sea.write_text(
        sea.read_text().replace(
            'mode = "precomputed"',
            'mode = "fes"\nmodel = "synthetic"\nmodel_files = ["m2.nc"]',
        )
    )
    with pytest.raises(ValueError, match="minor"):
        load_sealevel_config(sea)
    sea.write_text(
        sea.read_text().replace(
            'model = "synthetic"', 'model = "synthetic"\nminor = false'
        )
    )
    cfg = load_sealevel_config(sea)
    assert cfg["tides"]["model_files"] == [sea.parent / "m2.nc"]
    assert cfg["tides"]["minor"] is False


def test_generation_with_local_fes_assets(generation_inputs):
    steric, sea, raw = generation_inputs
    run_steric(load_steric_config(steric))
    path = raw / "m2_fes2022.nc"
    xr.Dataset(
        {
            "amplitude": (("lat", "lon"), np.full((2, 2), 100.0), {"units": "cm"}),
            "phase": (("lat", "lon"), np.full((2, 2), 30.0)),
        },
        coords={"lon": [122.0, 124.0], "lat": [-15.0, -13.0]},
    ).to_netcdf(path)
    sea.write_text(
        sea.read_text().replace(
            'mode = "precomputed"',
            'mode = "fes"\nmodel = "synthetic-FES"\nmodel_files = ["../data/raw/m2_fes2022.nc"]\nminor = false',
        )
    )
    cfg = load_sealevel_config(sea)
    result = run_sealevel(cfg)
    assert np.isfinite(result.eta_tide_fes).all()
    assert result.eta_tide_fes.attrs["model"] == "synthetic-FES"
    provenance = json.loads(result.attrs["tide_provenance"])
    assert str(path) in provenance["history"]
    assert "delta_sha256" in provenance["history"]
    assert provenance["pyTMD_version"]
    assert provenance["timescale_version"]


@pytest.mark.parametrize("tide_mode", ["precomputed", "fes"])
@pytest.mark.parametrize("compute_steric", [True, False])
def test_sealevel_notebook_executes_with_synthetic_inputs(
    generation_inputs, tmp_path, monkeypatch, tide_mode, compute_steric
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steric, sea, raw = generation_inputs
    if not compute_steric:
        run_steric(load_steric_config(steric))
    if tide_mode == "fes":
        xr.Dataset(
            {
                "amplitude": (("lat", "lon"), np.full((2, 2), 100.0), {"units": "cm"}),
                "phase": (("lat", "lon"), np.full((2, 2), 30.0)),
            },
            coords={"lon": [122.0, 124.0], "lat": [-15.0, -13.0]},
        ).to_netcdf(raw / "m2_fes2022.nc")
        sea.write_text(
            sea.read_text().replace(
                'mode = "precomputed"',
                'mode = "fes"\nmodel = "synthetic-FES"\nmodel_files = ["../data/raw/m2_fes2022.nc"]\nminor = false',
            )
        )
    # Execute the real notebook from workflows/, including its configuration cell.
    (sea.parent / "sealevel_S245.toml").write_text(sea.read_text())
    (steric.parent / "steric_S245.toml").write_text(steric.read_text())
    (tmp_path / "pyproject.toml").write_text("# Synthetic notebook checkout\n")
    workdir = tmp_path / "workflows"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    notebook_path = REPOSITORY / "workflows/calc_sealevel_mooring.ipynb"
    notebook = json.loads(notebook_path.read_text())
    assert notebook["nbformat"] == 4
    namespace = {}
    source_bytes = {p: p.read_bytes() for p in raw.iterdir()}
    try:
        for number, cell in enumerate(notebook["cells"], 1):
            if cell["cell_type"] != "code":
                continue
            assert cell["execution_count"] is None and cell["outputs"] == []
            source = "".join(cell["source"])
            # Exercise the user-selectable existing-product path as well as the default.
            source = source.replace(
                "COMPUTE_STERIC = True", f"COMPUTE_STERIC = {compute_steric}"
            )
            # Execute only this repository-owned walkthrough, with synthetic inputs.
            exec(compile(source, f"{notebook_path}:cell-{number}", "exec"), namespace)  # noqa: S102
        if compute_steric:
            assert "density" in namespace and "thickness" in namespace
            xr.testing.assert_allclose(
                namespace["ds_sh"].eta_steric, namespace["eta_steric_stepwise"]
            )
            assert not namespace["steric_cfg"]["output"]["netcdf"].exists()
            assert not namespace["steric_cfg"]["output"]["manifest"].exists()
        else:
            assert "ds_temperature" not in namespace
        preview = namespace["ds_ssh"]
        assert preview.eta_tide_fes.dims == ("lon", "time")
        # Striding before the window leaves the final target outside BPR coverage.
        assert np.isfinite(preview.eta.isel(time=slice(None, -1))).all()
        assert np.isnan(preview.eta.isel(time=-1))
        assert not namespace["cfg"]["output"]["netcdf"].exists()
        assert not namespace["cfg"]["output"]["manifest"].exists()
        # Exercise the actual export cell as a user enabling WRITE_OUTPUTS would.
        namespace["WRITE_OUTPUTS"] = True
        export_cells = [
            cell
            for cell in notebook["cells"]
            if cell["cell_type"] == "code"
            and "if WRITE_OUTPUTS:" in "".join(cell["source"])
        ]
        assert len(export_cells) == 1
        exec(  # noqa: S102 -- repository-owned notebook export cell
            compile("".join(export_cells[0]["source"]), "notebook-export", "exec"),
            namespace,
        )
        if compute_steric:
            assert namespace["steric_cfg"]["output"]["netcdf"].is_file()
            assert namespace["steric_cfg"]["output"]["manifest"].is_file()
        assert namespace["cfg"]["output"]["netcdf"].is_file()
        assert namespace["cfg"]["output"]["manifest"].is_file()
        assert all(p.read_bytes() == content for p, content in source_bytes.items())
    finally:
        plt.close("all")
