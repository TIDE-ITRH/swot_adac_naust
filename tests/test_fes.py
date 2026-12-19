"""Exercise the real pyTMD v3 reader using small synthetic FES files."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from swot_moorings.io.fes import extract_fes_constants


def model_file(tmp_path, *, group="z", phases=None, units="cm"):
    amp, phase = {"z": ("amplitude", "phase"), "u": ("Ua", "Ug")}[group]
    path = tmp_path / "m2_fes2022.nc"
    xr.Dataset(
        {
            amp: (("lat", "lon"), np.full((2, 2), 100.0), {"units": units}),
            phase: (
                ("lat", "lon"),
                np.full((2, 2), 90.0) if phases is None else phases,
            ),
        },
        coords={"lon": [120.0, 122.0], "lat": [-20.0, -18.0]},
    ).to_netcdf(path)
    return path


@pytest.mark.parametrize("group,units", [("z", "cm"), ("u", "cm/s")])
def test_real_reader_units_points_and_phase(tmp_path, group, units):
    path = model_file(tmp_path, group=group, units=units)
    result = extract_fes_constants(
        [path], [121, 125], [-19, -19], model="synthetic", group=group
    )
    assert result.amplitude.dims == ("point", "constituent")
    assert result.amplitude.values[0, 0] == pytest.approx(1)
    assert result.phase.values[0, 0] == pytest.approx(90)
    assert np.isnan(result.amplitude.values[1, 0])
    assert str(path) in result.attrs["history"]
    assert result.constituent.values.tolist() == ["m2"]


def test_complex_interpolation_phase_wrap(tmp_path):
    path = model_file(tmp_path, phases=[[350, 10], [350, 10]])
    result = extract_fes_constants([path], 121, -19, model="synthetic")
    assert result.amplitude.item() == pytest.approx(np.cos(np.deg2rad(10)))
    assert min(result.phase.item(), 360 - result.phase.item()) < 1e-10


def test_validation(tmp_path):
    path = model_file(tmp_path)
    with pytest.raises(ValueError, match="paired"):
        extract_fes_constants([path], [120, 121], [-19], model="synthetic")
    with pytest.raises(ValueError, match="distinct"):
        extract_fes_constants([path, path], 121, -19, model="synthetic")
    with pytest.raises(FileNotFoundError):
        extract_fes_constants([tmp_path / "missing.nc"], 121, -19, model="synthetic")


def test_cli_roundtrip_and_protection(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "extract_fes", Path(__file__).parents[1] / "scripts/extract_fes.py"
    )
    assert spec is not None and spec.loader is not None
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    path = model_file(tmp_path)
    monkeypatch.chdir(tmp_path)
    output = Path("data/processed/fes.nc")
    args = [
        str(path),
        "--model",
        "synthetic",
        "--longitude",
        "121",
        "--latitude",
        "-19",
        "--output",
        str(output),
    ]
    assert cli.main(args) == 0
    with xr.open_dataset(output) as result:
        assert result.amplitude.item() == pytest.approx(1)
        assert "history" in result.attrs
    before = output.read_bytes()
    with pytest.raises(SystemExit):
        cli.main(args)
    assert output.read_bytes() == before
    with pytest.raises(SystemExit):
        cli.main(args[:-1] + ["data/raw/no.nc"])
