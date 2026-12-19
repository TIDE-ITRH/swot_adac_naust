"""Alignment, signs and tide contracts from sea-level notebook cells 5–19."""

import numpy as np
import pytest
import xarray as xr

from swot_moorings.sealevel import (
    assemble_sealevel,
    interpolate_air_pressure,
    prepare_bottom_pressure,
    pressure_height_components,
)
from swot_moorings.steric import SIGN_CONVENTION
from swot_moorings.tides import attach_tide, predict_fes_tide


def series(values, seconds, units):
    return xr.DataArray(
        values,
        dims="time",
        coords={
            "time": np.datetime64("2023-04-22")
            + np.asarray(seconds) * np.timedelta64(1, "s")
        },
        attrs={"units": units},
    )


def test_stride_before_window_and_resample_boundaries():
    p = series(np.arange(200.0), np.arange(200), "dbar")
    target = series([0, 0, 0, 0], [0, 60, 120, 240], "m")
    result = prepare_bottom_pressure(
        p, target.time, start=p.time.values[10], end=p.time.values[-1], stride=16
    )
    np.testing.assert_allclose(result.values[:3], [32, 88, 152])
    assert np.isnan(result.values[-1])
    baseline = (
        p.isel(time=slice(None, None, 16))
        .sel(time=slice(p.time.values[10], p.time.values[-1]))
        .resample(time="60s")
        .mean()
        .interp(time=target.time)
    )
    xr.testing.assert_allclose(result, baseline)
    sparse = series([1.0, 2.0], [0, 120], "dbar")
    gap = prepare_bottom_pressure(
        sparse,
        target.time,
        start=sparse.time.values[0],
        end=sparse.time.values[-1],
        stride=1,
    )
    assert np.isnan(gap.values[1])


def test_pressure_formula_demeaning_and_air_interpolation():
    bottom = series([100.0, 102.0, 104.0], [0, 60, 120], "dbar")
    air = series([1000.0, 1003.0], [0, 120], "mbar")
    steric = series([0.1, 0.2, 0.3], [0, 60, 120], "m")
    aligned = interpolate_air_pressure(air, steric.time)
    np.testing.assert_allclose(aligned, [1000, 1001.5, 1003])
    result = pressure_height_components(bottom, aligned, steric)
    expected = (
        (bottom.values - bottom.mean().item()) * 10000
        - (aligned.values - aligned.mean().item()) * 100
        - 9.81 * 1024 * steric.values
    ) / (9.81 * 1024)
    np.testing.assert_allclose(result.eta, expected)
    np.testing.assert_allclose(
        result.eta, result.eta_b - result.eta_a - result.eta_steric
    )
    np.testing.assert_allclose(result.eta_steric, steric)
    shifted_bottom = bottom.copy(data=bottom.values + 20)
    shifted_air = aligned.copy(data=aligned.values + 50)
    xr.testing.assert_allclose(
        result, pressure_height_components(shifted_bottom, shifted_air, steric)
    )


def products():
    t = series(np.zeros(4), [0, 60, 120, 180], "m")
    sh = xr.Dataset(
        {"eta_steric": t},
        coords={"lon_nom": 123.0, "lat_nom": -14.0},
        attrs={"steric_sign_convention": SIGN_CONVENTION},
    )
    b = t.copy()
    b.attrs["units"] = "dbar"
    a = t.copy()
    a.attrs["units"] = "mbar"
    out = assemble_sealevel(sh, b, a)
    tide = xr.Dataset(
        {"z_tide": t},
        coords={"lon_nom": 123.0, "lat_nom": -14.0},
        attrs={"model": "synthetic"},
    )
    return sh, b, a, out, tide


def test_sign_and_exact_tide_attachment():
    sh, b, a, out, tide = products()
    before = out.copy(deep=True)
    result = attach_tide(out, tide)
    assert result.eta_tide_fes.dims == ("lon", "time")
    assert result.eta.dims == ("time",)
    xr.testing.assert_identical(out, before)
    for key in ("eta", "eta_b", "eta_a", "eta_steric"):
        xr.testing.assert_identical(result[key], out[key])
    old = sh.copy()
    old.attrs = {}
    with pytest.raises(ValueError, match="sign"):
        assemble_sealevel(old, b, a)
    assemble_sealevel(old, b, a, sign_convention=SIGN_CONVENTION)
    old.attrs["steric_sign_convention"] = "negative"
    with pytest.raises(ValueError):
        assemble_sealevel(old, b, a, sign_convention=SIGN_CONVENTION)
    with pytest.raises(ValueError, match="timestamps"):
        attach_tide(out, tide.isel(time=slice(1, None)))
    with pytest.raises(ValueError, match="lat_nom"):
        attach_tide(out, tide.assign_coords(lat_nom=-15.0))
    with pytest.raises(ValueError, match="dimensions"):
        attach_tide(out, tide.expand_dims(sensor=[1, 2]))


def test_real_pytmd_prediction_and_injected_contract(tmp_path):
    path = tmp_path / "m2_fes2022.nc"
    xr.Dataset(
        {
            "amplitude": (("lat", "lon"), np.full((2, 2), 100.0), {"units": "cm"}),
            "phase": (("lat", "lon"), np.full((2, 2), 30.0)),
        },
        coords={"lon": [122.0, 124.0], "lat": [-15.0, -13.0]},
    ).to_netcdf(path)
    _, _, _, out, _ = products()
    actual = predict_fes_tide(
        [path], 123, -14, out.time, model="synthetic", minor=False
    )
    assert actual.z_tide.shape == (1, 4)
    assert np.all(np.isfinite(actual.z_tide))
    assert not np.allclose(actual.z_tide.values[0, 0], actual.z_tide.values[0, -1])
    attach_tide(out, actual)

    def predictor(days, ds, **kwargs):
        assert kwargs["corrections"] == "FES"
        assert kwargs["deltat"].shape == (4,)
        assert ds.m2.item() == pytest.approx(np.exp(-1j * np.pi / 6))
        assert days[1] - days[0] == pytest.approx(60 / 86400)
        return xr.DataArray(np.arange(4), dims="time")

    injected = predict_fes_tide(
        [path], 123, -14, out.time, model="synthetic", minor=False, predictor=predictor
    )
    np.testing.assert_array_equal(injected.z_tide, [[0, 1, 2, 3]])
    assert "delta_sha256" in injected.attrs["history"]
    with pytest.raises(ValueError):
        predict_fes_tide([path], 123, -14, out.time, model="synthetic", minor=True)


def test_tide_conflicting_coordinates_units_and_model_are_rejected():
    _, _, _, out, tide = products()
    conflict = tide.expand_dims(lon=[123.0]).assign_coords(lon_nom=124.0)
    with pytest.raises(ValueError, match="lon_nom"):
        attach_tide(out, conflict)
    conflict = tide.copy(deep=True)
    conflict.z_tide.attrs["units"] = "cm"
    with pytest.raises(ValueError, match="units"):
        attach_tide(out, conflict)
    conflict = tide.copy(deep=True)
    conflict.attrs = {}
    with pytest.raises(ValueError, match="model provenance"):
        attach_tide(out, conflict)


def test_alignment_nans_are_preserved_and_demeaning_uses_target_record():
    bottom = series([100.0, 102.0, np.nan, 106.0], [0, 60, 120, 180], "dbar")
    air = series([1000.0, 1006.0, 1300.0], [0, 180, 240], "mbar")
    steric = series([0.1] * 4, [0, 60, 120, 180], "m")
    aligned = interpolate_air_pressure(air, steric.time)
    result = pressure_height_components(bottom, aligned, steric)
    np.testing.assert_allclose(
        result.eta_a, np.array([-3, -1, 1, 3]) * 100 / (9.81 * 1024)
    )
    assert np.isnan(result.eta.values[2])
    assert np.isnan(result.eta_b.values[2])
    np.testing.assert_allclose(result.eta_steric, 0.1)
    outside = series([0, 0], [-1, 241], "m")
    assert np.isnan(interpolate_air_pressure(air, outside.time)).all()
    with pytest.raises(ValueError, match="align"):
        pressure_height_components(bottom.isel(time=slice(1, None)), aligned, steric)
