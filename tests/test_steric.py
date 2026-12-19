"""Synthetic notebook baselines for steric cells 9–19, including real GSW."""

import gsw
import numpy as np
import pytest
import xarray as xr

from swot_moorings.steric import (
    SIGN_CONVENTION,
    compare_steric_methods,
    compute_steric_height,
    fill_temperature_depth,
    integrate_steric_height,
    layer_thickness,
    linear_density_anomaly,
    potential_density_anomaly,
)


def temperature(values=None):
    if values is None:
        values = np.array(
            [[10, 11, np.nan, 14], [12, np.nan, np.nan, 16], [16, 17, np.nan, np.nan]],
            dtype=float,
        )
    return xr.DataArray(
        values,
        dims=("z_nom", "time"),
        coords={
            "z_nom": [-100.0, -70.0, -10.0],
            "time": np.datetime64("2023-04-22")
            + np.arange(4) * np.timedelta64(60, "s"),
        },
        attrs={"units": "degree_Celsius"},
        name="Temperature",
    )


def test_depth_fill_edge_interior_all_missing_and_immutability():
    t = temperature()
    before = t.copy(deep=True)
    filled = fill_temperature_depth(t)
    assert filled.values[1, 1] == pytest.approx(13)
    assert filled.values[2, 3] == pytest.approx(20)
    assert np.isnan(filled.values[:, 2]).all()
    xr.testing.assert_identical(t, before)
    with pytest.raises(ValueError, match="dimensions"):
        fill_temperature_depth(t.transpose())
    with pytest.raises(ValueError, match="increasing"):
        fill_temperature_depth(t.isel(z_nom=[2, 1, 0]))


def test_real_gsw_and_notebook_baseline():
    t = temperature()
    ds = t.to_dataset().assign_coords(lon_nom=123.0, lat_nom=-14.0)
    ds.attrs["history"] = "original provenance"
    original = ds.copy(deep=True)
    filled = t.interpolate_na("z_nom", method="linear", fill_value="extrapolate")
    rho = gsw.pot_rho_t_exact(34.6, filled, -ds.z_nom, 0)
    rho = xr.where(np.isnan(rho), 1024, rho)
    bar = rho.mean(axis=1)
    anomaly = rho - bar
    dz = np.diff(np.r_[-120, [-85, -40], 0])
    expected = np.sum(anomaly / 1024 * dz[:, None], axis=0)
    result = compute_steric_height(ds, z_bot=-120, diagnostics=True)
    np.testing.assert_allclose(result.eta_steric, expected)
    np.testing.assert_allclose(result.rho_background, bar)
    np.testing.assert_allclose(result.rho_pr, anomaly)
    assert result.attrs["history"].startswith("original provenance")
    assert result.attrs["steric_sign_convention"] == SIGN_CONVENTION
    assert float(result.lon_nom) == 123
    assert "name" not in result.coords
    incidental = anomaly.copy()
    incidental["name"] = "rho_pr"
    assert "name" in incidental.coords
    xr.testing.assert_identical(ds, original)


def test_density_fill_before_mean_and_linear_zero_fill():
    t = temperature()

    def backend(salinity, temp, pressure, reference):
        assert salinity == 34.6 and reference == 0
        np.testing.assert_array_equal(pressure[:, 0], [100, 70, 10])
        return np.tile([1020, np.nan, 1028, np.nan], (3, 1))

    density = potential_density_anomaly(t, density_function=backend)
    np.testing.assert_allclose(density.rho_background, 1024)
    np.testing.assert_allclose(density.rho_pr[0], [-4, 0, 4, 0])
    linear = linear_density_anomaly(t)
    assert np.all(linear.values[:, 2] == 0)
    assert linear.values[0, 0] > linear.values[0, 1]
    all_missing = t.copy(data=np.full(t.shape, np.nan))
    np.testing.assert_array_equal(
        compute_steric_height(all_missing.to_dataset(), z_bot=-120).eta_steric, 0
    )


def test_layer_integral_sign_constant_temperature_and_methods():
    t = temperature(np.tile([10.0, 11.0, 12.0, 13.0], (3, 1)))
    dz = layer_thickness(t.z_nom, z_bot=-120)
    assert dz.sum().item() == 120
    np.testing.assert_allclose(dz, [35, 45, 40])
    constant_anomaly = xr.ones_like(t) * 2
    np.testing.assert_allclose(
        integrate_steric_height(constant_anomaly, dz), 2 * 120 / 1024
    )
    missing = constant_anomaly.copy(data=np.full(t.shape, np.nan))
    np.testing.assert_array_equal(
        integrate_steric_height(missing, dz),
        np.sum(missing / 1024 * dz.values[:, None], axis=0),
    )
    density = potential_density_anomaly(t)
    methods = compare_steric_methods(t, density, dz, z_bot=-120)
    np.testing.assert_allclose(methods.method2, methods.method3, atol=1e-13)
    b = 9.81 * (1 - density.rho.values / 1024)
    expected4 = np.sum(
        np.cumsum(b * -dz.values[:, None], axis=0) * dz.values[:, None], axis=0
    ) / (9.81 * 120)
    np.testing.assert_allclose(methods.method4, expected4)
    steady = t.copy(data=np.full(t.shape, 12.0))
    np.testing.assert_array_equal(
        compute_steric_height(steady.to_dataset(), z_bot=-120).eta_steric, 0
    )
    for bad in ([-10, -70, -100], [-100, -70, -70], [-200, -70, -10]):
        with pytest.raises(ValueError):
            layer_thickness(xr.DataArray(bad, dims="z_nom"), z_bot=-120)
