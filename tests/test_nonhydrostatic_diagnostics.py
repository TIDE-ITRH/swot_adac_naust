"""Scientific and artist checks for the three-panel nonhydrostatic diagnostic."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from matplotlib.collections import QuadMesh
from matplotlib.contour import QuadContourSet

from swot_moorings.nonhydrostatic import (
    nonhydrostatic_height,
    vertical_acceleration_terms,
)
from swot_moorings.plotting.diagnostics import plot_nonhydrostatic_diagnostics


def fields():
    time = np.datetime64("2023-04-28T00:00") + np.arange(7) * np.timedelta64(60, "s")
    depth = np.array([-30.0, -20.0, -10.0])
    w = 1e-4 * np.arange(7)[None, :] * 60 + 2e-3 * depth[:, None]
    velocity = xr.Dataset(
        {
            "w": (("prof_z_nom", "time"), w),
            "u": (("prof_z_nom", "time"), np.full(w.shape, 0.2)),
            "v": (("prof_z_nom", "time"), np.zeros(w.shape)),
        },
        coords={"prof_z_nom": depth, "time": time},
    )
    settings = {"depth_limit": -10, "speed": 1.0, "rotation": 0.0, "gravity": 9.81}
    temperature = xr.Dataset(
        {
            "Temperature": (
                ("z_nom", "time"),
                np.broadcast_to([10.0, 16.0, 22.0, 28.0], (4, 4)).T.copy(),
            )
        },
        coords={"z_nom": [-35.0, -25.0, -15.0, -5.0], "time": time[[0, 2, 4, 6]]},
    )
    return velocity, temperature, settings


def test_acceleration_terms_and_pressure_head_preserve_signs():
    velocity, _, settings = fields()
    original = velocity.copy(deep=True)
    terms = vertical_acceleration_terms(velocity, settings)
    np.testing.assert_allclose(terms.dw_dt, 1e-4, atol=1e-16)
    np.testing.assert_allclose(terms.u_dw_dx, -2e-5, atol=1e-16)
    np.testing.assert_allclose(terms.w_dw_dz, 2e-3 * velocity.w, atol=1e-16)
    np.testing.assert_allclose(terms.total, 8e-5 + 2e-3 * velocity.w, atol=1e-16)
    assert terms.total.attrs["units"] == "m s-2"
    height = nonhydrostatic_height(velocity, settings)
    np.testing.assert_allclose(
        height.eta_nh, -terms.total.integrate("prof_z_nom") / 9.81, atol=1e-16
    )
    np.testing.assert_allclose(height.eta_nh_1, -20 * 1e-4 / 9.81)
    np.testing.assert_allclose(height.eta_nh_2, 20 * 2e-5 / 9.81)
    assert height.eta_nh.attrs["units"] == "m"
    xr.testing.assert_identical(velocity, original)


def test_three_panels_native_isotherms_and_color_limits(tmp_path):
    velocity, temperature, settings = fields()
    originals = [ds.copy(deep=True) for ds in (velocity, temperature)]
    terms = vertical_acceleration_terms(velocity, settings)
    height = nonhydrostatic_height(velocity, settings)
    fig = plot_nonhydrostatic_diagnostics(height, velocity, terms, temperature)
    try:
        assert len(fig.axes) == 3
        top, middle, bottom = fig.axes
        assert len(top.lines) == 4
        np.testing.assert_allclose(np.asarray(top.lines[-1].get_ydata()), height.eta_nh)
        for ax, expected, clim in [
            (middle, velocity.w, (-0.1, 0.1)),
            (bottom, terms.total, (-0.001, 0.001)),
        ]:
            mesh = next(item for item in ax.collections if isinstance(item, QuadMesh))
            contours = next(
                item for item in ax.collections if isinstance(item, QuadContourSet)
            )
            np.testing.assert_allclose(np.asarray(mesh.get_array()), expected.values)
            assert mesh.get_clim() == clim
            np.testing.assert_allclose(np.asarray(contours.levels), np.arange(8, 32, 2))
            assert ax.get_ylim() == (-30, 0)
            assert ax.get_xlim() == top.get_xlim()
            assert len(ax.child_axes) == 1
        assert bottom.get_xlabel() == "Time [UTC]"
        fig.savefig(tmp_path / "diagnostic.png", dpi=40)
        assert (tmp_path / "diagnostic.png").stat().st_size > 1000
        for ds, original in zip((velocity, temperature), originals, strict=True):
            xr.testing.assert_identical(ds, original)
    finally:
        plt.close(fig)


def test_invalid_temperature_and_limits_fail_before_creating_figure():
    velocity, temperature, settings = fields()
    terms = vertical_acceleration_terms(velocity, settings)
    height = nonhydrostatic_height(velocity, settings)
    before = plt.get_fignums()
    with pytest.raises(ValueError, match="two depths and times"):
        plot_nonhydrostatic_diagnostics(
            height, velocity, terms, temperature.isel(time=[0])
        )
    with pytest.raises(ValueError, match="colour limits"):
        plot_nonhydrostatic_diagnostics(
            height, velocity, terms, temperature, {"acceleration_limits": [1, -1]}
        )
    assert plt.get_fignums() == before
