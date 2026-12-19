"""Synthetic numerical checks for the 500 m total-eta boxcar."""

import numpy as np
import pytest
import xarray as xr

from swot_moorings.filtering import swot_like_eta


def series(values):
    return xr.DataArray(
        values,
        dims="time",
        coords={
            "time": np.datetime64("2023-04-28T00:00:00", "ns")
            + np.arange(len(values)) * np.timedelta64(1, "s")
        },
        attrs={"units": "m", "history": "synthetic total eta"},
    )


@pytest.mark.parametrize(
    "speed,kernel", [(100.0, [0.2] * 5), (125.0, [0.125, 0.25, 0.25, 0.25, 0.125])]
)
def test_centred_boxcar_impulse_and_exact_width(speed, kernel):
    values = np.zeros(21)
    values[10] = 1
    data = series(values)
    original = data.copy(deep=True)
    result = swot_like_eta(data, speed)
    np.testing.assert_allclose(result.values[8:13], kernel)
    assert np.isnan(result.values[:2]).all()
    assert np.isnan(result.values[-2:]).all()
    assert np.nansum(result.values) == pytest.approx(1)
    assert np.nansum(np.arange(21) * result.values) == pytest.approx(10)
    assert result.attrs["boxcar_window_seconds"] == 500 / speed
    np.testing.assert_array_equal(result.time, data.time)
    xr.testing.assert_identical(data, original)


def test_constant_linear_and_missing_samples():
    np.testing.assert_allclose(swot_like_eta(series(np.ones(21)), 125).values[2:-2], 1)
    result = swot_like_eta(series(np.arange(21, dtype=float)), 125)
    np.testing.assert_allclose(result.values[2:-2], np.arange(21)[2:-2])
    data = series(np.ones(21))
    data[10] = np.nan
    result = swot_like_eta(data, 125)
    assert np.isnan(result.values[8:13]).all()
    assert result.values[7] == 1
    assert result.values[13] == 1


def test_short_window_and_short_record():
    data = series(np.arange(10, dtype=float))
    np.testing.assert_allclose(swot_like_eta(data, 1000), data)
    assert np.isnan(swot_like_eta(data, 1)).all()


@pytest.mark.parametrize("speed", [0, -1, np.nan, np.inf])
def test_invalid_speed(speed):
    with pytest.raises(ValueError, match="wave_speed"):
        swot_like_eta(series(np.ones(10)), speed)


def test_irregular_time_rejected():
    data = series(np.ones(10)).isel(time=[0, 1, 3, 4])
    with pytest.raises(ValueError, match="uniform"):
        swot_like_eta(data, 125)
