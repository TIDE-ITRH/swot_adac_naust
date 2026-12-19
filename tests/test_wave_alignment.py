"""Geometry, direction, precision and plotting tests using synthetic observations."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer

from swot_moorings.collocation import (
    STATION_COORDINATES,
    align_wave_observations,
    calculate_propagation_delay,
    shift_time_coordinate,
)
from swot_moorings.plotting.alignment import plot_wave_alignment


def observations():
    time = np.datetime64("2023-04-28T00:00:00.123456789") + np.arange(
        100
    ) * np.timedelta64(10, "s")
    values = np.sin(np.arange(100)[None, :] / 10) * np.array([[1], [0.5]])
    return xr.Dataset(
        {"u": (("depth", "time"), values, {"units": "m/s"})},
        coords={"time": time, "depth": [-200.0, -100.0]},
    )


def test_station_geometry_and_reference():
    data = observations()
    original = data.copy(deep=True)
    result = align_wave_observations(data, "L245")
    assert result.attrs["arrival_delay_seconds"] == pytest.approx(188.5077141216)
    assert result.attrs["relative_easting_m"] == pytest.approx(292.413409479)
    assert result.attrs["relative_northing_m"] == pytest.approx(-0.835773036)
    assert result.attrs["station_separation_m"] == pytest.approx(292.414603876)
    assert result.attrs["projected_distance_m"] == pytest.approx(207.358485534)
    np.testing.assert_array_equal(
        result.time, data.time.values - np.timedelta64(188507714122, "ns")
    )
    np.testing.assert_array_equal(result.time_original, data.time)
    np.testing.assert_array_equal(result.u, data.u)
    xr.testing.assert_identical(data, original)
    np.testing.assert_array_equal(align_wave_observations(data, "S245").time, data.time)
    reverse = align_wave_observations(data, "S245", reference_station="L245")
    assert reverse.attrs["time_shift_seconds"] == pytest.approx(188.507714122)


@pytest.mark.parametrize(
    "bearing,expected", [(0, 40), (90, 60), (180, -40), (270, -60)]
)
def test_cardinal_directions(bearing, expected):
    to_geo = Transformer.from_crs(32751, 4326, always_xy=True)
    reference = to_geo.transform(500000, 8400000)
    station = to_geo.transform(500120, 8400080)
    assert calculate_propagation_delay(
        reference, station, 2.0, bearing
    ) == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize(
    "speed,bearing", [(0, 135), (-1, 135), (np.nan, 135), (1, np.inf)]
)
def test_invalid_wave(speed, bearing):
    with pytest.raises(ValueError):
        calculate_propagation_delay(
            STATION_COORDINATES["S245"], STATION_COORDINATES["L245"], speed, bearing
        )


def test_dataarray_precision_and_double_shift_rejected():
    data = observations().u
    result = shift_time_coordinate(
        data, -0.000000123, speed=1.1, bearing=135, reference_station="S245"
    )
    assert isinstance(result, xr.DataArray)
    np.testing.assert_array_equal(
        result.time, data.time.values - np.timedelta64(123, "ns")
    )
    with pytest.raises(ValueError, match="unused"):
        shift_time_coordinate(
            result, 1.0, speed=1.1, bearing=135, reference_station="S245"
        )


def test_plot_common_limits_and_axes(tmp_path):
    reference = observations()
    station = reference.assign_coords(
        time=reference.time.values + np.timedelta64(188507714122, "ns")
    )
    aligned = align_wave_observations(station, "L245")
    figure = plot_wave_alignment(
        reference, station, aligned, fields=("u",), limits={"u": (-1, 1)}
    )
    axes = figure.axes[:4]
    assert all(ax.get_xlim() == axes[0].get_xlim() for ax in axes)
    assert all(ax.get_ylim() == axes[0].get_ylim() for ax in axes)
    assert all(ax.collections[0].get_clim() == (-1, 1) for ax in axes)
    np.testing.assert_array_equal(aligned.time, reference.time)
    figure.savefig(tmp_path / "comparison.png")
    plt.close(figure)
