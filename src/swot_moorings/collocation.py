"""collocation helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from pyproj import Transformer
from sfoda.utils.myproj import MyProj

from swot_moorings.coordinates import find_new_point, gen_line_coords
from swot_moorings.interpolation import interp_swot_line

STATION_COORDINATES = {
    "S245": (123.03041737634493, -14.230653066337094),
    "L245": (123.03312786502875, -14.230660262826481),
}


def _station_separation(
    reference: tuple[float, float], station: tuple[float, float], projection: str
) -> tuple[float, float]:
    for lon, lat in (reference, station):
        if not (
            np.isfinite([lon, lat]).all() and -180 <= lon <= 180 and -90 <= lat <= 90
        ):
            raise ValueError(
                "Station coordinates must be finite WGS84 longitude/latitude"
            )
    transformer = Transformer.from_crs("EPSG:4326", projection, always_xy=True)
    crs = transformer.target_crs
    if (
        crs is None
        or not crs.is_projected
        or any(axis.unit_conversion_factor != 1 for axis in crs.axis_info)
    ):
        raise ValueError("Alignment projection must have projected axes in metres")
    x0, y0 = transformer.transform(*reference, errcheck=True)
    x1, y1 = transformer.transform(*station, errcheck=True)
    return x1 - x0, y1 - y0


def calculate_propagation_delay(
    reference: tuple[float, float],
    station: tuple[float, float],
    speed: float,
    bearing: float,
    *,
    projection: str = "EPSG:32751",
) -> float:
    """Calculate a planar wave's arrival delay at a station relative to a reference.

    Parameters
    ----------
    reference, station : tuple of float
        WGS84 (longitude, latitude) coordinates in degrees.
    speed : float
        Positive propagation speed in m/s.
    bearing : float
        Direction of propagation clockwise from north in degrees, applied to
        projected easting/northing. No convergence correction or fitting is used.
    projection : str, default 'EPSG:32751'
        Local metric projection; use an appropriate CRS for other regions.

    Returns
    -------
    float
        Signed seconds, (dx*sin(bearing) + dy*cos(bearing))/speed. Positive means
        the station observes the wave later and must shift backwards to align.
    """
    if not np.isfinite([speed, bearing]).all() or speed <= 0:
        raise ValueError(
            "Propagation requires finite bearing and positive finite speed"
        )
    dx, dy = _station_separation(reference, station, projection)
    angle = np.deg2rad(bearing % 360)
    return float((dx * np.sin(angle) + dy * np.cos(angle)) / speed)


def shift_time_coordinate[Observation: (xr.Dataset, xr.DataArray)](
    data: Observation,
    shift_seconds: float,
    *,
    speed: float,
    bearing: float,
    reference_station: str,
    original_coordinate: str = "time_original",
) -> Observation:
    """Shift timestamps without resampling or altering observations.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        Observations on a one-dimensional UTC datetime coordinate named time.
    shift_seconds : float
        Signed shift added to time, rounded to the nearest nanosecond.
    speed, bearing : float
        Positive wave speed (m/s) and propagation bearing clockwise from north.
    reference_station : str
        Reference station name recorded in processing metadata.
    original_coordinate : str, default 'time_original'
        New auxiliary coordinate storing original timestamps. Existing names
        are rejected to prevent accidental repeated alignment.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        Independent copy with unchanged measurements, retained original times,
        applied shift and wave parameters in attributes. Naive times mean UTC.
    """
    from swot_moorings.validation import validate_time

    validate_time(data.time)
    if not np.isfinite([shift_seconds, speed, bearing]).all() or speed <= 0:
        raise ValueError(
            "Shift and bearing must be finite; wave speed must be positive"
        )
    if (
        not reference_station
        or not original_coordinate
        or original_coordinate in data.coords
        or original_coordinate in data.dims
    ):
        raise ValueError(
            "Require a reference station and an unused original-time coordinate"
        )
    if isinstance(data, xr.Dataset) and original_coordinate in data:
        raise ValueError(
            "Original-time coordinate would overwrite an existing variable"
        )
    original = data.time.values.copy()
    nanoseconds = original.astype("datetime64[ns]")
    if np.any(nanoseconds.astype(original.dtype) != original):
        raise ValueError("Timestamps cannot be represented exactly as datetime64[ns]")
    shift_ns = round(float(shift_seconds) * 1e9)
    limits = np.iinfo(np.int64)
    if (
        not limits.min <= shift_ns <= limits.max
        or not limits.min
        < int(nanoseconds.astype(np.int64).min()) + shift_ns
        <= int(nanoseconds.astype(np.int64).max()) + shift_ns
        <= limits.max
    ):
        raise ValueError("Time shift exceeds the datetime64[ns] range")
    result = data.copy(deep=True).assign_coords(
        {
            "time": ("time", nanoseconds + np.timedelta64(shift_ns, "ns")),
            original_coordinate: ("time", original),
        },
    )
    result.time.attrs.update(data.time.attrs)
    result.time.attrs["timezone"] = "UTC"
    result[original_coordinate].attrs.update(data.time.attrs)
    result[original_coordinate].attrs.update(
        long_name="Original observation timestamp before wave alignment", timezone="UTC"
    )
    applied = shift_ns / 1e9
    message = (
        f"Planar-wave alignment to {reference_station}: timestamp shift={applied:.9f} s; "
        f"speed={speed:g} m/s; propagation bearing={bearing % 360:g} degrees clockwise from north; "
        "constant speed and direction, no parameter optimization; samples unchanged"
    )
    result.attrs.update(
        time_shift_seconds=applied,
        propagation_speed_m_s=float(speed),
        propagation_bearing_degrees=float(bearing % 360),
        reference_station=reference_station,
        history=str(data.attrs.get("history", "")) + "\n" + message,
    )
    return result


def align_wave_observations[Observation: (xr.Dataset, xr.DataArray)](
    data: Observation,
    station: str,
    *,
    reference_station: str = "S245",
    speed: float = 1.1,
    bearing: float = 135.0,
    stations: Mapping[str, tuple[float, float]] | None = None,
    projection: str = "EPSG:32751",
) -> Observation:
    """Align one station to a configurable reference using a constant planar wave.

    Parameters
    ----------
    data : xarray.Dataset or xarray.DataArray
        UTC observations; values and input object are never modified.
    station, reference_station : str
        Names in the station mapping. The reference receives a zero time shift.
    speed, bearing : float
        Wave speed in m/s and propagation bearing clockwise from north.
    stations : mapping, optional
        WGS84 coordinates by station; defaults to the supplied S245/L245 positions.
    projection : str
        Metric CRS used for the separation calculation (default UTM 51S).

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        Shifted copy with time_original and geometry/wave metadata. No resampling.
    """
    coordinates = STATION_COORDINATES if stations is None else stations
    delay = calculate_propagation_delay(
        coordinates[reference_station],
        coordinates[station],
        speed,
        bearing,
        projection=projection,
    )
    dx, dy = _station_separation(
        coordinates[reference_station], coordinates[station], projection
    )
    result = shift_time_coordinate(
        data, -delay, speed=speed, bearing=bearing, reference_station=reference_station
    )
    result.attrs.update(
        station=station,
        alignment_crs=projection,
        relative_easting_m=float(dx),
        relative_northing_m=float(dy),
        station_separation_m=float(np.hypot(dx, dy)),
        projected_distance_m=delay * speed,
        arrival_delay_seconds=delay,
        reference_longitude=coordinates[reference_station][0],
        reference_latitude=coordinates[reference_station][1],
        station_longitude=coordinates[station][0],
        station_latitude=coordinates[station][1],
    )
    return result


def align_bottom_sensor(
    ds: xr.Dataset,
    site: str,
    speed: float = 1.1,
    bearing: float = 135.0,
    *,
    enabled: bool = True,
    reference_station: str = "S245",
    sensor_station: str = "L245",
    stations: Mapping[str, tuple[float, float]] | None = None,
    projection: str = "EPSG:32751",
) -> xr.Dataset:
    """Align S245 eta_b with the mooring, returning a nonmutating copy.

    Parameters
    ----------
    ds : xr.Dataset
        Filtered record with eta_b(time), using UTC timestamps.
    site : str
        Analysis mooring name. Only the configured reference site's eta_b shifts.
    speed, bearing : float
        Wave speed (m/s) and explicit propagation bearing clockwise from north.
    enabled : bool
        False returns an independent, unchanged copy.
    reference_station, sensor_station : str
        Reference and bottom-sensor station names, default S245 and L245.
    stations : mapping, optional
        Explicit WGS84 station coordinates, otherwise the supplied station pair.
    projection : str
        Projected metric CRS, default EPSG:32751.

    Returns
    -------
    xr.Dataset
        eta_b shifted backwards by projected separation/speed, then linearly
        interpolated onto the reference grid without extrapolation. Original and
        shifted native sensor times are retained on bottom_sensor_sample.
        Other fields and the common time coordinate remain unchanged.
    """
    out = ds.copy(deep=True)
    if site != reference_station or not enabled:
        return out
    if "bottom_sensor_sample" in ds.dims or "eta_b_time_original" in ds:
        raise ValueError("Bottom sensor has already been aligned")
    shifted = align_wave_observations(
        ds.eta_b,
        sensor_station,
        reference_station=reference_station,
        speed=speed,
        bearing=bearing,
        stations=stations,
        projection=projection,
    )
    out["eta_b"] = shifted.drop_vars("time_original").interp(time=ds.time)
    out = out.assign_coords(
        eta_b_time_original=("bottom_sensor_sample", shifted.time_original.values),
        eta_b_time_shifted=("bottom_sensor_sample", shifted.time.values),
    )
    out.eta_b_time_original.attrs.update(shifted.time_original.attrs)
    out.eta_b_time_shifted.attrs.update(shifted.time.attrs)
    out.eta_b.attrs.update(shifted.attrs)
    message = "Bottom sensor aligned after filtering, then interpolated to reference times without extrapolation"
    out.eta_b.attrs["history"] += "\n" + message
    out.attrs.update(
        {
            key: value
            for key, value in shifted.attrs.items()
            if key
            in {
                "time_shift_seconds",
                "propagation_speed_m_s",
                "propagation_bearing_degrees",
                "reference_station",
                "alignment_crs",
                "relative_easting_m",
                "relative_northing_m",
                "station_separation_m",
                "projected_distance_m",
                "arrival_delay_seconds",
                "reference_longitude",
                "reference_latitude",
                "station_longitude",
                "station_latitude",
            }
        }
    )
    out.attrs["history"] = (
        str(ds.attrs.get("history", ""))
        + "\n"
        + str(shifted.attrs["history"])
        + "\n"
        + message
    )
    return out


def build_transects(
    ssha: xr.DataArray, settings: dict[str, Any]
) -> list[tuple[NDArray, NDArray, NDArray, NDArray]]:
    """Generate parallel transects using the origin line in cell 11.

    Parameters
    ----------
    ssha : xr.DataArray
        Sea-surface height anomaly in metres with geographic coordinates.
    settings : dict[str, Any]
        Explicit processing or plotting settings; defaults and units follow the source cells.

    Returns
    -------
    list[tuple[NDArray, NDArray, NDArray, NDArray]]
        Result of the operation described above, preserving source ordering.
    """
    projection = MyProj("merc")
    x0, y0 = projection(settings["longitude"], settings["latitude"])
    x1, y1 = find_new_point(
        x0, y0, settings["origin_distance"], settings["origin_bearing"]
    )
    x, y = gen_line_coords(x0, x1, y0, y1, settings["origin_dx"])
    lon, lat = projection.to_ll(x, y)
    lines = [
        interp_swot_line(
            ssha, lo, la, settings["distance"], settings["bearing"], settings["dx"]
        )
        for lo, la in zip(lon, lat, strict=True)
    ]
    if len({len(line[0]) for line in lines}) != 1:
        raise ValueError("Transect lengths differ; adjust geometry or spacing")
    return lines


def transect_times(distance: NDArray, time: np.datetime64, speed: float) -> NDArray:
    """Reverse distances and truncate travel time to whole seconds (cell 13).

    Parameters
    ----------
    distance : NDArray
        Projected distance in metres.
    time : np.datetime64
        UTC observation time.
    speed : float
        Positive traveling-wave speed in metres per second.

    Returns
    -------
    NDArray
        Calculated array with the source algorithm and axis conventions.
    """
    if speed <= 0:
        raise ValueError("Wave speed must be positive")
    return time + (distance[::-1] / speed).astype("timedelta64[s]")
