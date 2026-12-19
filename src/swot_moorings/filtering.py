"""filtering helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from numpy.typing import NDArray
from scipy import signal


def filt(
    values: Any, period: Any, dt: float, *, btype: str = "high", order: int = 8
) -> NDArray:
    """Butterworth SOS forward/backward filter along time (utils.py:100–119).

    Parameters
    ----------
    values : Any
        Input samples, with time on the last axis for temporal filtering.
    period : Any
        Filter period(s) in the same time units as dt.
    dt : float
        Assumed uniform sample interval; no implicit resampling is performed.
    btype : str
        SciPy Butterworth filter kind, preserving the original high/low/band choice.
    order : int
        Butterworth filter order.

    Returns
    -------
    NDArray
        Calculated array with the source algorithm and axis conventions.
    """
    wn = 2 * dt / np.asarray(period)
    sos = signal.butter(order, wn, btype=btype, output="sos")
    return signal.sosfiltfilt(sos, values, axis=-1)


def smooth_depth(values: NDArray, nsmooth: int = 5) -> NDArray:
    """Zero-fill NaNs and boxcar-smooth the first (depth) axis.

    Parameters
    ----------
    values : numpy.ndarray
        Two-dimensional depth-by-time values. Input is copied before filling NaNs.
    nsmooth : int, default 5
        Number of depth bins in the normalized boxcar; boundaries are zero padded.

    Returns
    -------
    numpy.ndarray
        Same-shaped smoothed values. Source: comparison cell 20, combined cell 9.
    """
    copied = values.copy()
    copied[np.isnan(copied)] = 0
    return signal.convolve2d(copied, np.ones((nsmooth, 1)) / nsmooth, mode="same")


def swot_like_eta(total: xr.DataArray, wave_speed: float) -> xr.DataArray:
    """Boxcar-average total sea level over the travel time across 500 metres.

    Parameters
    ----------
    total : xarray.DataArray
        Total sea level in metres on a uniform, increasing UTC time coordinate.
        Must have only the time dimension and at least two samples.
    wave_speed : float
        Positive wave speed in m/s, matching the SWOT distance-to-time mapping.

    Returns
    -------
    xarray.DataArray
        ``eta_swot_like`` with unchanged timestamps and a centred boxcar of
        duration 500 / wave_speed seconds. Samples represent constant values
        over time bins centred on their timestamps. Fractional endpoint-bin
        weights retain the exact duration without rounding to whole samples or
        introducing a phase shift. Incomplete windows and windows containing
        nonfinite samples are NaN; there is no padding or gap interpolation.
        Input values and attributes are not modified.
    """
    from swot_moorings.validation import validate_time

    if total.dims != ("time",) or total.sizes["time"] < 2:
        raise ValueError("Total eta must have only time and at least two samples")
    validate_time(total.time)
    if not np.isfinite(wave_speed) or wave_speed <= 0:
        raise ValueError("wave_speed must be finite and positive")
    intervals = np.diff(total.time.values) / np.timedelta64(1, "s")
    dt = float(intervals[0])
    if not np.allclose(intervals, dt, rtol=1e-9, atol=1e-9):
        raise ValueError("SWOT-like eta requires uniformly sampled time")
    duration = 500.0 / wave_speed
    values = np.asarray(total.values, dtype=float)
    filtered = np.full(values.shape, np.nan)
    # No complete window can exist when its support exceeds the record.
    if np.isfinite(duration) and duration <= len(values) * dt:
        radius = int(np.ceil(max(0.0, (duration / dt - 1) / 2)))
        centres = np.arange(-radius, radius + 1) * dt
        weights = (
            np.minimum(centres + dt / 2, duration / 2)
            - np.maximum(centres - dt / 2, -duration / 2)
        ) / duration
        finite = np.isfinite(values)
        filtered = signal.convolve(
            np.where(finite, values, 0), weights, mode="same", method="direct"
        )
        counts = signal.convolve(
            finite.astype(int),
            np.ones(len(weights), dtype=int),
            mode="same",
            method="direct",
        )
        filtered[counts != len(weights)] = np.nan
    result = total.copy(deep=True, data=filtered).rename("eta_swot_like")
    result.attrs.update(
        long_name="SWOT-like total sea level",
        units="m",
        boxcar_window_seconds=duration,
        spatial_window_m=500.0,
        wave_speed_m_s=float(wave_speed),
        history=str(total.attrs.get("history", ""))
        + f"\nCentred 500 m boxcar ({duration:.9f} s at {wave_speed:g} m/s); "
        "fractional endpoint-bin weights; incomplete or nonfinite windows masked",
    )
    return result
