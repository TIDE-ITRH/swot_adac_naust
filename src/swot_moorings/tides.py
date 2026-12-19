"""Offline tide prediction and attachment (sea-level notebook cells 12–13, 18)."""

import hashlib
import json
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

from swot_moorings.provenance import record_processing
from swot_moorings.validation import require_units, site_coordinates, validate_time


def predict_fes_tide(
    model_files: Sequence[Path],
    longitude: float,
    latitude: float,
    time: xr.DataArray,
    *,
    model: str,
    minor: bool,
    method: str = "linear",
    delta_file: Path | None = None,
    predictor: Callable[..., Any] | None = None,
) -> xr.Dataset:
    """Predict at one site with pyTMD v3 and local time corrections.

    Parameters
    ----------
    model_files : sequence of pathlib.Path
        Explicit local FES elevation constituent files.
    longitude, latitude : float
        WGS84 coordinates in degrees, longitude -180..180.
    time : xarray.DataArray
        Increasing UTC timestamps; seconds and sub-seconds retained.
    model : str
        User-supplied model/asset identifier.
    minor : bool
        Explicit minor inference policy. Insufficient constituents raise errors.
    method : str
        Harmonic interpolation, linear or nearest; no extrapolation.
    delta_file : pathlib.Path, optional
        Local TT-UT1 table. Default is the installed timescale table, hashed
        in provenance. No network update is performed.
    predictor : callable, optional
        Test adapter matching pyTMD.predict.time_series(t, dataset, **kwargs).

    Returns
    -------
    xarray.Dataset
        z_tide(lon,time) in metres, with scalar lat_nom and model provenance.
    """
    import pyTMD.predict
    import timescale.time
    import timescale.utilities

    from swot_moorings.io.fes import extract_fes_constants

    validate_time(time)
    constants = extract_fes_constants(
        model_files, longitude, latitude, model=model, method=method
    )
    hc = constants.amplitude.values[0] * np.exp(
        -1j * np.deg2rad(constants.phase.values[0])
    )
    local = xr.Dataset(
        {
            str(c): xr.DataArray(value, attrs={"units": "m"})
            for c, value in zip(constants.constituent.values, hc, strict=True)
        },
        attrs={"group": "z"},
    )
    days = np.asarray(
        (time.values - np.datetime64("1992-01-01T00:00:00")) / np.timedelta64(1, "D"),
        dtype=float,
    )
    delta_path = Path(
        delta_file or timescale.utilities.get_data_path(["data", "merged_deltat.data"])
    ).resolve(strict=True)
    delta = timescale.time.interpolate_delta_time(delta_path, days)
    backend = predictor or pyTMD.predict.time_series
    prediction = backend(days, local, deltat=delta, corrections="FES")
    if minor:
        prediction = prediction + pyTMD.predict.infer_minor(
            days, local, deltat=delta, corrections="FES", raise_exception=True
        )
    values = np.asarray(prediction).reshape(-1)
    if values.size != time.size:
        raise ValueError("Tide predictor returned an unexpected shape")
    result = xr.Dataset(
        {"z_tide": (("lon", "time"), values[None, :], {"units": "m"})},
        coords={"lon": [longitude], "lat_nom": latitude, "time": time.values},
        attrs={**constants.attrs, "timescale_version": version("timescale")},
    )
    result.time.attrs["timezone"] = "UTC"
    return record_processing(
        result,
        "calc_sealevel_mooring.ipynb cells 12–13; pyTMD v3 adapter",
        {
            "minor": minor,
            "corrections": "FES",
            "delta_file": delta_path,
            "delta_sha256": hashlib.sha256(delta_path.read_bytes()).hexdigest(),
            "time_epoch": "1992-01-01T00:00:00 UTC",
            "predictor": "pyTMD.predict.time_series"
            if predictor is None
            else "injected predictor",
        },
    )


def attach_tide(
    ds: xr.Dataset, tide: xr.Dataset, *, variable: str = "z_tide"
) -> xr.Dataset:
    """Attach an exactly aligned single-site tide without broadcasting (cell 18).

    Parameters
    ----------
    ds : xarray.Dataset
        Sea-level components with nominal site coordinates.
    tide : xarray.Dataset
        Predicted or precomputed tide with metre units, model provenance and
        dimensions (time,) or (lon,time), with one longitude only.
    variable : str
        Tide field to attach as eta_tide_fes.

    Returns
    -------
    xarray.Dataset
        Components unchanged; eta_tide_fes(lon,time) supports isel(lon=0).
    """
    validate_time(ds.time)
    validate_time(tide.time)
    if not np.array_equal(ds.time.values, tide.time.values):
        raise ValueError("Tide timestamps must exactly match the steric grid")
    lon, lat = site_coordinates(ds)
    field = tide[variable]
    require_units(field, {"m"})
    if not tide.attrs.get("model"):
        raise ValueError(
            "Tide Dataset requires model provenance (use 'unresolved' if unknown)"
        )
    if field.dims == ("lon", "time"):
        if (
            field.sizes["lon"] != 1
            or "lon" not in tide.coords
            or not np.isclose(float(tide.lon[0]), lon, rtol=0, atol=1e-8)
        ):
            raise ValueError("Tide must represent the same single longitude")
        field = field.isel(lon=0, drop=True)
    elif field.dims != ("time",):
        raise ValueError("Tide must have dimensions (time,) or (lon,time)")
    for name, value in (("lon_nom", lon), ("lat_nom", lat)):
        if (
            name not in tide
            or tide[name].ndim != 0
            or not np.isclose(float(tide[name]), value, rtol=0, atol=1e-8)
        ):
            # Longitude is also carried by the supported legacy lon dimension.
            if (
                name == "lon_nom"
                and name not in tide
                and "lon" in tide.coords
                and tide.lon.size == 1
                and np.isclose(float(tide.lon[0]), lon, rtol=0, atol=1e-8)
            ):
                continue
            raise ValueError(f"Tide requires matching scalar {name} metadata")
    out = ds.copy(deep=True)
    out["eta_tide_fes"] = xr.DataArray(
        field.values[None, :],
        dims=("lon", "time"),
        coords={"lon": [lon], "time": ds.time},
        attrs={
            **field.attrs,
            "long_name": "tidal sea-level contribution",
            "model": tide.attrs["model"],
        },
    )
    out.attrs["tide_provenance"] = json.dumps(
        dict(tide.attrs), default=str, sort_keys=True
    )
    return record_processing(
        out,
        "calc_sealevel_mooring.ipynb cell 18 tide attachment",
        {
            "variable": variable,
            "alignment": "exact timestamps and site; no interpolation",
        },
    )
