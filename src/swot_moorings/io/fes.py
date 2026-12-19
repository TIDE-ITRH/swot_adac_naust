"""Extract local gridded FES harmonics using the pyTMD v3 Dataset API."""

from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyTMD.io
import xarray as xr
from numpy.typing import ArrayLike

from swot_moorings.provenance import record_processing


def extract_fes_constants(
    model_files: Sequence[Path],
    longitude: ArrayLike,
    latitude: ArrayLike,
    *,
    model: str,
    group: str = "z",
    method: str = "linear",
) -> xr.Dataset:
    """Interpolate local FES NetCDF harmonics to paired geographic points.

    Parameters
    ----------
    model_files : sequence of pathlib.Path
        One uncompressed gridded FES NetCDF per constituent. Filenames must
        identify constituents using pyTMD conventions (e.g. m2_fes2022.nc).
    longitude, latitude : array_like
        Paired scalar or one-dimensional coordinates in degrees, WGS84.
    model : str
        User-supplied asset/version identifier, recorded without verification.
    group : {'z', 'u', 'v'}
        Elevation, eastward velocity or northward velocity.
    method : {'linear', 'nearest'}
        Complex harmonic interpolation. No spatial extrapolation is performed.

    Returns
    -------
    xarray.Dataset
        Amplitude and Greenwich phase lag on (point, constituent), in metres
        or metres per second and degrees. Invalid model cells remain NaN.

    Notes
    -----
    Adapted from ../nwa_swot_tides/nwatides/fes.py functions
    load_tidal_amplitudes_np and get_dirs_scale, not extracted from a notebook.
    Units are converted from asset metadata rather than assumed centimetres.
    pyTMD masks cells with both zero amplitude and zero phase.
    """
    lon = np.atleast_1d(np.asarray(longitude, dtype=float))
    lat = np.atleast_1d(np.asarray(latitude, dtype=float))
    if lon.ndim != 1 or lon.shape != lat.shape or not lon.size:
        raise ValueError("Longitude and latitude must be nonempty paired 1-D arrays")
    if not np.all(np.isfinite(lon)) or not np.all(np.isfinite(lat)):
        raise ValueError("Coordinates must be finite")
    if np.any(np.abs(lon) > 180) or np.any(np.abs(lat) > 90):
        raise ValueError("Longitude must be -180..180 and latitude -90..90")
    if group not in {"z", "u", "v"} or method not in {"linear", "nearest"}:
        raise ValueError("Unsupported FES group or interpolation method")
    paths = [Path(p).expanduser().resolve(strict=True) for p in model_files]
    if not paths or not model.strip():
        raise ValueError("Supply model files and a model asset identifier")
    units = "m" if group == "z" else "m s-1"
    target_units = "m" if group == "z" else "m/s"
    values = []
    names = []
    # Process constituents separately to bound memory consumption.
    for path in paths:
        with pyTMD.io.FES.open_fes_dataset(
            path, group=group, format="netcdf", chunks={}
        ) as source:
            names_in_file = source.tmd.constituents
            if len(names_in_file) != 1 or names_in_file[0] in names:
                raise ValueError("Each file must identify one distinct constituent")
            name = names_in_file[0]
            sampled = source.tmd.interp(
                xr.DataArray(lon, dims="point"),
                xr.DataArray(lat, dims="point"),
                method=method,
                extrapolate=False,
            ).tmd.to_units(target_units)
            values.append(sampled[name].compute().values)
            names.append(name)
    harmonics = np.stack(values, axis=-1)
    result = xr.Dataset(
        {
            "amplitude": (("point", "constituent"), np.abs(harmonics)),
            "phase": (("point", "constituent"), (-np.angle(harmonics, deg=True)) % 360),
        },
        coords={
            "longitude": ("point", lon),
            "latitude": ("point", lat),
            "constituent": names,
        },
        attrs={"model": model, "group": group, "pyTMD_version": version("pytmd")},
    )
    result.amplitude.attrs = {"units": units, "long_name": "Tidal harmonic amplitude"}
    result.phase.attrs = {
        "units": "degrees",
        "long_name": "Greenwich phase lag",
        "convention": "h = amplitude * exp(-1j * phase * pi/180)",
    }
    result.longitude.attrs = {"standard_name": "longitude", "units": "degrees_east"}
    result.latitude.attrs = {"standard_name": "latitude", "units": "degrees_north"}
    return record_processing(
        result,
        "Extract local FES harmonics with pyTMD v3",
        {
            "source_files": paths,
            "model": model,
            "group": group,
            "method": method,
            "extrapolate": False,
            "source_implementation": "../nwa_swot_tides/nwatides/fes.py:load_tidal_amplitudes_np",
        },
    )
