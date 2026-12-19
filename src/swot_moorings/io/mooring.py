"""Readers for processed mooring products used by the GRL workflows.

Extracted from comparison cells 10, 21, 28–33 and combined cells 7, 10.
These readers preserve the existing product schema, depth sign and time grid.
"""

from pathlib import Path

import numpy as np
import xarray as xr


def read_mooring(
    path: Path,
    start: np.datetime64 | None = None,
    end: np.datetime64 | None = None,
) -> xr.Dataset:
    """Load a mooring product and close its source file.

    Parameters
    ----------
    path : Path
        Sea-level, ADCP, temperature or raw IMU NetCDF product.
    start, end : numpy.datetime64, optional
        Inclusive UTC bounds. Omit for records that will be time-filtered.

    Returns
    -------
    xarray.Dataset
        Materialized data retaining original dimensions, variables and metadata.
        Naive source times are interpreted as UTC, without resampling.
    """
    with xr.open_dataset(path) as source:
        result = (
            source.sel(time=slice(start, end)).load()
            if start is not None or end is not None
            else source.load()
        )
    result.attrs.update(
        source_file=str(path.resolve()),
        time_convention="UTC; timezone-naive source timestamps interpreted as UTC",
        history=str(result.attrs.get("history", ""))
        + "\nRead mooring product without resampling or QC filtering",
    )
    return result


def read_stacked_temperature(
    path: Path,
    *,
    variable: str = "Temperature",
    start: np.datetime64 | None = None,
    end: np.datetime64 | None = None,
    temperature_units: str | None = None,
    depth_units: str | None = None,
    depth_positive: str | None = None,
    longitude: float | None = None,
    latitude: float | None = None,
) -> xr.Dataset:
    """Read the stacked product without reordering or QC (steric cell 5).

    Parameters
    ----------
    path : pathlib.Path
        Stacked mooring NetCDF.
    variable : str
        Input temperature variable, normalized to Temperature.
    start, end : numpy.datetime64, optional
        Inclusive UTC bounds.
    temperature_units, depth_units, depth_positive : str, optional
        Explicit assumptions used only for missing metadata.
    longitude, latitude : float, optional
        Explicit nominal coordinates when absent; conflicts are rejected.

    Returns
    -------
    xarray.Dataset
        Materialized Temperature(z_nom,time), optional Pressure, and site metadata.
    """
    from swot_moorings.provenance import record_processing
    from swot_moorings.steric import _temperature_contract
    from swot_moorings.validation import require_units, site_coordinates, validate_time

    with xr.open_dataset(path) as source:
        validate_time(source.time)
        fields = [variable] + (
            ["Pressure"] if "Pressure" in source and variable != "Pressure" else []
        )
        for key in ("lon_nom", "lat_nom"):
            if key in source and key not in source.coords:
                fields.append(key)
        ds = source[fields].sel(time=slice(start, end)).load()
    if variable != "Temperature":
        ds = ds.rename({variable: "Temperature"})
    require_units(
        ds.Temperature,
        {
            "degree_Celsius",
            "degrees_Celsius",
            "degrees C",
            "degC",
            "degree_C",
            "Celsius",
        },
        temperature_units,
    )
    require_units(ds.z_nom, {"m", "metres", "meters"}, depth_units)
    if ds.z_nom.attrs.get("positive", depth_positive) != "up":
        raise ValueError("z_nom must explicitly use positive='up'")
    _temperature_contract(ds.Temperature)
    for key, value in (("lon_nom", longitude), ("lat_nom", latitude)):
        if value is not None:
            if key in ds and (ds[key].ndim != 0 or float(ds[key]) != value):
                raise ValueError(f"Configured {key} conflicts with source")
            ds = ds.assign_coords({key: value})
        elif key in ds:
            ds = ds.set_coords(key)
    site_coordinates(ds)
    ds.Temperature.attrs["units"] = "degree_Celsius"
    ds.z_nom.attrs.update(units="m", positive="up")
    ds.time.attrs["timezone"] = "UTC"
    ds.attrs.update(
        source_file=str(path.resolve()),
        time_convention="Naive timestamps interpreted as UTC",
    )
    return record_processing(
        ds,
        "calc_steric_height_moorings.ipynb cell 5 reader",
        {
            "variable": variable,
            "start": start,
            "end": end,
            "temperature_units_assumption": temperature_units,
            "depth_units_assumption": depth_units,
            "depth_positive_assumption": depth_positive,
            "longitude_override": longitude,
            "latitude_override": latitude,
            "qc": "none",
        },
    )


def read_bottom_pressure(
    path: Path, *, variable: str = "BPR_Pressure", units: str | None = None
) -> xr.Dataset:
    """Read the complete BPR record, retaining the stride origin (sea-level cell 5).

    Parameters
    ----------
    path : pathlib.Path
        BPR NetCDF input.
    variable : str
        Pressure field, normalized to BPR_Pressure.
    units : str, optional
        Explicit dbar assumption only if input units are missing.

    Returns
    -------
    xarray.Dataset
        BPR_Pressure(time), with source provenance and no slicing or QC.
    """
    from swot_moorings.provenance import record_processing
    from swot_moorings.validation import require_units, validate_time

    with xr.open_dataset(path) as source:
        ds = source[[variable]].load()
    if variable != "BPR_Pressure":
        ds = ds.rename({variable: "BPR_Pressure"})
    validate_time(ds.time)
    if ds.BPR_Pressure.dims != ("time",):
        raise ValueError("BPR_Pressure must have dimensions (time,)")
    require_units(ds.BPR_Pressure, {"dbar", "decibar", "decibars"}, units)
    ds.BPR_Pressure.attrs["units"] = "dbar"
    ds.time.attrs["timezone"] = "UTC"
    ds.attrs.update(
        source_file=str(path.resolve()),
        time_convention="Naive timestamps interpreted as UTC",
    )
    return record_processing(
        ds,
        "calc_sealevel_mooring.ipynb cell 5 reader",
        {
            "variable": variable,
            "units_assumption": units,
            "qc": "none",
            "stride_origin": "original record",
        },
    )
