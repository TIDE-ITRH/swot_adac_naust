"""swot helpers extracted from the SWOT/mooring scripts.

See docs/swot_mooring_provenance.md for notebook cells and source hashes.
"""

from __future__ import annotations

import xarray as xr

from swot_moorings.interpolation import interp_expert_to_unsmoothed


def corrected_ssha(ds: xr.Dataset, expert: xr.Dataset) -> xr.DataArray:
    """Apply the exact L2 correction signs from cell 6 without QC filtering.

    Parameters
    ----------
    ds : xr.Dataset
        Input dataset; original coordinate ordering and metadata are retained unless documented.
    expert : xr.Dataset
        Selected Expert correction fields on their original geographic grid.

    Returns
    -------
    xr.DataArray
        Computed field on the original or explicitly selected coordinates.
    """
    result = ds["ssh_karin_2"] - ds["mean_sea_surface_cnescls"]
    for name, sign in [
        ("height_cor_xover", 1),
        ("ocean_tide_fes", -1),
        ("solid_earth_tide", -1),
        ("internal_tide_hret", -1),
        ("pole_tide", -1),
        ("dac", -1),
    ]:
        correction = interp_expert_to_unsmoothed(
            expert.longitude.values,
            expert.latitude.values,
            expert[name].values,
            ds.longitude.values,
            ds.latitude.values,
        )
        result = result + sign * correction
    result.name = "ssha"
    result.attrs.update(
        units="m",
        source="notebook cell 6",
        history="SSH + crossover - MSS - ocean/solid/internal/pole tides - DAC",
    )
    return result


def corrected_combined_ssha(
    ds: xr.Dataset, expert: xr.Dataset, ssh_variable: str
) -> xr.DataArray:
    """Apply combined notebook cell 5 corrections in their original order.

    Parameters
    ----------
    ds, expert : xarray.Dataset
        Selected swath and Expert corrections.
    ssh_variable : str
        Explicit source variable; legacy combined configuration uses SSHA.

    Returns
    -------
    xarray.DataArray
        Corrected height without changing inputs or resolving the legacy ambiguity.
    """
    ssha = ds[ssh_variable].copy(deep=True)
    for name, sign in [
        ("height_cor_xover", 1),
        ("solid_earth_tide", -1),
        ("ocean_tide_fes", -1),
        ("internal_tide_hret", -1),
        ("pole_tide", -1),
        ("dac", -1),
    ]:
        correction = interp_expert_to_unsmoothed(
            expert.longitude.values,
            expert.latitude.values,
            expert[name].values,
            ds.longitude.values,
            ds.latitude.values,
        )
        ssha = ssha + sign * correction
        if name == "height_cor_xover":
            ssha = ssha - ds["mean_sea_surface_cnescls"]
    return ssha
