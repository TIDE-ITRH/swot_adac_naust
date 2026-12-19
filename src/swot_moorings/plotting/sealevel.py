"""Sea-level component diagnostics from notebook cells 11 and 14–16."""

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.figure import Figure


def plot_sealevel_components(ds: xr.Dataset) -> Figure:
    """Plot original component signs and predicted tide.

    Parameters
    ----------
    ds : xarray.Dataset
        Complete generated sea-level product.

    Returns
    -------
    matplotlib.figure.Figure
        Unsaved figure without global style changes.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    for name in ("eta", "eta_b", "eta_steric", "eta_a"):
        ax.plot(ds.time, ds[name], label=name)
    ax.plot(ds.time, ds.eta_tide_fes.isel(lon=0), label="FES tide")
    ax.set_ylabel("Height (m)")
    ax.legend()
    return fig


def plot_detided_components(ds: xr.Dataset) -> Figure:
    """Plot detided eta/bottom and negative steric/atmosphere (cell 16).

    Parameters
    ----------
    ds : xarray.Dataset
        Complete generated sea-level product.

    Returns
    -------
    matplotlib.figure.Figure
        Unsaved diagnostic with notebook display signs preserved.
    """
    fig, ax = plt.subplots(figsize=(10, 4))
    tide = ds.eta_tide_fes.isel(lon=0)
    for label, values in (
        ("eta - tide", ds.eta - tide),
        ("bottom - tide", ds.eta_b - tide),
        ("-steric", -ds.eta_steric),
        ("-atmosphere", -ds.eta_a),
    ):
        ax.plot(ds.time, values, label=label)
    ax.set_ylabel("Height (m)")
    ax.legend()
    return fig
