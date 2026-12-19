"""Optional diagnostics from steric notebook cells 6, 8–14 and 19."""

import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.figure import Figure


def plot_steric_diagnostics(source: xr.Dataset, result: xr.Dataset) -> Figure:
    """Build temperature, density, thickness and height diagnostics.

    Parameters
    ----------
    source, result : xarray.Dataset
        Reader output and steric output computed with diagnostics=True.

    Returns
    -------
    matplotlib.figure.Figure
        Unsaved figure; global styles are unchanged.
    """
    fig, axes = plt.subplots(3, 2, figsize=(12, 10), layout="constrained")
    source.Temperature.plot(ax=axes[0, 0], x="time", y="z_nom")
    result.Temperature_filled.plot(ax=axes[0, 1], x="time", y="z_nom")
    result.rho_pr.plot(ax=axes[1, 0], x="time", y="z_nom")
    axes[1, 1].plot(result.rho_background, result.z_nom)
    axes[1, 1].set(xlabel="Background density (kg m-3)", ylabel="Depth (m)")
    axes[2, 0].plot(result.layer_thickness, result.z_nom)
    axes[2, 0].set(xlabel="Layer thickness (m)", ylabel="Depth (m)")
    result.eta_steric.plot(ax=axes[2, 1])
    return fig


def plot_steric_methods(result: xr.Dataset) -> Figure:
    """Compare diagnostic methods against method 3 (cell 19).

    Parameters
    ----------
    result : xarray.Dataset
        Dataset containing method1 through method4.

    Returns
    -------
    matplotlib.figure.Figure
        Unsaved comparison retaining the notebook's method-4 baseline.
    """
    fig, ax = plt.subplots()
    for key in ("method1", "method2", "method4"):
        ax.plot(result.method3, result[key], ".", ms=0.6, label=key)
    ax.plot([-0.2, 0.2], [-0.2, 0.2], "k--")
    ax.set(xlabel="Method 3 (m)", ylabel="Diagnostic estimate (m)")
    ax.legend()
    return fig
