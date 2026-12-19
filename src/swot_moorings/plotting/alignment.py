"""Native-grid before/after diagnostics for constant planar-wave alignment."""

from collections.abc import Mapping, Sequence

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.figure import Figure


def plot_wave_alignment(
    reference: xr.Dataset,
    station: xr.Dataset,
    aligned: xr.Dataset,
    fields: Sequence[str] = ("u", "v", "w"),
    *,
    reference_name: str = "S245",
    station_name: str = "L245",
    limits: Mapping[str, tuple[float, float]] | None = None,
) -> Figure:
    """Compare original and aligned observations on common axes without resampling.

    Parameters
    ----------
    reference, station, aligned : xarray.Dataset
        Reference observations, original station observations and shifted copy.
        Fields must have time and positive-up depth dimensions, or time alone
        (e.g. independently calculated isopycnal displacement). Times are UTC.
        Supply a small event window rather than the full deployment.
    fields : sequence of str
        Explicit common variables to compare; absent fields raise an error.
    reference_name, station_name : str
        Station labels.
    limits : mapping, optional
        Shared colour/y limits per field. Defaults to symmetric finite extrema
        across both stations; no amplitude normalisation is applied.

    Returns
    -------
    matplotlib.figure.Figure
        Four columns: reference and station before, reference and station after.
        Time/depth axes and colour limits are shared for each field. No files
        are written and no observational data are modified.
    """
    if not fields:
        raise ValueError("Specify at least one common observation field")
    datasets = (reference, station, reference, aligned)
    fig, axes = plt.subplots(
        len(fields),
        4,
        figsize=(16, 3 * len(fields)),
        squeeze=False,
        layout="constrained",
    )
    tmin = min(ds.time.values.min() for ds in datasets)
    tmax = max(ds.time.values.max() for ds in datasets)
    titles = (
        f"Before: {reference_name}",
        f"Before: {station_name}",
        f"After: {reference_name}",
        f"After: {station_name}",
    )
    try:
        for row, field in enumerate(fields):
            arrays = [ds[field] for ds in datasets]
            dims = set(arrays[0].dims)
            if dims not in ({"time"}, {"time", "depth"}) or any(
                set(a.dims) != dims for a in arrays
            ):
                raise ValueError(
                    f"{field}: require matching time or time/depth dimensions"
                )
            units = arrays[0].attrs.get("units", "")
            if any(a.attrs.get("units", "") != units for a in arrays):
                raise ValueError(f"{field}: station units must match")
            if limits and field in limits:
                low, high = limits[field]
            else:
                finite = np.concatenate([a.values.ravel() for a in arrays])
                finite = finite[np.isfinite(finite)]
                if not finite.size:
                    raise ValueError(f"{field}: no finite observations")
                amplitude = float(np.max(np.abs(finite))) or 1.0
                low, high = -amplitude, amplitude
            if not np.isfinite([low, high]).all() or low >= high:
                raise ValueError(f"{field}: limits must be finite and increasing")
            for col, (ax, a) in enumerate(zip(axes[row], arrays)):
                if "depth" in dims:
                    mesh = ax.pcolormesh(
                        a.time.values,
                        a.depth.values,
                        a.transpose("depth", "time").values,
                        cmap="RdBu_r",
                        vmin=low,
                        vmax=high,
                        shading="auto",
                    )
                    ax.set_ylim(
                        min(float(x.depth.min()) for x in arrays),
                        max(float(x.depth.max()) for x in arrays),
                    )
                    ax.set_ylabel("Depth [m, positive up]")
                else:
                    ax.plot(a.time.values, a.values)
                    ax.set_ylim(low, high)
                    ax.set_ylabel(f"{field} [{units}]")
                ax.set_xlim(tmin, tmax)
                ax.set_title(f"{titles[col]} — {field}")
                ax.xaxis.set_major_locator(
                    mdates.AutoDateLocator(minticks=3, maxticks=4)
                )
                ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
                ax.tick_params(axis="x", rotation=25)
                ax.set_xlabel("Time [UTC]")
            if "depth" in dims:
                fig.colorbar(
                    mesh, ax=list(axes[row]), label=f"{field} [{units}]", shrink=0.8
                )
        fig.suptitle(
            f"{station_name} shift: {aligned.attrs.get('time_shift_seconds', 0):.6f} s; "
            "constant planar wave, no parameter fitting"
        )
    except Exception:
        plt.close(fig)
        raise
    return fig
