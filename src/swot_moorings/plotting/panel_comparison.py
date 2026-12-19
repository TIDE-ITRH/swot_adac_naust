"""Notebook viewer for comparison notebook cells 18/25.

Install the optional ``viewer`` extra before importing this module. Preparation
and core package imports do not require Panel or Bokeh. No scientific processing
is performed by callbacks; the original sample order and missing values remain.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import panel as pn
import xarray as xr
from bokeh.layouts import row
from bokeh.models import (
    ColorBar,
    ColumnDataSource,
    GlyphRenderer,
    HoverTool,
    LabelSet,
    LinearColorMapper,
    Range1d,
    TapTool,
)
from bokeh.plotting import figure
from matplotlib import colormaps
from matplotlib.colors import to_hex
from matplotlib.figure import Figure
from numpy.typing import NDArray
from sfoda.utils.myproj import MyProj

from swot_moorings.comparison import ComparisonData


def _interval_edges(values: NDArray, axis: int) -> NDArray:
    """Infer midpoint/extrapolated edges, matching xarray pcolormesh intervals."""
    delta = 0.5 * np.diff(values, axis=axis)
    first = np.take(values, [0], axis=axis) - np.take(delta, [0], axis=axis)
    last = np.take(values, [-1], axis=axis) + np.take(delta, [-1], axis=axis)
    middle = np.take(values, range(values.shape[axis] - 1), axis=axis) + delta
    return np.concatenate((first, middle, last), axis=axis)


def _cell_source(swot: xr.Dataset, settings: dict[str, Any]) -> ColumnDataSource:
    """Build native cells before cropping, retaining intersecting boundary cells."""
    ssha = swot.ssha
    if ssha.ndim != 2 or min(ssha.shape) < 2:
        raise ValueError(
            "SWOT SSHA must be a two-dimensional grid with at least 2x2 cells"
        )
    lon = ssha.longitude.broadcast_like(ssha).transpose(*ssha.dims).values
    lat = ssha.latitude.broadcast_like(ssha).transpose(*ssha.dims).values
    corners = []
    for centers in (lon, lat):
        edges = _interval_edges(_interval_edges(centers, 1), 0)
        corners.append(
            np.stack(
                (edges[:-1, :-1], edges[:-1, 1:], edges[1:, 1:], edges[1:, :-1]),
                axis=-1,
            )
        )
    xs, ys = corners
    valid = np.isfinite(xs).all(axis=-1) & np.isfinite(ys).all(axis=-1)
    xmin, xmax = settings["xlims"]
    ymin, ymax = settings["ylims"]
    visible = (
        valid
        & (xs.max(axis=-1) >= xmin)
        & (xs.min(axis=-1) <= xmax)
        & (ys.max(axis=-1) >= ymin)
        & (ys.min(axis=-1) <= ymax)
    )
    indices = np.indices(ssha.shape)
    if "time" in swot:
        observed = swot.time.broadcast_like(ssha).transpose(*ssha.dims).values
        observed_text = np.datetime_as_string(
            observed.astype("datetime64[ns]"), timezone="UTC"
        )
    else:
        observed_text = np.full(ssha.shape, "unavailable")
    values = ssha.values[visible]
    return ColumnDataSource(
        data={
            "xs": list(xs[visible]),
            "ys": list(ys[visible]),
            "grid_i": indices[0][visible],
            "grid_j": indices[1][visible],
            "longitude": lon[visible],
            "latitude": lat[visible],
            "ssha": values,
            "height_text": [
                f"{v:.6f}" if np.isfinite(v) else "missing" for v in values
            ],
            "observation_time": observed_text[visible],
            "product": [str(swot.attrs.get("product", "unspecified"))] * len(values),
        },
        name="swot_cells",
        tags=[
            {
                "invalid_geometry_cells": int((~valid).sum()),
                "grid_dimensions": list(ssha.dims),
            }
        ],
    )


def _transect_sources(
    data: ComparisonData, settings: dict[str, Any]
) -> list[ColumnDataSource]:
    projection = MyProj("merc")
    sources = []
    offset = settings["nonhydro_offset"]
    for i, (values, x, y, distance) in enumerate(data.lines):
        if not all(len(v) == len(data.times) for v in (values, x, y, distance)):
            raise ValueError("Transect coordinates and values must match mapped times")
        lon, lat = projection.to_ll(x, y)
        sources.append(
            ColumnDataSource(
                data={
                    "transect_id": np.full(len(values), i),
                    "sample_id": np.arange(len(values)),
                    "longitude": np.array(lon, copy=True),
                    "latitude": np.array(lat, copy=True),
                    "distance": np.array(distance, copy=True),
                    "mapping_distance": np.array(data.lines[-1][3][::-1], copy=True),
                    "time": data.times.copy(),
                    "ssha": np.array(values, copy=True),
                    "offset": np.full(len(values), offset),
                    "displayed_ssha": values + offset,
                },
                name=f"transect_{i}",
            )
        )
        # Match the static plot's iterative floating-point addition exactly.
        offset += settings["nonhydro_increment"]
    return sources


def _mooring_source(
    data: ComparisonData, settings: dict[str, Any] | None = None
) -> ColumnDataSource:
    for name in ("eta_b", "eta_steric"):
        if data.eta[name].dims != ("time",):
            raise ValueError(f"{name} must have only the time dimension")
    if data.nh.eta_nh.dims != ("time",):
        raise ValueError("eta_nh must have only the time dimension")
    hydro = data.eta.eta_b - data.eta.eta_steric
    nh = data.nh.eta_nh.interp(time=hydro.time)
    settings = settings or {}
    offset = settings.get("pressure_offset", 0.0)
    return ColumnDataSource(
        data={
            "displayed_total": (hydro + nh).values,
            "displayed_hydro": hydro.values
            + settings.get("hydrostatic_offset", offset),
            "displayed_bottom": data.eta.eta_b.values
            + settings.get("bottom_pressure_offset", offset),
            "displayed_negative_steric": -data.eta.eta_steric.values
            + settings.get("steric_offset", offset),
            "sample_id": np.arange(data.eta.sizes["time"]),
            "time": hydro.time.values.copy(),
            "bottom": data.eta.eta_b.values.copy(),
            "negative_steric": -data.eta.eta_steric.values,
            "hydro": hydro.values,
            "nonhydro": nh.values,
            "total": (hydro + nh).values,
        },
        name="mooring",
    )


def _add_context(
    plot: figure, bathymetry: xr.Dataset, settings: dict[str, Any]
) -> GlyphRenderer:
    """Transfer contour geometry without registering a pyplot figure."""
    ds = bathymetry.assign_coords(nx=bathymetry.X, ny=bathymetry.Y).sel(
        nx=slice(*settings["xlims"]), ny=slice(*settings["ylims"])
    )
    temporary = Figure()
    ax = temporary.subplots()
    contours = ax.contour(ds.X, ds.Y, -ds.topo, settings["bathy_contours"])
    segments = []
    labels: dict[str, Any] = {"x": [], "y": [], "text": []}
    for level, paths in zip(contours.levels, contours.allsegs, strict=True):
        for path in paths:
            if len(path) < 2:
                continue
            segments.append(path)
            midpoint = path[len(path) // 2]
            labels["x"].append(float(midpoint[0]))
            labels["y"].append(float(midpoint[1]))
            labels["text"].append(f"{level:g}")
    plot.multi_line(
        xs=[p[:, 0] for p in segments],
        ys=[p[:, 1] for p in segments],
        line_color="black",
        line_width=0.5,
        name="bathymetry",
    )
    plot.add_layout(
        LabelSet(
            x="x",
            y="y",
            text="text",
            source=ColumnDataSource(labels),
            text_font_size="9px",
            background_fill_color="white",
            background_fill_alpha=0.7,
        )
    )
    temporary.clear()
    sites = settings["sites"]
    site_source = ColumnDataSource(
        {
            "site": list(sites),
            "longitude": [v[0] for v in sites.values()],
            "latitude": [v[1] for v in sites.values()],
        },
        name="sites",
    )
    renderer = plot.scatter(
        "longitude",
        "latitude",
        source=site_source,
        size=8,
        fill_color="blue",
        line_color="black",
        name="mooring_sites",
    )
    plot.add_layout(
        LabelSet(
            x="longitude",
            y="latitude",
            text="site",
            source=site_source,
            y_offset=7,
            text_font_size="10px",
        )
    )
    return renderer


def build_comparison_viewer(
    data: ComparisonData, settings: dict[str, Any]
) -> pn.Column:
    """Build a notebook Panel view of the nonhydrostatic comparison.

    Parameters
    ----------
    data : ComparisonData
        Result of ``prepare_comparison``. Inputs are not mutated.
    settings : dict
        Comparison configuration's ``plot`` section, including nonhydrostatic
        offsets, geographic limits, color limits, contour levels and sites.

    Returns
    -------
    panel.Column
        Fresh plots, hover tools, transect selector and provenance details.
        Call ``pn.extension()`` before displaying in a notebook. Python widget
        callbacks require a live kernel; hover, zoom and selection run locally.

    Notes
    -----
    Heights are metres. Naive timestamps mean UTC. Bokeh's browser datetime
    coordinates have millisecond precision; scientific arrays retain precision.
    SWOT times on the comparison axis are mapped travel times, not acquisition
    timestamps. Native map cells are neither regridded nor downsampled.
    """
    if not data.lines or len(data.times) < 2:
        raise ValueError("The viewer requires transects with at least two mapped times")
    xmin, xmax = settings["xlims"]
    ymin, ymax = settings["ylims"]
    if not (xmax > xmin and ymax > ymin):
        raise ValueError("Map limits must be increasing")
    frame_width = 320
    frame_height = max(1, round(frame_width * (ymax - ymin) / (xmax - xmin)))
    map_plot = figure(
        name="comparison_map",
        title="(a) SWOT SSHA",
        frame_width=frame_width,
        frame_height=frame_height,
        x_range=Range1d(xmin, xmax),
        y_range=Range1d(ymin, ymax),
        x_axis_label="Longitude [°E]",
        y_axis_label="Latitude [°N]",
        tools="pan,wheel_zoom,box_zoom,reset",
        match_aspect=True,
    )
    time_plot = figure(
        name="comparison_time",
        title="(b) Nonhydrostatic comparison",
        frame_width=640,
        frame_height=frame_height,
        x_axis_type="datetime",
        x_range=Range1d(data.times[-1], data.times[0]),
        x_axis_label="UTC (SWOT: mapped time; mooring: sample time)",
        y_axis_label="SSHA [m]",
        y_axis_location="right",
        tools="pan,wheel_zoom,box_zoom,reset",
    )
    time_plot.grid.grid_line_dash = "dotted"
    time_plot.xaxis.major_label_orientation = np.radians(17)
    palette = [to_hex(c) for c in colormaps["RdBu_r"](np.linspace(0, 1, 256))]
    mapper = LinearColorMapper(
        palette=palette,
        low=settings["ssha_limits"][0],
        high=settings["ssha_limits"][1],
        nan_color="#00000000",
    )
    cells = _cell_source(data.swot, settings)
    cell_renderer = map_plot.patches(
        "xs",
        "ys",
        source=cells,
        fill_color={"field": "ssha", "transform": mapper},
        line_color=None,
        name="swot_mesh",
    )
    map_plot.add_layout(ColorBar(color_mapper=mapper, title="SSHA [m]"), "below")
    sites = _add_context(map_plot, data.bathymetry, settings)
    cell_hover = HoverTool(
        name="cell_hover",
        renderers=[cell_renderer],
        tooltips=[
            ("Grid indices", "(@grid_i, @grid_j)"),
            ("Product", "@product"),
            ("Cell center [°]", "@longitude{0.000000}, @latitude{0.000000}"),
            ("SSHA [m]", "@height_text"),
            ("Observation time (UTC)", "@observation_time"),
        ],
    )
    site_hover = HoverTool(
        name="site_hover",
        renderers=[],
        tooltips=[
            ("Site", "@site"),
            ("Position [°]", "@longitude{0.000000}, @latitude{0.000000}"),
        ],
    )
    transect_tips = [
        ("Transect / sample", "@transect_id / @sample_id"),
        ("Position [°]", "@longitude{0.000000}, @latitude{0.000000}"),
        ("Sample distance [m]", "@distance{0.000}"),
        ("Mapping distance [m]", "@mapping_distance{0.000}"),
        ("Mapped time (UTC)", "@time{%F %T}"),
        ("Sampled SSHA [m]", "@ssha{0.000000}"),
        ("Display offset [m]", "@offset{0.000000}"),
        ("Displayed SSHA [m]", "@displayed_ssha{0.000000}"),
    ]
    map_markers, time_markers, time_lines = [], [], []
    for source in _transect_sources(data, settings):
        map_markers.append(
            map_plot.scatter(
                "longitude",
                "latitude",
                source=source,
                size=4,
                color="gray",
                alpha=0.5,
                selection_color="orange",
                selection_alpha=1,
                nonselection_alpha=0.15,
            )
        )
        time_lines.append(
            time_plot.line(
                "time",
                "displayed_ssha",
                source=source,
                color="#1a1a1a",
                alpha=0.5,
                line_dash="dotted",
                line_width=1,
                legend_label="ηSWOT",
            )
        )
        time_markers.append(
            time_plot.scatter(
                "time",
                "displayed_ssha",
                source=source,
                size=4,
                color="#1a1a1a",
                alpha=0.5,
                selection_color="orange",
                selection_alpha=1,
                nonselection_alpha=0.15,
                legend_label="ηSWOT",
            )
        )
    map_hover = HoverTool(
        name="map_transect_hover",
        renderers=[],
        tooltips=transect_tips,
        formatters={"@time": "datetime"},
    )
    time_hover = HoverTool(
        name="time_transect_hover",
        renderers=time_markers,
        tooltips=transect_tips,
        formatters={"@time": "datetime"},
    )
    map_plot.add_tools(
        cell_hover, site_hover, map_hover, TapTool(renderers=map_markers)
    )
    time_plot.add_tools(time_hover, TapTool(renderers=time_markers))
    mooring = _mooring_source(data, settings)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for i, (field, label) in enumerate(
        [
            ("total", "η′ (total)"),
            ("hydro", "η′h (hydrostatic)"),
            ("bottom", "η′b (bottom)"),
            ("negative_steric", "−η′s (negative steric)"),
        ]
    ):
        time_plot.line(
            "time",
            f"displayed_{field}",
            source=mooring,
            line_width=1.5 if i == 0 else 0.5,
            line_dash="solid" if i == 0 else "dashed",
            color=colors[i],
            legend_label=label,
        )
        # Invisible hit targets inspect actual samples, never interpolated lines.
        points = time_plot.scatter(
            "time",
            f"displayed_{field}",
            source=mooring,
            size=8,
            alpha=0,
            hover_alpha=1,
            hover_color=colors[i],
            legend_label=label,
        )
        tips = [
            ("Component", label),
            ("Sample", "@sample_id"),
            ("Time (UTC)", "@time{%F %T.%3N}"),
            ("Height [m]", f"@{field}{{0.000000}}"),
            ("Displayed height [m]", f"@displayed_{field}{{0.000000}}"),
        ]
        if field == "total":
            tips.extend(
                [
                    ("Hydrostatic [m]", "@hydro{0.000000}"),
                    ("Interpolated nonhydrostatic [m]", "@nonhydro{0.000000}"),
                ]
            )
        time_plot.add_tools(
            HoverTool(
                name=f"{field}_hover",
                renderers=[points],
                tooltips=tips,
                formatters={"@time": "datetime"},
            )
        )
    time_plot.legend.click_policy = "hide"
    time_plot.legend.location = "top_right"
    time_plot.legend.label_text_font_size = "10px"

    selector = pn.widgets.Select(
        label="Highlight transect",
        options={"All": -1, **{str(i): i for i in range(len(data.lines))}},
        value=-1,
        width=180,
    )
    hover_mode = pn.widgets.RadioButtonGroup(
        label="Map hover",
        options=["SWOT cells", "Transects", "Sites"],
        value="SWOT cells",
    )

    def update_hover(*_: Any) -> None:
        selected = [i for i in range(len(data.lines)) if selector.value in (-1, i)]
        map_hover.renderers = (
            [map_markers[i] for i in selected]
            if hover_mode.value == "Transects"
            else []
        )
        time_hover.renderers = [time_markers[i] for i in selected]
        cell_hover.renderers = (
            [cell_renderer] if hover_mode.value == "SWOT cells" else []
        )
        site_hover.renderers = [sites] if hover_mode.value == "Sites" else []

    def highlight(*_: Any) -> None:
        for i, (map_marker, marker, line) in enumerate(
            zip(map_markers, time_markers, time_lines, strict=True)
        ):
            alpha = (
                0.5 if selector.value == -1 else (1.0 if selector.value == i else 0.1)
            )
            for renderer in (map_marker, marker):
                renderer.glyph.fill_alpha = alpha
                renderer.glyph.line_alpha = alpha
            line.glyph.line_alpha = alpha
        if selector.value != -1:
            hover_mode.value = "Transects"
        update_hover()

    selector.param.watch(highlight, "value")
    hover_mode.param.watch(update_hover, "value")
    metadata = {
        "configuration": data.configuration,
        "display_settings": settings,
        "datasets": {
            name: getattr(data, name).attrs
            for name in ("swot", "eta", "velocity", "nh", "bathymetry")
        },
        "bottom_sensor": data.eta.eta_b.attrs,
        "map": cells.tags[0],
    }
    details = pn.Accordion(
        (
            "Sources and processing",
            pn.pane.Str(
                json.dumps(metadata, indent=2, default=str),
                styles={"white-space": "pre-wrap"},
            ),
        ),
        active=[],
    )
    return pn.Column(
        pn.Row(selector, pn.Column("Map hover", hover_mode)),
        pn.pane.Bokeh(row(map_plot, time_plot)),
        pn.pane.Markdown(
            "Hover reports samples. Tap a transect point to select it on both plots. "
            "Click legend entries to hide/show curves. **All times are UTC; SWOT curve "
            "times are travel-time mapped.** Heights and display offsets are metres. "
            "Map hover covers native cells intersecting the configured extent; "
            "invalid geometry is omitted and missing heights remain gaps."
        ),
        details,
    )
