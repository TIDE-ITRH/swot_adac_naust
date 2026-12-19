# SWOT–mooring SSH comparison

The scripts are now CLI wrappers around the installed `swot_moorings` package.
See [module usage and migration notes](../docs/swot_mooring_modules.md) for
imports, reader contracts and the new JSON run manifests. The scientific and
notebook provenance notes below continue to apply.

`config/figure3.toml` now uses the cycle 504 L2 version D Unsmoothed granule.
Set `[swot]` `cycle` and `satpass` to select another granule. `inputs.swot`
substitutes `{cycle}` and `{satpass}` as three-digit numbers and uses a wildcard
for timestamps. Exactly one file must match; exact filenames also remain supported.
Version D uses `ssha_karin_2 + height_cor_xover` directly and needs no Expert
file; it does not subtract MSS or tides again. Its `time_index = [100]` selects
an along-track time after strict geographic subsetting, with no latitude padding.
Use `swot.time_utc` to override that selection. Legacy `version = "L2"` still
requires an Expert file and retains its original corrections; L3 is unchanged.
Other paths reproduce the
notebook archive locations; adjust them for your machine. Paths are absolute or
relative to the TOML file, not the working directory. Run from the repository root:

```sh
uv sync
uv run python scripts/compare_swot_mooring_ssh_grl.py config/figure3.toml
```

Figure 3 explicitly enables `[alignment]` for the S245/L245 bottom sensor pair.
The supplied coordinates are projected into EPSG:32751; separation projected
onto bearing 135 degrees at 1.1 m/s gives a 188.507714 s arrival delay.
L245 timestamps shift backwards by that delay. These parameters are independent
of transect geometry and other wave-speed settings. Figure 4 disables alignment.
Detiding/filtering precede alignment, then linear interpolation returns `eta_b`
to the S245 grid before windowing. Unsupported edges become NaN. Original native
sensor times are retained as auxiliary coordinates. See [wave alignment](../docs/wave_alignment.md).

Individual plot-only `hydrostatic_offset`, `bottom_pressure_offset` and
`steric_offset` (metres) fall back to `pressure_offset`. The steric offset is
added after negating steric height; calculated total sea level is unchanged.

Use `--help` for CLI usage. Configuration contains the geographic subset, input
files, swath group/product level, time index, wave speeds, transect geometry,
filter parameters, depth/rotation settings, site coordinates, plot limits and
output options. Python 3.12 is required. Dependencies and development tools are
recorded in the root `pyproject.toml` and `uv.lock`; sfoda is pinned to the source
revision installed when extracting the notebook. No authentication is performed.

By default the script produces hydrostatic and nonhydrostatic comparison PNGs,
an SSH/backscatter overview, a transect diagnostic and a vertical-acceleration
height diagnostic. The principal nonhydrostatic filename retains the notebook's
`SWOT_mooring_ssha_comparison_<t1>_<t2>_highpass_v2.png` convention. Output defaults
to `outputs/compare_swot_mooring/`; repeat runs replace matching figure files.
`output.show = false` uses a noninteractive backend. Disable `output.diagnostics`
to save only the two comparison figures. Raw inputs are opened read-only.

With `inputs.temperature` configured and `output.diagnostics = true`, the workflow
also writes `acceleration_terms_<start>_<end>_highpass.png`. Its three panels show
(a) the three depth-integrated nonhydrostatic pressure-head terms and their sum
in metres, (b) prepared vertical velocity in m/s, and (c) the summed vertical
acceleration `dw/dt - u_rotated/c * dw/dt + w * dw/dz` in m/s² before depth
integration. Panels (b) and (c) overlay black temperature contours on the native
temperature time/depth grid; no extra temperature interpolation or velocity
smoothing is applied. Depth is positive upward and timestamps are UTC.

`config/figure3.toml` includes the S245 temperature input and
`[plot.nonhydrostatic_diagnostics]` settings for figure size, depth/colour limits,
temperature variable and isotherm levels. The temperature depth dimension is
inferred from its two-dimensional field, or specified with `temperature_depth`.
The default velocity palette is `PuOr`, matching the combined mooring plot;
summed acceleration uses `RdBu` with limits ±0.001 m/s². Other comparison configs
can enable this figure by adding `inputs.temperature`; without that input their
existing diagnostics remain available. Disabling diagnostics avoids loading the
temperature file. This is a new diagnostic arrangement; the calculation retains
the signs, rotation, wave speed and depth selection of source cells 22 and 24.

The optional `[momentum]` workflow reproduces the exploratory momentum estimate.
Its defaults (0.85 m/s, 35 degrees, -12 m) deliberately retain cell 34's active
values, which differ from the main mode-1 comparison. Review these before enabling
it for a particular event. `[raw_velocity]` enables filtered raw velocity/IMU
plots and cumulative acceleration only when an explicit `inputs.raw_velocity`
is supplied. The notebook does not define that input filename.

## Extraction provenance

Source: `NOTEBOOKS/compare_swot_mooring_ssh_grl.ipynb` at repository revision
`2780449`. Cell numbers are 1-based JSON positions, including non-code cells.
The original notebook is unchanged. Reusable functions now live in
`src/swot_moorings/`; complete analyses live in `workflows/`. The
[module extraction map](../docs/swot_mooring_provenance.md) records destinations
for the original script function names below.

| Source cells | Script functions / behavior |
| --- | --- |
| 1–4 | Imports, plot style and TOML defaults; `plot_sites`, `plot_swot_basemap` |
| 5–6 | `subsample_ds`, `load_swot`, `corrected_ssha` |
| 7 | SSH/backscatter overview in `run` |
| 9 | `find_new_point`, `gen_line_coords`, `compute_cumulative_distance_np`, `interp_swot_line` |
| 10 | `filter_mooring`; only the selected mooring is loaded |
| 11, 13–14 | `build_transects`, `observation_time`, `transect_times`, time-window selection |
| 18, 25 | `plot_comparison`; hydrostatic and nonhydrostatic figures |
| 20–22, 24 | `smooth_uvw`, `prepare_velocity`, `nonhydrostatic_height` |
| 28–33 | Optional `raw_velocity_diagnostics`; consolidated filtered/IMU plots |
| 34–37 | Optional `momentum_height`, sharing filtered/smoothed velocities |

`filt` is extracted from `NOTEBOOKS/utils.py` lines 100–119 (called by cells
10, 21, 32, 34); correction interpolation is extracted from that file's
`interp_expert_to_unsmoothed`, lines 132–190 (called by cell 6). The latter helper
credits Alex Fore / SWOT-OpenToolkit. The script keeps linear grid interpolation
and longitude centering, while using explicit array copies.

Raw cells 15 and 23 were not executable and remain excluded. Empty cells and
standalone arithmetic checks are omitted. Cells 42 and 44–48 are duplicate or
incomplete experiments (including undefined `ssha_f`, and `var1` unavailable in
L3); they are not executed. The main scientific estimates and optional momentum
calculation are retained. Diagnostic plotting is consolidated into named files;
notebook-only displays and redundant velocity inspection plots are omitted.

## Scientific assumptions retained

- The example uses the final active cell 4 settings: L2 cycle 504/pass 021,
  left swath, S245. Explicit filenames replace the first sorted glob match.
- L2 SSHA = SSH + crossover - MSS - ocean tide - solid Earth tide - internal
  tide - pole tide - DAC. L3 uses `ssha_unfiltered`. No new QC filtering,
  longitude conversion, unit conversion or implicit correction is introduced.
- Geographic bounds are strict inequalities. Input longitude is assumed to
  use -180 to 180 degrees. The original two-dimensional time index `[100,100]`
  is applied after subsetting; it is **not** a nearest-mooring lookup. Change
  `swot.time_index` for other layouts or supply `swot.time_utc`. Naive times
  are interpreted as UTC; explicit offsets are normalized to UTC.
- sfoda's WGS84 Mercator projection and barycentric interpolation are retained,
  including its default unmasked behavior outside the convex hull. Samples
  progress from minimum to maximum projected x, exclude the endpoint and use
  x spacing rather than along-track spacing. Vertical or undersampled lines
  now fail clearly. Traveling-wave times use reversed distance divided by
  speed, truncated to whole seconds.
- The default eighth-order Butterworth high-pass has a four-hour period and
  assumes 60-second samples on the last (`time`) axis. Full records are filtered
  before selecting the comparison window. The script does not resample data.
- Bottom-pressure NaNs are zero-filled before subtracting the FES tide at
  `lon=0`; steric and total-height NaNs retain the original propagation behavior.
  Horizontal-velocity NaNs are zero-filled before filtering. Vertical velocity
  is not high-pass filtered. Depth smoothing zero-fills NaNs and uses zero-padded
  convolution; it now avoids the original accidental input-array mutation.
- Depth is positive upward; depth order is retained, including its effect on
  integration sign and `slice(None, -10)` selection. East/north velocity rotates
  by adding the configured angle. Nonhydrostatic height is the negative depth
  integral of each vertical acceleration term divided by 9.81 m/s².
- Momentum integration preserves the lower-depth horizontal velocity in the
  advection term, nearest depth lookup, first-interval time step, forward
  cumulative sum and original integration sign. It is exploratory, not validated
  against observations by this conversion.
- Hydrostatic and nonhydrostatic overlays retain separate offsets/increments:
  -0.12/0.025 m and -0.10/0.035 m. They are display offsets, not corrections.

## Verification

```sh
uv run ruff format .
uv run ruff check .
uv run pyright
uv run pytest
```

Formatting excludes historical notebooks. Tests use synthetic arrays and small
NetCDF files in temporary directories: correction signs, filter equivalence,
geometry/time conventions, analytic nonhydrostatic and momentum estimates,
input immutability, raw-IMU filtering, CLI errors/help, and L2/L3 figure generation.
No archived observations or scientific conclusions have been validated.

Source notebook SHA-256: `fef0b8a6a66c9fdc8e2c9c228dc9334dfeac8b3b742b24f2206a2aabc9859ebe`.
Helper source SHA-256: `4545cf982d04805f64e0202c7a87be312c7697cfa80700e8125b72b9c4897c76`.


## Combined SWOT and mooring panels (Figures 1–2)

`plot_swot_and_mooring_grl.py` converts
`NOTEBOOKS/plot_swot_and_mooring_grl.ipynb`. Edit `config/figure1.toml` to select
the SWOT cycle/pass and the three moorings' sea-level, ADCP and temperature
files. `inputs.swot` supports a filename pattern with `{cycle}` and `{satpass}`
from `[swot]` (padded to three digits) and glob wildcards for timestamps.
Exactly one file must match; missing or ambiguous matches raise an error.
Each `[sites.NAME]` table accepts `arrow_times = ["2023-04-28T10:00:00Z"]`
to draw downward arrows at the top of its depth panel (d/e/f in `site_order`).
Supply multiple timestamps for multiple arrows, or `[]` for none. Times use UTC
(explicit offsets are converted; naive times mean UTC). Arrows outside the
visible time interval are omitted and do not extend the plot limits.
Exact filenames remain supported. All local paths are absolute or resolved
relative to the configuration.

```sh
uv sync
uv run python scripts/plot_swot_and_mooring_grl.py config/figure1.toml
```

The default reproduces the notebook's **final active** settings: cycle 526,
pass 021, L2 version D, left swath and a window extending six hours either side
of the first selected observation time. Earlier cycle assignments in cell 3
were overwritten in the notebook. The `figure1.toml` filename does not switch
these defaults to the earlier cycle 504 case. To plot that case, change the
input granule and cycle, sigma limits to `[20, 50]`, window start/end to
`2023-04-28T02:00:00Z` / `2023-04-28T15:00:00Z`, and the SWOT marker to
`2023-04-28T10:44:22Z`; choose the correct product version for that file.

The CLI writes one combined PNG under `outputs/plot_swot_and_mooring/`, retaining
the `swot_<version>_<variable>_w_all_mooring_w_eta_<start>_<end>.png` naming pattern.
Timestamps are normalized to ISO UTC strings. Repeated runs replace matching
figure files. The figure contains the SSH map, backscatter zoom, globe locator,
filtered sea-level curves and three temperature/vertical-velocity panels.
`output.show` enables interactive display. `plot.coastlines = false` prevents
Natural Earth downloads; `plot.locator = false` omits the globe entirely.

### Product and scientific behavior

- `L2_versionD` uses configured SSHA plus on-grid `height_cor_xover`, with no
  additional tide/MSS corrections. Time is the first selected sample along
  original swath column 10 (configurable), before two-dimensional subsetting.
- Legacy `L2` interpolates Expert corrections and computes configured SSH +
  crossover - MSS - solid Earth/ocean/internal/pole tides - DAC. Cell 3 sets
  `var1 = "ssha_karin_2"`, although a cell 5 comment refers to `ssh_karin_2`.
  The script deliberately preserves the actual variable default, exposes it
  as `swot.ssh_variable`, and does not silently correct this scientific ambiguity.
- `L3` uses `ssha_unfiltered` and `sigma0`. L2/L3 retain the subset time index
  `[100,100]`, configurable for smaller grids or different time layouts.
- L2 selections retain the 0.05-degree latitude padding; L3 uses the strict
  original area. Longitude is assumed to be -180 to 180 degrees. No implicit
  QC masks, unit conversion or longitude wrapping are added.
- Mooring filtering retains the eighth-order four-hour Butterworth high-pass
  with assumed 60-second samples. Entire steric and bottom-height records are
  filtered before slicing. Bottom-height NaNs are zero-filled, then FES tide
  at `lon=0` is subtracted; steric NaNs retain their original propagation.
  Other height variables are not filtered in this workflow.
- Vertical velocity is not time-filtered. It is zero-filled and smoothed only
  in depth with a five-bin, zero-padded boxcar. Input arrays are now copied,
  eliminating the original accidental mutation. Depth stays positive upward;
  velocity and temperature arrays retain their source ordering and coordinates.
- W310, N280 and S245 retain their order, colors and +0.05/0/-0.05 m display
  offsets. Temperature contours retain 8–30 degrees in steps of two; plot
  ranges, positions, site coordinates and time bounds are configurable.

### Optional spatial high-pass

Cell 11 defaults to disabled spatial filtering. Enable `spatial_filter.enabled`
and install the pinned optional GPtide dependency:

```sh
uv sync --extra gp
uv run --extra gp python scripts/plot_swot_and_mooring_grl.py config/figure1.toml
```

The implementation retains GPtideDask, its Matérn 3/2 kernel and numerical
regularization, 5,000 sorted samples drawn **with replacement**, and the SSH
non-NaN mask shared by SSH and backscatter. Defaults remain amplitude 0.05,
length scale 5 **degrees**, noise 0.05 and chunk size 1,000. Configure a `seed`
for repeatability; omitted seeds preserve nondeterministic sampling. This is
an expensive dense GP calculation. Disabling it avoids the unused random draw
and GP dependency entirely. The separable alternative kernel from cell 8 is
also available as a reusable function, but the workflow uses the active
isotropic kernel.

### Extraction map and documented fixes

Source revision: `2780449`; cell references are 1-based JSON positions.
Reusable functions now live in `src/swot_moorings/`, with orchestration in
`workflows/`; the table retains original script names for notebook provenance.

| Source cells | Script behavior |
| --- | --- |
| 1–3, 7, 12 | Imports, TOML inputs, plot defaults and per-site settings |
| 4–5 | `geographic_mask`, `subsample_ds`, `swot_observation_time`, `load_swot` |
| 6 | `time_window` and UTC normalization |
| 8, 11 | Matérn kernels and `spatial_highpass` |
| 9 | `smooth_w`, `plot_sites`, `plot_swot_basemap` |
| 10 | `filter_mooring`, `load_mooring`, `plot_mooring_filt`, mooring layout in `make_figure` |
| 13 | Combined map/layout in `make_figure`, PNG writing in `run` |

Butterworth filtering and Expert interpolation reuse package
helpers, originally extracted from `NOTEBOOKS/utils.py` lines 100–119 and
132–190. The unused unfiltered `plot_mooring` alternative is omitted; the
active filtered workflow is retained. Cell 14's array display and empty cells
15–16 are omitted. Unused instrument paths, bottom-depth constants, GPtideScipy
imports and commented experiments are not executed.

The original L2/L3 branches did not initialize all variables needed by cell 13
(`sigma`, and some geolocation/time paths). The script supplies these explicitly.
Automatic windows now work for all product branches. Dataset contexts are closed
and only the selected bathymetry region is loaded. No historical notebook is
modified.

The original Orthographic axes received longitude/latitude without a source
transform and used degree-valued projected limits. The new script explicitly
uses PlateCarree transforms for raster/site/locator coordinates and geographic
`set_extent` for the backscatter inset. This corrects map placement without
changing scientific arrays. Legends now use the curves actually present, so
missing optional bottom-height data cannot mislabel later sites.

Synthetic tests cover all three product formulas, padded selection, time-column
selection, UTC windows, filter equivalence, nonmutation, kernels, optional GP
agreement with a dense posterior, and complete offline figure rendering for
all product branches. Run `uv run --extra gp pytest` to include the optional GP
test; a core installation skips it. Archived observations have not been run.

Source notebook SHA-256: `bac999c0afba290ea68e6355834217df9e79db6b1641da8308953405fb7fbe31`.

## Local FES harmonic extraction

`uv run python scripts/extract_fes.py --help` describes extraction from local
gridded FES NetCDF files using pyTMD v3. Supply explicit files, a model label,
and paired longitude/latitude lists. Outputs contain harmonic amplitudes and
Greenwich phase lags, not predicted tide time series. See the
[FES usage and scientific contract](../docs/swot_mooring_plan.md#dependencies-exclusions-and-unresolved-evidence).

## Steric and sea-level generation (Phase 2)

```sh
uv run python scripts/calc_steric_height_moorings.py config/steric_S245.toml
uv run python scripts/calc_sealevel_mooring.py config/sealevel_S245.toml
```

Configure actual input paths first. Paths are TOML-relative, and generation
requires scalar nominal site coordinates and explicit units or documented missing-
metadata assumptions. Sea-level generation accepts precomputed tides or local
FES model files with an explicit minor-inference policy. Existing outputs require
`output.overwrite = true`; raw data and input aliases are always protected.
See the [Phase 2 implementation and validation](../docs/swot_mooring_plan.md#implemented-workflows-and-validation)
for output schemas, provenance, scientific assumptions and unresolved archive checks.

For an interactive, step-by-step demonstration, open
[`workflows/calc_sealevel_mooring.ipynb`](../workflows/calc_sealevel_mooring.ipynb).
It uses both steric and sea-level TOML configurations to demonstrate the full
temperature-to-sea-level calculation, with an option to load existing steric
height. Results remain in memory until the optional export cell is enabled.

The Figure 3/4 comparison now adds **SWOT-like η** to panel (b): total η
(including the nonhydrostatic contribution when present) averaged with a centred
boxcar of duration `500 / transects.speed` seconds. This uses the same wave speed
as the SWOT distance-to-time mapping, not the separate bottom-sensor alignment
speed. At 1.05 and 0.85 m/s the windows are 476.190476 and 588.235294 seconds.
The reusable `swot_moorings.filtering.swot_like_eta` requires uniform time spacing,
uses fractional endpoint-bin weights to preserve the exact window duration and
has no phase shift. Samples represent constant values over centred time bins.
Windows overlapping missing data or extending beyond the available record are
NaN; they are not padded or renormalised. This is a 500 m boxcar approximation,
not a full satellite response model. The original total η remains in panel (b),
and the component curves and display offsets are unchanged.
