"""Small run manifests; no copying or hashing of observation datasets."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


def record_processing(
    ds: xr.Dataset, operation: str, settings: dict[str, Any]
) -> xr.Dataset:
    """Append processing metadata to a newly created dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        Newly created result. This helper deliberately updates its attributes.
    operation : str
        Description identifying the operation and original notebook cells.
    settings : dict
        Explicit settings used for processing, serialized without altering values.

    Returns
    -------
    xarray.Dataset
        The same result with appended history; input observations are not modified.
    """
    ds.attrs["history"] = (
        str(ds.attrs.get("history", ""))
        + "\n"
        + operation
        + ": "
        + json.dumps(settings, default=_json_value, sort_keys=True)
    )
    return ds


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (Path, np.datetime64, datetime)):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize provenance value of type {type(value).__name__}")


def write_run_manifest(
    path: Path,
    cfg: dict[str, Any],
    swot: xr.Dataset,
    outputs: list[Path],
    workflow_file: Path,
) -> Path:
    """Write an additive JSON record beside generated figures.

    Parameters
    ----------
    path : Path
        Manifest destination in the configured derived-output directory.
    cfg : dict
        Effective settings, including original TOML text when loaded from a file.
    swot : xarray.Dataset
        Reader result with resolved SWOT/Expert paths and selected observation time.
    outputs : list of Path
        Figure artifacts produced by this invocation.
    workflow_file : Path
        Actual installed workflow source, used to identify the implementation.

    Returns
    -------
    Path
        Written manifest path. Observation files are identified, never hashed.
    """
    manifest = _manifest_core(cfg, outputs, workflow_file)
    manifest.update(
        schema_version=1,
        swot_provenance=dict(swot.attrs),
        gp_seed=cfg.get("spatial_filter", {}).get("seed"),
        gp_enabled=cfg.get("spatial_filter", {}).get("enabled", False),
    )
    return _write_manifest(path, manifest)


def _manifest_core(
    cfg: dict[str, Any], outputs: list[Path], workflow_file: Path
) -> dict[str, Any]:
    package = Path(__file__).parent
    code = {
        str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(package.rglob("*.py"))
    }
    code[f"workflows/{workflow_file.name}"] = hashlib.sha256(
        workflow_file.read_bytes()
    ).hexdigest()
    dependencies = {}
    for name in (
        "swot-adac-naust-scripts",
        "numpy",
        "scipy",
        "xarray",
        "matplotlib",
        "netCDF4",
        "cartopy",
        "cmocean",
        "sfoda",
        "gptide",
        "gsw",
        "pytmd",
        "timescale",
        "pandas",
    ):
        try:
            dependencies[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            dependencies[name] = None
    original = cfg.get("_configuration_source")
    settings = {
        key: value for key, value in cfg.items() if key != "_configuration_source"
    }
    manifest = {
        "created_utc": datetime.now(UTC).isoformat(),
        "configuration_source": original,
        "effective_configuration": settings,
        "outputs": outputs,
        "python": platform.python_version(),
        "dependencies": dependencies,
        "source_sha256": code,
    }
    return manifest


def _write_manifest(path: Path, manifest: dict[str, Any]) -> Path:
    path.write_text(
        json.dumps(manifest, default=_json_value, indent=2, sort_keys=True) + "\n"
    )
    return path


def write_generation_manifest(
    path: Path,
    cfg: dict[str, Any],
    inputs: dict[str, xr.Dataset],
    result: xr.Dataset,
    outputs: list[Path],
    workflow_file: Path,
) -> Path:
    """Write a generation manifest without inventing SWOT provenance.

    Parameters
    ----------
    path : pathlib.Path
        Destination prepared by the workflow output policy.
    cfg : dict
        Effective configuration and original TOML provenance.
    inputs : dict of xarray.Dataset
        Named input datasets; attributes only are serialized.
    result : xarray.Dataset
        Generated product carrying processing and tide provenance.
    outputs : list of pathlib.Path
        Produced NetCDF and figure artifacts.
    workflow_file : pathlib.Path
        Source of the orchestration module.

    Returns
    -------
    pathlib.Path
        Written manifest with schema version 2; observations are never hashed.
    """
    manifest = _manifest_core(cfg, outputs, workflow_file)
    manifest.update(
        schema_version=2,
        workflow=workflow_file.stem,
        input_provenance={name: dict(ds.attrs) for name, ds in inputs.items()},
        processing_provenance=dict(result.attrs),
    )
    return _write_manifest(path, manifest)
