"""Protected, atomic writes for Phase 2 derived artifacts."""

import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path

import xarray as xr


def validate_outputs(
    paths: Sequence[Path], inputs: Sequence[Path], *, overwrite: bool = False
) -> None:
    """Reject raw paths, input aliases, duplicate destinations and implicit replacement.

    Parameters
    ----------
    paths : sequence of pathlib.Path
        All planned output files; must be under outputs or data/interim/processed.
    inputs : sequence of pathlib.Path
        Input paths, including tide assets.
    overwrite : bool
        Explicit permission to replace an existing derived file.
    """
    resolved = [p.resolve() for p in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Output paths must be distinct")
    for path in resolved:
        parts = path.parts
        raw = any(parts[i : i + 2] == ("data", "raw") for i in range(len(parts) - 1))
        derived = "outputs" in parts[:-1] or any(
            parts[i : i + 2] in (("data", "processed"), ("data", "interim"))
            for i in range(len(parts) - 2)
        )
        if raw or not derived:
            raise ValueError(
                "Outputs must be under outputs, data/interim or data/processed, never data/raw"
            )
        for source in inputs:
            if path == source.resolve() or (
                path.exists() and source.exists() and path.samefile(source)
            ):
                raise ValueError("Output aliases an input")
        if path.exists() and (not overwrite or not path.is_file()):
            raise ValueError(
                f"Output exists; set output.overwrite=true to replace derived files: {path}"
            )


def atomic_write(
    path: Path, writer: Callable[[Path], object], *, overwrite: bool = False
) -> None:
    """Write a complete artifact before atomically installing it.

    Parameters
    ----------
    path : pathlib.Path
        Already validated destination.
    writer : callable
        Function writing an artifact to the supplied temporary path.
    overwrite : bool
        Replace a derived file only when explicitly requested.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=".generation-", suffix=path.suffix, dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(name)
    try:
        writer(temporary)
        if overwrite:
            temporary.replace(path)
        else:
            # Atomic no-clobber installation; temporary is on the same filesystem.
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_product(ds: xr.Dataset, path: Path, *, overwrite: bool = False) -> None:
    """Write a generated Dataset as NetCDF without partial final files.

    Parameters
    ----------
    ds : xarray.Dataset
        Fully materialized derived product.
    path : pathlib.Path
        Validated output destination.
    overwrite : bool
        Explicit derived-file replacement policy.
    """
    atomic_write(path, lambda target: ds.to_netcdf(target), overwrite=overwrite)
