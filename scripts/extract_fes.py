"""Extract FES harmonic constants at paired points from local model files."""

import argparse
from pathlib import Path

from swot_moorings.io.fes import extract_fes_constants


def main(argv: list[str] | None = None) -> int:
    """Run local extraction and write a new derived NetCDF product."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_files", nargs="+", type=Path)
    parser.add_argument("--model", required=True, help="Asset/version identifier")
    parser.add_argument("--longitude", nargs="+", type=float, required=True)
    parser.add_argument("--latitude", nargs="+", type=float, required=True)
    parser.add_argument("--group", choices=["z", "u", "v"], default="z")
    parser.add_argument("--method", choices=["linear", "nearest"], default="linear")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        output = args.output.resolve()
        allowed = [
            Path(p).resolve() for p in ("data/interim", "data/processed", "outputs")
        ]
        if not any(output.is_relative_to(root) for root in allowed):
            raise ValueError(
                "Output must be under data/interim, data/processed or outputs"
            )
        if output.exists() or output in [p.resolve() for p in args.model_files]:
            raise ValueError("Output must be a new file distinct from all inputs")
        ds = extract_fes_constants(
            args.model_files,
            args.longitude,
            args.latitude,
            model=args.model,
            group=args.group,
            method=args.method,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive creation prevents replacing an existing file.
        with output.open("xb") as stream:
            ds.to_netcdf(stream, engine="scipy")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
