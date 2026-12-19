"""Generate the sealevel mooring product from a TOML configuration."""

import argparse
from pathlib import Path

from swot_moorings.config import load_sealevel_config
from swot_moorings.workflows.calc_sealevel import run  # pyright: ignore[reportMissingModuleSource]


def main(argv: list[str] | None = None) -> int:
    """Run the standalone generation CLI.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments; defaults to the process arguments.

    Returns
    -------
    int
        Zero on success; configuration and data errors exit with status 2.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args(argv)
    try:
        cfg = load_sealevel_config(args.config)
        if cfg["diagnostics"]["enabled"]:
            import matplotlib

            matplotlib.use("Agg")
        run(cfg)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
