"""Run the combined SWOT/mooring workflow from a TOML configuration."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from swot_moorings.config import load_combined_config as load_config
from swot_moorings.workflows.plot_swot_and_mooring import run  # pyright: ignore[reportMissingModuleSource]


def main(argv: list[str] | None = None) -> int:
    """Run the standalone TOML CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="TOML configuration file")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config)
        if not cfg["output"]["show"]:
            plt.switch_backend("Agg")
        run(cfg)
    except (OSError, ValueError, KeyError, IndexError) as error:
        parser.exit(2, f"error: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
