#!/usr/bin/env bash
# Generate every config/figure*.toml using its corresponding plotting workflow.
# Run from any directory; outputs follow each TOML file's [output] settings.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"
cd -- "$repo_dir"

if ! command -v uv >/dev/null 2>&1; then
    printf 'Error: uv is required. Install it and run uv sync first.\n' >&2
    exit 1
fi

shopt -s nullglob
configs=(config/figure*.toml)
if ((${#configs[@]} == 0)); then
    printf 'Error: no config/figure*.toml files found.\n' >&2
    exit 1
fi

failed=()
for config in "${configs[@]}"; do
    case "$config" in
        config/figure3.toml|config/figure4.toml) plotter=scripts/compare_swot_mooring_ssh_grl.py ;;
        *) plotter=scripts/plot_swot_and_mooring_grl.py ;;
    esac
    printf '\nGenerating figures from %s\n' "$config"
    if uv run python "$plotter" "$config"; then
        printf 'Completed: %s\n' "$config"
    else
        status=$?
        printf 'Failed: %s (exit %s)\n' "$config" "$status" >&2
        failed+=("$config")
    fi
done

if ((${#failed[@]} > 0)); then
    printf '\nFailed configurations:\n' >&2
    printf '  %s\n' "${failed[@]}" >&2
    exit 1
fi

printf '\nSuccessfully generated figures from all %s configurations.\n' "${#configs[@]}"
