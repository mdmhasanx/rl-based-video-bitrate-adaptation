#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHON="${PYTHON:-$PWD/.venv/bin/python}"
if ! command -v "$PYTHON" >/dev/null 2>&1; then
    echo 'Create the local environment first: conda env create --prefix ./.venv -f environment.yml' >&2
    exit 1
fi
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export DISPLAY_VIDEO="${DISPLAY_VIDEO:-0}"

# macOS headless playback uses only the plugins needed by the browser preview.
if [[ "$(uname -s)" == Darwin && "$DISPLAY_VIDEO" == 0 && -z "${GST_PLUGIN_SYSTEM_PATH_1_0:-}" ]]; then
    prefix=$("$PYTHON" -c 'import sys; print(sys.prefix)')
    library_dir="$prefix/lib/gstreamer-1.0"
    if [[ -d "$library_dir" ]]; then
        plugins="$PWD/.v4-runtime/gstreamer-plugins"
        mkdir -p "$plugins"
        for plugin in app audioparsers coreelements debugutilsbad jpeg libav matroska playback rtp rtpmanager typefindfunctions udp videoconvertscale videoparsersbad videorate x264; do
            library="libgst$plugin.dylib"
            if [[ -f "$library_dir/$library" ]]; then
                ln -sfn "$library_dir/$library" "$plugins/$library"
            fi
        done
        export GST_PLUGIN_SYSTEM_PATH_1_0="$plugins"
        export GST_REGISTRY="${GST_REGISTRY:-$PWD/.v4-runtime/gstreamer-registry.bin}"
    fi
fi

mkdir -p testbed_runs
out=${OUT:-$(mktemp -d "$PWD/testbed_runs/local_run.XXXXXX")}
printf 'Logs: %s\n' "$out"
OUT="$out" DURATION="${DURATION:-15}" \
    bash testbed/run_emulated.sh "${1:-lg50_04}" "${2:-dqn}" "${3:-capture4k_30fps_Aug_07_2026.mkv}"
