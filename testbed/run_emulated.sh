#!/usr/bin/env bash
# One emulated run on this machine: link_emulator.py (capacity + packet trace),
# receiver.py and sender.py, for DURATION seconds. Prints the sender summary
# (same columns as evaluate.py) and leaves the logs in OUT.
#
#   testbed/run_emulated.sh lg50_04 dqn  capture4k_30fps_Aug_07_2026.mkv
#   testbed/run_emulated.sh lg50_04 fixed4000 capture4k_30fps_Aug_07_2026.mkv
#
# Environment: MODEL (default weights/dqn_100ms_long/seed_0/best.zip),
# RADIO_DELAY_LOSS=1 enables extra probe-based delay and packet loss.
# DURATION (60), OUT (testbed_runs), PYTHON (python3), DISPLAY_VIDEO=1 to show windows,
# MONITOR=1 to open the live page at http://localhost:8050 (testbed/monitor.py).
set -euo pipefail
TRACE=$1; CONTROLLER=$2; VIDEO=$3
HERE=$(cd "$(dirname "$0")" && pwd)
PROJECT=$(dirname "$HERE")
DATA=$PROJECT/data/traces_sampled_capacity_every_100ms
MODEL=${MODEL:-$PROJECT/weights/dqn_100ms_long/seed_0/best.zip}
DURATION=${DURATION:-60}
OUT=${OUT:-testbed_runs}
PY=${PYTHON:-python3}
mkdir -p "$OUT"
TAG=${CONTROLLER}_${TRACE}

if [[ $CONTROLLER == dqn || $CONTROLLER == dqn03 || $CONTROLLER == dqn7 ]]; then
    if [[ $CONTROLLER == dqn03 ]]; then
        MODEL=$PROJECT/weights/sensitivity_v1_switching_03/seed_0/best.zip
    elif [[ $CONTROLLER == dqn7 ]]; then
        MODEL=$PROJECT/weights/dqn_100ms_7actions_switching_06/seed_0/best.zip
    fi
    if [[ ! -r "$MODEL" || ! -r "$(dirname "$MODEL")/settings.json" ]]; then
        printf 'Missing DQN checkpoint or settings: %s\n' "$MODEL" >&2
        exit 1
    fi
    printf 'DQN checkpoint: %s\n' "$MODEL"
    MODE=(--mode dqn --model "$MODEL")
elif [[ $CONTROLLER == fixed* ]]; then
    MODE=(--mode fixed --bitrate "${CONTROLLER#fixed}")
else
    echo "controller: dqn, dqn03, dqn7, or fixed<kbps>" >&2; exit 1
fi
PACKETS=$DATA/packet_traces_100ms/${TRACE}_packets.csv
RADIO=(--no-radio)
if [[ ${RADIO_DELAY_LOSS:-0} == 1 && -f $PACKETS ]]; then
    RADIO=(--packets "$PACKETS")
fi
VIEW=(--no-display); PREVIEW=(--no-preview)
[[ ${DISPLAY_VIDEO:-0} == 1 ]] && VIEW=() && PREVIEW=()

TRACE_FILE="$DATA/test/$TRACE.txt"
TRACE_MODE=(--loop)
SENDER_LOOP=(--loop)
LISTEN=()
if [[ -f "$DATA/demo/$TRACE.txt" ]]; then
    TRACE_FILE="$DATA/demo/$TRACE.txt"
    TRACE_MODE=(--start-on-video --hold-final)
    if [[ ${LOOP_DEMO_TRACE:-0} == 1 ]]; then
        TRACE_MODE=(--start-on-video --loop)
    fi
fi
if [[ ${FULL_TRACE_REPLAY:-0} == 1 ]]; then
    TRACE_MODE=(--start-on-video --hold-final)
    SENDER_LOOP=()
    LISTEN=(--listen 127.0.0.1)
fi

"$PY" "$HERE/link_emulator.py" --trace "$TRACE_FILE" "${RADIO[@]}" "${TRACE_MODE[@]}" ${LISTEN[@]+"${LISTEN[@]}"} \
    --log "$OUT/emu_$TAG.csv" > "$OUT/emu_$TAG.log" 2>&1 &
EMU=$!
QUALITY_DIR=$(mktemp -d "${TMPDIR:-/tmp}/ee5280-quality.XXXXXX")
"$PY" "$HERE/receiver.py" "${VIEW[@]}" --quality-dir "$QUALITY_DIR" --quality-log "$OUT/tx_$TAG.quality.csv" > "$OUT/rx_$TAG.log" 2>&1 &
RX=$!
MON=
if [[ ${MONITOR:-0} == 1 ]]; then
    "$PY" "$HERE/monitor.py" --sender-log "$OUT/tx_$TAG.csv" --emulator-log "$OUT/emu_$TAG.csv" &
    MON=$!
fi
trap 'kill $EMU $RX $MON 2>/dev/null || true; rm -rf -- "$QUALITY_DIR"' EXIT
sleep 2
if ! kill -0 "$EMU" "$RX" 2>/dev/null; then
    printf 'Testbed startup failed. See emulator and receiver logs in %s\n' "$OUT" >&2
    exit 1
fi
"$PY" "$HERE/sender.py" "${MODE[@]}" --video "$VIDEO" --port 6000 --feedback-port 6005 \
    ${SENDER_LOOP[@]+"${SENDER_LOOP[@]}"} "${PREVIEW[@]}" --quality-dir "$QUALITY_DIR" --duration "$DURATION" --log "$OUT/tx_$TAG.csv" | tail -6
