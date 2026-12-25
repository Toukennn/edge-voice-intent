#!/usr/bin/env bash
# Lab 5: profile the five variants on the Raspberry Pi with the course script.
#     ./profile_all.sh [repetitions]      default: 30, as in the lab
set -euo pipefail
cd "$(dirname "$0")"

REPEAT="${1:-30}"
TEXT="Start sending measurements to cloud storage."  # same sentence for all: length changes latency
SCRIPT=profile_onnx_runtime.py
URL=https://valentinopeluso.github.io/ECAI27/assets/downloads/$SCRIPT

[ -f "$SCRIPT" ] || curl -fsSL -o "$SCRIPT" "$URL"
mkdir -p profiles

printf '%-20s %14s %14s\n' Model "Median (ms)" "RAM (bytes)"
for model in intent_classifier int4 dynamic8 dynamic8_reduced static8; do
    out="profiles/$model.txt"
    python3 "$SCRIPT" "$TEXT" --model-dir results --onnx-path "results/$model.onnx" --repeat "$REPEAT" > "$out"
    median=$(awk '/Inference median:/ {print $3}' "$out")
    ram=$(awk '/ORT CPU arena held:/ {gsub(",", "", $5); print $5}' "$out")
    printf '%-20s %14s %14s\n' "$model" "$median" "$ram"
done
rm -f intent_inference_*.json  # raw traces: the summaries are in profiles/
