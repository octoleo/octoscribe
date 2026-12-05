#!/usr/bin/env bash
set -euo pipefail
program=$1
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd -- "$work"
mkdir -p source
ffmpeg -nostdin -v error -f lavfi -i sine=frequency=440:duration=1 source/tone.wav
"$program" --audio-path ./audio --transcript-path ./transcripts --manifest-path ./manifest.json download --folder ./source
test -s manifest.json
find audio -name '*.wav' -type f | grep -q .
