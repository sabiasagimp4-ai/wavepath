#!/bin/sh
# Renders every picture shown in the README: raw data in out/, PNG in images/.
# About 1.5 hours on 4 cores; pass smaller counts through the variables.
set -e
cd "$(dirname "$0")/.."
: "${LENS_LAMBDAS:=48}" "${EYE_LAMBDAS:=96}" "${SPP:=320}"
python3 scenes/make_lens.py
python3 scenes/make_eye.py
cargo build --release
W=target/release/wavepath
mkdir -p out images
for s in lens_uncoated lens_coated; do
    $W wave scenes/$s.json out/$s.wave.wp --res 900,600 --lambdas "$LENS_LAMBDAS" --splat 1500000
    $W path scenes/$s.json out/$s.path.wp --res 900,600 --spp "$SPP"
done
for s in eye_open eye_squint eye_1_pupil_only eye_2_lens eye_3_no_lashes; do
    $W wave scenes/$s.json out/$s.wave.wp --lambdas "$EYE_LAMBDAS" --oversample 1 --discover 1000000
done
sh tools/develop_all.sh
