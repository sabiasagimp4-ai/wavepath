#!/bin/sh
# Renders every picture shown in the README: raw data in out/, PNG in images/.
# About 3 hours on 4 cores; pass smaller counts through the variables.
set -e
cd "$(dirname "$0")/.."
: "${LENS_LAMBDAS:=48}" "${EYE_LAMBDAS:=96}" "${SPP:=320}"  # coated: 192, eye_1..3: 48 in the README
python3 scenes/make_lens.py
python3 scenes/make_eye.py
python3 scenes/make_glass.py
cargo build --release
W=target/release/wavepath
mkdir -p out images
for s in lens_uncoated lens_coated; do
    $W wave scenes/$s.json out/$s.wave.wp --res 900,600 --lambdas "$LENS_LAMBDAS" --splat 600000
    $W path scenes/$s.json out/$s.path.wp --res 900,600 --spp "$SPP"
done
for s in eye_open eye_squint eye_1_pupil_only eye_2_lens eye_3_no_lashes; do
    $W wave scenes/$s.json out/$s.wave.wp --lambdas "$EYE_LAMBDAS" --oversample 1 --discover 1000000
done
$W light scenes/glass_table.json out/glass_table.light.wp --paths 120000000
$W path scenes/glass_table.json out/glass_table.path.wp --spp "$SPP" --with-light
# Flat faces make no caustic: waves give the same picture (3.5% apart), much slower.
$W light scenes/glass_prism.json out/glass_prism.light.wp --paths 80000000 --geometric
$W path scenes/glass_prism.json out/glass_prism.path.wp --spp 200 --with-light
$W light scenes/drop_rainbow.json out/drop_rainbow.light.wp --paths 100000 --waves 350
$W light scenes/drop_rainbow_sun.json out/drop_rainbow_sun.light.wp --paths 100000 --waves 700 --samples 15000
$W light scenes/drop_rainbow.json out/drop_rainbow.rays.wp --paths 60000000 --geometric
sh tools/develop_all.sh
