#!/bin/sh
# Turns out/*.wp into the pictures of the README.  Exposure is the only knob:
# a linear scale, or a stated number of decades in the log views.
set -e
cd "$(dirname "$0")/.."
W=${WAVEPATH:-target/release/wavepath}
mkdir -p images
for s in lens_uncoated lens_coated; do
    $W develop images/$s.png out/$s.wave.wp out/$s.path.wp --exposure 1.5 --camera
    $W develop images/${s}_log.png out/$s.wave.wp --log 6 --exposure 0.3 --camera
done
$W develop images/glass_table.png out/glass_table.light.wp out/glass_table.path.wp --exposure 0.08 --camera
$W develop images/glass_prism.png out/glass_prism.light.wp out/glass_prism.path.wp --exposure 3 --camera
$W develop images/glass_polarisation.png out/glass_table.light.wp out/glass_table.path.wp --dolp --camera
$W develop images/lens_polarisation.png out/lens_uncoated.wave.wp out/lens_uncoated.path.wp --dolp --camera
$W develop images/drop_rainbow.png out/drop_rainbow.light.wp --exposure 250 --camera
$W develop images/drop_rainbow_rays.png out/drop_rainbow.rays.wp --exposure 250 --camera
$W develop images/drop_rainbow_sun.png out/drop_rainbow_sun.light.wp --exposure 250 --camera
for s in eye_open eye_squint eye_1_pupil_only eye_2_lens eye_3_no_lashes; do
    $W develop images/$s.png out/$s.wave.wp --exposure 0.04
done
for s in eye_open eye_squint; do
    $W develop images/${s}_log.png out/$s.wave.wp --log 5 --exposure 0.003
done
