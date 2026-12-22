#!/bin/bash
# lut_wide.sh: the colour LUT rebuilt with more kinds of landscape, then tried on Enrico's three examples.
#   1. footprints of the A02 tiles on the FTP (from 1 Oct), then about 20 tiles picked in the landscapes the December
#      build lacks (South Asia, Middle East, Balkans, Iberia, Africa, Asia, Americas, northern Europe); Enrico's
#      three are NOT picked: they are kept for the test. You see the list before anything is downloaded.
#   2. download, then the LUT build: the 31 December products kept as they are (nothing redone for them), the new ones
#      added (Sentinel-2, alignment, pairs), the table fitted again, a new AUX file and its scores
#   3. Enrico's three through the processor (01.03) with the new AUX file, against Sentinel-2 next to the 01.03 L1D
# From the repository folder, with the laptop's ssh open with -R 1080 (FTP relay); it takes hours, so best in tmux:
#     tmux new -s lut      (then: bash dist/lut_wide.sh 2>&1 | tee /var/tmp/lut_wide_log.txt)
# With the GPU image of gpu_image.sh: LUT_IMAGE=eaglet-lut-gpu DEVICE=cuda bash dist/lut_wide.sh ...
# Asks for the FTP password (twice: footprints, download) and the Copernicus id and secret (hidden, memory only).
# Run again after a stop: what is done is skipped.
set -uo pipefail

REPO=$(pwd)
W=/var/tmp/lut_wide
OLD=/var/tmp/opt2/work/refit_dec
E=/var/tmp/enrico
APP=/opt/ipf-ime-msi-l1d/iride_eaglet_processor_v2-main
IMAGE=ipf-ime-msi-l1d:01.03
LUT_IMAGE=${LUT_IMAGE:-eaglet-lut-tools}     # LUT_IMAGE=eaglet-lut-gpu DEVICE=cuda: Sentinel-2 clouds on the GPU
DEVICE=${DEVICE:-cpu}
GPU=(); [ "$DEVICE" = cuda ] && GPU=(--gpus all)
ENRICO=(
    IME03_1CSP__RGB3_20261114T102032_20261114T102034_20261127T210330_04871_R007_O_A02
    IME05_1CSP__RGB3_20261129T092401_20261129T092403_20261130T200518_09219_R027_O_A02
    IME04_1CSP__RGB3_20261209T052600_20261209T052602_20261209T115805_05248_R004_O_A02
)
for f in dist/ftp_a02.py dist/pick_landscapes.py dist/lut_wide.py dist/s2_compare.py dist/rome_dig.py \
         "$OLD/inventory.json"; do
    [ -f "$f" ] || { echo "missing: $f"; exit 2; }
done
mkdir -p "$W" dist/lut_wide
df -h /var/tmp | tail -n 1

echo; echo "== 1 the tiles"
if [ ! -s "$W/names.txt" ]; then
    python3 dist/ftp_a02.py footprints /var/tmp/ftp_list.txt /var/tmp/a02_footprints.csv --since 20261001
    python3 dist/pick_landscapes.py /var/tmp/a02_footprints.csv --inventory "$OLD/inventory.json" \
        --skip "${ENRICO[@]}" --out "$W/names.txt"
    read -r -p "Download these tiles and build the LUT? Enter to go on, Ctrl+C to stop (edit $W/names.txt and run again to change the list) "
fi

echo; echo "== 2a download"
python3 dist/ftp_a02.py get /var/tmp/ftp_list.txt "$W/names.txt" "$W/l1c"
want=$(grep -v '^#' "$W/names.txt" | awk 'NF {print $1}' | wc -l)
have=0
for z in $(grep -v '^#' "$W/names.txt" | awk 'NF {print $1}'); do [ -f "$W/l1c/$z" ] && have=$((have + 1)); done
echo "$have of $want tiles downloaded"
if [ "$have" -lt "$want" ]; then
    echo "not all downloaded: is the laptop's ssh with -R 1080 open and the laptop awake? Run this script again"
    echo "to resume (or remove the missing ones from $W/names.txt to build without them)."
    exit 1
fi

echo; echo "== 2b the LUT build (the December products kept, the new ones added)"
if ! ls "$W"/work/aux/IME___AXE1D_CLUT_*.xml > /dev/null 2>&1; then
    mkdir -p "$W/work"
    for d in s2 eag10 pairs s2_chips; do [ -e "$W/work/$d" ] || cp -al "$OLD/$d" "$W/work/"; done   # links, no space
    for d in align xml; do [ -e "$W/work/$d" ] || cp -a "$OLD/$d" "$W/work/"; done
    read -r -s -p "CDSE client id (hidden): " CDSE_CLIENT_ID; echo
    read -r -s -p "CDSE client secret (hidden): " CDSE_CLIENT_SECRET; echo
    export CDSE_CLIENT_ID CDSE_CLIENT_SECRET
    docker run --rm --network host "${GPU[@]}" -u 0 -e HOME=/tmp -e MPLCONFIGDIR=/tmp -e CDSE_CLIENT_ID \
        -e CDSE_CLIENT_SECRET -e LUT_TOOLS="$APP/tools" -v /var/tmp:/var/tmp -v "$REPO/src:$APP/src:ro" \
        -v "$REPO/tools:$APP/tools:ro" -v "$REPO/aux:$APP/aux:ro" -v "$REPO/dist:/dist:ro" "$LUT_IMAGE" \
        python /dist/lut_wide.py --keep "$OLD/inventory.json" --work "$W/work" --products "$W/l1c" --baseline A02 \
        --share-max-dt 2 --k-groups 2 --chips "$W/work/s2_chips" --device "$DEVICE"
    unset CDSE_CLIENT_ID CDSE_CLIENT_SECRET
fi
NEW_AUX=$(ls "$W"/work/aux/IME___AXE1D_CLUT_*.xml 2> /dev/null | tail -n 1)
[ -n "$NEW_AUX" ] || { echo "no new AUX file: see the build's messages above"; exit 1; }
echo "new AUX file: $(basename "$NEW_AUX")"
cp "$W/work/summary.txt" dist/lut_wide/lut_summary.txt
cp "$W/work/lut_check.png" dist/lut_wide/ 2> /dev/null

echo; echo "== 3 Enrico's three with the new AUX file, against Sentinel-2 and 01.03"
for n in "${ENRICO[@]}"; do
    sat=${n:0:5}; start=${n:17:15}
    old_l1d=$(ls "$E/$sat"/WD_*/"${sat}"_1DSP__*.zip 2> /dev/null | head -n 1)
    s2=$(ls "$E/s2_cache/${sat}_${start}"_*.tif 2> /dev/null | head -n 1)
    [ -f "$E/l1c/$n.zip" ] && [ -n "$old_l1d" ] && [ -n "$s2" ] || { echo "$sat: run enrico_scenes.sh first"; continue; }
    if ! ls "$W/test/$sat"/WD_*/"${sat}"_1DSP__*.zip > /dev/null 2>&1; then
        TEST_ROOT="$W/test/$sat" AUX="$NEW_AUX" IMAGE_NAME=ipf-ime-msi-l1d docker/test_image.sh "$E/l1c/$n.zip" \
            > "$W/test_$sat.log" 2>&1
        grep -E "FAIL|ALL CHECKS" "$W/test_$sat.log" | sed "s/^/$sat: /"
    fi
    new_l1d=$(ls "$W/test/$sat"/WD_*/"${sat}"_1DSP__*.zip 2> /dev/null | head -n 1)
    [ -n "$new_l1d" ] || { echo "$sat: no new L1D, see $W/test_$sat.log"; continue; }
    echo "---- $sat"
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$REPO:/repo" -v /var/tmp:/var/tmp "$IMAGE" \
        python /repo/dist/s2_compare.py --l1c "$E/l1c/$n.zip" --s2 "$s2" --l1d "01.03=$old_l1d" \
        --l1d "wider=$new_l1d" --out "$W/compare/$sat" --src /repo/src
    for f in report.txt scene.jpg windows.jpg; do
        [ -f "$W/compare/$sat/$f" ] && cp "$W/compare/$sat/$f" "dist/lut_wide/${sat}_$f"
    done
done
runs=$(ls -d "$W"/test/IME*/WD_*/ 2> /dev/null | tr '\n' ' ')
if [ -n "$runs" ]; then
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$REPO:/repo" -v /var/tmp:/var/tmp "$IMAGE" \
        python /repo/tools/readme_figure.py $runs --fetch --cache "$E/s2_cache" --out "$W/panels" \
        && cp "$W/panels/"*.jpg dist/lut_wide/
fi
echo; echo "done: dist/lut_wide/ (the build's summary, the comparisons, the panels)"
df -h /var/tmp | tail -n 1
