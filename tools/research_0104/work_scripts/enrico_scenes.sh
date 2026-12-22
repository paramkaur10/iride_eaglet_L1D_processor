#!/bin/bash
# enrico_scenes.sh: Enrico's examples: download, L1D with 01.03, panel with Sentinel-2, position and colour check.
# From the repository folder, with the laptop's ssh to this server open with -R 1080 (the FTP relay):
#     bash dist/enrico_scenes.sh
# Asks for the FTP password (ftp_a02.py) and the Copernicus id and secret (hidden, kept in memory only).
# Results: /var/tmp/enrico/<satellite>/ ; pictures and reports also in dist/enrico/ for download.
# Run again after a stop: what is done is skipped.
set -uo pipefail

REPO=$(pwd)
W=/var/tmp/enrico
IMAGE=ipf-ime-msi-l1d:01.03
NAMES=(
    IME03_1CSP__RGB3_20261114T102032_20261114T102034_20261127T210330_04871_R007_O_A02
    IME05_1CSP__RGB3_20261129T092401_20261129T092403_20261130T200518_09219_R027_O_A02
    IME04_1CSP__RGB3_20261209T052600_20261209T052602_20261209T115805_05248_R004_O_A02
)
AUX_FILE=$(ls aux/IME___AXE1D_CLUT_*.xml | tail -n 1)
mkdir -p "$W/l1c" "$W/l1d_pdgs" dist/enrico
df -h /var/tmp | tail -n 1

echo; echo "== 1 download (L1C, and the PDGS L1D when on the FTP)"
missing=()
for n in "${NAMES[@]}"; do [ -f "$W/l1c/$n.zip" ] || missing+=("$n"); done
if [ ${#missing[@]} -gt 0 ]; then
    python3 dist/ftp_a02.py update --since 20991231 --max 0 --csv "$W/none.csv" --names "$W/names.txt" \
        --to "$W/l1c" --l1d-to "$W/l1d_pdgs" --also "${missing[@]}" --yes
fi
ls -la "$W/l1c"

echo; echo "== 2 L1D with 01.03"
for n in "${NAMES[@]}"; do
    sat=${n:0:5}
    [ -f "$W/l1c/$n.zip" ] || { echo "$sat: no L1C, left out"; continue; }
    if ls "$W/$sat"/WD_*/"${sat}"_1DSP__*.zip > /dev/null 2>&1; then echo "$sat: done before"; continue; fi
    TEST_ROOT="$W/$sat" AUX=none IMAGE_NAME=ipf-ime-msi-l1d docker/test_image.sh "$W/l1c/$n.zip" > "$W/run_$sat.log" 2>&1
    grep -E "FAIL|ALL CHECKS|Processing times" "$W/run_$sat.log" | sed "s/^/$sat: /"
done

echo; echo "== 3 panels with Sentinel-2 (Copernicus Data Space)"
read -r -s -p "CDSE client id (hidden): " CDSE_CLIENT_ID; echo
read -r -s -p "CDSE client secret (hidden): " CDSE_CLIENT_SECRET; echo
export CDSE_CLIENT_ID CDSE_CLIENT_SECRET
runs=()
for n in "${NAMES[@]}"; do
    sat=${n:0:5}
    for d in "$W/$sat"/WD_*/; do [ -d "$d" ] && runs+=("/w/$sat/$(basename "$d")"); done
done
docker run --rm --network host -u 0 -e PYTHONDONTWRITEBYTECODE=1 -e CDSE_CLIENT_ID -e CDSE_CLIENT_SECRET \
    -v "$REPO:/repo" -v "$W:/w" "$IMAGE" sh -c \
    "pip install -q requests && python /repo/tools/readme_figure.py ${runs[*]} --fetch --out /w/panels --cache /w/s2_cache"
unset CDSE_CLIENT_ID CDSE_CLIENT_SECRET

echo; echo "== 4 position and colours against Sentinel-2"
for n in "${NAMES[@]}"; do
    sat=${n:0:5}; start=${n:17:15}
    l1d=$(ls "$W/$sat"/WD_*/"${sat}"_1DSP__*.zip 2> /dev/null | head -n 1)
    s2=$(ls "$W/s2_cache/${sat}_${start}"_*.tif 2> /dev/null | head -n 1)
    [ -n "$l1d" ] && [ -n "$s2" ] || { echo "$sat: no L1D or no Sentinel-2, left out"; continue; }
    echo "---- $sat"
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$REPO:/repo" -v "$W:/w" "$IMAGE" \
        python /repo/dist/rome_dig.py --l1c "/w/l1c/$n.zip" --l1d "/w/${l1d#$W/}" --s2 "/w/${s2#$W/}" \
        --aux "/repo/$AUX_FILE" --out "/w/$sat/dig"
    mkdir -p "dist/enrico/$sat"
    cp "$W/$sat/dig/"*.{txt,jpg} "dist/enrico/$sat/" 2> /dev/null
done
cp "$W/panels/"*.jpg dist/enrico/ 2> /dev/null
echo; echo "done: pictures and reports in dist/enrico/; L1Ds in $W/<satellite>/WD_*/"
ls "$W"/IME*/WD_*/IME*_1DSP__*.zip 2> /dev/null
