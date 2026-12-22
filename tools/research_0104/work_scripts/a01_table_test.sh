#!/bin/bash
# a01_table_test.sh: was it the TABLE that changed? The A01 LUT (01.01 and 01.02) on today's problem scenes.
# The A01 colour table, with the A02 colour balance (the A02 calibration made the A01 balance wrong: the pink L1Ds),
# is run through the processor on Enrico's three A02 products and set against 01.03 and Sentinel-2.
#   If the A01 table does clearly better there, the change of table in 01.03 is what started the problems.
#   If not, the problem scenes are simply harder (season, landscapes) and the A01 table would have failed as well.
# Also fetches the 01.03-against-01.02 checks of 7 Dec from Hugging Face, to read them again.
# From the repository folder; asks for the Hugging Face token (hidden, memory only):
#     bash dist/a01_table_test.sh 2>&1 | tee /var/tmp/a01_table_log.txt
set -uo pipefail

REPO=$(pwd)
W=/var/tmp/a01table
E=/var/tmp/enrico
A01_AUX_NAME=IME___AXE1D_CLUT_20261017T000000_20990101T000000_20261019T112255____________O_001
ENRICO=(
    IME03_1CSP__RGB3_20261114T102032_20261114T102034_20261127T210330_04871_R007_O_A02
    IME05_1CSP__RGB3_20261129T092401_20261129T092403_20261130T200518_09219_R027_O_A02
    IME04_1CSP__RGB3_20261209T052600_20261209T052602_20261209T115805_05248_R004_O_A02
)
mkdir -p "$W/aux" dist/a01table

echo "== 1 the A01 AUX file and the checks of 7 Dec, from Hugging Face"
if [ ! -f "$W/hf/var_tmp/aux_0102/$A01_AUX_NAME.xml" ]; then
    read -r -s -p "HF token: " HF_TOKEN; echo; export HF_TOKEN
    docker run --rm --network host -e HF_TOKEN -v "$W:/w" python:3.12-slim sh -c \
        "pip install -q huggingface_hub 2> /dev/null && hf download paramkaur10/iride-eaglet-a02 --repo-type dataset \
         --include 'var_tmp/aux_0102/*' --include 'var_tmp/l1d_0103_check/*.txt' --include 'var_tmp/files/*.txt' \
         --local-dir /w/hf > /dev/null"
    unset HF_TOKEN
fi
[ -f "$W/hf/var_tmp/aux_0102/$A01_AUX_NAME.xml" ] || { echo "no A01 AUX file from Hugging Face"; exit 1; }
cp "$W"/hf/var_tmp/l1d_0103_check/*.txt "$W"/hf/var_tmp/files/*.txt dist/a01table/ 2> /dev/null

echo; echo "== 2 the A01 table with the A02 colour balance"
A02_AUX=$(ls aux/IME___AXE1D_CLUT_*.xml | tail -n 1)
HYBRID=$(python3 - "$W/hf/var_tmp/aux_0102/$A01_AUX_NAME.xml" "$A02_AUX" "$W/aux" <<'EOF'
import re, sys
from datetime import datetime, timezone
from pathlib import Path
a01, a02, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
t1, t2 = a01.read_text(), a02.read_text()
pat = re.compile(r"<Colour_Balance\b[^>]*/>")
b2 = pat.search(t2)
if not pat.search(t1) or not b2:
    sys.exit("no <Colour_Balance .../> in one of the AUX files")
name_old = a01.stem
now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
name_new = name_old[:49] + now + name_old[64:]
text = pat.sub(b2.group(0), t1, count=1).replace(name_old, name_new)
(out / f"{name_new}.xml").write_text(text)
print(out / f"{name_new}.xml")
EOF
) || exit 1
echo "made $(basename "$HYBRID")"
grep -o '<Colour_Balance[^>]*>' "$W/hf/var_tmp/aux_0102/$A01_AUX_NAME.xml" | sed 's/^/   A01 AUX: /'
grep -o '<Colour_Balance[^>]*>' "$HYBRID" | sed 's/^/   new:     /'

echo; echo "== 3 Enrico's three with the A01 table, against 01.03 and Sentinel-2"
for n in "${ENRICO[@]}"; do
    sat=${n:0:5}; start=${n:17:15}
    old_l1d=$(ls "$E/$sat"/WD_*/"${sat}"_1DSP__*.zip 2> /dev/null | head -n 1)
    s2=$(ls "$E/s2_cache/${sat}_${start}"_*.tif 2> /dev/null | head -n 1)
    [ -f "$E/l1c/$n.zip" ] && [ -n "$old_l1d" ] && [ -n "$s2" ] || { echo "$sat: files of enrico_scenes.sh missing"; continue; }
    if ! ls "$W/test/$sat"/WD_*/"${sat}"_1DSP__*.zip > /dev/null 2>&1; then
        TEST_ROOT="$W/test/$sat" AUX="$HYBRID" IMAGE_NAME=ipf-ime-msi-l1d docker/test_image.sh "$E/l1c/$n.zip" \
            > "$W/test_$sat.log" 2>&1
        grep -E "FAIL|ALL CHECKS|Colour correction" "$W/test_$sat.log" | head -n 4 | sed "s/^/$sat: /"
    fi
    new_l1d=$(ls "$W/test/$sat"/WD_*/"${sat}"_1DSP__*.zip 2> /dev/null | head -n 1)
    [ -n "$new_l1d" ] || { echo "$sat: no L1D with the A01 table, see $W/test_$sat.log"; continue; }
    echo "---- $sat"
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$REPO:/repo" -v /var/tmp:/var/tmp \
        ipf-ime-msi-l1d:01.03 python /repo/dist/s2_compare.py --l1c "$E/l1c/$n.zip" --s2 "$s2" \
        --l1d "01.03=$old_l1d" --l1d "A01table=$new_l1d" --out "$W/compare/$sat" --src /repo/src
    for f in report.txt scene.jpg windows.jpg; do
        [ -f "$W/compare/$sat/$f" ] && cp "$W/compare/$sat/$f" "dist/a01table/${sat}_$f"
    done
done
echo; echo "done: dist/a01table/ (comparisons, and the checks of 7 Dec: *.compare.txt, compare_*.txt)"
