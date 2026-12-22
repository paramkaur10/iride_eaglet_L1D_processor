#!/bin/bash
# run_0104.sh: the 01.04 test on this server (each satellite's added light taken off before the colour table).
#   1. a worktree of main (dc07381) with dist/added_light_0104.patch: /var/tmp/v104/src
#   2. the table fitted again from the December LUT build, with the added light per satellite: /var/tmp/v104/work
#      (the December build in /var/tmp/opt2/work/refit_dec is only read; no download, no network)
#   3. the 01.04 test image with the new AUX file (eaglet-offsets:01.04)
#   4. Rome (IME03 8 Dec), Naples (IME04 5 Dec), IME02 4 Dec and IME08 8 Dec through it: /var/tmp/v104/runs/<scene>
#   5. 01.03 and 01.04 of each scene against Sentinel-2: /var/tmp/v104/compare/<scene>, pictures also in dist/v104/
# From the repository folder, with added_light_0104.patch, run_0104.sh, s2_compare.py and rome_dig.py in dist/:
#     nohup bash dist/run_0104.sh > /var/tmp/v104_log.txt 2>&1 &
#     tail -f /var/tmp/v104_log.txt
# Run again after a stop: the steps already done are skipped.
set -euo pipefail

REPO=$(pwd)
W=/var/tmp/v104
OLD=/var/tmp/opt2/work/refit_dec
BASE=dc07381
IMG=eaglet-offsets
LUT_IMAGE=eaglet-lut-tools
OLD_IMAGE=ipf-ime-msi-l1d:01.03
APP=/opt/ipf-ime-msi-l1d/iride_eaglet_processor_v2-main
SCENES=(
    "rome   IME03 /var/tmp/ime03_1208 IME03_1CSP__RGB3_20261208T"
    "naples IME04 /var/tmp/ime04_1205 IME04_1CSP__RGB3_20261205T"
    "ime02  IME02 /var/tmp/new_1209   IME02_1CSP__RGB3_20261204T095430"
    "ime08  IME08 /var/tmp/new_1209   IME08_1CSP__RGB3_20261208T095505"
)
step() { echo; echo "== $* ($(date -u +%H:%M:%S) UTC)"; }

step "0 checks"
for f in dist/added_light_0104.patch dist/s2_compare.py dist/rome_dig.py models/clarity_eaglet2_fp32/SHA256SUMS \
         "$OLD/fit.json" "$OLD/inventory.json" "$OLD/lut_fit.npz"; do
    [ -f "$f" ] || { echo "missing: $f" >&2; exit 2; }
done
for d in s2 eag10 align; do [ -d "$OLD/$d" ] || { echo "missing: $OLD/$d" >&2; exit 2; }; done
for i in "$LUT_IMAGE" "$OLD_IMAGE"; do
    docker image inspect "$i" > /dev/null 2>&1 || { echo "no Docker image $i" >&2; exit 2; }
done
git cat-file -e "$BASE^{commit}" || { echo "no commit $BASE in this repository" >&2; exit 2; }
df -h /var/tmp "$(docker info -f '{{.DockerRootDir}}')"
FREE=$(df -BG --output=avail /var/tmp | tail -n 1 | tr -dc 0-9)
[ "$FREE" -ge 15 ] || { echo "only ${FREE} GB free in /var/tmp; about 15 GB are needed" >&2; exit 2; }
mkdir -p "$W" dist/v104

step "1 the 01.04 worktree"
if [ ! -d "$W/src" ]; then
    git worktree add --detach "$W/src" "$BASE"
    git -C "$W/src" apply "$REPO/dist/added_light_0104.patch"
    ln -s "$REPO/models/clarity_eaglet2_fp32" "$W/src/models/clarity_eaglet2_fp32"
fi
git -C "$W/src" status --short

step "2 the table fitted again, with the added light per satellite (no download)"
if ! ls "$W"/work/aux/IME___AXE1D_CLUT_*.xml > /dev/null 2>&1; then
    mkdir -p "$W/work"
    cp "$OLD/inventory.json" "$W/work/"
    for d in s2 pairs eag10 align s2_chips xml; do
        [ -e "$OLD/$d" ] && ln -sfn "$OLD/$d" "$W/work/$d"
    done
    # the options of the December build (left-out satellites, days for the shares, real pairs, k_groups)
    read -r EX DT RP KG < <(docker run --rm --network none -v /var/tmp:/var/tmp "$LUT_IMAGE" python -c "
import json, numpy as np
f = json.load(open('$OLD/fit.json')); z = np.load('$OLD/lut_fit.npz')
print(','.join(f.get('excluded_sats', [])) or '-', f['share_max_dt'], 'yes' if f.get('real_products', 0) else 'no',
      float(z['k_groups']) if 'k_groups' in z.files else '-')")
    OPTS=(--baseline A02 --share-max-dt "$DT")
    [ "$EX" != - ] && OPTS+=(--exclude-sats "$EX")
    [ "$RP" = no ] && OPTS+=(--no-real-pairs)
    [ "$KG" != - ] && OPTS+=(--k-groups "$KG")
    # the world chips of the December build (its s2_chips, or else the first chips.csv found)
    CHIPS="$OLD/s2_chips"
    if [ ! -f "$CHIPS/chips.csv" ]; then
        CSV=$(find /var/tmp/opt2 /root/lut -name chips.csv 2> /dev/null | head -n 1 || true)
        [ -n "$CSV" ] && CHIPS=$(dirname "$CSV")
    fi
    [ -f "$CHIPS/chips.csv" ] && OPTS+=(--chips "$CHIPS") || echo "no world chips found: the table from the footprints alone"
    echo "as the December build: ${OPTS[*]} (the 01.03 AUX file says 79 Sentinel-2 sources; the fit below should too)"
    MOUNTS=(-v /var/tmp:/var/tmp)
    [ -d /root/lut ] && MOUNTS+=(-v /root/lut:/root/lut:ro)
    docker run --rm --network none -u 0 -e HOME=/tmp -e MPLCONFIGDIR=/tmp "${MOUNTS[@]}" \
        -v "$W/src/src:$APP/src:ro" -v "$W/src/tools:$APP/tools:ro" -v "$W/src/aux:$APP/aux:ro" \
        "$LUT_IMAGE" python "$APP/tools/build_lut_v4.py" --work "$W/work" --reuse-work --offset-per-satellite \
        "${OPTS[@]}"
fi
NEW_AUX=$(ls "$W"/work/aux/IME___AXE1D_CLUT_*.xml | tail -n 1)
echo "new AUX file: $(basename "$NEW_AUX")"
cp "$W/work/summary.txt" dist/v104/lut_summary.txt
cp "$W/work/lut_check.png" dist/v104/ 2>/dev/null || true

step "3 the 01.04 test image ($IMG:01.04) with the new AUX file"
if ! docker image inspect "$IMG:01.04" > /dev/null 2>&1; then
    cp "$NEW_AUX" "$W/src/aux/"
    git -C "$W/src" add aux/ src/ tools/ tests/ process_l1c.py task_table.xml
    (cd "$W/src" && IMAGE_NAME=$IMG docker/build_image.sh) > "$W/build.log" 2>&1 \
        || { tail -n 30 "$W/build.log"; echo "build failed: $W/build.log" >&2; exit 1; }
    tail -n 3 "$W/build.log"
    rm -rf "$W/src/dist/build"
    docker builder prune -f > /dev/null || true
fi

step "4 the scenes through 01.04"
for s in "${SCENES[@]}"; do
    read -r name sat folder prefix <<< "$s"
    l1c=$(find "$folder" -name "${prefix}*.zip" -not -path "*/WD_*" 2> /dev/null | head -n 1 || true)
    [ -n "$l1c" ] || l1c=$(find "$folder" -name "${prefix}*.zip" 2> /dev/null | head -n 1 || true)
    [ -n "$l1c" ] || { echo "$name: no L1C ${prefix}*.zip in $folder, left out"; continue; }
    if ls "$W/runs/$name"/WD_*/IME??_1DSP__*.zip > /dev/null 2>&1; then
        echo "$name: done before"; continue
    fi
    echo "$name: $(basename "$l1c")"
    (cd "$W/src" && TEST_ROOT="$W/runs/$name" AUX=none IMAGE_NAME=$IMG docker/test_image.sh "$l1c") \
        > "$W/runs_$name.log" 2>&1 || true
    grep -h "added light of" "$W/runs/$name"/WD_*.log 2>/dev/null | sed 's/^.* : //' | tail -n 1 || true
    grep -E "FAIL|ALL CHECKS|Processing times" "$W/runs_$name.log" || echo "$name: see $W/runs_$name.log"
done

step "5 01.03 and 01.04 against Sentinel-2"
for s in "${SCENES[@]}"; do
    read -r name sat folder prefix <<< "$s"
    ls "$W/runs/$name"/WD_*/IME??_1DSP__*.zip > /dev/null 2>&1 || { echo "$name: no 01.04 L1D"; continue; }
    old_l1d=("$folder")
    [ "$folder" = /var/tmp/new_1209 ] && old_l1d=("$folder/$sat")
    echo; echo "---- $name"
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$REPO:/repo" -v /var/tmp:/var/tmp \
        "$OLD_IMAGE" python /repo/dist/s2_compare.py --sat "$sat" \
        --l1d "01.03=${old_l1d[0]}" --l1d "01.04=$W/runs/$name" \
        --s2 /repo/dist /var/tmp/new_1209 /var/tmp/ime03_1208 /var/tmp/ime04_1205 \
        --out "$W/compare/$name" --src /repo/src || { echo "$name: comparison failed"; continue; }
    for f in report.txt scene.jpg windows.jpg; do
        [ -f "$W/compare/$name/$f" ] && cp "$W/compare/$name/$f" "dist/v104/${name}_$f"
    done
done

step "done"
echo "LUT build: $W/work/summary.txt; comparisons: $W/compare/<scene>/; copies in dist/v104/"
du -sh "$W" 2>/dev/null || true
df -h /var/tmp
