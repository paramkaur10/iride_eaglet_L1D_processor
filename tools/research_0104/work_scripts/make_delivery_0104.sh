#!/bin/bash
# Builds the delivery package of EAGLET2_L1D_PROC 01.04 for the PDGS, in dist/delivery_01.04/, from what is already
# built: the image ipf-ime-msi-l1d:01.04 (it is saved, not rebuilt), its build context in dist/build/, the two
# sample L1Ds in deliverables_0104/ and the repository files (manuals issue 1.2, Task Table, AUX file, CHANGELOG).
# Run from the repository folder:   bash dist/make_delivery_0104.sh
set -euo pipefail

VERSION=01.04
IMAGE=ipf-ime-msi-l1d:$VERSION
IMAGE_ID=sha256:fdd9f5b0b68957fa468a5d13da55f4a0d946a2e553b55a3c41ef3b3c36215510
AUX=IME___AXE1D_CLUT_20261001T000000_20990101T000000_20261204T155521____________O_001
OUT=dist/delivery_$VERSION
fail() { echo "STOP: $*" >&2; exit 1; }

# ---- checks before anything is written ----
[ -f task_table.xml ] || fail "run this from the repository folder"
grep -q "<Version>$VERSION</Version>" task_table.xml || fail "task_table.xml is not version $VERSION"
grep -q "1.2, 12 December 2026" <(unzip -p docs/EAGLET2_L1D_User_Manual.docx word/document.xml) \
    || fail "docs/ does not hold the issue 1.2 manuals: extract dist/repo_0104_files.tar.gz first"
id=$(docker image inspect "$IMAGE" --format '{{.Id}}') || fail "no image $IMAGE"
[ "$id" = "$IMAGE_ID" ] || fail "$IMAGE is $id, not the tested image $IMAGE_ID"
[ -f "aux/$AUX.xml" ] || fail "no aux/$AUX.xml"
[ -f "dist/${IMAGE%%:*}_$VERSION.pip-freeze.txt" ] || fail "no dist/${IMAGE%%:*}_$VERSION.pip-freeze.txt"
[ -f dist/build/Dockerfile-e2l1d-trixie ] || fail "no build context in dist/build"
grep -q "EAGLET2_L1D_PROC $VERSION" dist/build/Dockerfile-e2l1d-trixie || fail "dist/build is not the context of $VERSION"
for m in clarity_eaglet2_fp32 colour_residual_eaglet2_fp32; do
    (cd dist/build/$m && sha256sum --quiet -c SHA256SUMS) || fail "dist/build/$m does not match its SHA256SUMS"
done
(cd deliverables_0104 && sha256sum --quiet -c SHA256SUMS.txt) || fail "deliverables_0104 does not match its SHA256SUMS.txt"

rm -rf "$OUT"; mkdir -p "$OUT/samples"

# ---- the image, saved and gzipped as docker/build_image.sh --save does ----
ARCHIVE=IPF-IME-MSI-L1D-$VERSION.tar.gz
echo "Saving $IMAGE to $OUT/$ARCHIVE (a few minutes)"
docker save "$IMAGE" | gzip > "$OUT/$ARCHIVE"
gzip -t "$OUT/$ARCHIVE"
(cd "$OUT" && sha256sum "$ARCHIVE" > "$ARCHIVE.sha256")

# ---- the rest of the package ----
cp task_table.xml CHANGELOG.md "$OUT/"
cp "aux/$AUX.xml" "$OUT/"
cp docs/EAGLET2_L1D_ICD.pdf docs/EAGLET2_L1D_User_Manual.pdf "$OUT/"
cp "dist/${IMAGE%%:*}_$VERSION.pip-freeze.txt" "$OUT/"
tar czf "$OUT/build_context_$VERSION.tar.gz" -C dist/build .
cp deliverables_0104/*.zip deliverables_0104/SHA256SUMS.txt "$OUT/samples/"

# ---- one checksum file for the whole package ----
(cd "$OUT" && find . -type f ! -name SHA256SUMS | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS)

# ---- check it as the PDGS will ----
(cd "$OUT" && sha256sum -c "$ARCHIVE.sha256" && sha256sum --quiet -c SHA256SUMS && echo "SHA256SUMS: all files OK")
loaded=$(gunzip -c "$OUT/$ARCHIVE" | docker load 2>&1 | tail -n 1)
echo "docker load: $loaded"
[ "$(docker image inspect "$IMAGE" --format '{{.Id}}')" = "$IMAGE_ID" ] && echo "image ID after load: $IMAGE_ID (the tested image)"
docker run --rm --network none "$IMAGE" python -c "import torch, rasterio; print('image runs offline: ok')"

echo
ls -la "$OUT" "$OUT/samples"
du -sh "$OUT"
