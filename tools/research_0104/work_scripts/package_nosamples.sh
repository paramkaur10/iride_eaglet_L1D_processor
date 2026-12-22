#!/bin/bash
# Makes Enrico's package without the sample L1Ds: dist/EAGLET2_L1D_01.04_delivery.tar
# Run from the repository folder, after extracting manual_nosamples.tar.gz into docs/.
set -euo pipefail
OUT=dist/delivery_01.04
if grep -q "samples/" <(unzip -p docs/EAGLET2_L1D_User_Manual.docx word/document.xml); then
    echo "STOP: docs/ still has the manual that lists samples/"; exit 1
fi
rm -rf "$OUT/samples"
cp docs/EAGLET2_L1D_User_Manual.pdf "$OUT/"
(cd "$OUT" && rm -f SHA256SUMS && find . -type f | sed 's|^\./||' | sort | xargs sha256sum > SHA256SUMS \
    && sha256sum --quiet -c SHA256SUMS && sha256sum -c IPF-IME-MSI-L1D-01.04.tar.gz.sha256)
rm -f dist/EAGLET2_L1D_01.04_delivery*.tar
tar cf dist/EAGLET2_L1D_01.04_delivery.tar -C dist delivery_01.04
tar tvf dist/EAGLET2_L1D_01.04_delivery.tar
ls -la dist/EAGLET2_L1D_01.04_delivery.tar
