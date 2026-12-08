#!/usr/bin/env python3
"""
aux_validity.py: a colour AUX file (AXE1D_CLUT) with another validity start, under the name that goes with it.

The fitting tools copy the validity of the file they start from (build_lut_v4.py's template). A new table is
delivered valid from the first day of the products it was fitted on, as the built-in file of 01.02 (17 Oct 2026,
the A01 products of its LUT). The name, <File_Name> and <Validity_Start> change; everything else, the creation time
in the name included, stays as it is. The tables are not touched: their SHA-256 in the file still match.

    python tools/aux_validity.py <AUX .xml> --start 2026-10-01 --out <folder>
"""
import argparse
import re
from datetime import datetime
from pathlib import Path

NAME = re.compile(r"^(IME___AXE1D_CLUT)_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{8}T\d{6})(_+O_\d{3})$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aux", type=Path)
    ap.add_argument("--start", required=True, help="first day of validity, YYYY-MM-DD")
    ap.add_argument("--out", type=Path, required=True, help="folder for the new file")
    a = ap.parse_args()

    start = datetime.strptime(a.start, "%Y-%m-%d")
    m = NAME.match(a.aux.stem)
    if not m:
        raise SystemExit(f"not a colour AUX file name: {a.aux.name}")
    name = f"{m.group(1)}_{start:%Y%m%dT%H%M%S}_{m.group(3)}_{m.group(4)}{m.group(5)}"
    text = a.aux.read_text(encoding="utf-8")
    for pattern, new in ((r"<File_Name>[^<]*</File_Name>", f"<File_Name>{name}</File_Name>"),
                         (r"<Validity_Start>[^<]*</Validity_Start>",
                          f"<Validity_Start>UTC={start:%Y-%m-%dT%H:%M:%S}</Validity_Start>")):
        text, n = re.subn(pattern, new, text, count=1)
        if n != 1:
            raise SystemExit(f"{a.aux.name}: no {pattern.split('>')[0]}>")
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{name}.xml"
    if path.resolve() == a.aux.resolve():
        raise SystemExit("the new file would replace the input: choose another --out")
    path.write_text(text, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
