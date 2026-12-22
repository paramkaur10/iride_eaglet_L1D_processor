#!/usr/bin/env python3
"""
older_reference.py: Sentinel-2 references from ANOTHER time for the products of a LUT build, on the same 10 m grids.

reference_test.py fits each product's calibration against Sentinel-2 of the same days. At run time the reference
would be older: a composite of the same season a year before, or of the last months. This builds such references
the way the LUT build builds its composites (Sentinel-2 L1C, clouds out with the L2A classes and OmniCloudMask, the
closest clear passes first), only around another date: the EAGLET date shifted by --shift-days (default -365: the
same season a year before), searching --window days around it. Then:
    reference_test.py --work <the LUT build> --ref <this --out>
scores each product with its calibration and NIR from the older reference, against the same-day Sentinel-2.

Writes <out>/s2/<product>_composite.tif (R, G, B, NIR, days) and <out>/s2/<product>.json; the single passes are
deleted once a composite is made. Needs the Copernicus Data Space (client id and secret are asked for, hidden, and
kept in memory only) and the LUT tools image (OmniCloudMask). Run again after a stop: what is on disk is kept.

From the repository folder:
    docker run --rm -it -u 0 -e HOME=/tmp -v "$PWD:/repo" -v /var/tmp:/var/tmp eaglet-lut-tools \\
        python /repo/dist/older_reference.py --work /var/tmp/opt2/work/refit_dec --out /var/tmp/ref_older
"""
import argparse
import getpass
import os
import shutil
import sys
from datetime import timedelta
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True, help="the LUT build (inventory.json, pairs/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--shift-days", type=float, default=-365.0)
    ap.add_argument("--window", type=float, default=10.0, help="days around the shifted date (then twice that)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.out.resolve() == a.work.resolve():
        raise SystemExit("--out must be a new folder, not the LUT build")
    sys.path.insert(0, str(a.repo / "tools"))
    import build_lut_v4 as bv            # noqa: E402

    if not os.environ.get("CDSE_CLIENT_ID"):
        os.environ["CDSE_CLIENT_ID"] = getpass.getpass("CDSE client id (hidden): ").strip()
    if not os.environ.get("CDSE_CLIENT_SECRET"):
        os.environ["CDSE_CLIENT_SECRET"] = getpass.getpass("CDSE client secret (hidden): ").strip()
    bv.WINDOW_DAYS, bv.WINDOW_DAYS_MAX = a.window, 2 * a.window
    cdse, ocm = bv.Lazy(bv.CDSE), bv.Lazy(lambda: bv.CloudMask(a.device))

    folder = a.out / "s2"
    folder.mkdir(parents=True, exist_ok=True)
    prods = [p for p in bv.load_inventory(a.work)
             if (a.work / "pairs" / f"{p['stem']}.npz").exists() and p.get("calibration_ok", True)]
    bv.log(f"{len(prods)} products with pairs in {a.work}; references around the EAGLET date "
           f"{a.shift_days:+g} days, within {a.window:g} (then {2 * a.window:g}) days")

    def one(p):
        q = dict(p)
        q["time"] = (bv.utc(p["time"]) + timedelta(days=a.shift_days)).isoformat()
        bv.s2_one(q, folder, cdse, ocm, False)
        shutil.rmtree(folder / p["stem"], ignore_errors=True)      # the single passes: the composite is enough

    bv.each_product(prods, "older Sentinel-2", one)
    made = sorted(folder.glob("*_composite.tif"))
    bv.log(f"{len(made)} references in {folder}")


if __name__ == "__main__":
    main()
