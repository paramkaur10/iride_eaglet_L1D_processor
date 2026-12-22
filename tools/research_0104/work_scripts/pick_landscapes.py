#!/usr/bin/env python3
"""
pick_landscapes.py: A02 L1C tiles for a LUT build with more kinds of landscape than the Mediterranean.

Reads the footprints CSV of ftp_a02.py (footprints) and picks, in each region below, the clearest full-size tiles
with the sun high enough: one per pass, never two within 1 degree, never one already in the LUT build named with
--inventory (same satellite and sensing time), never one named with --skip (e.g. the scenes kept for the test).
Writes the names file for ftp_a02.py get, and shows what it picked.

    python3 pick_landscapes.py /var/tmp/a02_footprints.csv --inventory <LUT build>/inventory.json \\
        --skip <names...> --out /var/tmp/lut_wide/names.txt
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftp_a02 import MIN_MB, UNKNOWN_CLOUD, number      # noqa: E402

# (name, lon from, lon to, lat from, lat to, tiles at most): the first region that holds a tile's centre wins
REGIONS = [
    ("South Asia (irrigated winter crops)", 66, 92, 5, 35, 4),
    ("Middle East", 34, 62, 12, 40, 2),
    ("Balkans and Anatolia (dry hills)", 18.6, 45, 36, 47, 3),
    ("Iberia (dry hills, farmland)", -10, 3.5, 36, 44, 2),
    ("North Africa and Sahel", -18, 45, 10, 36, 2),
    ("Africa south of the Sahel", -18, 52, -35, 10, 2),
    ("East and Southeast Asia", 92, 150, -11, 46, 2),
    ("Americas", -170, -30, -56, 70, 2),
    ("Central and northern Europe (farmland)", -10, 40, 47, 62, 2),
]


def region_of(lon, lat):
    for name, x0, x1, y0, y1, _ in REGIONS:
        if x0 <= lon < x1 and y0 <= lat < y1:
            return name
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--inventory", type=Path, help="the LUT build's inventory.json: its products are not picked")
    ap.add_argument("--skip", nargs="*", default=[], help="product names not to pick (L1C names)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-cloud", type=float, default=UNKNOWN_CLOUD, help="cloud %% at most, when known")
    ap.add_argument("--min-sun", type=float, default=20.0, help="sun elevation at least (degrees)")
    a = ap.parse_args()

    have = set()
    if a.inventory and a.inventory.exists():
        have = {(p["sat"], p["sensing"][:15]) for p in json.loads(a.inventory.read_text())}
    have |= {(n[:5], n[17:32]) for n in a.skip}
    rows = [r for r in csv.DictReader(a.csv.open()) if not r.get("note")]
    print(f"{len(rows)} tiles in {a.csv}; {len(have)} acquisitions not to pick (the LUT build's and --skip)")

    per_pass = {}
    for r in rows:
        lon, lat, sun = number(r.get("lon")), number(r.get("lat")), number(r.get("sun_elevation"))
        cloud = number(r.get("cloud"))
        if lon is None or lat is None or int(r["size_mb"]) < MIN_MB or (r["sat"], r["sensing"][:15]) in have:
            continue
        if (cloud if cloud is not None else UNKNOWN_CLOUD) > a.max_cloud or (sun is not None and sun < a.min_sun):
            continue
        reg = region_of(lon, lat)
        if reg:
            per_pass.setdefault((reg, r["sat"], r["orbit"]), []).append(r)

    chosen = []
    for name, *_, n_max in REGIONS:
        cands = []
        for (reg, _, _), rs in per_pass.items():
            if reg != name:
                continue
            r = min(rs, key=lambda r: (number(r.get("cloud")) if number(r.get("cloud")) is not None else UNKNOWN_CLOUD,
                                       -(number(r.get("sun_elevation")) or 0)))
            cands.append(r)
        cands.sort(key=lambda r: (number(r.get("cloud")) if number(r.get("cloud")) is not None else UNKNOWN_CLOUD,
                                  -(number(r.get("sun_elevation")) or 0)))
        got = []
        for r in cands:
            if len(got) >= n_max:
                break
            if any(abs(float(r["lat"]) - float(c["lat"])) < 1 and abs(float(r["lon"]) - float(c["lon"])) < 1
                   for c, _ in chosen + got):
                continue
            got.append((r, name))
        if not got:
            print(f"  {name}: no tile")
        chosen += got

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as fh:
        fh.write("# LUT build with more landscapes: one tile per line, then its region\n")
        for r, name in chosen:
            fh.write(f"{r['name']}  # {name}, lat {r['lat']} lon {r['lon']}, sun {r['sun_elevation']}, "
                     f"cloud {r.get('cloud') or '?'}\n")
    print(f"\n{len(chosen)} tiles, {sum(int(r['size_mb']) for r, _ in chosen) / 1e3:.1f} GB, in {a.out}:")
    for r, name in chosen:
        print(f"  {r['sat']} {r['sensing']}  lat {float(r['lat']):6.2f} lon {float(r['lon']):8.2f}  "
              f"sun {number(r.get('sun_elevation')) or 0:4.1f}  cloud {r.get('cloud') or '?':>4}  "
              f"{int(r['size_mb']):4} MB  {name}")


if __name__ == "__main__":
    main()
