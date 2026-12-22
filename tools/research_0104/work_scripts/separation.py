#!/usr/bin/env python3
"""
separation.py: how much of Sentinel-2's colour difference between red (roofs, soil) and green (vegetation) survives in
an L1C? For comparing processing baselines (A01, A02) on scenes that have a Sentinel-2 file of the same days.

For each L1C and its Sentinel-2 tif: the L1C at 10 m in TOA reflectance (its own XML calibration), moved onto
Sentinel-2's 20 m grid (shift measured on edges); Sentinel-2 sorts the pixels into red (R/G > 1.08), green
(CIELAB a* < -2) and dark (darkest 15%). Then, in ln(R/G) and ln(B/G):
    separation = (mean of red - mean of green) / spread inside the two groups
for Sentinel-2 and for the L1C, and their ratio: the share of Sentinel-2's separation the L1C keeps (1 = all of it).
Reads only. Uses rome_dig.py (same folder).

    python separation.py --scene <L1C zip> <Sentinel-2 tif> [--scene ...] --out <folder> [--src /repo/src]
"""
import argparse
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import rasterio
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_dig as rd           # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", nargs=2, action="append", required=True, metavar=("L1C", "S2"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=Path("/repo/src"))
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"{'product':34} {'base':4} {'red%':>5} {'green%':>6}   {'ln(R/G): S2':>11} {'L1C':>6} {'kept':>5}   "
        f"{'ln(B/G): S2':>11} {'L1C':>6} {'kept':>5}   {'R/G red, green: S2':>18} {'L1C':>11}  shift (m)")
    for z, s2 in a.scene:
        z, s2 = Path(z), Path(s2)
        tif, names = rd.members(z)
        cal, _ = rd.l1c_calibration(z, names)
        g = np.array([cal[b][0] for b in (1, 2, 3)])
        o = np.array([cal[b][1] for b in (1, 2, 3)])
        with rasterio.open(tif) as src:
            f = max(1, int(round(10.0 / abs(src.transform.a))))
        R, tf, crs = rd.block_means(tif, f, lambda dn: dn * g[:, None, None] + o[:, None, None])
        with rasterio.open(s2) as src:
            T = src.read([1, 2, 3]).astype("float64")
            T = np.where(T > 0, T, np.nan)
            ref = SimpleNamespace(transform=src.transform, crs=src.crs, height=T.shape[1], width=T.shape[2])
        G = rd.onto(R[1:2], tf, crs, ref)[0]
        ok = np.isfinite(G) & np.isfinite(T[1])
        dr, dc, peak = rd.phase_shift(rd.edges(T[1], ok), rd.edges(G, ok))
        dx, dy = dc * ref.transform.a, dr * ref.transform.e
        A = rd.onto(R, Affine.translation(dx, dy) * tf, crs, ref)
        ok = np.isfinite(A).all(0) & (np.nan_to_num(A) > 0).all(0) & np.isfinite(T).all(0)
        x, t = A[:, ok].T.astype("float64"), T[:, ok].T
        lt = rd.lab(np.clip(t / 0.3, 0, 1))
        s = t.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (t[:, 0] / t[:, 1] > 1.08)
        m = re.search(r"_(A\d\d)\.zip$", z.name)
        base = m.group(1) if m else "?"
        if red.sum() < 100 or green.sum() < 100:
            say(f"{z.name[:34]:34} {base:4}  too few red or green pixels by Sentinel-2 (red {red.sum()}, green {green.sum()})")
            continue

        def sep(c, j):
            return (c[red, j].mean() - c[green, j].mean()) / np.sqrt(0.5 * (c[red, j].var() + c[green, j].var()))

        cs = np.column_stack([np.log(t[:, 0] / t[:, 1]), np.log(t[:, 2] / t[:, 1])])
        cx = np.column_stack([np.log(x[:, 0] / x[:, 1]), np.log(x[:, 2] / x[:, 1])])
        s_rg, x_rg, s_bg, x_bg = sep(cs, 0), sep(cx, 0), sep(cs, 1), sep(cx, 1)
        say(f"{z.name[:34]:34} {base:4} {100 * red.mean():5.1f} {100 * green.mean():6.1f}   {s_rg:11.2f} {x_rg:6.2f} "
            f"{x_rg / s_rg:5.2f}   {s_bg:11.2f} {x_bg:6.2f} {x_bg / s_bg:5.2f}   "
            f"{np.median(t[red, 0] / t[red, 1]):8.2f} {np.median(t[green, 0] / t[green, 1]):5.2f}    "
            f"{np.median(x[red, 0] / x[red, 1]):5.2f} {np.median(x[green, 0] / x[green, 1]):5.2f}  "
            f"{dx:+.0f} {dy:+.0f} (peak {peak:.2f})")
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()