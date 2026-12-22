#!/usr/bin/env python3
"""
a01_a02.py: what did processing baseline A02 change against A01, on the SAME acquisition?

For each pair (the A01 and the A02 L1C of one acquisition), at 10 m (block means), each in TOA reflectance with its own
XML calibration, the two lined up (the shift between them measured on edges):
  1. the calibration of each (gain and offset per band, from its XML);
  2. per band, A02 against A01: A02 = a x A01 + c, how well that holds (R2), and whether it bends (the slope in the
     dark, middle and bright thirds);
  3. whether A02 mixes the bands: A02 band = m_R x A01 R + m_G x A01 G + m_B x A01 B + c (the 3 x 3 matrix);
  4. the colour information: the spread of ln(R/G) and ln(B/G) over the scene in each, and how well A02's colours
     follow A01's (correlation). If A02 squeezed or mixed the colours, its spread is smaller and the correlation low;
  5. with --s2 for the pair (a Sentinel-2 tif of the same days): on what Sentinel-2 shows red (roofs, soil) and green,
     how far apart the two groups are in each baseline's colours (difference of the means over the spread inside
     the groups). If A01 tells them apart and A02 does not, A02 lost what the colour table needs.
Reads only; changes nothing. Uses rome_dig.py (same folder).

    python a01_a02.py --pair <A01 zip> <A02 zip> [--s2 <tif>] [--pair ...] --out <folder> [--src /repo/src]
(--s2 belongs to the --pair before it.)
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rasterio.transform import Affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_dig as rd           # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("A01", "A02"))
    ap.add_argument("--s2", action="append", default=[], help="Sentinel-2 tif for the --pair before it")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=Path("/repo/src"))
    raw = sys.argv[1:]
    s2_of, k = {}, -1
    for i, x in enumerate(raw):                       # which --s2 belongs to which --pair
        if x == "--pair":
            k += 1
        if x == "--s2" and i + 1 < len(raw):
            s2_of[k] = Path(raw[i + 1])
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    def load(zp):
        tif, names = rd.members(zp)
        cal, _ = rd.l1c_calibration(Path(zp), names)
        g = np.array([cal[b][0] for b in (1, 2, 3)])
        o = np.array([cal[b][1] for b in (1, 2, 3)])
        import rasterio
        with rasterio.open(tif) as src:
            f = max(1, int(round(10.0 / abs(src.transform.a))))
        R, tf, crs = rd.block_means(tif, f, lambda dn: dn * g[:, None, None] + o[:, None, None])
        return R, tf, crs, g, o

    def grid_of(tf, crs, shape):
        return SimpleNamespace(transform=tf, crs=crs, height=shape[0], width=shape[1])

    def align(R, tf, crs, ref, refG):
        """R moved onto ref's grid, after measuring how far its edges must move to lie on refG's"""
        G = rd.onto(R[1:2], tf, crs, ref)[0]
        ok = np.isfinite(G) & np.isfinite(refG)
        dr, dc, peak = rd.phase_shift(rd.edges(refG, ok), rd.edges(G, ok))
        dx, dy = dc * ref.transform.a, dr * ref.transform.e
        return rd.onto(R, Affine.translation(dx, dy) * tf, crs, ref), dx, dy, peak

    for k, (z1, z2) in enumerate(a.pair):
        z1, z2 = Path(z1), Path(z2)
        say(f"\n==== {z1.name[:32]}  (A01: {z1.name[49:64]} processing, A02: {z2.name[49:64]})")
        R1, tf1, crs1, g1, o1 = load(z1)
        R2, tf2, crs2, g2, o2 = load(z2)
        say("1. CALIBRATION in the XML (reflectance = gain x DN + offset)")
        for lab, g, o in (("A01", g1, o1), ("A02", g2, o2)):
            say(f"   {lab}  gain " + " ".join(f"{v:.4e}" for v in g) + "   offset " + " ".join(f"{v:+.4f}" for v in o))
        say("   A02 / A01 gain: " + " ".join(f"{v:.3f}" for v in g2 / g1)
            + "   (red/green " + f"{(g2[0] / g2[1]) / (g1[0] / g1[1]):.3f}, blue/green {(g2[2] / g2[1]) / (g1[2] / g1[1]):.3f})")

        s2 = s2_of.get(k)
        if s2 and s2.exists():
            import rasterio
            with rasterio.open(s2) as src:
                T = src.read([1, 2, 3]).astype("float64")
                T = np.where(T > 0, T, np.nan)
                ref = grid_of(src.transform, src.crs, T.shape[1:])
            A2, dx2, dy2, p2 = align(R2, tf2, crs2, ref, T[1])
            A1, dx1, dy1, p1 = align(R1, tf1, crs1, ref, T[1])
            say(f"   on Sentinel-2's grid ({s2.name}): A01 moved {dx1:+.0f} m east {dy1:+.0f} m north (peak {p1:.2f}), "
                f"A02 moved {dx2:+.0f} m east {dy2:+.0f} m north (peak {p2:.2f})")
        else:
            T = None
            ref = grid_of(tf2, crs2, R2.shape[1:])
            A2 = R2.astype("float32")
            A1, dx1, dy1, p1 = align(R1, tf1, crs1, ref, R2[1])
            say(f"   A01 moved {dx1:+.0f} m east {dy1:+.0f} m north onto A02 (peak {p1:.2f})")

        ok = np.isfinite(A1).all(0) & np.isfinite(A2).all(0) & (A1 > 0).all(0) & (A2 > 0).all(0)
        if T is not None:
            ok &= np.isfinite(T).all(0)
        x1, x2 = A1[:, ok].T.astype("float64"), A2[:, ok].T.astype("float64")
        say(f"   {ok.sum()} cells in common")

        say("2. PER BAND, A02 = a x A01 + c   (R2; slope in the dark / middle / bright third of A01)")
        for b, nm in enumerate("RGB"):
            A = np.column_stack([x1[:, b], np.ones(len(x1))])
            (s, c), *_ = np.linalg.lstsq(A, x2[:, b], rcond=None)
            r2 = 1 - np.var(x2[:, b] - A @ [s, c]) / np.var(x2[:, b])
            q = np.percentile(x1[:, b], [0, 33, 67, 100])
            slopes = []
            for lo, hi in zip(q[:-1], q[1:]):
                m = (x1[:, b] >= lo) & (x1[:, b] <= hi)
                slopes.append(np.polyfit(x1[m, b], x2[m, b], 1)[0] if m.sum() > 100 else np.nan)
            say(f"   {nm}: a {s:.3f}  c {c:+.4f}  R2 {r2:.3f}   slopes {' / '.join(f'{v:.3f}' for v in slopes)}")

        say("3. DOES A02 MIX THE BANDS? A02 band = m_R x A01 R + m_G x A01 G + m_B x A01 B + c")
        A = np.column_stack([x1, np.ones(len(x1))])
        for b, nm in enumerate("RGB"):
            m, *_ = np.linalg.lstsq(A, x2[:, b], rcond=None)
            r2 = 1 - np.var(x2[:, b] - A @ m) / np.var(x2[:, b])
            say(f"   A02 {nm} = {m[0]:+.3f} R {m[1]:+.3f} G {m[2]:+.3f} B {m[3]:+.4f}   (R2 {r2:.4f})")

        say("4. THE COLOURS: spread over the scene of ln(R/G), ln(B/G), and how well A02's follow A01's")
        c1 = np.column_stack([np.log(x1[:, 0] / x1[:, 1]), np.log(x1[:, 2] / x1[:, 1])])
        c2 = np.column_stack([np.log(x2[:, 0] / x2[:, 1]), np.log(x2[:, 2] / x2[:, 1])])
        for j, nm in enumerate(("ln(R/G)", "ln(B/G)")):
            say(f"   {nm}: spread (std) A01 {c1[:, j].std():.4f}, A02 {c2[:, j].std():.4f} "
                f"(A02/A01 {c2[:, j].std() / c1[:, j].std():.2f}); correlation A01-A02 {np.corrcoef(c1[:, j], c2[:, j])[0, 1]:.3f}")

        if T is not None:
            t = T[:, ok].T
            lt = rd.lab(np.clip(t / 0.3, 0, 1))
            s = t.sum(1)
            dark = s < np.percentile(s, 15)
            green = ~dark & (lt[:, 1] < -2)
            red = ~dark & ~green & (t[:, 0] / t[:, 1] > 1.08)
            ct = np.column_stack([np.log(t[:, 0] / t[:, 1]), np.log(t[:, 2] / t[:, 1])])
            say(f"5. RED (roofs, soil: {100 * red.mean():.1f}%) AGAINST GREEN ({100 * green.mean():.1f}%) by Sentinel-2: "
                "how far apart in each one's colours (difference of the means / spread inside the groups; bigger = "
                "easier to tell apart)")
            if red.sum() > 100 and green.sum() > 100:
                for lab_, cc in (("Sentinel-2", ct), ("A01", c1), ("A02", c2)):
                    sep = [(cc[red, j].mean() - cc[green, j].mean()) / np.sqrt(0.5 * (cc[red, j].var() + cc[green, j].var()))
                           for j in range(2)]
                    say(f"   {lab_:11} ln(R/G) {sep[0]:+.2f}   ln(B/G) {sep[1]:+.2f}   "
                        f"(median R/G red {np.exp(np.median(cc[red, 0])):.2f}, green {np.exp(np.median(cc[green, 0])):.2f})")
            else:
                say("   too few red or green cells")
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt")


if __name__ == "__main__":
    main()