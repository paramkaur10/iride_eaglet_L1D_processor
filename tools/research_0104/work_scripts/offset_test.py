#!/usr/bin/env python3
"""
offset_test.py: the 01.03 colour table was fitted on A02 products that add, on top of Sentinel-2, about the median
of the LUT build (fit.json "offsets", e.g. 0.035 / 0.027 / 0.047). A satellite that adds more (IME03) or less (IME04)
lands elsewhere in the table. Here the L1C is brought to that average before the table; and the table made from
Sentinel-2 alone (no real pair, so no offset learnt into it) is tried with and without the satellite's offset.

    python offset_test.py --l1c <L1C zip> --l1d <01.03 L1D zip> --s2 <Sentinel-2 tif of readme_figure>
                          --aux <colour AUX xml of 01.03> --work <LUT build work folder> --out <folder> [--src /repo/src]

The satellite's offset: the median over its products that fit well in fit.json (delivered = scale x (EAGLET made
from Sentinel-2 + offset)), in the L1C's own reflectance (scale x offset).
Versions, each compared with Sentinel-2 on its 20 m grid with the image moved onto it (as rome_dig.py):
  01.03 as made                       the L1D
  01.03, offset at the average        the satellite's offset replaced by the A02 average, then the 01.03 table
  simulation table                    the L1C as it is, then the table made from Sentinel-2 alone (lut_fit.npz q_sim)
  simulation table, offset off        the satellite's offset taken off, then the simulation table
Writes report.txt, scene.jpg, windows.jpg in --out (windows: Rome's places when the scene is Rome, otherwise the
greenest 1 km and the 1 km with the most red roofs and bare soil, by Sentinel-2). Reads only; changes nothing.
Uses rome_dig.py (same folder).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import Affine
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_dig as rd           # noqa: E402

DISPLAY, GAMMA = 0.3, 1.6
WINDOW_M = 1000
FLOOR = 0.002                   # reflectance a band keeps at least


def offsets_of(work, sat):
    """(offset of sat, A02 average offset, scale of sat (3,), text); offsets on Sentinel-2's scale"""
    fit = json.loads((work / "fit.json").read_text())
    inv = {p.get("label"): p for p in json.loads((work / "inventory.json").read_text())}
    rows = [r for r in fit["products"] if inv.get(r.get("product"), {}).get("sat") == sat and "off_b1" in r
            and r.get("R2_worst", 0) >= 0.8 and 0.8 <= r.get("brightness_x", 0) <= 1.6]
    if not rows:
        raise SystemExit(f"no product of {sat} fits well enough in {work / 'fit.json'} to measure its offset")
    off = np.array([np.median([r[f"off_b{b}"] for r in rows]) for b in (1, 2, 3)])
    avg = np.asarray(fit["offsets"], dtype="float64")
    bx = float(np.median([r["brightness_x"] for r in rows]))
    scale = bx * np.array([np.median([r["b1_over_g"] for r in rows]), 1.0, np.median([r["b3_over_g"] for r in rows])])
    text = (f"{sat} from {len(rows)} products ({', '.join(r['product'] for r in rows)}): adds {off[0]:+.3f} / "
            f"{off[1]:+.3f} / {off[2]:+.3f} on top of Sentinel-2, brightness x{bx:.2f}; the A02 average the 01.03 "
            f"table was fitted on: {avg[0]:+.3f} / {avg[1]:+.3f} / {avg[2]:+.3f}")
    return off, avg, scale, text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("l1c", "l1d", "s2", "aux", "work", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--src", type=Path, default=Path("/repo/src"), help="the processor's src folder")
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    from iride_eaglet_processor.colour_correction import ColourCorrection
    a.out.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    cc = ColourCorrection(a.aux)
    z = np.load(a.work / "lut_fit.npz")
    if "q_sim" not in z.files or z["q_sim"].shape != cc.q.shape:
        raise SystemExit(f"{a.work / 'lut_fit.npz'} has no simulation table of the AUX file's shape")
    cc_sim = ColourCorrection(a.aux)
    cc_sim.q = z["q_sim"].astype("float64")
    off, avg, scale, text = offsets_of(a.work, a.l1c.name[:5])
    say(text)
    to_avg = scale * (off - avg)                   # taken off the L1C (negative: added) to bring it to the average
    to_none = scale * off                          # taken off the L1C to leave no offset
    say(f"change to the L1C's reflectance before the table (+ adds, - takes off): to the average "
        f"{-to_avg[0]:+.4f} / {-to_avg[1]:+.4f} / {-to_avg[2]:+.4f}; offset off "
        f"{-to_none[0]:+.4f} / {-to_none[1]:+.4f} / {-to_none[2]:+.4f}")

    l1c_tif, names = rd.members(a.l1c)
    l1d_tif, _ = rd.members(a.l1d)
    cal, _ = rd.l1c_calibration(a.l1c, names)
    gains = np.array([cal[b][0] for b in (1, 2, 3)])
    offsets = np.array([cal[b][1] for b in (1, 2, 3)])
    with rasterio.open(l1c_tif) as src:
        px_m = abs(src.transform.a)
    f = cc.block_factor(px_m)

    def l1c_rho(dn):
        return dn * gains[:, None, None] + offsets[:, None, None]

    def l1d_rho(v):
        return v * 1e-4 - 0.1

    R, btf, bcrs = rd.block_means(l1c_tif, f, l1c_rho)
    D, _, _ = rd.block_means(l1d_tif, f, l1d_rho)
    ok_b = np.isfinite(R).all(0) & (np.nan_to_num(R) > 0).all(0) & np.isfinite(D).all(0)

    def table(tab, X, good=None):
        out = np.full_like(X, np.nan)
        good = (ok_b if good is None else good) & (np.nan_to_num(X) > 0).all(0)
        amap = tab.around_map(np.moveaxis(np.where(good, X, np.nan), 0, -1))
        out[:, good] = tab.apply(X[:, good].T, amap[good]).T
        return out

    def shifted(X, d):
        return np.maximum(X - d[:, None, None], FLOOR)

    plans = {"01.03 as made": None, "01.03, offset at the average": (cc, to_avg),
             "simulation table": (cc_sim, np.zeros(3)), "simulation table, offset off": (cc_sim, to_none)}
    blocks = {n: (D if p is None else table(p[0], shifted(R, p[1]))) for n, p in plans.items()}

    with rasterio.open(a.s2) as ref:
        T = ref.read().astype("float32")
        T = np.where(T > 0, T, np.nan)
        s2_tf, s2_crs = ref.transform, ref.crs
        G0 = rd.onto(R[1:2], btf, bcrs, ref)[0]
        both = np.isfinite(T).all(0) & np.isfinite(G0)
        dr, dc, _ = rd.phase_shift(rd.edges(T[1], both), rd.edges(G0, both))
        dx, dy = dc * s2_tf.a, dr * s2_tf.e
        moved = Affine.translation(dx, dy) * btf
        V = {n: rd.onto(v, moved, bcrs, ref) for n, v in blocks.items()}
    say(f"image moved {dx:+.0f} m east, {dy:+.0f} m north onto Sentinel-2")
    ok = np.isfinite(T).all(0)
    for v in V.values():
        ok &= np.isfinite(v).all(0) & (np.nan_to_num(v) > 0).all(0)
    ok = ndimage.binary_erosion(ok, iterations=2)
    t = T[:, ok].T
    lt = rd.lab(np.clip(t / DISPLAY, 0, 1))
    k = {n: float(np.median(v[:, ok].T.sum(1) / t.sum(1))) for n, v in V.items()}
    labs = {n: rd.lab(np.clip(v[:, ok].T / k[n] / DISPLAY, 0, 1)) for n, v in V.items()}
    de = {n: np.linalg.norm(labs[n] - lt, axis=1) for n in V}
    s = t.sum(1)
    dark = s < np.percentile(s, 15)
    green = ~dark & (lt[:, 1] < -2)
    red = ~dark & ~green & (t[:, 0] / t[:, 1] > 1.08)
    classes = [("whole scene", np.ones(len(t), bool)), ("Sentinel-2 green", green),
               ("Sentinel-2 red (roofs, soil)", red), ("Sentinel-2 dark (shadows, water, dense trees)", dark),
               ("the rest", ~(dark | green | red))]
    short = dict(zip(V, ("as made", "avg offset", "sim", "sim, off")))
    say(f"\n{int(ok.sum())} pixels of 20 m; brightness against Sentinel-2: "
        + ", ".join(f"{short[n]} x{k[n]:.2f}" for n in V))
    say("colour error against Sentinel-2 (CIELAB dE, lower is better)")
    say(f"   {'':46} {'share':>6} " + " ".join(f"{short[n]:>10}" for n in V))
    for name, m in classes:
        say(f"   {name:46} {100 * m.mean():5.1f}% " + " ".join(f"{de[n][m].mean():10.2f}" for n in V))
    say(f"   {'green shown green':46} {'':6} " + " ".join(f"{100 * (labs[n][green, 1] < 0).mean():9.0f}%"
                                                         for n in V))
    say("colours, median R/G and B/G (Sentinel-2 is the target)")
    say(f"   {'':46} {'Sentinel-2':>10} " + " ".join(f"{short[n]:>10}" for n in V))
    for name, m in classes:
        def rgbg(x):
            return f"{np.median(x[m, 0] / x[m, 1]):.2f} {np.median(x[m, 2] / x[m, 1]):.2f}"
        say(f"   {name:46} {rgbg(t):>10} " + " ".join(f"{rgbg(V[n][:, ok].T):>10}" for n in V))

    # ---- pictures -------------------------------------------------------------------------------------------------
    vals = T[:, ok]
    lo = np.percentile(vals, 2, axis=1)
    hi = lo + float(np.percentile((vals - lo[:, None]).ravel(), 98))

    def draw(X, valid=None, kk=1.0):
        rgb = np.clip((np.moveaxis(X / kk, 0, -1) - lo) / (hi - lo), 0, 1) ** (1 / GAMMA)
        rgb = np.nan_to_num(rgb, nan=1.0)
        if valid is not None:
            rgb[~valid] = 1.0
        return (255 * rgb).astype("uint8")

    def sheet(rows, path, title, cell):
        pad, top, head = 12, 40, 22
        ncol = max(len(r[1]) for r in rows)
        img = Image.new("RGB", (pad + ncol * (cell + pad), top + len(rows) * (head + cell + pad)), "white")
        d = ImageDraw.Draw(img)
        d.text((pad, 12), title, fill="black")
        for i, (label, cells) in enumerate(rows):
            y = top + i * (head + cell + pad)
            for j, (cap, arr) in enumerate(cells):
                x = pad + j * (cell + pad)
                d.text((x, y + 4), f"{label}: {cap}" if label and j == 0 else cap, fill="black")
                im = Image.fromarray(arr)
                zz = cell / max(im.size)
                im = im.resize((max(1, round(im.width * zz)), max(1, round(im.height * zz))),
                               Image.NEAREST if zz > 1 else Image.LANCZOS)
                img.paste(im, (x, y + head))
        img.save(path, quality=90)

    sheet([("", [("Sentinel-2 L1C", draw(T, ok))] + [(n, draw(V[n], ok, k[n])) for n in V])], a.out / "scene.jpg",
          "The image moved onto Sentinel-2; all drawn the same way (each at Sentinel-2's brightness, its stretch)", 560)

    def window_row(name, x, y):
        """a full-resolution window of WINDOW_M around the true position (x, y), or None outside the image"""
        margin = 200.0
        with rasterio.open(l1c_tif) as src:
            col, row = ~src.transform * (x - dx, y - dy)
            n = int(round((WINDOW_M + 2 * margin) / px_m))
            r0, c0 = int(round(row - n / 2)), int(round(col - n / 2))
            dn = src.read([1, 2, 3], window=Window(c0, r0, n, n), boundless=True, fill_value=0).astype("float64")
        good = (dn > 0).all(0)
        if good.mean() < 0.5:
            return None
        rho = np.where(good, l1c_rho(dn), np.nan)
        with rasterio.open(l1d_tif) as src:
            v = src.read([1, 2, 3], window=Window(c0, r0, n, n), boundless=True, fill_value=0).astype("float64")
        made = np.where((v > 0).all(0), l1d_rho(v), np.nan)
        br0, bc0 = -(-r0 // f) * f - r0, -(-c0 // f) * f - c0
        nb_r, nb_c = (n - br0) // f, (n - bc0) // f
        rr_, cc_ = np.mgrid[0:n, 0:n]
        coords = [(rr_ - br0 + 0.5) / f - 0.5, (cc_ - bc0 + 0.5) / f - 0.5]
        m = int(round(margin / px_m))
        crop = (slice(None), slice(m, n - m), slice(m, n - m))
        with rasterio.open(a.s2) as s2src:
            cs, rs = ~s2src.transform * (x, y)
            ns = int(round(WINDOW_M / abs(s2src.transform.a)))
            s2w = s2src.read([1, 2, 3], window=Window(int(round(cs - ns / 2)), int(round(rs - ns / 2)), ns, ns),
                             boundless=True, fill_value=0).astype("float64")
        cells = [("Sentinel-2 (20 m)", draw(s2w, (s2w > 0).all(0) & np.isfinite(s2w).all(0))),
                 ("01.03 as made", draw(made[crop], np.isfinite(made[crop]).all(0), k["01.03 as made"]))]
        for vname, p in list(plans.items())[1:]:
            tab, d = p
            X = np.maximum(rho - d[:, None, None], FLOOR)
            sub = X[:, br0:br0 + nb_r * f, bc0:bc0 + nb_c * f]
            gsub = good[br0:br0 + nb_r * f, bc0:bc0 + nb_c * f]
            tot = np.where(gsub, sub, 0).reshape(3, nb_r, f, nb_c, f).sum((2, 4))
            cnt = gsub.reshape(nb_r, f, nb_c, f).sum((1, 3))
            bm = np.where(cnt > 0.5 * f * f, tot / np.maximum(cnt, 1), np.nan)
            bok = np.isfinite(bm).all(0) & (np.nan_to_num(bm) > 0).all(0)
            amb = tab.around_map(np.moveaxis(np.where(bok, bm, np.nan), 0, -1))
            fac = np.ones_like(bm)
            fac[:, bok] = tab.apply(bm[:, bok].T, amb[bok]).T / bm[:, bok]
            if (~bok).any():
                idx = ndimage.distance_transform_edt(~bok, return_distances=False, return_indices=True)
                fac = fac[:, idx[0], idx[1]]
            F = np.stack([ndimage.map_coordinates(fac[b], coords, order=1, mode="nearest") for b in range(3)])
            cells.append((vname, draw((X * F)[crop], good[crop[1:]], k[vname])))
        return name, cells

    def auto_spots():
        ws = int(round(WINDOW_M / abs(s2_tf.a)))
        Tn = np.nan_to_num(T)
        a2 = rd.lab(np.clip(Tn.reshape(3, -1).T / DISPLAY, 0, 1))[:, 1].reshape(Tn.shape[1:])
        s2sum = Tn.sum(0)
        dk = s2sum < np.percentile(s2sum[ok], 15)
        gr = ok & ~dk & (a2 < -2)
        rd2 = ok & ~dk & ~gr & (Tn[0] / np.maximum(Tn[1], 1e-6) > 1.08)
        full = ndimage.uniform_filter(ok.astype("float32"), ws, mode="constant") > 0.98
        spots = []
        for label, mask in (("greenest 1 km (by Sentinel-2)", gr), ("most red roofs and bare soil (by Sentinel-2)",
                                                                     rd2)):
            share = np.where(full, ndimage.uniform_filter(mask.astype("float32"), ws, mode="constant"), -1.0)
            r, c = np.unravel_index(int(share.argmax()), share.shape)
            spots.append((label, s2_tf.c + (c + 0.5) * s2_tf.a, s2_tf.f + (r + 0.5) * s2_tf.e))
        return spots

    spots = []
    for name, lat, lon in rd.WINDOWS:
        xs, ys = warp_transform("EPSG:4326", s2_crs, [lon], [lat])
        spots.append((name, xs[0], ys[0]))
    rows_w = [r for r in (window_row(*sp) for sp in spots) if r is not None]
    if not rows_w:
        rows_w = [r for r in (window_row(*sp) for sp in auto_spots()) if r is not None]
    if rows_w:
        sheet(rows_w, a.out / "windows.jpg", f"{WINDOW_M / 1000:.1f} km at full resolution, the image moved onto "
              "Sentinel-2; all drawn the same way", 400)
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt, scene.jpg, windows.jpg")


if __name__ == "__main__":
    main()
