#!/usr/bin/env python3
"""
map_test.py: option 2 on Rome with last year's vegetation map in the right place.

    python map_test.py --l1c <L1C zip> --s2 <Sentinel-2 tif of readme_figure> --aux <colour AUX xml of 01.03>
                       --table <table.npz of opt2_build.py> --map <vegetation map tif of opt2_build.py> --out <folder>
                       [--src /repo/src]

The L1C is 1.3 km off on the ground, so the 01.04 option 2 build read the map 1.3 km away from the ground it
coloured. Here the shift is measured first (as rome_dig.py), and the map is read where the ground really is. On the
~10 m blocks of the L1C (the processor's), compared with Sentinel-2 on its 20 m grid with the image moved onto it:
  01.03                         the 01.03 colour table
  option 2, map misplaced       option 2 as the processor did it (the map read at the L1C's own position)
  option 2, map in place        option 2 with the map read where the ground is
Writes report.txt, scene.jpg, windows.jpg in --out. Reads only; changes nothing. Uses rome_dig.py (same folder).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_dig as rd           # noqa: E402

DISPLAY, GAMMA = 0.3, 1.6
WINDOW_M = 1000


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("l1c", "s2", "aux", "table", "map", "out"):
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
    z = np.load(a.table)
    q4 = z["q4"].astype("float64")
    nodes = z["g_nodes"].astype("float64")
    lim = math.log(float(z["max_adjust"]))
    m_from, m_full = float(z["map_from"]), float(z["map_full"])
    b_full, b_none = float(z["bright_full"]), float(z["bright_none"])
    if str(z["aux"]) != cc.name or q4.shape[1:4] != cc.q.shape[1:]:
        raise SystemExit(f"{a.table} is not made for {cc.name}")

    l1c_tif, names = rd.members(a.l1c)
    cal, _ = rd.l1c_calibration(a.l1c, names)
    gains = np.array([cal[b][0] for b in (1, 2, 3)])
    offsets = np.array([cal[b][1] for b in (1, 2, 3)])
    with rasterio.open(l1c_tif) as src:
        px_m, l1c_tf = abs(src.transform.a), src.transform
    f = cc.block_factor(px_m)

    def l1c_rho(dn):
        return dn * gains[:, None, None] + offsets[:, None, None]

    def table_and_option2(R, map_tf, crs):
        """on block means R (3, h, w): the 01.03 colours, and option 2 with the map read on the blocks placed by
        map_tf (as the processor: bilinear onto the blocks, then VegetationMap.adjust)"""
        ok = np.isfinite(R).all(0) & (np.nan_to_num(R) > 0).all(0)
        around = cc.around_map(np.moveaxis(np.where(ok, R, np.nan), 0, -1))
        out3 = np.full_like(R, np.nan)
        out3[:, ok] = cc.apply(R[:, ok].T, around[ok]).T
        G = np.full(R.shape[1:], np.nan, "float32")
        with rasterio.open(a.map) as m:
            reproject(m.read(1).astype("float32"), G, src_transform=m.transform, src_crs=m.crs, src_nodata=np.nan,
                      dst_transform=map_tf, dst_crs=crs, dst_nodata=np.nan, resampling=Resampling.bilinear)
        g = np.where(np.isfinite(G), G, -1.0)
        w = np.clip((g - m_from) / (m_full - m_from), 0, 1) * np.clip((b_none - np.nan_to_num(R[1])) /
                                                                      (b_none - b_full), 0, 1)
        has = ok & (w > 0)
        out = out3.copy()
        if has.any():
            E = (R[:, has] / cc.balance[:, None]).T
            t = cc._index(E, around[has])
            gi = np.clip((g[has] - nodes[0]) / (nodes[1] - nodes[0]), 0, len(nodes) - 1)
            out4 = E * np.stack([ndimage.map_coordinates(q4[k], [t[0], t[1], t[2], gi], order=1, mode="nearest")
                                 for k in range(3)], 1)
            o3 = out3[:, has].T
            ladj = np.clip(np.log(np.maximum(out4, 1e-9) / np.maximum(o3, 1e-9)), -lim, lim)
            out[:, has] = (o3 * np.exp(w[has][:, None] * ladj)).T
        return out3, out, G, ok

    R, btf, bcrs = rd.block_means(l1c_tif, f, l1c_rho)
    with rasterio.open(a.s2) as ref:
        T = ref.read().astype("float32")
        T = np.where(T > 0, T, np.nan)
        s2_tf, s2_crs = ref.transform, ref.crs
        G0 = rd.onto(R[1:2], btf, bcrs, ref)[0]
        both = np.isfinite(T).all(0) & np.isfinite(G0)
        dr, dc, _ = rd.phase_shift(rd.edges(T[1], both), rd.edges(G0, both))
        dx, dy = dc * s2_tf.a, dr * s2_tf.e
        moved = Affine.translation(dx, dy) * btf
        say(f"image moved {dx:+.0f} m east, {dy:+.0f} m north onto Sentinel-2 (and the map read there)")
        out3, wrong, Gw, ok_b = table_and_option2(R, btf, bcrs)
        _, right, Gr, _ = table_and_option2(R, moved, bcrs)
        for name, G in (("misplaced", Gw), ("in place", Gr)):
            say(f"map {name}: on {100 * np.isfinite(G[ok_b]).mean():.0f}% of the blocks, median NDVI "
                f"{np.nanmedian(G[ok_b]):.2f}")
        V = {"01.03": rd.onto(out3, moved, bcrs, ref),
             "option 2, map misplaced": rd.onto(wrong, moved, bcrs, ref),
             "option 2, map in place": rd.onto(right, moved, bcrs, ref)}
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
               ("Sentinel-2 red (roofs, soil)", red), ("Sentinel-2 dark (shadows, dense trees)", dark),
               ("the rest", ~(dark | green | red))]
    short = dict(zip(V, ("01.03", "misplaced", "in place")))
    say(f"\n{int(ok.sum())} pixels of 20 m")
    say("colour error against Sentinel-2 (CIELAB dE, lower is better)")
    say(f"   {'':40} {'share':>6} " + " ".join(f"{short[n]:>10}" for n in V))
    for name, m in classes:
        say(f"   {name:40} {100 * m.mean():5.1f}% " + " ".join(f"{de[n][m].mean():10.2f}" for n in V))
    say(f"   {'green shown green':40} {'':6} " + " ".join(f"{100 * (labs[n][green, 1] < 0).mean():9.0f}%"
                                                         for n in V))
    say("colours, median R/G and B/G (Sentinel-2 is the target)")
    say(f"   {'':40} {'Sentinel-2':>10} " + " ".join(f"{short[n]:>10}" for n in V))
    for name, m in classes:
        def rgbg(x):
            return f"{np.median(x[m, 0] / x[m, 1]):.2f} {np.median(x[m, 2] / x[m, 1]):.2f}"
        say(f"   {name:40} {rgbg(t):>10} " + " ".join(f"{rgbg(V[n][:, ok].T):>10}" for n in V))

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
          "The image moved onto Sentinel-2; all drawn the same way (each at Sentinel-2's brightness, its stretch)", 600)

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
        br0, bc0 = -(-r0 // f) * f - r0, -(-c0 // f) * f - c0
        nb_r, nb_c = (n - br0) // f, (n - bc0) // f
        sub = rho[:, br0:br0 + nb_r * f, bc0:bc0 + nb_c * f]
        gsub = good[br0:br0 + nb_r * f, bc0:bc0 + nb_c * f]
        tot = np.where(gsub, sub, 0).reshape(3, nb_r, f, nb_c, f).sum((2, 4))
        cnt = gsub.reshape(nb_r, f, nb_c, f).sum((1, 3))
        bm = np.where(cnt > 0.5 * f * f, tot / np.maximum(cnt, 1), np.nan)
        wtf = l1c_tf * Affine.translation(c0 + bc0, r0 + br0) * Affine.scale(f)
        o3, ow, _, bok = table_and_option2(bm, wtf, bcrs)
        _, orr, _, _ = table_and_option2(bm, Affine.translation(dx, dy) * wtf, bcrs)
        rr_, cc_ = np.mgrid[0:n, 0:n]
        coords = [(rr_ - br0 + 0.5) / f - 0.5, (cc_ - bc0 + 0.5) / f - 0.5]
        m = int(round(margin / px_m))
        crop = (slice(None), slice(m, n - m), slice(m, n - m))
        with rasterio.open(a.s2) as s2src:
            cs, rs = ~s2src.transform * (x, y)
            ns = int(round(WINDOW_M / abs(s2src.transform.a)))
            s2w = s2src.read([1, 2, 3], window=Window(int(round(cs - ns / 2)), int(round(rs - ns / 2)), ns, ns),
                             boundless=True, fill_value=0).astype("float64")
        cells = [("Sentinel-2 (20 m)", draw(s2w, (s2w > 0).all(0) & np.isfinite(s2w).all(0)))]
        for vname, ob in zip(V, (o3, ow, orr)):
            fac = np.where(bok, ob / np.where(bok, bm, 1.0), np.nan)
            if (~bok).any():
                idx = ndimage.distance_transform_edt(~bok, return_distances=False, return_indices=True)
                fac = fac[:, idx[0], idx[1]]
            F = np.stack([ndimage.map_coordinates(np.nan_to_num(fac[b], nan=1.0), coords, order=1, mode="nearest")
                          for b in range(3)])
            cells.append((vname, draw((rho * F)[crop], good[crop[1:]], k[vname])))
        return name, cells


    def auto_spots():
        """not Rome: the 1 km of the scene that Sentinel-2 shows the greenest, and the one with the most red roofs and
        bare soil (the classes of the report)"""
        ws = int(round(WINDOW_M / abs(s2_tf.a)))
        Tn = np.nan_to_num(T)
        a2 = rd.lab(np.clip(Tn.reshape(3, -1).T / DISPLAY, 0, 1))[:, 1].reshape(Tn.shape[1:])
        s2sum = Tn.sum(0)
        dk = s2sum < np.percentile(s2sum[ok], 15)
        gr = ok & ~dk & (a2 < -2)
        rd2 = ok & ~dk & ~gr & (Tn[0] / np.maximum(Tn[1], 1e-6) > 1.08)
        full = ndimage.uniform_filter(ok.astype("float32"), ws, mode="constant") > 0.98
        spots = []
        for label, m in (("greenest 1 km (by Sentinel-2)", gr), ("most red roofs and bare soil (by Sentinel-2)", rd2)):
            share = np.where(full, ndimage.uniform_filter(m.astype("float32"), ws, mode="constant"), -1.0)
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
              "Sentinel-2; all drawn the same way", 480)
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt, scene.jpg, windows.jpg")


if __name__ == "__main__":
    main()
