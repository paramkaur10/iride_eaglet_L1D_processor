#!/usr/bin/env python3
"""
rome_dig.py: two checks on one scene, against Sentinel-2.

    python rome_dig.py --l1c <L1C zip> --l1d <L1D zip of 01.03> --s2 <Sentinel-2 tif of readme_figure>
                       --aux <colour AUX xml of 01.03> --out <folder> [--src /repo/src]

1. WHERE IS THE IMAGE: the shift between the L1C and Sentinel-2 (phase correlation of their edges on the Sentinel-2
   grid, 20 m), for the whole scene and for 3 x 3 parts of it, and landmark pictures: a window around the true
   position of famous places (red cross), in Sentinel-2, in the L1D where its own georeference puts it, and in the
   L1D moved by the measured shift.
2. WHERE THE COLOUR GOES WRONG, with the image moved onto Sentinel-2: the colour table of 01.03 as the processor
   applies it (on every pixel, the L1D as made) against the same table on the ~10 m block means of the L1C, which is
   what the table was fitted and scored on (the LUT builds compare 10 m pixels). Colour error (CIELAB dE as the LUT
   builds score it) and colours (R/G, B/G) for the whole scene and for what Sentinel-2 shows: green, red (roofs,
   soil), dark (shadows, dense trees), the rest. Pictures: the whole scene, and full-resolution windows of a dense
   quarter and a park with the table on every pixel and the table's colour taken from the 10 m blocks.

Writes report.txt, shift.json, scene.jpg, landmarks.jpg, windows.jpg in --out. Reads only; changes nothing.
"""
import argparse
import json
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window
from scipy import ndimage

DISPLAY = 0.3                     # reflectance 0 to 0.3, as the LUT builds score colours
GAMMA = 1.6                       # pictures: as the quicklook
LANDMARKS = [("Stadio Olimpico", 41.9339, 12.4547), ("St Peter's Square", 41.9022, 12.4572),
             ("Colosseum", 41.8902, 12.4922)]
WINDOWS = [("dense quarter, Esquilino", 41.8946, 12.5047), ("park, Villa Borghese", 41.9135, 12.4853)]
LANDMARK_M = 3200                 # landmark windows (m): wide enough to show a ~1.5 km shift
WINDOW_M = 1000                   # full-resolution windows (m)
CELL = 300                        # pixels per picture cell


# ---- reading ------------------------------------------------------------------------------------------------------

def members(zp):
    with zipfile.ZipFile(zp) as zf:
        names = zf.namelist()
    tif = next(n for n in names if "/IMG_DATA/" in n and n.lower().endswith(".tif"))
    return f"/vsizip/{Path(zp).resolve()}/{tif}", names


def l1c_calibration(zp, names):
    """{band: (gain, offset)} from the L1C's product XML (or its STAC sidecar), as the processor reads them"""
    from iride_eaglet_processor.calibration import read_stac_calibration, read_xml_calibration
    import json
    root_level = [n for n in names if n.count("/") <= 1 and not n.endswith("/")]
    with zipfile.ZipFile(zp) as zf, tempfile.TemporaryDirectory() as tmp:
        for n in [n for n in root_level if n.lower().endswith(".xml")]:
            p = Path(tmp) / Path(n).name
            p.write_bytes(zf.read(n))
            try:
                return read_xml_calibration(p), n
            except Exception:
                continue
        for n in [n for n in root_level if n.lower().endswith(".json")]:
            try:
                return read_stac_calibration(json.loads(zf.read(n))), n
            except Exception:
                continue
    raise SystemExit(f"no GAIN / OFFSET found in {zp}")


def block_means(path, f, decode, strip=512):
    """mean of each f x f block of pixels (the processor's ~10 m blocks), NaN where half of the block is no data"""
    with rasterio.open(path) as src:
        H, W = src.height, src.width
        nby, nbx = -(-H // f), -(-W // f)
        tot, cnt = np.zeros((3, nby, nbx)), np.zeros((nby, nbx))
        rows = f * max(1, strip // f)
        for r0 in range(0, H, rows):
            h = min(rows, H - r0)
            dn = src.read([1, 2, 3], window=Window(0, r0, W, h))
            valid = (dn > 0).all(0)
            X = np.where(valid, decode(dn.astype("float64")), 0.0)
            hb = -(-h // f)
            Xp = np.pad(X, ((0, 0), (0, hb * f - h), (0, nbx * f - W)))
            vp = np.pad(valid, ((0, hb * f - h), (0, nbx * f - W)))
            tot[:, r0 // f:r0 // f + hb] += Xp.reshape(3, hb, f, nbx, f).sum((2, 4))
            cnt[r0 // f:r0 // f + hb] += vp.reshape(hb, f, nbx, f).sum((1, 3))
        out = np.where(cnt > 0.5 * f * f, tot / np.maximum(cnt, 1), np.nan)
        return out, src.transform * Affine.scale(f), src.crs


def onto(arr, tf, crs, ref, resampling=Resampling.average):
    out = np.full((arr.shape[0], ref.height, ref.width), np.nan, "float32")
    for i in range(arr.shape[0]):
        reproject(arr[i].astype("float32"), out[i], src_transform=tf, src_crs=crs, src_nodata=np.nan,
                  dst_transform=ref.transform, dst_crs=ref.crs, dst_nodata=np.nan, resampling=resampling)
    return out


# ---- the shift ----------------------------------------------------------------------------------------------------

def edges(a, ok):
    a = ndimage.gaussian_filter(np.where(ok, a, np.nanmean(a[ok])), 1.0)
    g = np.hypot(ndimage.sobel(a, 0), ndimage.sobel(a, 1))
    g[~ndimage.binary_erosion(ok, iterations=4)] = 0.0
    return g


def phase_shift(a, b):
    """(rows, cols, peak): how far b's content must move to lie on a's (sub-pixel)"""
    w = np.hanning(a.shape[0])[:, None] * np.hanning(a.shape[1])[None, :]
    A, B = np.fft.fft2((a - a.mean()) * w), np.fft.fft2((b - b.mean()) * w)
    R = A * np.conj(B)
    r = np.real(np.fft.ifft2(R / (np.abs(R) + 1e-9)))
    i = np.unravel_index(r.argmax(), r.shape)
    sub = []
    for ax, (k, n) in enumerate(zip(i, r.shape)):
        lo, hi = list(i), list(i)
        lo[ax], hi[ax] = (k - 1) % n, (k + 1) % n
        y0, y1, y2 = r[tuple(lo)], r[i], r[tuple(hi)]
        d = y0 - 2 * y1 + y2
        sub.append((k if k <= n // 2 else k - n) + (0.5 * (y0 - y2) / d if d != 0 else 0.0))
    return sub[0], sub[1], float(r.max())


# ---- colours ------------------------------------------------------------------------------------------------------

def lab(rgb):
    """CIELAB (D65) of sRGB values 0..1, rows of 3 (as build_lut_v4.srgb_to_lab)"""
    c = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = c @ np.array([[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169],
                        [0.019334, 0.119193, 0.950227]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.column_stack([np.where(xyz[:, 1] > 0.008856, 116 * np.cbrt(xyz[:, 1]) - 16, 903.3 * xyz[:, 1]),
                            500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("l1c", "l1d", "s2", "aux", "out"):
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
    l1c_tif, l1c_names = members(a.l1c)
    l1d_tif, _ = members(a.l1d)
    cal, cal_from = l1c_calibration(a.l1c, l1c_names)
    gains = np.array([cal[b][0] for b in (1, 2, 3)])
    offsets = np.array([cal[b][1] for b in (1, 2, 3)])
    with rasterio.open(l1c_tif) as src:
        px_m, l1c_crs, l1c_tf = abs(src.transform.a), src.crs, src.transform
    f = cc.block_factor(px_m)
    say(f"L1C {a.l1c.name}: {px_m:.2f} m pixels, {l1c_crs}; calibration from {cal_from}")
    say(f"Blocks of {f} x {f} pixels ({f * px_m:.1f} m), as the processor's 'vegetation around'")

    def l1c_rho(dn):
        return dn * gains[:, None, None] + offsets[:, None, None]

    def l1d_rho(v):
        return v * 1e-4 - 0.1

    R, btf, bcrs = block_means(l1c_tif, f, l1c_rho)              # the L1C, reflectance, ~10 m
    D, _, _ = block_means(l1d_tif, f, l1d_rho)                     # the L1D as made (table on every pixel), ~10 m
    ok_b = np.isfinite(R).all(0) & (np.nan_to_num(R) > 0).all(0) & np.isfinite(D).all(0)
    around = cc.around_map(np.moveaxis(np.where(ok_b, R, np.nan), 0, -1))
    B = np.full_like(R, np.nan)                                    # the same table on the ~10 m block means
    B[:, ok_b] = cc.apply(R[:, ok_b].T, around[ok_b]).T
    say(f"{int(ok_b.sum())} blocks with data")

    # ---- 1. where is the image ------------------------------------------------------------------------------------
    with rasterio.open(a.s2) as ref:
        T = ref.read().astype("float32")
        T = np.where(T > 0, T, np.nan)
        s2_tf, s2_crs = ref.transform, ref.crs
        G0 = onto(R[1:2], btf, bcrs, ref)[0]
        okT = np.isfinite(T).all(0)
        okG = np.isfinite(G0)
        both = okT & okG
        e_s2, e_l1c = edges(T[1], both), edges(G0, both)
        dr, dc, peak = phase_shift(e_s2, e_l1c)
        dx, dy = dc * s2_tf.a, dr * s2_tf.e                       # metres to move the L1C onto Sentinel-2
        say("\n1. WHERE IS THE IMAGE (L1C against Sentinel-2, edges, 20 m grid)")
        say(f"   whole scene: the L1C must move {dx:+.0f} m east and {dy:+.0f} m north to lie on Sentinel-2 "
            f"(correlation peak {peak:.3f}), {np.hypot(dx, dy):.0f} m in all")
        say(f"   so the L1C puts the ground {abs(dx):.0f} m too far {'west' if dx > 0 else 'east'} and "
            f"{abs(dy):.0f} m too far {'south' if dy > 0 else 'north'}")
        (a.out / "shift.json").write_text(json.dumps(dict(
            east_m=round(dx), north_m=round(dy), for_product=a.l1c.stem,
            measured=f"against Sentinel-2 L1C {a.s2.stem}, edges on a 20 m grid, rome_dig.py"), indent=1) + "\n")
        rows, cols = np.where(both)
        r0, r1, c0, c1 = rows.min(), rows.max(), cols.min(), cols.max()
        parts = []
        for i in range(3):
            for j in range(3):
                rs = slice(r0 + i * (r1 - r0) // 3, r0 + (i + 1) * (r1 - r0) // 3)
                cs = slice(c0 + j * (c1 - c0) // 3, c0 + (j + 1) * (c1 - c0) // 3)
                if both[rs, cs].mean() < 0.6:
                    continue
                pr, pc_, pk = phase_shift(edges(T[1][rs, cs], both[rs, cs]), edges(G0[rs, cs], both[rs, cs]))
                parts.append((i, j, pc_ * s2_tf.a, pr * s2_tf.e, pk))
        for i, j, x, y, pk in parts:
            say(f"   part row {i + 1} column {j + 1}: {x:+6.0f} m east, {y:+6.0f} m north (peak {pk:.3f})")
        if parts:
            xs, ys = np.array([p[2] for p in parts]), np.array([p[3] for p in parts])
            say(f"   spread over the parts: {xs.max() - xs.min():.0f} m east-west, {ys.max() - ys.min():.0f} m "
                f"north-south (a few tens of metres: one shift; more: also a turn or a stretch)")

        moved = Affine.translation(dx, dy) * btf
        G1 = onto(R[1:2], moved, bcrs, ref)[0]
        both1 = okT & np.isfinite(G1)
        c_before = np.corrcoef(e_s2[both].ravel(), e_l1c[both].ravel())[0, 1]
        e1 = edges(G1, both1)
        c_after = np.corrcoef(edges(T[1], both1)[both1].ravel(), e1[both1].ravel())[0, 1]
        rr, rc, _ = phase_shift(edges(T[1], both1), e1)
        say(f"   edge correlation with Sentinel-2: {c_before:.2f} as delivered, {c_after:.2f} moved; what is left: "
            f"{rc * s2_tf.a:+.0f} m east, {rr * s2_tf.e:+.0f} m north")

        # ---- 2. the colours, on Sentinel-2's grid, the image moved ------------------------------------------------
        V = {"L1C as delivered": onto(R, moved, bcrs, ref),
             "01.03 as made (table on every pixel)": onto(D, moved, bcrs, ref),
             "01.03 table on the 10 m blocks": onto(B, moved, bcrs, ref)}
    ok = okT.copy()
    for v in V.values():
        ok &= np.isfinite(v).all(0) & (np.nan_to_num(v) > 0).all(0)
    ok = ndimage.binary_erosion(ok, iterations=2)
    t = T[:, ok].T
    lt = lab(np.clip(t / DISPLAY, 0, 1))
    k = {n: float(np.median(v[:, ok].T.sum(1) / t.sum(1))) for n, v in V.items()}
    labs = {n: lab(np.clip(v[:, ok].T / k[n] / DISPLAY, 0, 1)) for n, v in V.items()}
    de = {n: np.linalg.norm(labs[n] - lt, axis=1) for n in V}
    s = t.sum(1)
    dark = s < np.percentile(s, 15)
    green = ~dark & (lt[:, 1] < -2)
    red = ~dark & ~green & (t[:, 0] / t[:, 1] > 1.08)
    classes = [("whole scene", np.ones(len(t), bool)), ("Sentinel-2 green", green),
               ("Sentinel-2 red (roofs, soil)", red), ("Sentinel-2 dark (shadows, dense trees)", dark),
               ("the rest", ~(dark | green | red))]
    short = {n: x for n, x in zip(V, ("L1C", "01.03 made", "01.03 10 m"))}
    say(f"\n2. THE COLOURS, image moved onto Sentinel-2 ({int(ok.sum())} pixels of 20 m); each version brought to "
        f"Sentinel-2's brightness (" + ", ".join(f"{short[n]} x{k[n]:.2f}" for n in V) + ")")
    say("   colour error against Sentinel-2 (CIELAB dE, lower is better), and green: of the pixels Sentinel-2 shows "
        "green, the share shown green")
    say(f"   {'':40} {'share':>6} " + " ".join(f"{short[n]:>11}" for n in V))
    for name, m in classes:
        say(f"   {name:40} {100 * m.mean():5.1f}% " + " ".join(f"{de[n][m].mean():11.2f}" for n in V))
    say(f"   {'green shown green':40} {'':6} " + " ".join(f"{100 * (labs[n][green, 1] < 0).mean():10.0f}%"
                                                         for n in V))
    say("   colours, median R/G and B/G (Sentinel-2 is the target)")
    say(f"   {'':40} {'Sentinel-2':>11} " + " ".join(f"{short[n]:>11}" for n in V))
    for name, m in classes:
        def rgbg(x):
            return f"{np.median(x[m, 0] / x[m, 1]):.2f} {np.median(x[m, 2] / x[m, 1]):.2f}"
        say(f"   {name:40} {rgbg(t):>11} " + " ".join(f"{rgbg(V[n][:, ok].T):>11}" for n in V))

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

    def sheet(rows, path, title, crosses=None, cell=CELL):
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
                z = cell / max(im.size)                            # enlarge small (20 m) cells, shrink big ones
                im = im.resize((max(1, round(im.width * z)), max(1, round(im.height * z))),
                               Image.NEAREST if z > 1 else Image.LANCZOS)
                img.paste(im, (x, y + head))
                if crosses and crosses[i][j] is not None:
                    u, v = crosses[i][j]
                    cx, cy = x + u * im.width, y + head + v * im.height
                    d.line([(cx - 10, cy), (cx + 10, cy)], fill=(255, 0, 0), width=2)
                    d.line([(cx, cy - 10), (cx, cy + 10)], fill=(255, 0, 0), width=2)
        img.save(path, quality=90)

    scene_cells = [("Sentinel-2 L1C", draw(T, ok))] + [(short[n], draw(V[n], ok, k[n])) for n in V]
    sheet([("", scene_cells)], a.out / "scene.jpg", "The image moved onto Sentinel-2; all drawn the same way "
          "(each at Sentinel-2's brightness, Sentinel-2's stretch)", cell=600)

    def to_xy(lat, lon):
        x, y = warp_transform("EPSG:4326", s2_crs, [lon], [lat])
        return x[0], y[0]

    def read_win(path, x, y, size, decode, tf_shift=(0.0, 0.0)):
        """size m around (x, y) of a raster whose ground is where its georeference puts it, moved by tf_shift"""
        with rasterio.open(path) as src:
            tf = Affine.translation(*tf_shift) * src.transform
            col, row = ~tf * (x, y)
            n = int(round(size / abs(tf.a)))
            r0, c0 = int(round(row - n / 2)), int(round(col - n / 2))
            win = Window(c0, r0, n, n)
            arr = src.read([1, 2, 3], window=win, boundless=True, fill_value=0).astype("float64")
            good = (arr > 0).all(0)
            return np.where(good, decode(arr), np.nan), good, (r0, c0, n)

    rows_l, crosses = [], []
    for name, lat, lon in LANDMARKS:
        x, y = to_xy(lat, lon)
        s2w, s2g, _ = read_win(a.s2, x, y, LANDMARK_M, lambda v: v)
        if s2g.mean() < 0.5:
            continue
        own, owng, _ = read_win(l1d_tif, x, y, LANDMARK_M, l1d_rho)
        mov, movg, _ = read_win(l1d_tif, x, y, LANDMARK_M, l1d_rho, (dx, dy))
        if owng.mean() < 0.3 and movg.mean() < 0.3:
            continue
        kk = k["01.03 as made (table on every pixel)"]
        rows_l.append((name, [("Sentinel-2", draw(s2w, s2g)), ("L1D where its georeference puts it", draw(own, owng, kk)),
                              ("L1D moved by the shift", draw(mov, movg, kk))]))
        crosses.append([(0.5, 0.5)] * 3)
    if rows_l:
        sheet(rows_l, a.out / "landmarks.jpg", f"Red cross: the true position. {LANDMARK_M / 1000:.1f} km windows. "
              f"Shift applied: {dx:+.0f} m east, {dy:+.0f} m north", crosses, cell=420)
        say(f"\nlandmarks.jpg: {', '.join(r[0] for r in rows_l)}")

    rows_w = []
    for name, lat, lon in WINDOWS:
        x, y = to_xy(lat, lon)
        xe, ye = x - dx, y - dy                                    # where the L1C has this ground
        margin = 200.0
        rho, good, (r0, c0, n) = read_win(l1c_tif, xe, ye, WINDOW_M + 2 * margin, l1c_rho)
        if good.mean() < 0.5:
            continue
        made, mgood, _ = read_win(l1d_tif, xe, ye, WINDOW_M + 2 * margin, l1d_rho)
        # the table's colour from the processor's blocks (blocks start at the image's first pixel)
        br0, bc0 = -(-r0 // f) * f - r0, -(-c0 // f) * f - c0
        nb_r, nb_c = (n - br0) // f, (n - bc0) // f
        sub = rho[:, br0:br0 + nb_r * f, bc0:bc0 + nb_c * f]
        gsub = good[br0:br0 + nb_r * f, bc0:bc0 + nb_c * f]
        tot = np.where(gsub, sub, 0).reshape(3, nb_r, f, nb_c, f).sum((2, 4))
        cnt = gsub.reshape(nb_r, f, nb_c, f).sum((1, 3))
        bm = np.where(cnt > 0.5 * f * f, tot / np.maximum(cnt, 1), np.nan)
        bok = np.isfinite(bm).all(0) & (np.nan_to_num(bm) > 0).all(0)
        amb = cc.around_map(np.moveaxis(np.where(bok, bm, np.nan), 0, -1))
        fac = np.ones_like(bm)
        fac[:, bok] = (cc.apply(bm[:, bok].T, amb[bok]).T / bm[:, bok])
        if (~bok).any():                                           # blocks without data: the nearest block's factor
            idx = ndimage.distance_transform_edt(~bok, return_distances=False, return_indices=True)
            fac = fac[:, idx[0], idx[1]]
        rr_, cc_ = np.mgrid[0:n, 0:n]
        coords = [(rr_ - br0 + 0.5) / f - 0.5, (cc_ - bc0 + 0.5) / f - 0.5]
        F = np.stack([ndimage.map_coordinates(fac[b], coords, order=1, mode="nearest") for b in range(3)])
        blockcol = rho * F
        m = int(round(margin / px_m))
        crop = (slice(None), slice(m, n - m), slice(m, n - m))
        s2w, s2g, _ = read_win(a.s2, x, y, WINDOW_M, lambda v: v)
        ka = k["01.03 as made (table on every pixel)"]
        kb = k["01.03 table on the 10 m blocks"]
        rows_w.append((name, [("Sentinel-2 (20 m)", draw(s2w, s2g)),
                              ("L1C as delivered", draw(rho[crop], good[crop[1:]], k["L1C as delivered"])),
                              ("01.03 as made", draw(made[crop], mgood[crop[1:]], ka)),
                              ("01.03, colour from 10 m blocks", draw(blockcol[crop], good[crop[1:]], kb))]))
    if rows_w:
        sheet(rows_w, a.out / "windows.jpg", f"{WINDOW_M / 1000:.1f} km at full resolution, the image moved onto "
              "Sentinel-2; all drawn the same way", cell=520)
        say(f"windows.jpg: {', '.join(r[0] for r in rows_w)}")
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    print(f"\nwritten: {a.out}/report.txt, scene.jpg, landmarks.jpg, windows.jpg")


if __name__ == "__main__":
    main()
