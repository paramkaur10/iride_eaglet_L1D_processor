#!/usr/bin/env python3
"""
make_supervisor_panel_v3.py: Generates 3 supervisor-ready PNGs for Track C v3:
  1. supervisor_panel_v3_zoom.png   (4-col 1.5 km crops + metrics card under every tile)
  2. supervisor_panel_v3_full.png   (4-col full swath  + metrics card under every tile)
  3. supervisor_metrics_v3.png      (31-scene per-satellite + Enrico 3-scene benchmark chart)
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.transform import Affine
from scipy import ndimage

FLOOR = 0.003
DISPLAY_MAX = 0.30
DISPLAY_GAMMA = 1.6


def load_font(size, bold=False):
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size=size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def to_rgb_u8(chw, mask=None):
    c = np.clip(chw / DISPLAY_MAX, 0.0, 1.0) ** (1.0 / DISPLAY_GAMMA)
    u8 = np.round(np.nan_to_num(c, nan=0.08) * 255.0).astype("uint8")
    if mask is not None:
        u8[:, ~mask] = 28
    return np.transpose(u8, (1, 2, 0))


def pick_battleground_crop(T_chw, ok_hw, win_px=150, stride=25):
    import build_lut_v4 as bv

    _, H, W = T_chw.shape
    win_h, win_w = min(win_px, H), min(win_px, W)
    best_score = -1.0
    best_box = (0, 0, win_h, win_w)

    for y0 in range(0, max(1, H - win_h + 1), stride):
        for x0 in range(0, max(1, W - win_w + 1), stride):
            y1, x1 = y0 + win_h, x0 + win_w
            m = ok_hw[y0:y1, x0:x1]
            vfrac = float(m.mean())
            if vfrac < 0.85:
                continue
            pix = T_chw[:, y0:y1, x0:x1][:, m].T
            lt = bv.srgb_to_lab(bv.show(pix))
            s = pix.sum(1)
            dark = s < np.percentile(s, 15)
            g_frac = float((~dark & (lt[:, 1] < -2.0)).mean())
            r_frac = float((~dark & (lt[:, 1] >= -2.0) & (pix[:, 0] / np.maximum(pix[:, 1], 1e-4) > 1.08)).mean())
            score = vfrac * (min(g_frac, r_frac) + 0.15 * (g_frac + r_frac))
            if score > best_score:
                best_score = score
                best_box = (y0, x0, y1, x1)
    return best_box


def eval_slice(P_chw, T_chw, ok_hw):
    import build_lut_v4 as bv

    P = P_chw[:, ok_hw].T
    T = T_chw[:, ok_hw].T
    kk = float(np.median(P.sum(1) / np.maximum(T.sum(1), 1e-6)))
    P_disp = P_chw / max(kk, 1e-4)

    lt = bv.srgb_to_lab(bv.show(T))
    lp = bv.srgb_to_lab(bv.show(P / max(kk, 1e-4)))
    de = np.linalg.norm(lp - lt, axis=1)
    s = T.sum(1)
    dark = s < np.percentile(s, 15)
    green = ~dark & (lt[:, 1] < -2.0)
    red = ~dark & ~green & (T[:, 0] / np.maximum(T[:, 1], 1e-4) > 1.08)

    stats = dict(
        err=float(de.mean()),
        err_red=float(de[red].mean()) if red.sum() > 20 else np.nan,
        err_green=float(de[green].mean()) if green.sum() > 20 else np.nan,
        gpct=float(100.0 * (lp[green, 1] < 0.0).mean()) if green.sum() > 20 else np.nan,
        r_rg=float(np.median(P[red, 0] / np.maximum(P[red, 1], 1e-4))) if red.sum() > 20 else np.nan,
        g_rg=float(np.median(P[green, 0] / np.maximum(P[green, 1], 1e-4))) if green.sum() > 20 else np.nan,
    )
    return P_disp, stats


def draw_footer_card(draw, box, line1, line2, accent, font_b, font_r):
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(26, 31, 41, 255), outline=(55, 62, 76, 255), width=1)
    draw.rectangle([x0, y0, x0 + 4, y1], fill=accent)
    draw.text((x0 + 12, y0 + 8), line1, fill=(245, 247, 250), font=font_b)
    draw.text((x0 + 12, y0 + 29), line2, fill=(180, 190, 206), font=font_r)


def render_grid(rows_data, out_path, tile_w, title_text, subtitle_text):
    font_title = load_font(23, bold=True)
    font_sub = load_font(13, bold=False)
    font_col = load_font(15, bold=True)
    font_col_sub = load_font(12, bold=False)
    font_row = load_font(15, bold=True)
    font_stat_b = load_font(13, bold=True)
    font_stat_r = load_font(12, bold=False)

    col_specs = [
        ("1. L1C As Delivered", "Raw TOA (NIR-leaked)", (160, 168, 180)),
        ("2. Sentinel-2 Reference", "Same-week ground truth", (88, 180, 255)),
        ("3. Current 01.03 L1D", "Operational baseline LUT", (235, 165, 65)),
        ("4. Track C v3 (Full Fix)", "18-ch ResNet34 Residual-Net", (72, 215, 145)),
    ]
    ncols = len(col_specs)
    margin = 24
    gap = 16
    header_h = 112
    row_label_h = 32
    footer_h = 52

    row_heights = []
    for r in rows_data:
        _, H, W = r["imgs"][0].shape
        th = max(210, int(round(tile_w * H / max(W, 1))))
        row_heights.append(th)

    canvas_w = margin * 2 + ncols * tile_w + (ncols - 1) * gap
    canvas_h = header_h + sum(row_label_h + rh + footer_h + margin for rh in row_heights) + 10
    canvas = Image.new("RGBA", (canvas_w, canvas_h), (18, 21, 28, 255))
    draw = ImageDraw.Draw(canvas, "RGBA")

    draw.text((margin, 18), title_text, fill=(248, 250, 252), font=font_title)
    draw.text((margin, 49), subtitle_text, fill=(165, 175, 192), font=font_sub)

    col_y = 74
    for c_idx, (ctitle, csub, accent) in enumerate(col_specs):
        cx = margin + c_idx * (tile_w + gap)
        draw.rounded_rectangle([cx, col_y, cx + tile_w, col_y + 38], radius=6, fill=(28, 33, 44, 255))
        draw.rectangle([cx, col_y, cx + tile_w, col_y + 3], fill=accent)
        draw.text((cx + 12, col_y + 6), ctitle, fill=(242, 245, 250), font=font_col)
        draw.text((cx + 12, col_y + 22), csub, fill=(155, 165, 182), font=font_col_sub)

    cur_y = header_h + 10
    for r_idx, r in enumerate(rows_data):
        th = row_heights[r_idx]
        draw.text((margin, cur_y + 5), r["row_title"], fill=(235, 240, 248), font=font_row)
        cur_y += row_label_h
        for c_idx in range(ncols):
            cx = margin + c_idx * (tile_w + gap)
            u8 = to_rgb_u8(r["imgs"][c_idx], r["mask"])
            pil_tile = Image.fromarray(u8, mode="RGB").resize((tile_w, th), Image.Resampling.BILINEAR)
            canvas.paste(pil_tile, (cx, cur_y))
            draw.rectangle([cx, cur_y, cx + tile_w - 1, cur_y + th - 1], outline=(55, 62, 76, 255), width=1)
            l1, l2 = r["footers"][c_idx]
            draw_footer_card(
                draw,
                (cx, cur_y + th, cx + tile_w - 1, cur_y + th + footer_h),
                l1,
                l2,
                col_specs[c_idx][2],
                font_stat_b,
                font_stat_r,
            )
        cur_y += th + footer_h + margin

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, quality=95)
    print(f"Saved panel: {out_path} ({canvas_w}x{canvas_h})")


def render_metrics_summary(scores_path, enrico_path, out_path):
    """Draw a clean dark-themed executive metrics chart (no matplotlib dependency)."""
    if not scores_path.exists():
        return
    rows = json.loads(scores_path.read_text())
    erows = json.loads(enrico_path.read_text()) if enrico_path.exists() else []
    by_p = {}
    for r in rows:
        by_p.setdefault(r["product"], {})[r["version"]] = r

    v0, v1 = "01.03 table", "Track C v3 (Full Fix)"
    sats = sorted({v[v0]["sat"] for v in by_p.values()})
    sat_stats = []
    for sat in sats:
        items = [v for v in by_p.values() if v[v0]["sat"] == sat]
        e0 = float(np.nanmean([v[v0]["err"] for v in items]))
        e1 = float(np.nanmean([v[v1]["err"] for v in items]))
        g0 = float(np.nanmean([v[v0]["green_pct"] for v in items]))
        g1 = float(np.nanmean([v[v1]["green_pct"] for v in items]))
        sat_stats.append((sat, len(items), e0, e1, g0, g1))

    all_e0 = float(np.nanmean([v[v0]["err"] for v in by_p.values()]))
    all_e1 = float(np.nanmean([v[v1]["err"] for v in by_p.values()]))
    all_r0 = float(np.nanmean([v[v0]["err_red"] for v in by_p.values()]))
    all_r1 = float(np.nanmean([v[v1]["err_red"] for v in by_p.values()]))
    all_g0 = float(np.nanmean([v[v0]["green_pct"] for v in by_p.values()]))
    all_g1 = float(np.nanmean([v[v1]["green_pct"] for v in by_p.values()]))
    wins = sum(v[v1]["err"] < v[v0]["err"] for v in by_p.values())

    W, H = 1480, 760
    img = Image.new("RGBA", (W, H), (18, 21, 28, 255))
    draw = ImageDraw.Draw(img, "RGBA")
    f_title = load_font(24, bold=True)
    f_sub = load_font(14, bold=False)
    f_h = load_font(16, bold=True)
    f_b = load_font(14, bold=True)
    f_r = load_font(13, bold=False)
    f_kpi = load_font(26, bold=True)

    c_03 = (235, 165, 65)
    c_v3 = (72, 215, 145)
    draw.text((28, 20), "Track C v3 vs. Operational 01.03 - Out-of-Fold & Operational Failure Summary", fill=(248, 250, 252), font=f_title)
    draw.text((28, 52), "Strict 4-fold leave-acquisition-out CV (31 scenes) + Enrico's 3 real 2 m operational failure scenes (zero S2 input)", fill=(165, 175, 192), font=f_sub)

    kpis = [
        ("31-Scene Mean dE", f"{all_e0:.2f} -> {all_e1:.2f}", f"{all_e1 - all_e0:+.2f} dE ({wins}/{len(by_p)} wins)"),
        ("Red / Soil / Roof dE", f"{all_r0:.2f} -> {all_r1:.2f}", f"{all_r1 - all_r0:+.2f} dE reduction"),
        ("Green Veg Recovery", f"{all_g0:.1f}% -> {all_g1:.1f}%", f"{all_g1 - all_g0:+.1f} percentage points"),
    ]
    if erows:
        ind0 = next((r for r in erows if "IME04" in r["scene"] and r["version"] == v0), None)
        ind1 = next((r for r in erows if "IME04" in r["scene"] and r["version"] == v1), None)
        if ind0 and ind1:
            kpis.append((
                "IME04 India Green %",
                f"{ind0['green_pct']:.1f}% -> {ind1['green_pct']:.1f}%",
                f"dE {ind0['err']:.2f} -> {ind1['err']:.2f} | R/G {ind1['red_rg']:.2f}/{ind1['green_rg']:.2f}",
            ))

    card_w = (W - 56 - 16 * (len(kpis) - 1)) // len(kpis)
    for i, (kt, kv, ks) in enumerate(kpis):
        x0 = 28 + i * (card_w + 16)
        draw.rounded_rectangle([x0, 88, x0 + card_w, 184], radius=8, fill=(28, 33, 44, 255), outline=(55, 62, 76, 255))
        draw.rectangle([x0, 88, x0 + card_w, 92], fill=c_v3)
        draw.text((x0 + 16, 102), kt, fill=(165, 175, 192), font=f_r)
        draw.text((x0 + 16, 124), kv, fill=(248, 250, 252), font=f_kpi)
        draw.text((x0 + 16, 158), ks, fill=c_v3, font=f_b)

    lx, ly, lw, lh = 28, 214, 700, 515
    draw.rounded_rectangle([lx, ly, lx + lw, ly + lh], radius=8, fill=(24, 28, 38, 255), outline=(55, 62, 76, 255))
    draw.text((lx + 18, ly + 14), "Per-Satellite CIELAB dE (Lower is Better)", fill=(242, 245, 250), font=f_h)
    draw.rectangle([lx + 455, ly + 18, lx + 471, ly + 30], fill=c_03)
    draw.text((lx + 477, ly + 15), "01.03", fill=(210, 218, 230), font=f_r)
    draw.rectangle([lx + 540, ly + 18, lx + 556, ly + 30], fill=c_v3)
    draw.text((lx + 562, ly + 15), "Track C v3", fill=(210, 218, 230), font=f_r)

    max_de = max(12.0, max(max(s[2], s[3]) for s in sat_stats) + 1.0)
    bar_x0, bar_max_w = lx + 125, 455
    row_step = (lh - 70) // max(len(sat_stats), 1)
    for idx, (sat, n, e0, e1, g0, g1) in enumerate(sat_stats):
        ry = ly + 56 + idx * row_step
        draw.text((lx + 18, ry + 10), f"{sat} (n={n})", fill=(230, 236, 245), font=f_b)
        w0 = int(bar_max_w * e0 / max_de)
        w1 = int(bar_max_w * e1 / max_de)
        draw.rounded_rectangle([bar_x0, ry + 3, bar_x0 + w0, ry + 20], radius=3, fill=c_03)
        draw.text((bar_x0 + w0 + 8, ry + 3), f"{e0:.2f}", fill=c_03, font=f_r)
        draw.rounded_rectangle([bar_x0, ry + 23, bar_x0 + w1, ry + 40], radius=3, fill=c_v3)
        diff = e1 - e0
        dcol = c_v3 if diff <= 0 else (240, 110, 110)
        draw.text((bar_x0 + w1 + 8, ry + 23), f"{e1:.2f} ({diff:+.2f})", fill=dcol, font=f_b)

    rx, ry0, rw, rh = 752, 214, 700, 515
    draw.rounded_rectangle([rx, ry0, rx + rw, ry0 + rh], radius=8, fill=(24, 28, 38, 255), outline=(55, 62, 76, 255))
    draw.text((rx + 18, ry0 + 14), "Operational Failure Scenes (Enrico's 3 Real 2 m Scenes)", fill=(242, 245, 250), font=f_h)

    enrico_scenes = sorted({r["scene"] for r in erows}, key=lambda s: ("IME04" not in s, "IME05" not in s, s))
    ey = ry0 + 54
    for sc in enrico_scenes:
        r0 = next((r for r in erows if r["scene"] == sc and r["version"] == v0), None)
        r1 = next((r for r in erows if r["scene"] == sc and r["version"] == v1), None)
        if not r0 or not r1:
            continue
        draw.rounded_rectangle([rx + 18, ey, rx + rw - 18, ey + 136], radius=7, fill=(32, 37, 50, 255), outline=(60, 68, 84, 255))
        draw.text((rx + 32, ey + 10), sc, fill=(248, 250, 252), font=f_h)
        de_d = r1["err"] - r0["err"]
        gp_d = r1["green_pct"] - r0["green_pct"]
        draw.text((rx + 32, ey + 38), f"Overall dE:   01.03 = {r0['err']:.2f}   ->   Track C v3 = {r1['err']:.2f}  ({de_d:+.2f})", fill=(235, 240, 248), font=f_b)
        draw.text((rx + 32, ey + 62), f"Green Veg %:  01.03 = {r0['green_pct']:.1f}%  ->   Track C v3 = {r1['green_pct']:.1f}%  ({gp_d:+.1f} pts)", fill=c_v3, font=f_b)
        draw.text(
            (rx + 32, ey + 86),
            f"Red dE: {r0['err_red']:.2f} -> {r1['err_red']:.2f}  |  Veg dE: {r0['err_green']:.2f} -> {r1['err_green']:.2f}",
            fill=(185, 195, 210),
            font=f_r,
        )
        draw.text(
            (rx + 32, ey + 108),
            f"Red / Green R/G split:  01.03 = {r0['red_rg']:.2f}/{r0['green_rg']:.2f}   ->   Track C v3 = {r1['red_rg']:.2f}/{r1['green_rg']:.2f}",
            fill=(185, 195, 210),
            font=f_r,
        )
        ey += 150

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out_path, quality=95)
    print(f"Saved summary chart: {out_path} ({W}x{H})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=Path("/var/tmp/opt2/work/refit_dec"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("/var/tmp/sim2real_res_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("/repo"))
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path, default=None)
    ap.add_argument("--crop-px", type=int, default=150)
    a = ap.parse_args()

    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "tools"))
    sys.path.insert(0, str(a.repo / "dist"))
    import build_lut_v4 as bv  # noqa: E402
    import rome_dig as rd  # noqa: E402
    import sim2real_residual_v3 as s2r  # noqa: E402

    ckpts = sorted(a.ckpt_dir.glob("fold_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"No fold_*.pt checkpoints in {a.ckpt_dir}. Run sim2real_residual_v3.py first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tpl = bv.read_aux(a.aux or bv.newest_aux(a.repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float32")

    nets = []
    for ck in ckpts:
        payload = torch.load(ck, map_location=device)
        m = s2r.ResidualCorrector(encoder_name=payload["encoder"], encoder_weights=None).to(device)
        m.load_state_dict(payload["state_dict"])
        m.eval()
        nets.append(m)

    scenes = [
        ("Row 1 - IME04 India (9 Dec 2026) | Low-Sun NIR-Leak Metamerism (Crops vs. Bare Soil)",
         Path("/var/tmp/enrico/l1c/IME04_1CSP__RGB3_20261209T052600_20261209T052602_20261209T115805_05248_R004_O_A02.zip"),
         Path("/var/tmp/enrico/s2_cache/IME04_20261209T052600_2026-12-08.tif")),
        ("Row 2 - IME05 (29 Nov 2026) | Inter-Satellite B/G Shift",
         Path("/var/tmp/enrico/l1c/IME05_1CSP__RGB3_20261129T092401_20261129T092403_20261130T200518_09219_R027_O_A02.zip"),
         Path("/var/tmp/enrico/s2_cache/IME05_20261129T092401_2026-11-30.tif")),
        ("Row 3 - IME03 (14 Nov 2026) | Urban Roofs & Vegetation Boundary",
         Path("/var/tmp/enrico/l1c/IME03_1CSP__RGB3_20261114T102032_20261114T102034_20261127T210330_04871_R007_O_A02.zip"),
         Path("/var/tmp/enrico/s2_cache/IME03_20261114T102032_2026-11-15.tif")),
    ]

    full_rows, zoom_rows = [], []
    for label, zpath, s2path in scenes:
        if not zpath.exists() or not s2path.exists():
            print(f"Skipping missing scene: {zpath}")
            continue
        print(f"Processing {label} ...")
        l1c_tif, mnames = rd.members(zpath)
        cal, _ = rd.l1c_calibration(zpath, mnames)
        gains = np.array([cal[b][0] for b in (1, 2, 3)], dtype="float32")
        offs = np.array([cal[b][1] for b in (1, 2, 3)], dtype="float32")

        with rasterio.open(l1c_tif) as src:
            h10, w10 = src.height // 5, src.width // 5
            dn = src.read([1, 2, 3], out_shape=(3, h10, w10), resampling=Resampling.average).astype("float32")
            tf10 = src.transform * Affine.scale(src.width / w10, src.height / h10)
            crs = src.crs

        okE = (dn > 0).all(0)
        E_raw = dn * gains[:, None, None] + offs[:, None, None]
        E_bal = E_raw / bal[:, None, None]
        okE &= np.isfinite(E_bal).all(0) & (E_bal > 1e-4).all(0)
        okE = ndimage.binary_erosion(okE, iterations=2)

        amap0 = lut.around_map(np.where(okE[None], E_bal, np.nan), tpl["veg_share"]).astype("float32")
        ok0 = okE & np.isfinite(amap0)
        P0 = np.zeros_like(E_bal)
        P0[:, ok0] = lut.apply(tpl["q"], E_bal[:, ok0].T, amap0[ok0]).T.astype("float32")

        e_st = s2r.scene_stats(E_bal, ok0)
        p_st = s2r.scene_stats(P0, ok0)
        feat = s2r.build_input(np.where(ok0[None], E_bal, 0.0), P0, amap0, e_st, p_st, ok0)
        dmap = np.mean([s2r.predict_delta_map(m, feat, device) for m in nets], axis=0)
        Pc = np.where(ok0[None], np.maximum(P0 * np.exp(dmap), FLOOR), np.nan)

        E_raw_nan = np.where(ok0[None], np.maximum(E_raw, FLOOR), np.nan)
        P0_nan = np.where(ok0[None], np.maximum(P0, FLOOR), np.nan)

        with rasterio.open(s2path) as ref:
            T_full = ref.read().astype("float32")
            T_full = np.where(T_full > 0, T_full, np.nan)[:3]
            G0 = rd.onto(E_bal[1:2], tf10, crs, ref)[0]
            both = np.isfinite(T_full).all(0) & np.isfinite(G0)
            dr, dc, _ = rd.phase_shift(rd.edges(T_full[1], both), rd.edges(G0, both))
            moved = Affine.translation(dc * ref.transform.a, dr * ref.transform.e) * tf10

            L1C_s2 = rd.onto(E_raw_nan, moved, crs, ref)
            P0_s2 = rd.onto(P0_nan, moved, crs, ref)
            Pc_s2 = rd.onto(Pc, moved, crs, ref)

        ok_all = (
            np.isfinite(T_full).all(0)
            & np.isfinite(L1C_s2).all(0)
            & np.isfinite(P0_s2).all(0)
            & np.isfinite(Pc_s2).all(0)
        )
        ok_all = ndimage.binary_erosion(ok_all, iterations=2)

        ys, xs = np.where(ok_all)
        fy0, fy1 = int(ys.min()), int(ys.max()) + 1
        fx0, fx1 = int(xs.min()), int(xs.max()) + 1

        def build_row(y0, x0, y1, x1, rtitle):
            m = ok_all[y0:y1, x0:x1]
            T_sub = T_full[:, y0:y1, x0:x1]
            raw_d, st_r = eval_slice(L1C_s2[:, y0:y1, x0:x1], T_sub, m)
            s2_d, st_s = eval_slice(T_sub, T_sub, m)
            p0_d, st_0 = eval_slice(P0_s2[:, y0:y1, x0:x1], T_sub, m)
            pc_d, st_c = eval_slice(Pc_s2[:, y0:y1, x0:x1], T_sub, m)

            de_diff = st_c["err"] - st_0["err"]
            footers = [
                (
                    f"dE {st_r['err']:.2f} | Green {st_r['gpct']:.1f}%",
                    f"Red dE {st_r['err_red']:.1f} | Veg dE {st_r['err_green']:.1f} | R/G {st_r['r_rg']:.2f}/{st_r['g_rg']:.2f}",
                ),
                (
                    "dE 0.00 | Green 100.0% (Target)",
                    f"Ground truth | Red/Veg R/G {st_s['r_rg']:.2f}/{st_s['g_rg']:.2f}",
                ),
                (
                    f"dE {st_0['err']:.2f} | Green {st_0['gpct']:.1f}%",
                    f"Red dE {st_0['err_red']:.1f} | Veg dE {st_0['err_green']:.1f} | R/G {st_0['r_rg']:.2f}/{st_0['g_rg']:.2f}",
                ),
                (
                    f"dE {st_c['err']:.2f} ({de_diff:+.2f}) | Green {st_c['gpct']:.1f}%",
                    f"Red dE {st_c['err_red']:.1f} | Veg dE {st_c['err_green']:.1f} | R/G {st_c['r_rg']:.2f}/{st_c['g_rg']:.2f}",
                ),
            ]
            return dict(row_title=rtitle, mask=m, imgs=[raw_d, s2_d, p0_d, pc_d], footers=footers)

        full_rows.append(build_row(fy0, fx0, fy1, fx1, label))
        zy0, zx0, zy1, zx1 = pick_battleground_crop(T_full, ok_all, win_px=a.crop_px)
        zoom_rows.append(build_row(zy0, zx0, zy1, zx1, f"{label} - 1.5 km Mixed Crop/Soil Zoom"))

    render_grid(
        zoom_rows,
        a.out_dir / "supervisor_panel_v3_zoom.png",
        tile_w=410,
        title_text="EAGLET-2 L1D Colour Recovery - Track C v3 Full Fix (1.5 km Detail Crops)",
        subtitle_text="L1C-only inference (zero Sentinel-2 input) | Brightness-matched sRGB | Metrics below each tile vs. Sentinel-2",
    )
    render_grid(
        full_rows,
        a.out_dir / "supervisor_panel_v3_full.png",
        tile_w=410,
        title_text="EAGLET-2 L1D Colour Recovery - Track C v3 Full Fix (Full-Swath Comparison)",
        subtitle_text="L1C-only inference (zero Sentinel-2 input) | Brightness-matched sRGB | Metrics below each tile vs. Sentinel-2",
    )
    render_metrics_summary(
        a.ckpt_dir / "scores.json",
        a.ckpt_dir / "enrico_scores.json",
        a.out_dir / "supervisor_metrics_v3.png",
    )


if __name__ == "__main__":
    main()
