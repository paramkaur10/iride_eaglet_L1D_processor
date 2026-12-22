#!/usr/bin/env python3
"""
overlap_figure.py: one picture for point 2. For one scene: the red/green colour of what Sentinel-2 shows as vegetation
and of what it shows as soil or roofs, in Sentinel-2 (two separate groups) and in the L1C (on top of each other).

    python overlap_figure.py --l1c <L1C zip> --s2 <Sentinel-2 tif> --out <png> [--title "..."] [--src /repo/src]
Uses rome_dig.py (same folder). Reads only.
"""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import rasterio  # noqa: E402
from rasterio.transform import Affine  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rome_dig as rd           # noqa: E402

VEG, SOIL, INK, MUTED = "#3f7f3f", "#b0602a", "#222222", "#666666"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--l1c", type=Path, required=True)
    ap.add_argument("--s2", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--src", type=Path, default=Path("/repo/src"))
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))

    tif, names = rd.members(a.l1c)
    cal, _ = rd.l1c_calibration(a.l1c, names)
    g = np.array([cal[b][0] for b in (1, 2, 3)])
    o = np.array([cal[b][1] for b in (1, 2, 3)])
    with rasterio.open(tif) as src:
        f = max(1, int(round(10.0 / abs(src.transform.a))))
    R, tf, crs = rd.block_means(tif, f, lambda dn: dn * g[:, None, None] + o[:, None, None])
    with rasterio.open(a.s2) as src:
        T = src.read([1, 2, 3]).astype("float64")
        T = np.where(T > 0, T, np.nan)
        ref = SimpleNamespace(transform=src.transform, crs=src.crs, height=T.shape[1], width=T.shape[2])
    G = rd.onto(R[1:2], tf, crs, ref)[0]
    ok = np.isfinite(G) & np.isfinite(T[1])
    dr, dc, _ = rd.phase_shift(rd.edges(T[1], ok), rd.edges(G, ok))
    A = rd.onto(R, Affine.translation(dc * ref.transform.a, dr * ref.transform.e) * tf, crs, ref)
    ok = np.isfinite(A).all(0) & (np.nan_to_num(A) > 0).all(0) & np.isfinite(T).all(0)
    x, t = A[:, ok].T.astype("float64"), T[:, ok].T
    lt = rd.lab(np.clip(t / 0.3, 0, 1))
    s = t.sum(1)
    dark = s < np.percentile(s, 15)
    veg = ~dark & (lt[:, 1] < -2)
    soil = ~dark & ~veg & (t[:, 0] / t[:, 1] > 1.08)
    rg_s2, rg_l1c = t[:, 0] / t[:, 1], x[:, 0] / x[:, 1]

    bins = np.linspace(0.5, 1.5, 81)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for ax, rg, name in ((axes[0], rg_s2, "Sentinel-2"), (axes[1], rg_l1c, "EAGLET L1C")):
        for m, col, lab in ((veg, VEG, "vegetation (by Sentinel-2)"), (soil, SOIL, "soil and roofs (by Sentinel-2)")):
            h, _ = np.histogram(rg[m], bins=bins)
            ax.fill_between(bins[:-1], 100 * h / max(h.sum(), 1), step="post", color=col, alpha=0.35, linewidth=0)
            ax.step(bins[:-1], 100 * h / max(h.sum(), 1), where="post", color=col, linewidth=2, label=lab)
            med = np.median(rg[m])
            ax.axvline(med, color=col, linewidth=1, linestyle="--")
        mv, ms = np.median(rg[veg]), np.median(rg[soil])
        ax.set_title(f"{name}\nmedian red/green: vegetation {mv:.2f}, soil and roofs {ms:.2f}", color=INK,
                     fontsize=11, loc="left")
        ax.set_xlabel("red / green of each 20 m pixel", color=MUTED)
        ax.set_xlim(0.5, 1.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[0].set_ylabel("share of the group's pixels (%)", color=MUTED)
    hs, ls = axes[0].get_legend_handles_labels()
    fig.legend(hs, ls, frameon=False, loc="lower center", ncol=2, fontsize=10)
    if a.title:
        fig.suptitle(a.title, color=INK, fontsize=13, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(a.out, dpi=150)
    print(f"vegetation {veg.sum()} px, soil and roofs {soil.sum()} px; medians S2 {np.median(rg_s2[veg]):.2f} / "
          f"{np.median(rg_s2[soil]):.2f}, L1C {np.median(rg_l1c[veg]):.2f} / {np.median(rg_l1c[soil]):.2f}; "
          f"written {a.out}")


if __name__ == "__main__":
    main()
