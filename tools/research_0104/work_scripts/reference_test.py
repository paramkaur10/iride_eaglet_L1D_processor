#!/usr/bin/env python3
"""
reference_test.py: what if the processor had Sentinel-2 as a reference when it makes each L1D?

What we learnt: one colour table for every product cannot be right. (1) The products differ from each other (gain,
added light): the same sea arrives in different colours from different products. (2) Each EAGLET band carries part
of the near-infrared, so roofs and trees arrive with the same colour: three measurements for four unknowns (R, G, B,
NIR). A table can only guess the fourth, and guesses grey.

The idea: give the processor a Sentinel-2 reference of the place (like the elevation model it would use for
terrain): per product, fit its own calibration against Sentinel-2 (per band: gain, added light, and how much NIR
leaks in: X_band = a x S2_band + b x S2_NIR + c, a robust fit on a few hundred thousand pixels), then undo it pixel by
pixel, taking the leaked NIR off with the NIR that Sentinel-2 measured there:
    colour_band = (X_band - c - b x NIR) / a
EAGLET keeps its own measurement and detail; Sentinel-2 supplies only the calibration and the one thing EAGLET cannot
measure (the NIR).

This test runs it on the real pairs of a LUT build (10 m, aligned): half of each product's pairs to fit, the other
half to score, against the same Sentinel-2. Versions:

    as delivered
    01.03 table                        the colour AUX file as it is
    own calibration + NIR 10 m         per band X = a x S2 + b x NIR + c, NIR from Sentinel-2 at 10 m
    guarded + NIR 10 m                 the same, but when the product's NIR shares b / (a + b) are not plausible
                                       (fits on poor pairs find 5.7 or -0.9), the satellite's shares (median of its
                                       other products' plausible fits) and only gain and added light of its own
    satellite shares + NIR 10 m        always the satellite's shares, gain and added light of its own
    guarded + NIR 100 m                guarded, with a NIR of 100 m (a much smaller reference to carry)
No colour goes below 0.003 (bad_pct: how many were set to it).

Scores as the LUT build (CIELAB dE at Sentinel-2's brightness) and on what Sentinel-2 shows red (roofs, soil), green
and dark. NOTE: without --ref the reference is from the same days as the target (at most a few days apart); at run time it
would be older. With --ref (older_reference.py) the calibration and the NIR come from an older Sentinel-2 composite
on the same grid; the score is still against the same-day Sentinel-2.

In the processor's image, from the repository folder:
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/repo" -v /var/tmp:/var/tmp \\
        ipf-ime-msi-l1d:01.03 python /repo/dist/reference_test.py --work /var/tmp/opt2/work/refit_dec --out /var/tmp/ref
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import ndimage

PAIRS_PER_PRODUCT = 200_000
FLOOR = 0.003                                   # no colour below this (reflectance)
PLAUSIBLE = [(0.20, 0.60), (0.05, 0.35), (0.10, 0.45)]   # NIR shares a sane fit finds, per band


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path)
    ap.add_argument("--ref", type=Path, help="older references (older_reference.py --out): calibration and NIR from "
                                             "them, scored against the same-day Sentinel-2")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "tools"))
    import build_lut_v4 as bv            # noqa: E402
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    tpl = bv.read_aux(a.aux or bv.newest_aux(a.repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float64")
    shares = np.asarray(tpl["shares"], "float64")
    prods = bv.load_inventory(a.work)
    say(f"LUT build {a.work}: {len(prods)} products; 01.03 table {Path(tpl['path']).name}; "
        f"its NIR shares {' / '.join(f'{s:.3f}' for s in shares)}")
    say(f"calibration and NIR from: {'the older references in ' + str(a.ref) if a.ref else 'the same-day Sentinel-2'}; "
        "scored against the same-day Sentinel-2")

    def smooth(img, n):
        ok = np.isfinite(img)
        num = ndimage.uniform_filter(np.where(ok, img, 0.0), n, mode="constant")
        den = ndimage.uniform_filter(ok.astype("float64"), n, mode="constant")
        return np.where(den > 0.2, num / np.maximum(den, 1e-9), np.nan)

    def invert(X, S, N, fit_idx, fixed=None):
        """per band, X = a S + b N + c fitted (robust) on fit_idx; colour = (X - c - b N) / a. fixed: shares s, then
        X = g ((1 - s) S + s N) + c. N None: X = a S + c. Returns the colours and the implied NIR shares"""
        out, implied = np.full_like(X, np.nan), []
        for k in range(3):
            if N is None:
                (sl, c), _ = bv.robust_fit(S[fit_idx, k:k + 1], X[fit_idx, k])
                out[:, k] = (X[:, k] - c) / sl
                implied.append(0.0)
            elif fixed is not None:
                mix = (1 - fixed[k]) * S[:, k] + fixed[k] * N
                (g, c), _ = bv.robust_fit(mix[fit_idx, None], X[fit_idx, k])
                out[:, k] = ((X[:, k] - c) / g - fixed[k] * N) / (1 - fixed[k])
                implied.append(fixed[k])
            else:
                (al, be, c), _ = bv.robust_fit(np.column_stack([S[fit_idx, k], N[fit_idx]]), X[fit_idx, k])
                out[:, k] = (X[:, k] - c - be * N) / al
                implied.append(be / (al + be))
        return out, implied

    names = ["as delivered", "01.03 table", "own calibration + NIR 10 m", "guarded + NIR 10 m",
             "satellite shares + NIR 10 m", "guarded + NIR 100 m"]

    def plausible(sh):
        return all(lo <= v <= hi for v, (lo, hi) in zip(sh, PLAUSIBLE))

    def load(i, p):
        """the product's pairs, cleaned, shuffled the same way every time; None if unusable"""
        d = bv.load_pairs(a.work, p)
        eag = a.work / "eag10" / f"{p['stem']}.npz"
        comp, _ = bv.load_composite(a.work, p)
        if d is None or comp is None or not eag.exists() or not p.get("calibration_ok", True):
            return None
        X = d["e_refl"].astype("float64")
        S4 = d["s2"].astype("float64")
        r, c = d["row"], d["col"]
        if a.ref:                                   # calibration and NIR from the older reference
            refc, refdt = bv.load_composite(a.ref, p)
            if refc is None or refc.shape[1:] != comp.shape[1:]:
                return None
            R4 = np.where(refc > 0, refc, np.nan).astype("float64")[:, r, c].T
            nir = np.where(refc[3] > 0, refc[3], np.nan).astype("float64")
            ref_days = float(np.nanmedian(refdt[r, c]))
        else:
            R4 = S4
            nir = np.where(comp[3] > 0, comp[3], np.nan).astype("float64")
            ref_days = 0.0
        N = {10: R4[:, 3], 100: smooth(nir, 10)[r, c]}
        img = np.load(eag)["refl"].astype("float64") / bal[:, None, None]
        img = np.where(np.isfinite(img) & (img > 0), img, np.nan)
        around = lut.around_map(img, tpl["veg_share"])[r, c]
        ok = ((X > 0).all(1) & (S4 > 0).all(1) & np.isfinite(R4).all(1) & np.isfinite(around)
              & np.all([np.isfinite(v) for v in N.values()], 0))
        idx = np.flatnonzero(ok)
        if len(idx) < 4000:
            return None
        np.random.default_rng(i).shuffle(idx)
        idx = idx[:PAIRS_PER_PRODUCT]
        return dict(X=X[idx], S=S4[idx, :3], R=R4[idx, :3], N={k: v[idx] for k, v in N.items()}, around=around[idx],
                    half=len(idx) // 2, ref_days=ref_days)

    # first pass: each product's own NIR shares (on its fitting half)
    own = {}
    for i, p in enumerate(prods):
        dd = load(i, p)
        if dd is None:
            continue
        _, sh = invert(dd["X"], dd["R"], dd["N"][10], np.arange(dd["half"]))
        own[p["stem"]] = (p["sat"], np.array(sh), plausible(sh))
    say(f"{len(own)} products; own NIR shares plausible on {sum(v[2] for v in own.values())} "
        f"(ranges {', '.join(f'{lo}-{hi}' for lo, hi in PLAUSIBLE)})")

    def satellite_shares(stem):
        """median plausible shares of the satellite's OTHER products; else of all other products; else the AUX"""
        sat = own[stem][0]
        same = [v[1] for k, v in own.items() if k != stem and v[0] == sat and v[2]]
        if same:
            return np.median(same, axis=0), f"{sat}, {len(same)} other product(s)"
        every = [v[1] for k, v in own.items() if k != stem and v[2]]
        return (np.median(every, axis=0), "all other products") if every else (shares, "AUX file")

    rows, share_rows = [], []
    for i, p in enumerate(prods):
        dd = load(i, p)
        if dd is None or p["stem"] not in own:
            continue
        X, S, N, around, half = dd["X"], dd["S"], dd["N"], dd["around"], dd["half"]
        R = dd["R"]                                 # what the calibration is fitted against (S, or the older reference)
        fit_i, score_i = np.arange(half), np.arange(half, len(X))
        sat_sh, sat_from = satellite_shares(p["stem"])
        own_ok = own[p["stem"]][2]
        outs = {"as delivered": X, "01.03 table": lut.apply(tpl["q"], X / bal, around)}
        outs["own calibration + NIR 10 m"], implied = invert(X, R, N[10], fit_i)
        outs["satellite shares + NIR 10 m"], _ = invert(X, R, N[10], fit_i, fixed=sat_sh)
        outs["guarded + NIR 10 m"] = outs["own calibration + NIR 10 m"] if own_ok else outs["satellite shares + NIR 10 m"]
        outs["guarded + NIR 100 m"], _ = (invert(X, R, N[100], fit_i) if own_ok
                                         else invert(X, R, N[100], fit_i, fixed=sat_sh))
        share_rows.append(dict(product=p["label"], satellite=p["sat"],
                               **{f"own_b{k + 1}": round(float(implied[k]), 3) for k in range(3)},
                               plausible="yes" if own_ok else "NO", ref_days=round(dd["ref_days"]),
                               satellite_shares=" / ".join(f"{v:.3f}" for v in sat_sh), from_=sat_from))

        T = S[score_i]
        lt = bv.srgb_to_lab(bv.show(T))
        s = T.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)
        for name in names:
            P = outs[name][score_i]
            good = np.isfinite(P).all(1) & (P > FLOOR).all(1)
            P = np.maximum(np.nan_to_num(P, nan=FLOOR), FLOOR)
            kk = float(np.median(P[good].sum(1) / T[good].sum(1)))
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)

            def m_(v, m):
                return float(np.mean(v[m])) if m.sum() > 50 else np.nan

            rows.append(dict(product=p["label"], satellite=p["sat"], version=name, err=m_(de, np.ones(len(de), bool)),
                             err_red=m_(de, red), err_green=m_(de, green), err_dark=m_(de, dark),
                             green_pct=100 * m_((lp[:, 1] < 0).astype(float), green),
                             red_rg=float(np.median(P[red, 0] / P[red, 1])) if red.sum() > 50 else np.nan,
                             red_rg_s2=float(np.median(T[red, 0] / T[red, 1])) if red.sum() > 50 else np.nan,
                             green_rg=float(np.median(P[green, 0] / P[green, 1])) if green.sum() > 50 else np.nan,
                             green_rg_s2=float(np.median(T[green, 0] / T[green, 1])) if green.sum() > 50 else np.nan,
                             bad_pct=100 * float((~good).mean())))

    cols = ["err", "err_red", "err_green", "err_dark", "green_pct", "red_rg", "green_rg", "bad_pct"]

    def table(rs, by=None):
        out = []
        for kv in (sorted({r[by] for r in rs}) if by else [None]):
            for name in names:
                sel = [r for r in rs if r["version"] == name and (by is None or r[by] == kv)]
                if sel:
                    out.append(({by: kv} if by else {}) | {"version": name, "products": len(sel)}
                               | {c_: round(float(np.nanmean([r[c_] for r in sel])), 2) for c_ in cols})
            if by is None:
                s2 = [r for r in rs if r["version"] == names[0]]
                out.append({"version": "Sentinel-2 (target)", "products": len(s2)}
                           | {c_: "" for c_ in cols}
                           | {"red_rg": round(float(np.nanmean([r["red_rg_s2"] for r in s2])), 2),
                              "green_rg": round(float(np.nanmean([r["green_rg_s2"] for r in s2])), 2)})
        return bv.table_text(out)

    say("\nCOLUMNS: err = colour error (CIELAB dE at Sentinel-2's brightness, lower is better); err_red, err_green, "
        "err_dark = on what Sentinel-2 shows red (roofs, soil), green, dark; green_pct = green shown green; "
        "red_rg, green_rg = R/G of the red and of the green (Sentinel-2 below); bad_pct = pixels the version put "
        "below the floor (0.003, set to it)")
    say("\nAVERAGE OVER THE PRODUCTS (scored on the half of the pairs not used for the fit)")
    say(table(rows))
    say("\nPER SATELLITE")
    say(table(rows, "satellite"))
    say("\nEACH PRODUCT: colour error / on red / on green")
    per = {}
    short = {"as delivered": "delivered", "01.03 table": "01.03", "own calibration + NIR 10 m": "own+NIR10",
             "guarded + NIR 10 m": "guarded+NIR10", "satellite shares + NIR 10 m": "sat+NIR10",
             "guarded + NIR 100 m": "guarded+NIR100"}
    for r in rows:
        per.setdefault(r["product"], {"product": r["product"]})[short[r["version"]]] = \
            f"{r['err']:.1f} / {r['err_red']:.1f} / {r['err_green']:.1f}"
    say(bv.table_text(list(per.values())))
    say("\nNIR SHARES: each product's own fit (b / (a + b) per band), whether plausible, and the satellite's "
        "(median of its other products' plausible fits) used when not")
    say(bv.table_text(share_rows))
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    (a.out / "scores.json").write_text(json.dumps(rows, indent=0))
    print(f"\nwritten: {a.out}/report.txt, scores.json")


if __name__ == "__main__":
    main()
