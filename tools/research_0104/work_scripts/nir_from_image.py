#!/usr/bin/env python3
"""
nir_from_image.py: can EAGLET's own image tell us the near-infrared, so that no fresh Sentinel-2 is needed?

reference_test.py showed: with each product's calibration (gain, added light, NIR leak) and the NIR of Sentinel-2 at
every spot, the leaked NIR can be taken off and the colours come out right (roofs red, trees green). With a Sentinel-2
reference from a year before it fails. Two questions, answered here on the pairs of a LUT build:

  1. Which part needs fresh Sentinel-2: the calibration, or the NIR at every spot?
  2. Can the NIR at every spot be predicted without fresh Sentinel-2? A small neural network sees each 10 m cell
     and ~400 m around it, in today's EAGLET image AND in last year's Sentinel-2 (colour and NIR), and predicts today's
     NIR pattern: it can keep last year's NIR where the place looks the same and correct it where it changed (a
     field ploughed, crops grown). It learns from the products' same-day Sentinel-2 NIR; each product is predicted by
     a network that never saw its acquisition (4 folds of acquisitions). For comparison: last year's NIR as it is,
     and a NIR guessed from the cell's own colour (a table, no surroundings). (A first run with the EAGLET image
     alone reached R2 -0.40 on average, against 0.68 for last year's NIR: they fail in different places.)

The NIR pattern (NIR against the scene's median) comes from the prediction; the scene's NIR level from the reference.
Versions (all scored on the half of each product's pairs not used to fit the calibration, against same-day Sentinel-2):

    as delivered, 01.03 table
    A  fresh calibration + fresh NIR           the upper bound (reference_test's 'guarded + NIR 10 m')
    B  old calibration + fresh NIR             is an old reference enough for the calibration?
    C  old calibration + old NIR               last year's reference as it is (reference_test --ref)
    D  old calibration + NIR from colour       no surroundings: the table's kind of guess
    E  old calibration + NIR network           the network: no fresh Sentinel-2 at all
    F  fresh calibration + NIR network         how good the network's NIR is, on its own
'old' = the year-before reference of older_reference.py (--ref); 'fresh' = the same-day Sentinel-2.
Every calibration is guarded: NIR shares that are not plausible are replaced by the satellite's (median of its other
products' plausible fits from the same source). No colour below 0.003.

In the processor's image (it has torch), from the repository folder:
    docker run --rm --network none -u 0 -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/repo" -v /var/tmp:/var/tmp \\
        ipf-ime-msi-l1d:01.03 python /repo/dist/nir_from_image.py --work /var/tmp/opt2/work/refit_dec \\
        --ref /var/tmp/ref_older --out /var/tmp/nir_test
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

PAIRS_PER_PRODUCT = 200_000
FLOOR = 0.003
PLAUSIBLE = [(0.20, 0.60), (0.05, 0.35), (0.10, 0.45)]
FOLDS = 4
PATCH, BATCH, STEPS = 80, 16, 1000
CHANNELS = 24
IN_CH = 9          # EAGLET R G B, its mask; last year's R G B NIR, its mask


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--ref", type=Path, required=True, help="older_reference.py --out")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--repo", type=Path, default=Path("/repo"))
    ap.add_argument("--aux", type=Path)
    ap.add_argument("--steps", type=int, default=STEPS, help="training steps per fold")
    ap.add_argument("--reuse", action="store_true", help="the predictions of an earlier run in --out: no training")
    a = ap.parse_args()
    warnings.simplefilter("ignore", RuntimeWarning)
    sys.path.insert(0, str(a.repo / "tools"))
    import build_lut_v4 as bv            # noqa: E402
    import torch                         # noqa: E402
    a.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    tpl = bv.read_aux(a.aux or bv.newest_aux(a.repo / "aux"))
    lut = bv.Lut(tpl["axes"], tpl["window"])
    bal = np.asarray(tpl["balance"], "float64")
    prods = bv.load_inventory(a.work)
    groups = bv.acquisition_groups(prods)
    t0 = time.time()

    # ---- per product: the images (for the network) and the pairs (for calibration and scores) -----------------------
    data = {}
    for i, p in enumerate(prods):
        d = bv.load_pairs(a.work, p)
        eag = a.work / "eag10" / f"{p['stem']}.npz"
        comp, _ = bv.load_composite(a.work, p)
        refc, _ = bv.load_composite(a.ref, p)
        if (d is None or comp is None or refc is None or not eag.exists() or not p.get("calibration_ok", True)
                or refc.shape != comp.shape):
            continue
        E = np.load(eag)["refl"].astype("float32")
        if E.shape[1:] != comp.shape[1:]:
            continue
        E = np.where(np.isfinite(E) & (E > 0), E, np.nan)
        lg = np.log(np.maximum(E, 1e-4))
        okE = np.isfinite(E).all(0)
        lvl = float(np.nanmedian(lg[1][okE]))
        x_img = np.where(okE[None], lg - lvl, 0.0).astype("float32")             # log bands against the scene
        okR = (refc > 0).all(0)
        lr = np.log(np.maximum(refc.astype("float64"), 1e-4))
        lr_rgb = lr[:3] - np.median(lr[1][okR])
        lr_nir = lr[3:4] - np.median(lr[3][okR])
        x_ref = np.where(okR[None], np.concatenate([lr_rgb, lr_nir]), 0.0).astype("float32")
        inp = np.concatenate([x_img, okE[None].astype("float32"),                 # today's EAGLET, where it has data
                              x_ref, okR[None].astype("float32")])                # last year's Sentinel-2, where
        nir_f = np.where(comp[3] > 0, comp[3], np.nan).astype("float64")
        nir_o = np.where(refc[3] > 0, refc[3], np.nan).astype("float64")
        r, c = d["row"], d["col"]
        X = d["e_refl"].astype("float64")
        S4 = d["s2"].astype("float64")
        R4 = np.where(refc > 0, refc, np.nan).astype("float64")[:, r, c].T
        around = lut.around_map(np.where(okE[None], E / bal[:, None, None], np.nan), tpl["veg_share"])[r, c]
        ok = ((X > 0).all(1) & (S4 > 0).all(1) & np.isfinite(R4).all(1) & np.isfinite(around)
              & np.isfinite(nir_o[r, c]) & okE[r, c])
        idx = np.flatnonzero(ok)
        if len(idx) < 4000:
            continue
        np.random.default_rng(i).shuffle(idx)
        idx = idx[:PAIRS_PER_PRODUCT]
        r, c = r[idx], c[idx]
        target = np.full(E.shape[1:], np.nan, "float32")                          # NIR pattern, at the pairs only
        lf = np.log(S4[idx, 3])
        target[r, c] = lf - np.median(lf)
        data[p["stem"]] = dict(
            p=p, group=groups[p["stem"]], inp=inp, target=target, r=r, c=c, X=X[idx], S=S4[idx, :3], N=S4[idx, 3],
            R=R4[idx, :3], NR=R4[idx, 3], around=around[idx], half=len(idx) // 2,
            lvl_fresh=float(np.median(lf)), lvl_old=float(np.median(np.log(R4[idx, 3]))))
    say(f"{len(data)} products with pairs, a same-grid reference ({a.ref}) and images ({time.time() - t0:.0f} s)")

    # ---- 2. the NIR pattern: network on the image, and a table on the cell's colour -----------------------------------
    gl = sorted({d["group"] for d in data.values()})
    fold_of_group = {g: k % FOLDS for k, g in enumerate(gl)}
    for d in data.values():
        d["fold"] = fold_of_group[d["group"]]

    class Net(torch.nn.Module):
        def __init__(self, ch=CHANNELS):
            super().__init__()
            layers, cin = [], IN_CH
            for dil in (1, 2, 4, 8, 16):
                layers += [torch.nn.Conv2d(cin, ch, 3, padding=dil, dilation=dil), torch.nn.ReLU()]
                cin = ch
            self.body = torch.nn.Sequential(*layers)
            self.head = torch.nn.Sequential(torch.nn.Conv2d(ch + IN_CH, ch, 1), torch.nn.ReLU(),
                                            torch.nn.Conv2d(ch, 1, 1))

        def forward(self, x):
            return self.head(torch.cat([self.body(x), x], 1))[:, 0]

    def patches(train, rng):
        xs, ys = [], []
        while len(xs) < BATCH:
            d = train[rng.integers(len(train))]
            h, w = d["target"].shape
            if h < PATCH or w < PATCH:
                continue
            y0, x0 = rng.integers(0, h - PATCH + 1), rng.integers(0, w - PATCH + 1)
            t = d["target"][y0:y0 + PATCH, x0:x0 + PATCH]
            if np.isfinite(t).sum() < 50:
                continue
            xs.append(d["inp"][:, y0:y0 + PATCH, x0:x0 + PATCH])
            ys.append(t)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys))

    def predict_image(net, d):
        with torch.no_grad():
            return net(torch.from_numpy(d["inp"][None]))[0].numpy()

    pred_file = a.out / "predictions.npz"
    if a.reuse and pred_file.exists():
        z = np.load(pred_file)
        for stem, d in data.items():
            if f"img_{stem}" in z.files and len(z[f"img_{stem}"]) == len(d["r"]):
                d["nir_img"], d["nir_tab"] = z[f"img_{stem}"], z[f"tab_{stem}"]
        missing = [st for st, d in data.items() if "nir_img" not in d]
        if missing:
            raise SystemExit(f"--reuse: {len(missing)} products have no saved prediction; run without --reuse")
        say(f"predictions of the earlier run: {pred_file}")
    folds = [] if a.reuse and pred_file.exists() else range(FOLDS)
    torch.set_num_threads(max(1, __import__("os").cpu_count() or 1))
    for k in folds:
        train = [d for d in data.values() if d["fold"] != k]
        test = [d for d in data.values() if d["fold"] == k]
        if not test:
            continue
        net = Net()
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        rng = np.random.default_rng(100 + k)
        t1 = time.time()
        for step in range(a.steps):
            xb, yb = patches(train, rng)
            pred = net(xb)
            m = torch.isfinite(yb)
            loss = torch.nn.functional.l1_loss(pred[m], yb[m])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            if (step + 1) % 500 == 0:
                print(f"   fold {k + 1}/{FOLDS}: step {step + 1}, loss {loss.item():.3f} ({time.time() - t1:.0f} s)",
                      flush=True)
        net.eval()
        for d in test:
            d["nir_img"] = predict_image(net, d)[d["r"], d["c"]]
        # the table: mean NIR pattern per cell of the cell's own colour (log R/G, log B/G, brightness)
        def cells(d):
            x = d["inp"][:, d["r"], d["c"]]
            ix = np.clip(((x[0] - x[1] + 1.0) / 0.04).astype(int), 0, 59)
            iy = np.clip(((x[2] - x[1] + 1.0) / 0.04).astype(int), 0, 59)
            ib = np.clip(((x[1] + 2.0) / 0.25).astype(int), 0, 15)
            return (ix * 60 + iy) * 16 + ib, ix * 60 + iy
        n3, s3, n2, s2 = np.zeros(60 * 60 * 16), np.zeros(60 * 60 * 16), np.zeros(3600), np.zeros(3600)
        for d in train:
            k3, k2 = cells(d)
            t = d["target"][d["r"], d["c"]]
            n3 += np.bincount(k3, minlength=n3.size)
            s3 += np.bincount(k3, weights=t, minlength=s3.size)
            n2 += np.bincount(k2, minlength=n2.size)
            s2 += np.bincount(k2, weights=t, minlength=s2.size)
        for d in test:
            k3, k2 = cells(d)
            d["nir_tab"] = np.where(n3[k3] >= 30, s3[k3] / np.maximum(n3[k3], 1),
                                    np.where(n2[k2] >= 30, s2[k2] / np.maximum(n2[k2], 1), 0.0))
        say(f"fold {k + 1}/{FOLDS}: trained on {len(train)} products, predicted {len(test)} "
            f"({time.time() - t1:.0f} s)")

    if folds:
        np.savez_compressed(pred_file, **{f"img_{st}": d["nir_img"] for st, d in data.items()},
                            **{f"tab_{st}": d["nir_tab"] for st, d in data.items()})
        say(f"predictions saved: {pred_file} (--reuse to score again without training)")

    say("\nNIR PATTERN, how well each guess follows Sentinel-2's (R2 of log NIR against the scene's median, "
        "on the scoring half; 1 = perfect, 0 = no better than one value)")
    qrows = []
    for d in data.values():
        h = d["half"]
        truth = np.log(d["N"][h:]) - d["lvl_fresh"]
        def r2(g):
            return float(1 - np.mean((truth - g) ** 2) / max(np.var(truth), 1e-12))
        qrows.append(dict(product=d["p"]["label"], old_reference=round(r2(np.log(d["NR"][h:]) - d["lvl_old"]), 2),
                          from_colour=round(r2(d["nir_tab"][h:]), 2), network=round(r2(d["nir_img"][h:]), 2)))
    say(bv.table_text(qrows))
    say("average: " + ", ".join(f"{k_} {np.mean([q[k_] for q in qrows]):.2f}"
                                for k_ in ("old_reference", "from_colour", "network")))

    # ---- 1 and the colours: calibrations, guarded, then the versions ---------------------------------------------------
    def fit(X, S, N, idx):
        coefs, sh = [], []
        for b in range(3):
            (al, be, c0), _ = bv.robust_fit(np.column_stack([S[idx, b], N[idx]]), X[idx, b])
            coefs.append((al, be, c0))
            sh.append(be / (al + be))
        return coefs, np.array(sh)

    def fit_fixed(X, S, N, idx, sh):
        coefs = []
        for b in range(3):
            mix = (1 - sh[b]) * S[idx, b] + sh[b] * N[idx]
            (g, c0), _ = bv.robust_fit(mix[:, None], X[idx, b])
            coefs.append((g * (1 - sh[b]), g * sh[b], c0))
        return coefs

    def plausible(sh):
        return all(lo <= v <= hi for v, (lo, hi) in zip(sh, PLAUSIBLE))

    cal = {"fresh": {}, "old": {}}
    for stem, d in data.items():
        fi = np.arange(d["half"])
        cal["fresh"][stem] = fit(d["X"], d["S"], d["N"], fi)
        cal["old"][stem] = fit(d["X"], d["R"], d["NR"], fi)
    guarded = {"fresh": {}, "old": {}}
    for src, (Sk, Nk) in (("fresh", ("S", "N")), ("old", ("R", "NR"))):
        for stem, d in data.items():
            coefs, sh = cal[src][stem]
            if not plausible(sh):
                same = [cal[src][s][1] for s, o in data.items() if s != stem and o["p"]["sat"] == d["p"]["sat"]
                        and plausible(cal[src][s][1])]
                every = [cal[src][s][1] for s in data if s != stem and plausible(cal[src][s][1])]
                sat_sh = np.median(same or every or [np.asarray(tpl["shares"])], axis=0)
                coefs = fit_fixed(d["X"], d[Sk], d[Nk], np.arange(d["half"]), sat_sh)
            guarded[src][stem] = (coefs, plausible(sh))
    cal = guarded

    def undo(d, coefs, N):
        h = d["half"]
        X = d["X"][h:]
        return np.stack([(X[:, b] - coefs[b][2] - coefs[b][1] * N) / coefs[b][0] for b in range(3)], 1)

    names = ["as delivered", "01.03 table", "A fresh calibration + fresh NIR", "B old calibration + fresh NIR",
             "C old calibration + old NIR", "D old calibration + NIR from colour", "E old calibration + NIR network",
             "F fresh calibration + NIR network"]
    rows = []
    for stem, d in data.items():
        h = d["half"]
        nf, no = d["N"][h:], d["NR"][h:]
        n_tab = np.exp(d["nir_tab"][h:] + d["lvl_old"])
        n_img_old = np.exp(d["nir_img"][h:] + d["lvl_old"])
        n_img_fresh = np.exp(d["nir_img"][h:] + d["lvl_fresh"])
        cf, co = cal["fresh"][stem][0], cal["old"][stem][0]
        outs = {"as delivered": d["X"][h:], "01.03 table": lut.apply(tpl["q"], d["X"][h:] / bal, d["around"][h:]),
                names[2]: undo(d, cf, nf), names[3]: undo(d, co, nf), names[4]: undo(d, co, no),
                names[5]: undo(d, co, n_tab), names[6]: undo(d, co, n_img_old), names[7]: undo(d, cf, n_img_fresh)}
        T = d["S"][h:]
        lt = bv.srgb_to_lab(bv.show(T))
        s = T.sum(1)
        dark = s < np.percentile(s, 15)
        green = ~dark & (lt[:, 1] < -2)
        red = ~dark & ~green & (T[:, 0] / T[:, 1] > 1.08)
        for name in names:
            P = outs[name]
            good = np.isfinite(P).all(1) & (P > FLOOR).all(1)
            P = np.maximum(np.nan_to_num(P, nan=FLOOR), FLOOR)
            kk = float(np.median(P[good].sum(1) / T[good].sum(1))) if good.any() else 1.0
            lp = bv.srgb_to_lab(bv.show(P / kk))
            de = np.linalg.norm(lp - lt, axis=1)

            def m_(v, m):
                return float(np.mean(v[m])) if m.sum() > 50 else np.nan

            rows.append(dict(product=d["p"]["label"], satellite=d["p"]["sat"], version=name,
                             err=m_(de, np.ones(len(de), bool)), err_red=m_(de, red), err_green=m_(de, green),
                             err_dark=m_(de, dark), green_pct=100 * m_((lp[:, 1] < 0).astype(float), green),
                             red_rg=float(np.median(P[red, 0] / P[red, 1])) if red.sum() > 50 else np.nan,
                             green_rg=float(np.median(P[green, 0] / P[green, 1])) if green.sum() > 50 else np.nan,
                             red_rg_s2=float(np.median(T[red, 0] / T[red, 1])) if red.sum() > 50 else np.nan,
                             green_rg_s2=float(np.median(T[green, 0] / T[green, 1])) if green.sum() > 50 else np.nan,
                             bad_pct=100 * float((~good).mean())))

    cols = ["err", "err_red", "err_green", "err_dark", "green_pct", "red_rg", "green_rg", "bad_pct"]

    def table(rs, by=None):
        out = []
        for kv in (sorted({r_[by] for r_ in rs}) if by else [None]):
            for name in names:
                sel = [r_ for r_ in rs if r_["version"] == name and (by is None or r_[by] == kv)]
                if sel:
                    out.append(({by: kv} if by else {}) | {"version": name, "products": len(sel)}
                               | {c_: round(float(np.nanmean([r_[c_] for r_ in sel])), 2) for c_ in cols})
            if by is None:
                s2 = [r_ for r_ in rs if r_["version"] == names[0]]
                out.append({"version": "Sentinel-2 (target)", "products": len(s2)} | {c_: "" for c_ in cols}
                           | {"red_rg": round(float(np.nanmean([r_["red_rg_s2"] for r_ in s2])), 2),
                              "green_rg": round(float(np.nanmean([r_["green_rg_s2"] for r_ in s2])), 2)})
        return bv.table_text(out)

    say("\nCOLUMNS: err = colour error (CIELAB dE at Sentinel-2's brightness, lower is better); err_red, err_green, "
        "err_dark = on what Sentinel-2 shows red (roofs, soil), green, dark; green_pct = green shown green; "
        "red_rg, green_rg = R/G of the red and of the green (Sentinel-2 below); bad_pct = pixels set to the floor")
    say("\nAVERAGE OVER THE PRODUCTS")
    say(table(rows))
    clean = {s for s in data if cal["fresh"][s][1]}
    say(f"\nTHE {len(clean)} PRODUCTS WHOSE FRESH CALIBRATION IS PLAUSIBLE")
    say(table([r_ for r_ in rows if any(r_["product"] == data[s]["p"]["label"] for s in clean)]))
    say("\nPER SATELLITE")
    say(table(rows, "satellite"))
    say("\nEACH PRODUCT: colour error / on red / on green")
    per = {}
    for r_ in rows:
        key = r_["version"].split()[0] if r_["version"][1] == " " else r_["version"]
        per.setdefault(r_["product"], {"product": r_["product"]})[key] = \
            f"{r_['err']:.1f} / {r_['err_red']:.1f} / {r_['err_green']:.1f}"
    say(bv.table_text(list(per.values())))
    (a.out / "report.txt").write_text("\n".join(lines) + "\n")
    (a.out / "scores.json").write_text(json.dumps(rows, indent=0))
    print(f"\nwritten: {a.out}/report.txt, scores.json ({time.time() - t0:.0f} s in all)")


if __name__ == "__main__":
    main()
