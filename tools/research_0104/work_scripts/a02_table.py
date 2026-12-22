#!/usr/bin/env python3
"""a02_table.py: every A02 product of the LUT build, sorted by sun height: EAGLET brightness over Sentinel-2, the
colour balance of its L1C calibration, what each band adds on top of Sentinel-2 (haze or a calibration offset, which
the colour table cannot remove), and the alignment shift. Reads the LUT build work folder (default
/var/tmp/opt2/work/refit_dec); changes nothing."""
import json, math, sys
from datetime import datetime
W = sys.argv[1] if len(sys.argv) > 1 else "/var/tmp/opt2/work/refit_dec"
fit = json.load(open(f"{W}/fit.json"))
inv = {p.get("label"): p for p in json.load(open(f"{W}/inventory.json"))}


def sun(t, lat, lon):
    """sun elevation (degrees) at UTC time t over lat, lon (NOAA approximation, about 0.5 degree)"""
    g = 2 * math.pi / 365 * (t.timetuple().tm_yday - 1 + (t.hour - 12) / 24)
    d = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
         + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eq = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g)
                   - 0.040849 * math.sin(2 * g))
    ha = math.radians((t.hour * 60 + t.minute + eq + 4 * lon) / 4 - 180)
    la = math.radians(lat)
    return math.degrees(math.asin(math.sin(la) * math.sin(d) + math.cos(la) * math.cos(d) * math.cos(ha)))


def num(v, f="6.3f"):
    return format(v, f) if isinstance(v, (int, float)) and v == v else " " * (int(f.split(".")[0]) - 1) + "-"


out = []
for r in fit["products"]:
    p = inv.get(r.get("product"))
    if p is None or "off_b1" not in r:
        continue
    t = datetime.fromisoformat(p["time"].replace("Z", "+00:00"))
    b = p["bbox_ll"]
    el = sun(t, (b[1] + b[3]) / 2, (b[0] + b[2]) / 2)
    try:
        al = json.load(open(f"{W}/align/{p['stem']}.json"))
    except Exception:
        al = {}
    out.append((el, r, t, al))
print("bright = EAGLET's brightness over Sentinel-2's; R/G, B/G = colour balance of the L1C calibration (01.03 uses "
      f"{fit['balance'][0]:.3f} and {fit['balance'][2]:.3f}); add R, G, B = what each band adds on top of Sentinel-2, "
      "as reflectance; shift = the alignment the LUT build found (m)")
print(f"{'product':24} {'date':10} {'sun':>5} {'bright':>6} {'R/G':>6} {'B/G':>6} {'add R':>6} {'add G':>6} "
      f"{'add B':>6} {'R2':>5} {'east':>6} {'north':>6}")
for el, r, t, al in sorted(out, key=lambda x: x[0]):
    print(f"{r['product'][:24]:24} {t:%Y-%m-%d} {el:5.1f} {num(r.get('brightness_x'), '6.2f')} "
          f"{num(r.get('b1_over_g'))} {num(r.get('b3_over_g'))} {num(r['off_b1'])} {num(r['off_b2'])} "
          f"{num(r['off_b3'])} {num(r.get('R2_worst'), '5.2f')} {num(al.get('east_m'), '6.0f')} "
          f"{num(al.get('north_m'), '6.0f')}")
print(f"{len(out)} products; median added on top of Sentinel-2 used in the fit: "
      + " / ".join(f"{v:.3f}" for v in fit.get("offsets", [])))
