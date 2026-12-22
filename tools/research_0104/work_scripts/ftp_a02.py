#!/usr/bin/env python3
"""
ftp_a02.py: the A02 L1C products on the ESA FTP, where they are, and the download of a chosen few.

Runs on the server (python3 and curl, nothing else), through the laptop's SOCKS relay: the laptop's ssh to this
server must have -R 1080. The FTP password is asked once (hidden), kept in memory and handed to curl on its
standard input: never on the command line, never in a file.

    python3 ftp_a02.py footprints /var/tmp/ftp_list.txt /var/tmp/a02_footprints.csv [--since 20261101]
    python3 ftp_a02.py pick /var/tmp/a02_footprints.csv /var/tmp/refit_names.txt
    python3 ftp_a02.py get /var/tmp/ftp_list.txt /var/tmp/refit_names.txt /var/tmp/refit_a02
    python3 ftp_a02.py update --since 20261130 --to /var/tmp/refit_a02/december --also <product names>

update      all in one go, the password asked once: a fresh listing (written to /var/tmp/ftp_list.txt), the
            footprints of the tiles sensed from --since on, about ten of them picked without a hand-made list (one
            per pass, the clearest, spread over the latitudes: pick_new), the L1C (and the L1D, when they are on
            the FTP) of the products named with --also; it shows the list, then downloads once you say yes.

footprints  keeps the newest processing of each A02 L1C tile in the folder listing and reads, for each, only the
            small STAC file inside its zip (two short range requests, not the whole zip): bounding box, time, cloud
            cover and sun elevation when the STAC has them. One line per tile in the CSV, then one line per pass.
            Run it again to fill in the tiles that failed: the ones already in the CSV are kept.
pick        writes the names file of the colour LUT refit: one tile from each pass in REFIT, the one nearest the
            latitude asked for (the middle of the pass when none is asked for)
get         downloads the products named in the names file (one per line, # for comments), resumes partial
            files (.part), checks the size against the listing and that the zip opens.
"""
import argparse
import concurrent.futures as cf
import csv
import getpass
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

URL = "ftp://ftp.eopp.esa.int/to_esa/PDGS_Data_EAGLET-2/"
USER = "iride-exprivia"
CURL = ["curl", "--socks5-hostname", "localhost:1080", "--ssl-reqd", "-k",
        "--pinnedpubkey", "sha256//yjyW39N/5bIG3TlVcrKpw/Wc5Powc4TFeYLx2p09dnI=", "-K", "-"]
NAME = re.compile(r"^(IME\d{2})_1CSP__RGB3_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{8}T\d{6})_(\d{5})_(R\d{3})_([A-Z])_A02\.zip$")
UNIX = re.compile(r"^\S+\s+\d+\s+\S+\s+\S+\s+(\d+)\s+\w{3}\s+\d+\s+[\d:]+\s+(\S+)\s*$")
IIS = re.compile(r"^\d\d-\d\d-\d\d\s+\d\d:\d\d[AP]M\s+(\d+)\s+(\S+)\s*$")
RELAY_HINT = ("; the relay passes no connection: is the laptop's ssh with -R 1080 still open, the laptop awake "
              "and online, and does the FTP still answer the laptop?")
STOP_AFTER = 10                   # failures in a row that stop the run (a dead relay, not a bad product)
FIELDS = ["name", "sat", "sensing", "orbit", "size_mb", "lon_min", "lat_min", "lon_max", "lat_max",
          "lon", "lat", "cloud", "sun_elevation", "note"]


def listing(path):
    """{name: size in bytes} from a long FTP listing"""
    out = {}
    for line in Path(path).read_text(errors="replace").splitlines():
        m = UNIX.match(line) or IIS.match(line)
        if m:
            out[m.group(2)] = int(m.group(1))
    if not out:
        sys.exit(f"no file with a size in {path}: is it a long listing (curl without -l)?")
    return out


def config():
    pw = getpass.getpass(f"FTP password for {USER}: ")
    esc = pw.replace("\\", "\\\\").replace('"', '\\"')
    return f'user = "{USER}:{esc}"\n'.encode()


class Remote(io.RawIOBase):
    """a file on the FTP read by byte ranges, enough for zipfile to read one small member"""
    BLOCK = 1 << 18

    def __init__(self, name, size, cfg):
        super().__init__()
        self.name, self.size, self.cfg, self.pos, self.cache = name, size, cfg, 0, []
        a = max(0, size - self.BLOCK)                     # the end of the zip: its directory
        self.cache.append((a, self.fetch(a, size)))

    def fetch(self, a, b):
        r = subprocess.run(CURL + ["-s", "-S", "-r", f"{a}-{b - 1}", URL + self.name],
                           input=self.cfg, capture_output=True)
        if len(r.stdout) < b - a:
            err = r.stderr.decode(errors="replace").strip().splitlines()
            raise IOError(f"curl {r.returncode}: {err[-1] if err else 'short read'} ({len(r.stdout)} of {b - a} bytes)"
                          + (RELAY_HINT if r.returncode in (5, 7, 97) else ""))
        return r.stdout[:b - a]

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        for s, data in self.cache:
            if s <= self.pos and self.pos + n <= s + len(data):
                out = data[self.pos - s:self.pos - s + n]
                self.pos += n
                return out
        a, b = self.pos, min(self.size, self.pos + max(n, self.BLOCK))
        data = self.fetch(a, b)
        self.cache.append((a, data))
        self.pos += n
        return data[:n]

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[:len(data)] = data
        return len(data)


def stac_of(name, size, cfg):
    m = NAME.match(name)
    stem = name[:-4]
    row = dict(name=name, sat=m.group(1), sensing=m.group(2), orbit=m.group(5), size_mb=round(size / 1e6))
    with zipfile.ZipFile(Remote(name, size, cfg)) as zf:
        names = zf.namelist()
        js = f"{stem}/{stem}.json"
        if js not in names:
            js = next((n for n in names if n.endswith(".json") and n.count("/") == 1), None)
        if js is None:
            raise ValueError("no STAC file in the zip")
        stac = json.loads(zf.read(js))
    x0, y0, x1, y1 = [float(v) for v in stac["bbox"][:4]]
    p = stac.get("properties", {})
    row.update(lon_min=round(x0, 4), lat_min=round(y0, 4), lon_max=round(x1, 4), lat_max=round(y1, 4),
               lon=round((x0 + x1) / 2, 3), lat=round((y0 + y1) / 2, 3),
               cloud=p.get("eo:cloud_cover", ""), sun_elevation=p.get("view:sun_elevation", ""), note="")
    return row, sorted(p)


def footprints(a, cfg=None):
    sizes = listing(a.listing)
    newest = {}
    for name, size in sizes.items():
        m = NAME.match(name)
        if m and m.group(2)[:8] >= a.since:
            key = (m.group(1), m.group(2))
            if key not in newest or name > newest[key][0]:
                newest[key] = (name, size)
    out = Path(a.out)
    done = {}
    if out.exists():
        done = {r["name"]: r for r in csv.DictReader(out.open()) if not r.get("note")}
    todo = sorted((t for t in newest.values() if t[0] not in done), key=lambda t: NAME.match(t[0]).group(2))
    print(f"{len(newest)} A02 L1C tiles sensed from {a.since} on ({sum(s for _, s in newest.values()) / 1e9:.0f} GB); "
          f"{len(done)} already read, {len(todo)} to read with {a.workers} at a time")
    rows = list(done.values())
    if todo:
        cfg = cfg or config()
        n, s = todo[0]                                    # one first, alone: a dead relay stops here
        try:
            row, keys = stac_of(n, s, cfg)
        except Exception as e:
            sys.exit(f"the first product could not be read, nothing else tried: {type(e).__name__}: {e}")
        print(f"  first product read; STAC properties: {', '.join(keys)}")
        rows.append(row)
        failed_in_a_row, stopped = 0, False
        with cf.ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(stac_of, n, s, cfg): (n, s) for n, s in todo[1:]}
            for k, f in enumerate(cf.as_completed(futs), 2):
                n, s = futs[f]
                if f.cancelled():
                    continue
                try:
                    row, _ = f.result()
                    failed_in_a_row = 0
                except Exception as e:
                    failed_in_a_row += 1
                    m = NAME.match(n)
                    row = dict(name=n, sat=m.group(1), sensing=m.group(2), orbit=m.group(5), size_mb=round(s / 1e6),
                               note=f"{type(e).__name__}: {e}"[:300])
                rows.append(row)
                if failed_in_a_row >= STOP_AFTER and not stopped:
                    stopped = True
                    for g in futs:
                        g.cancel()
                    print(f"  stopped: {STOP_AFTER} failures in a row ({row['note']})", flush=True)
                if k % 25 == 0 or k == len(todo):
                    bad = sum(1 for r in rows if r.get("note"))
                    print(f"  {k}/{len(todo)} read, {bad} failed so far", flush=True)
    rows.sort(key=lambda r: r["sensing"])
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)
    summary(rows)
    bad = [r for r in rows if r.get("note")]
    print(f"\n{len(rows) - len(bad)} tiles with a footprint in {out}; {len(bad)} failed"
          + (f" (first: {bad[0]['note']}): run the same command again to retry them" if bad else ""))


def summary(rows):
    passes = {}
    for r in rows:
        passes.setdefault((r["sat"], r["orbit"]), []).append(r)
    print(f"\n{len(passes)} passes. pass: satellite, day, orbit, tiles, sensing from-to (UTC), "
          "lat and lon range of the tiles, median cloud %, sun elevation, GB")
    for (sat, orbit), rs in sorted(passes.items(), key=lambda kv: kv[1][0]["sensing"]):
        ok = [r for r in rs if not r.get("note")]
        rs.sort(key=lambda r: r["sensing"])
        lat = f"{min(float(r['lat']) for r in ok):6.2f} {max(float(r['lat']) for r in ok):6.2f}" if ok else "   ?      ?  "
        lon = f"{min(float(r['lon']) for r in ok):7.2f} {max(float(r['lon']) for r in ok):7.2f}" if ok else "    ?       ? "
        cl = sorted(float(r["cloud"]) for r in ok if str(r.get("cloud", "")) not in ("", "None"))
        sun = [float(r["sun_elevation"]) for r in ok if str(r.get("sun_elevation", "")) not in ("", "None")]
        print(f"  {sat} {rs[0]['sensing'][:8]} {orbit} {len(rs):3} {rs[0]['sensing'][9:]}-{rs[-1]['sensing'][9:]}  "
              f"lat {lat}  lon {lon}  cloud {cl[len(cl) // 2] if cl else '?':>5}  "
              f"sun {sum(sun) / len(sun) if sun else float('nan'):5.1f}  "
              f"{sum(int(r['size_mb']) for r in rs) / 1e3:5.1f}")


# the colour LUT refit of Dec 2026: November A02 passes, mostly northern mountains and hills under a low sun (the
# blue shadows of IME07 25 Nov), plus a few summer scenes of the south so that the table stays general. IME07 of
# 25 Nov (orbit 05039) is left out on purpose: it is the test scene.
REFIT = [  # satellite, sensing day, orbit, latitude of the tile wanted (None: middle of the pass), what it is
    ("IME03", "20261114", "04871", 45.9, "Alps, Val Camonica and Adamello"),
    ("IME03", "20261114", "04871", 46.6, "Alps, Ortler and Val Venosta"),
    ("IME01", "20261110", "08959", 44.45, "Ligurian Apennines"),
    ("IME04", "20261107", "04764", None, "Romania, hills around Cluj"),
    ("IME08", "20261108", "04779", None, "Turkey, mountains around Denizli"),
    ("IME06", "20261129", "05098", None, "Turkey, Denizli, end of November"),
    ("IME07", "20261125", "05036", None, "Afghanistan, Kabul and the Hindu Kush"),
    ("IME04", "20261125", "05037", None, "Syria, Anti-Lebanon"),
    ("IME06", "20261129", "05097", 35.85, "Iran, Alborz foothills"),
    ("IME02", "20261128", "05079", None, "North Korea, hills"),
    ("IME01", "20261121", "09105", 34.7, "Japan, hills north of Okayama"),
    ("IME01", "20261117", "09055", 33.4, "Morocco, Middle Atlas"),
    ("IME05", "20261101", "08835", 41.35, "Spain, hills south of the Ebro"),
    ("IME01", "20261115", "09027", 39.4, "Sardinia, south-east mountains"),
    ("IME05", "20261104", "08876", None, "Sicily, mountains around Palermo"),
    ("IME03", "20261125", "05043", None, "Texas, El Paso and the Franklin Mountains"),
    ("IME01", "20261113", "09005", None, "Nevada, basin and range"),
    ("IME04", "20261124", "05027", None, "Alabama, forested ridges"),
    ("IME07", "20261128", "05087", None, "Chile, Santiago and the Andes (summer)"),
    ("IME02", "20261108", "04773", -41.7, "Tasmania, Cradle Mountain (spring)"),
    ("IME01", "20261120", "09099", None, "Peru, Arequipa (summer)"),
    # October, a higher sun: the table must stay right for the scenes it was first fitted on
    ("IME01", "20261008", "08505", 40.0, "October: Sardinia, Gennargentu"),
    ("IME01", "20261009", "08518", None, "October: Sicily, Nebrodi and Etna"),
    ("IME01", "20261023", "08711", None, "October: Sicily, north coast and Nebrodi"),
    ("IME08", "20261022", "04521", 40.6, "October: Campania, Sorrento peninsula"),
    ("IME01", "20261001", "08414", None, "October: California, Santa Ynez Mountains"),
    ("IME08", "20261026", "04580", 26.1, "October: Oman, Musandam mountains"),
    ("IME07", "20261006", "04280", None, "October: Brazil, Minas Gerais (spring)"),
]
MIN_MB = 300                      # smaller tiles are mostly empty (the edge of an image)


def pick(a):
    rows = [r for r in csv.DictReader(open(a.csv)) if not r.get("note")]
    chosen = []
    for sat, day, orbit, lat, what in REFIT:
        rs = [r for r in rows if r["sat"] == sat and r["sensing"][:8] == day and r["orbit"] == orbit]
        if not rs:
            print(f"  {sat} {day} {orbit}: not in {a.csv}, skipped ({what})")
            continue
        full = [r for r in rs if int(r["size_mb"]) >= MIN_MB]
        rs = full or rs
        lats = sorted(float(r["lat"]) for r in rs)
        want = lat if lat is not None else lats[len(lats) // 2]
        r = min(rs, key=lambda r: abs(float(r["lat"]) - want))
        if any(r["name"] == c["name"] for c, _ in chosen):
            print(f"  {sat} {day} {orbit}: the tile nearest {want} is already chosen, skipped ({what})")
            continue
        chosen.append((r, what))
    with open(a.names, "w") as fh:
        fh.write("# colour LUT refit: one tile per line, then what it is\n")
        for r, what in chosen:
            fh.write(f"{r['name']}  # {what}, lat {r['lat']} lon {r['lon']}, sun {r['sun_elevation']}\n")
    print(f"{len(chosen)} tiles, {sum(int(r['size_mb']) for r, _ in chosen) / 1e3:.1f} GB, in {a.names}:")
    for r, what in chosen:
        print(f"  {r['sat']} {r['sensing']}  lat {float(r['lat']):6.2f} lon {float(r['lon']):8.2f}  "
              f"sun {float(r['sun_elevation']):4.1f}  {int(r['size_mb']):4} MB  {what}")


def get(a):
    sizes = listing(a.listing)
    names = [l.split()[0] for l in Path(a.names).read_text().splitlines() if l.strip() and not l.startswith("#")]
    download(names, sizes, Path(a.to))


def download(names, sizes, out, cfg=None):
    """downloads names (in the listing sizes) into out: resumes .part files, checks the size and that the zip opens"""
    unknown = [n for n in names if n not in sizes]
    if unknown:
        sys.exit(f"not in the listing: {', '.join(unknown)}")
    out.mkdir(parents=True, exist_ok=True)
    need = sum(sizes[n] for n in names if not ((out / n).exists() and (out / n).stat().st_size == sizes[n]))
    free = shutil.disk_usage(out).free
    print(f"{len(names)} products, {need / 1e9:.1f} GB still to download; {free / 1e9:.0f} GB free in {out}")
    if need > free - 10e9:
        sys.exit("not enough room: at least 10 GB must stay free")
    failed = []
    for k, n in enumerate(names, 1):
        dst, part = out / n, out / (n + ".part")
        if dst.exists() and dst.stat().st_size == sizes[n]:
            print(f"[{k}/{len(names)}] {n}: already here")
            continue
        if cfg is None:
            cfg = config()
        print(f"[{k}/{len(names)}] {n} ({sizes[n] / 1e9:.2f} GB)", flush=True)
        for _ in range(3):
            subprocess.run(CURL + ["--progress-bar", "-C", "-", "-o", str(part), URL + n], input=cfg)
            if part.exists() and part.stat().st_size >= sizes[n]:
                break
        got = part.stat().st_size if part.exists() else 0
        if got != sizes[n]:
            print(f"   {got / 1e9:.2f} of {sizes[n] / 1e9:.2f} GB: left as .part, run again to resume")
            failed.append(n)
            continue
        try:
            with zipfile.ZipFile(part) as zf:
                zf.namelist()
        except zipfile.BadZipFile as e:
            print(f"   not a valid zip ({e}): left as .part")
            failed.append(n)
            continue
        part.rename(dst)
    print(f"\n{len(names) - len(failed)} of {len(names)} products in {out}"
          + (f"; not complete: {', '.join(failed)}" if failed else ""))
    return failed


def ftp_listing(path, cfg):
    """the long listing of the FTP folder, written to path: {name: size}. Fetched to a new file first, so a failed
    fetch keeps the earlier listing; when the fetch fails and that listing is less than a day old, it is used."""
    import time
    path = Path(path)
    tmp = path.with_name(path.name + ".new")
    r = subprocess.run(CURL + ["-sS", "-o", str(tmp), URL], input=cfg)
    if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(path)
        return listing(path)
    tmp.unlink(missing_ok=True)
    if path.exists() and path.stat().st_size > 0 and time.time() - path.stat().st_mtime < 86400:
        age = (time.time() - path.stat().st_mtime) / 3600
        print(f"no new listing (curl exit code {r.returncode}): the one of {age:.1f} hours ago in {path} is used")
        return listing(path)
    sys.exit(f"no listing of {URL} (curl exit code {r.returncode}){RELAY_HINT}")


def number(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


BANDS = ((40, 91, "north of 40N"), (15, 40, "15N to 40N"), (-15, 15, "tropics"), (-91, -15, "south of 15S"))


def band_of(lat):
    return next(name for lo, hi, name in BANDS if lo <= lat < hi)


UNKNOWN_CLOUD = 15.0                # cloud % given to a tile whose STAC has none


def pick_new(rows, n_max, max_cloud, min_sun, skip_orbits=(), passes_wanted=()):
    """
    Tiles for a refit, chosen from the footprints rows without a hand-made list: in each pass, the least cloudy
    full-size tile (MIN_MB or more) with at most max_cloud % of cloud (UNKNOWN_CLOUD when its STAC has none), and the
    sun at min_sun degrees or more; only the passes in passes_wanted ("SAT:ORBIT") when it is given. Then one tile per latitude band in turn (BANDS, north first: winter in the north and summer in the south
    are both in), each time the clearest of that band left, never within 2 degrees of a tile already chosen (the
    same place), until n_max tiles.
    """
    passes = {}
    for r in rows:
        if r.get("note") or int(r["size_mb"]) < MIN_MB or r["orbit"] in skip_orbits:
            continue
        if passes_wanted and f"{r['sat']}:{r['orbit']}" not in passes_wanted:
            continue
        cloud, sun = number(r.get("cloud")), number(r.get("sun_elevation"))
        if cloud is None:
            cloud = UNKNOWN_CLOUD           # the A02 STAC has no eo:cloud_cover: kept, after the known clear ones
        if cloud > max_cloud or (sun is not None and sun < min_sun):
            continue
        passes.setdefault((r["sat"], r["orbit"]), []).append((cloud, r))
    per_band = {name: [] for _, _, name in BANDS}
    for rs in passes.values():
        lats = sorted(float(r["lat"]) for _, r in rs)
        mid = lats[len(lats) // 2]
        cloud, r = min(rs, key=lambda t: (t[0], abs(float(t[1]["lat"]) - mid)))
        per_band[band_of(float(r["lat"]))].append((cloud, -(number(r.get("sun_elevation")) or 0.0), r["sensing"], r))
    for queue in per_band.values():
        queue.sort(key=lambda t: t[:3])
    chosen = []

    def near(r):
        return any(abs(float(r["lat"]) - float(c["lat"])) < 2 and abs(float(r["lon"]) - float(c["lon"])) < 2
                   for c in chosen)
    while len(chosen) < n_max and any(per_band.values()):
        for _, _, name in BANDS:
            queue = per_band[name]
            while queue and len(chosen) < n_max:
                r = queue.pop(0)[3]
                if not near(r):
                    chosen.append(r)
                    break
    return sorted(chosen, key=lambda r: r["sensing"])


GIVEN = re.compile(r"^(IME\d{2})_(1CSP|1DSP)__RGB3_(\d{8}T\d{6})_(\d{8}T\d{6})_")


def products_of(given, sizes):
    """for a product name (L1C or L1D, with or without .zip): (the newest L1C of that tile in the listing or None,
    the L1D of that tile in the listing or None: the one named if it is there, else the newest)"""
    m = GIVEN.match(given)
    if not m:
        sys.exit(f"not an EAGLET-2 RGB3 product name: {given}")
    sat, _, t0, _ = m.groups()
    found = []
    for kind in ("1CSP", "1DSP"):
        prefix = f"{sat}_{kind}__RGB3_{t0}_"
        hits = sorted(n for n in sizes if n.startswith(prefix) and n.endswith(".zip"))
        named = given if given.endswith(".zip") else given + ".zip"
        found.append(named if named in hits else (hits[-1] if hits else None))
    return found


def update(a):
    """
    All of it with the password asked once: a fresh listing, the footprints of the A02 tiles sensed from --since on,
    the tiles picked for a refit (pick_new), the L1C (and the L1D, when on the FTP) of the products named with --also,
    then, once you agree, the download: the L1C to --to, the L1D to --l1d-to.
    """
    cfg = config()
    sizes = ftp_listing(a.listing, cfg)
    print(f"listing: {len(sizes)} files in {URL}, written to {a.listing}")
    a.out = a.csv
    if a.skip_footprints and Path(a.csv).exists():
        print(f"footprints: the ones already in {a.csv}, none read again (--skip-footprints)")
    else:
        footprints(a, cfg)
    rows = [r for r in csv.DictReader(open(a.csv)) if r["sensing"][:8] >= a.since]
    also_l1c, also_l1d = [], []
    for given in a.also:
        l1c, l1d = products_of(given, sizes)
        print(f"  {given}: L1C {l1c or 'NOT ON THE FTP'}; L1D {l1d or 'not on the FTP'}")
        if l1c:
            also_l1c.append(l1c)
        if l1d:
            also_l1d.append(l1d)
    skip = {NAME.match(n).group(5) for n in also_l1c if NAME.match(n)}
    wanted = set(a.passes)
    picked = pick_new(rows, len(wanted) if wanted else a.max, a.max_cloud, a.min_sun, skip, wanted)
    missing = wanted - {f"{r['sat']}:{r['orbit']}" for r in picked}
    if missing:
        print(f"  passes asked for but no tile picked (not read yet, too small or the sun too low): {', '.join(sorted(missing))}")
    print(f"\n{len(picked)} tiles picked (one per pass, cloud {a.max_cloud:g}% or less, sun {a.min_sun:g} degrees "
          f"or more, the clearest of each latitude band in turn):")
    for r in picked:
        print(f"  {r['sat']} {r['sensing']} {r['orbit']}  lat {float(r['lat']):6.2f} lon {float(r['lon']):8.2f}  "
              f"cloud {r['cloud'] or '?':>5}  sun {number(r['sun_elevation']) or float('nan'):4.1f}  "
              f"{int(r['size_mb']):4} MB  {band_of(float(r['lat']))}")
    names = [r["name"] for r in picked] + [n for n in also_l1c if n not in {r["name"] for r in picked}]
    with open(a.names, "w") as fh:
        fh.write(f"# refit tiles sensed from {a.since} on (pick_new), then the products asked for with --also\n")
        for r in picked:
            fh.write(f"{r['name']}  # lat {r['lat']} lon {r['lon']}, cloud {r['cloud']}, sun {r['sun_elevation']}\n")
        for n in also_l1c:
            fh.write(f"{n}  # asked for\n")
    total = sum(sizes[n] for n in names) + sum(sizes[n] for n in also_l1d)
    print(f"\n{len(names)} L1C to {a.to} and {len(also_l1d)} L1D to {a.l1d_to}, {total / 1e9:.1f} GB; "
          f"the list is in {a.names}")
    if not a.yes and input("download them now? [y/N] ").strip().lower() not in ("y", "yes"):
        print("nothing downloaded; to download later: python3 ftp_a02.py get "
              f"{a.listing} {a.names} {a.to}")
        return
    failed = download(names, sizes, Path(a.to), cfg)
    if also_l1d:
        failed += download(also_l1d, sizes, Path(a.l1d_to), cfg)
    if failed:
        print("run the same command again to resume what is missing (what is complete is kept)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("footprints")
    f.add_argument("listing")
    f.add_argument("out")
    f.add_argument("--since", default="20261101", help="sensing day, YYYYMMDD (default %(default)s)")
    f.add_argument("--workers", type=int, default=2, help="FTP connections at a time (default %(default)s)")
    k = sub.add_parser("pick")
    k.add_argument("csv")
    k.add_argument("names")
    g = sub.add_parser("get")
    g.add_argument("listing")
    g.add_argument("names")
    g.add_argument("to")
    u = sub.add_parser("update", help="listing, footprints, pick and download in one go, one password")
    u.add_argument("--since", required=True, help="sensing day of the first tiles to look at, YYYYMMDD")
    u.add_argument("--to", required=True, help="folder for the L1C picked and asked for")
    u.add_argument("--also", nargs="*", default=[], help="products to fetch as well (L1C or L1D names): their L1C "
                   "go to --to, their L1D (when on the FTP) to --l1d-to")
    u.add_argument("--l1d-to", default="/var/tmp/l1d_from_ftp", help="folder for the L1D (default %(default)s)")
    u.add_argument("--passes", nargs="*", default=[], help="pick only in these passes, SAT:ORBIT (e.g. IME04:05175)")
    u.add_argument("--max", type=int, default=10, help="tiles to pick at most (default %(default)s)")
    u.add_argument("--max-cloud", type=float, default=20, help="cloud cover %% at most (default %(default)s)")
    u.add_argument("--min-sun", type=float, default=10, help="sun elevation, degrees, at least (default %(default)s)")
    u.add_argument("--listing", default="/var/tmp/ftp_list.txt", help="(default %(default)s)")
    u.add_argument("--csv", default="/var/tmp/a02_new.csv", help="the footprints (default %(default)s)")
    u.add_argument("--names", default="/var/tmp/a02_new_names.txt", help="the list picked (default %(default)s)")
    u.add_argument("--workers", type=int, default=2, help="FTP connections at a time (default %(default)s)")
    u.add_argument("--yes", action="store_true", help="download without asking")
    u.add_argument("--skip-footprints", action="store_true", help="use the footprints already in --csv, read none")
    a = ap.parse_args()
    {"footprints": footprints, "pick": pick, "get": get, "update": update}[a.cmd](a)


if __name__ == "__main__":
    main()
