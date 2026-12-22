#!/usr/bin/env python3
"""
lut_wide.py: tools/build_lut_v4.py with the products of an earlier LUT build kept, plus new L1C zips.

build_lut_v4.py lists its products from the L1C zips in --products. The zips of the December build are no longer on
the server (they are on Hugging Face), but everything the build made from them is (Sentinel-2, alignment, pairs, 10 m
images): its products are taken from its inventory.json (--keep), the new ones are read from --products, and the
build runs as usual. Stages already done for a product are skipped, so only the new products are aligned and paired.
All of build_lut_v4.py's options apply.

    python lut_wide.py --keep <old work>/inventory.json --work <new work> --products <new L1C zips> [options]
"""
import json
import os
import sys
from pathlib import Path

def main():
    argv = sys.argv[1:]
    if "--keep" not in argv:
        raise SystemExit("--keep <old inventory.json> is needed")
    i = argv.index("--keep")
    keep = Path(argv[i + 1])
    del argv[i:i + 2]
    sys.argv = [sys.argv[0]] + argv
    sys.path.insert(0, os.environ.get("LUT_TOOLS", "/repo/tools"))     # the repository's tools/
    import build_lut_v4 as bv           # noqa: E402

    inventory_of_new = bv.inventory_stage

    def inventory_stage(a, work):
        new = inventory_of_new(a, work)
        old = json.loads(keep.read_text())
        new_keys = {(p["sat"], p["sensing"]) for p in new}
        kept = [p for p in old if (p["sat"], p["sensing"]) not in new_keys]
        prods = sorted(kept + new, key=lambda p: p["sensing"])
        for k, p in enumerate(prods):
            p["label"] = f"#{k} {p['sat']} {p['sensing'][:8]}"
        (work / "inventory.json").write_text(json.dumps(prods, indent=1))
        bv.log(f"kept from {keep}: {len(kept)} products; new from {a.products}: {len(new)}; {len(prods)} in all")
        return prods

    bv.inventory_stage = inventory_stage
    bv.main()


if __name__ == "__main__":
    main()
