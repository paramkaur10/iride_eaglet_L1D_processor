#!/usr/bin/env python3
"""
ftp_probe.py: why do FTP downloads fail? Asks for the first kilobyte of a few files with curl's verbose output
and shows the FTP server's answers (the password line is never shown).

    python3 dist/ftp_probe.py <file name> [<file name> ...]
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftp_a02 import CURL, URL, config      # noqa: E402

names = sys.argv[1:]
if not names:
    sys.exit(__doc__)
cfg = config()
for n in names:
    print(f"\n==== {n}")
    r = subprocess.run(CURL + ["-v", "-s", "-r", "0-1023", "-o", "/dev/null", "--max-time", "60", URL + n],
                       input=cfg, capture_output=True)
    lines = [l for l in r.stderr.decode(errors="replace").splitlines()
             if (l.startswith("<") or l.startswith("> ") or "curl:" in l or "*" in l[:2])
             and not l.startswith("> PASS") and "TLS" not in l and "SSL" not in l and "certificate" not in l]
    print("\n".join(lines[-25:]))
    print(f"curl exit code {r.returncode}")
