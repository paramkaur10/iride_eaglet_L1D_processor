#!/usr/bin/env python3
"""
Backs up release 01.04 to the private Hugging Face dataset, under releases/01.04/:
  delivery/         the whole delivery package (dist/delivery_01.04/)
  model/            the colour residual model package (models/colour_residual_eaglet2_fp32/)
  training/         the scripts that trained and scored it (dist/sim2real_residual_*.py, dist/run_0104.sh)
The token is asked for, hidden, and kept in memory only. The upload stops unless the dataset is private.
Run from the repository folder:   python3 dist/hf_backup_0104.py
"""
import getpass
import sys
from pathlib import Path

from huggingface_hub import HfApi

REPO = "paramkaur10/iride-eaglet-a02"
BASE = "releases/01.04"

delivery = Path("dist/delivery_01.04")
model = Path("models/colour_residual_eaglet2_fp32")
training = sorted(Path("dist").glob("sim2real_residual_*.py")) + [Path("dist/run_0104.sh")]
for p in (delivery / "SHA256SUMS", model / "SHA256SUMS"):
    if not p.is_file():
        sys.exit(f"STOP: {p} missing (run dist/make_delivery_0104.sh first)")

api = HfApi(token=getpass.getpass("Hugging Face token (hidden): "))
info = api.repo_info(REPO, repo_type="dataset")
if not info.private:
    sys.exit(f"STOP: {REPO} is not private; nothing uploaded")
print(f"{REPO} is private: uploading to {BASE}/")

api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(delivery), path_in_repo=f"{BASE}/delivery",
                  commit_message="Release 01.04: delivery package")
api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=str(model), path_in_repo=f"{BASE}/model",
                  commit_message="Release 01.04: colour residual model package")
for p in training:
    if p.is_file():
        api.upload_file(repo_id=REPO, repo_type="dataset", path_or_fileobj=str(p),
                        path_in_repo=f"{BASE}/training/{p.name}", commit_message=f"Release 01.04: {p.name}")

files = [f for f in api.list_repo_files(REPO, repo_type="dataset") if f.startswith(BASE + "/")]
print(f"{len(files)} files under {BASE}/ in {REPO}:")
for f in sorted(files):
    print("  " + f)
