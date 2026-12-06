"""High-speed remote pilot downloader for UCSF-PDGM (4 MRI modalities + tumor seg + clinical metadata).

Downloads a stratified/deterministic subset (default 100 patients) + clinical metadata CSV
from Hugging Face (MedOtter/UCSF-PDGM, mirror configurable via HF_ENDPOINT) using aria2c,
and verifies every .nii.gz header integrity via nibabel.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Dict, List

import nibabel as nib
import requests

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_API_URL = f"{HF_ENDPOINT}/api/datasets/MedOtter/UCSF-PDGM"
HF_RESOLVE_BASE = f"{HF_ENDPOINT}/datasets/MedOtter/UCSF-PDGM/resolve/main"
REQUIRED_SUFFIXES = (
    "_T1.nii.gz",
    "_T1c.nii.gz",
    "_T2.nii.gz",
    "_FLAIR.nii.gz",
    "_tumor_segmentation.nii.gz",
)


def fetch_repo_manifest() -> List[str]:
    resp = requests.get(HF_API_URL, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return [s["rfilename"] for s in data.get("siblings", []) if "rfilename" in s]


def build_aria2_input(files: List[str], out_dir: pathlib.Path, input_txt: pathlib.Path) -> None:
    lines: List[str] = []
    for rel in files:
        dest = out_dir / rel
        aria_ctrl = pathlib.Path(str(dest) + ".aria2")
        if dest.exists() and dest.stat().st_size > 1024 and not aria_ctrl.exists():
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = f"{HF_RESOLVE_BASE}/{rel}"
        lines.append(url)
        lines.append(f"  dir={dest.parent}")
        lines.append(f"  out={dest.name}")
    input_txt.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--num-patients", type=int, default=100)
    parser.add_argument("--concurrent-downloads", type=int, default=4)
    parser.add_argument("--conns-per-file", type=int, default=8)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"[INFO] Querying {HF_API_URL} ...", flush=True)
    all_files = fetch_repo_manifest()
    meta_files = [f for f in all_files if f.endswith(".csv") or f == "README.md"]

    patient_map: Dict[str, List[str]] = {}
    for f in all_files:
        if "/" in f and f.endswith(".nii.gz"):
            pid = f.split("/")[0]
            patient_map.setdefault(pid, []).append(f)

    complete_pids = sorted(
        pid
        for pid, flist in patient_map.items()
        if all(any(fn.endswith(suf) for fn in flist) for suf in REQUIRED_SUFFIXES)
    )
    selected_pids = complete_pids[: args.num_patients]
    selected_files = list(meta_files)
    for pid in selected_pids:
        for suf in REQUIRED_SUFFIXES:
            matched = [fn for fn in patient_map[pid] if fn.endswith(suf)]
            if matched:
                selected_files.append(matched[0])

    print(
        f"[INFO] Found {len(complete_pids)} complete patients; selecting {len(selected_pids)} "
        f"({len(selected_files)} total files incl. {len(meta_files)} metadata files).",
        flush=True,
    )

    input_txt = out_dir / "_aria2_ucsf_pdgm_urls.txt"
    build_aria2_input(selected_files, out_dir, input_txt)

    if input_txt.stat().st_size > 0:
        cmd = [
            "aria2c",
            "-c",
            "-i",
            str(input_txt),
            "-j",
            str(args.concurrent_downloads),
            "-x",
            str(args.conns_per_file),
            "-s",
            str(args.conns_per_file),
            "--max-tries=5",
            "--retry-wait=3",
            "--summary-interval=15",
            "--console-log-level=notice",
        ]
        print(f"[RUN] {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    else:
        print("[INFO] All selected files already downloaded.", flush=True)

    # Verify NIfTI header integrity
    ok_patients = 0
    bad_files: List[str] = []
    for pid in selected_pids:
        all_ok = True
        for suf in REQUIRED_SUFFIXES:
            fp = out_dir / pid / f"{pid}{suf}"
            if not fp.exists() or fp.stat().st_size < 1024:
                bad_files.append(str(fp))
                all_ok = False
                continue
            try:
                img = nib.load(str(fp))
                _ = img.shape
            except Exception as exc:
                bad_files.append(f"{fp} ({exc})")
                all_ok = False
        if all_ok:
            ok_patients += 1

    audit = {
        "source": HF_API_URL,
        "requested_patients": args.num_patients,
        "verified_patients": ok_patients,
        "selected_pids": selected_pids,
        "metadata_files": meta_files,
        "bad_files": bad_files,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    audit_path = out_dir / "download_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(
        f"[DONE] Verified {ok_patients}/{len(selected_pids)} UCSF-PDGM patients in {audit['elapsed_sec']}s "
        f"| bad={len(bad_files)} | audit -> {audit_path}",
        flush=True,
    )
    if bad_files:
        sys.exit(1)


if __name__ == "__main__":
    main()
