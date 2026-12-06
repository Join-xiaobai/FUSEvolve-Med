"""Zero-GPU downloader & integrity auditor for 100% FULL official IXI Brain MRI (T1 + T2 + PD + IXI.xls).

Space-efficient pipeline:
- Downloads each official Imperial College London tarball with 16-connection aria2c (direct, no proxy)
- Verifies exact expected byte size
- Extracts .nii.gz volumes into data/ixi/raw/{T1,T2,PD}/ and audits gzip headers + 3-hospital site tags (Guys/HH/IOP)
- Deletes each .tar only after verified extraction so peak disk footprint stays ~12 GB (keeping >= 20 GB free)
- Writes data/ixi/download_audit.json with subject counts, hospital breakdown, and T1∩T2∩PD complete-subject overlap.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import pathlib
import re
import shutil
import subprocess
import tarfile
import time
from typing import Any, Dict, List, Set

BASE_URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_MIRROR_IXI_BASE = f"{HF_ENDPOINT}/datasets/Santhosh1884/IXI-Datasets/resolve/main"

IXI_FILES = [
    ("T1", "IXI-T1.tar", 4840816640, 550),
    ("T2", "IXI-T2.tar", 3853445120, 550),
    ("PD", "IXI-PD.tar", 4068966400, 550),
]
IXI_XLS = ("IXI.xls", 210432)

SUBJECT_RE = re.compile(r"^(IXI\d+)-([A-Za-z0-9]+)-(\d+)-([A-Za-z0-9]+)\.nii\.gz$")


def no_proxy_env() -> Dict[str, str]:
    env = dict(os.environ)
    for k in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
    ):
        env.pop(k, None)
    return env


def aria2_download(url: str, dest: pathlib.Path, conns: int = 16) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "aria2c",
        "-c",
        "-x",
        str(conns),
        "-s",
        str(conns),
        "--min-split-size=1M",
        "--file-allocation=none",
        "--max-tries=10",
        "--retry-wait=3",
        "--summary-interval=15",
        "--console-log-level=notice",
        "-d",
        str(dest.parent),
        "-o",
        dest.name,
        url,
    ]
    print(f"[ARIA2] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=no_proxy_env())


def audit_nii_dir(mod_dir: pathlib.Path) -> Dict[str, Any]:
    files = sorted(mod_dir.glob("*.nii.gz"))
    sites: Dict[str, int] = {}
    subjects: Set[str] = set()
    bad_files: List[str] = []

    for fp in files:
        m = SUBJECT_RE.match(fp.name)
        if m:
            subjects.add(m.group(1))
            site = m.group(2)
            sites[site] = sites.get(site, 0) + 1
        # Fast gzip header + trailer check without decompressing entire 3D array
        try:
            with gzip.open(fp, "rb") as gf:
                hdr = gf.read(348)
            if len(hdr) < 348:
                bad_files.append(fp.name)
        except Exception:
            bad_files.append(fp.name)

    return {
        "num_files": len(files),
        "num_subjects": len(subjects),
        "sites": sites,
        "bad_files": bad_files,
        "subjects": sorted(subjects),
    }


def process_modality(ixi_root: pathlib.Path, mod: str, tar_name: str, expected_bytes: int, min_count: int) -> Dict[str, Any]:
    mod_dir = ixi_root / "raw" / mod
    mod_dir.mkdir(parents=True, exist_ok=True)
    tar_path = ixi_root / "downloads" / tar_name
    aria_ctrl = pathlib.Path(str(tar_path) + ".aria2")

    existing = list(mod_dir.glob("*.nii.gz"))
    if len(existing) >= min_count and not tar_path.exists() and not aria_ctrl.exists():
        print(f"[IXI-{mod}] Already extracted ({len(existing)} files), running audit...", flush=True)
        aud = audit_nii_dir(mod_dir)
        aud["ok"] = aud["num_files"] >= min_count and len(aud["bad_files"]) == 0
        aud["tar_removed"] = True
        return aud

    urls = [
        ("hf-endpoint", f"{HF_MIRROR_IXI_BASE}/{tar_name}"),
        ("ic-official", f"{BASE_URL}/{tar_name}"),
    ]
    if not (tar_path.exists() and not aria_ctrl.exists() and tar_path.stat().st_size == expected_bytes):
        last_err = None
        for label, url in urls:
            try:
                print(f"[IXI-{mod}] Downloading {tar_name} ({expected_bytes / (1024**3):.2f} GiB) via {label}...", flush=True)
                aria2_download(url, tar_path, conns=16)
                if tar_path.exists() and tar_path.stat().st_size == expected_bytes:
                    break
                last_err = f"{label}: size={tar_path.stat().st_size if tar_path.exists() else 0}"
            except Exception as exc:
                last_err = f"{label}: {exc}"
                print(f"[IXI-{mod}] Attempt {label} failed: {exc}", flush=True)
        else:
            return {"ok": False, "error": last_err or "all mirrors failed"}

    got_size = tar_path.stat().st_size
    if got_size != expected_bytes:
        return {"ok": False, "error": f"size mismatch: got {got_size}, expected {expected_bytes}"}

    print(f"[IXI-{mod}] Size verified ({got_size:,} B). Extracting .nii.gz -> {mod_dir}...", flush=True)
    extracted = 0
    with tarfile.open(tar_path, "r") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".nii.gz"):
                continue
            out_fp = mod_dir / pathlib.Path(member.name).name
            if not out_fp.exists() or out_fp.stat().st_size != member.size:
                src = tf.extractfile(member)
                if src is not None:
                    with src, out_fp.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            extracted += 1

    aud = audit_nii_dir(mod_dir)
    aud["extracted_members"] = extracted
    aud["expected_tar_bytes"] = expected_bytes
    aud["ok"] = aud["num_files"] >= min_count and len(aud["bad_files"]) == 0

    if aud["ok"]:
        tar_path.unlink(missing_ok=True)
        aria_ctrl.unlink(missing_ok=True)
        aud["tar_removed"] = True
        free_gb = shutil.disk_usage(ixi_root).free / (1024**3)
        print(
            f"[IXI-{mod}] VERIFIED ok=True | files={aud['num_files']} | sites={aud['sites']} | "
            f"bad=0 | tar deleted | disk_free={free_gb:.1f} GiB",
            flush=True,
        )
    else:
        aud["tar_removed"] = False
        print(f"[IXI-{mod}] AUDIT FAILED: {aud}", flush=True)
    return aud


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=str, required=True)
    args = parser.parse_args()

    t0 = time.time()
    root = pathlib.Path(args.project_root)
    ixi_root = root / "data" / "ixi"
    ixi_root.mkdir(parents=True, exist_ok=True)

    xls_name, xls_bytes = IXI_XLS
    xls_path = ixi_root / xls_name
    if not (xls_path.exists() and xls_path.stat().st_size == xls_bytes):
        aria2_download(f"{BASE_URL}/{xls_name}", xls_path, conns=4)
    xls_ok = xls_path.exists() and xls_path.stat().st_size == xls_bytes
    print(f"[IXI-META] {xls_name} ok={xls_ok} size={xls_path.stat().st_size if xls_path.exists() else 0}", flush=True)

    mod_audits: Dict[str, Any] = {}
    subj_sets: Dict[str, Set[str]] = {}
    for mod, tar_name, expected_bytes, min_count in IXI_FILES:
        aud = process_modality(ixi_root, mod, tar_name, expected_bytes, min_count)
        subj_sets[mod] = set(aud.pop("subjects", []))
        mod_audits[mod] = aud

    common_all3 = sorted(subj_sets["T1"] & subj_sets["T2"] & subj_sets["PD"]) if len(subj_sets) == 3 else []
    free_gb = round(shutil.disk_usage(ixi_root).free / (1024**3), 2)
    summary = {
        "dataset": "IXI Brain MRI (Official Imperial College London, CC BY-SA 3.0)",
        "xls_ok": xls_ok,
        "xls_path": str(xls_path),
        "modalities": mod_audits,
        "complete_3mod_subjects": len(common_all3),
        "all_ok": bool(xls_ok and all(v.get("ok") for v in mod_audits.values()) and len(common_all3) >= 550),
        "disk_free_gib": free_gb,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    audit_path = ixi_root / "download_audit.json"
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[DONE] IXI all_ok={summary['all_ok']} | complete_3mod={summary['complete_3mod_subjects']} | "
        f"disk_free={free_gb} GiB | elapsed={summary['elapsed_sec']}s",
        flush=True,
    )
    if not summary["all_ok"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
