"""Zero-GPU downloader & integrity auditor for 100% FULL official 2D US datasets and MedSegX weights.

Downloads & verifies:
1. BUS-BRA (100% FULL OFFICIAL, Zenodo 8231412 BUSBRA.zip, 133,917,740 bytes, MD5 verified):
   all 1,875 breast ultrasound images + 1,875 segmentation masks + clinical metadata CSV.
2. BUS-UCLM (100% FULL OFFICIAL, MedOtter/BUS-UCLM parquet, 334,879,488 bytes, SHA-256 verified):
   all 683 breast ultrasound scans with image + segmentation mask + metadata columns.
3. Official SAM ViT-B checkpoint (sam_vit_b_01ec64.pth) -> playground/SAM/
4. Official MedSegX ViT-B checkpoint (medsegx_vit_b.pth, Google Drive) -> playground/MedSegX/

Never uses GPU (strictly CPU-only integrity verification).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")

BUSBRA_ZENODO_URL = "https://zenodo.org/api/records/8231412/files/BUSBRA.zip/content"
BUSBRA_EXPECTED_SIZE = 133917740
BUSBRA_EXPECTED_MD5 = "1f8b2be6476d58fc97bfb5e5a1ea9bab"

BUS_UCLM_PARQUET_URL = f"{HF_ENDPOINT}/datasets/MedOtter/BUS-UCLM/resolve/main/data/train-00000-of-00001.parquet"
BUS_UCLM_EXPECTED_SIZE = 334879488
BUS_UCLM_EXPECTED_SHA256 = "78858b79a0e662bbc98d14dae7a1bceaaa6046e702ecd7c70812d09a23263b09"

SAM_URLS = [
    "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
    f"{HF_ENDPOINT}/Buqi7/sam_vit_b_01ec64/resolve/main/sam_vit_b_01ec64.pth",
]
SAM_EXPECTED_MIN_BYTES = 350_000_000

MEDSEGX_GDRIVE_ID = "1_lTLYQ1p0Et8GGgUNJWzONVSc6RwbRGe"
MEDSEGX_EXPECTED_MIN_BYTES = 15_000_000


def hash_file(path: pathlib.Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def turbo_proxy_env() -> Dict[str, str]:
    env = dict(os.environ)
    turbo = pathlib.Path("/etc/network_turbo")
    if turbo.exists():
        text = turbo.read_text(encoding="utf-8", errors="ignore")
        for line in text.splitlines():
            for seg in line.split("&&"):
                seg = seg.strip()
                if seg.startswith("export ") and "=" in seg:
                    kv = seg[len("export ") :].strip()
                    k, v = kv.split("=", 1)
                    env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def aria2_download(url: str, dest: pathlib.Path, env: Dict[str, str], conns: int = 16) -> None:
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
        "--max-tries=8",
        "--retry-wait=3",
        "--summary-interval=10",
        "--console-log-level=notice",
        "-d",
        str(dest.parent),
        "-o",
        dest.name,
        url,
    ]
    print(f"[ARIA2] {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, env=env)


def download_and_audit_bus_bra(us_root: pathlib.Path) -> Dict[str, Any]:
    # Clean up earlier mask-less HuggingFace classification-only copy if present
    legacy_dir = us_root / "bus_bra"
    if legacy_dir.exists() and (legacy_dir / "data" / "train-00000-of-00001.parquet").exists():
        print(f"[BUS-BRA] Removing mask-less HF copy at {legacy_dir}", flush=True)
        shutil.rmtree(legacy_dir)

    out_dir = us_root / "bus_bra_official"
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "BUSBRA.zip"
    aria_ctrl = pathlib.Path(str(zip_path) + ".aria2")

    need = True
    if zip_path.exists() and not aria_ctrl.exists() and zip_path.stat().st_size == BUSBRA_EXPECTED_SIZE:
        if hash_file(zip_path, "md5") == BUSBRA_EXPECTED_MD5:
            need = False
            print(f"[BUS-BRA] Existing BUSBRA.zip MD5 verified.", flush=True)

    if need:
        last_err: Optional[str] = None
        for label, env in [("zenodo-direct", no_proxy_env()), ("zenodo-turbo", turbo_proxy_env())]:
            try:
                print(f"[BUS-BRA] Downloading Zenodo 8231412 via {label}...", flush=True)
                aria2_download(BUSBRA_ZENODO_URL, zip_path, env=env, conns=16)
                got_md5 = hash_file(zip_path, "md5")
                if got_md5 == BUSBRA_EXPECTED_MD5 and zip_path.stat().st_size == BUSBRA_EXPECTED_SIZE:
                    print(f"[BUS-BRA] MD5 verified ({got_md5})", flush=True)
                    break
                last_err = f"{label}: md5={got_md5} size={zip_path.stat().st_size}"
            except Exception as exc:
                last_err = f"{label}: {exc}"
                print(f"[BUS-BRA] Attempt {label} failed: {exc}", flush=True)
        else:
            return {"ok": False, "error": last_err or "download failed"}

    # Extract and verify contents
    extract_dir = out_dir / "extracted"
    if not extract_dir.exists() or not any(extract_dir.rglob("*.png")):
        extract_dir.mkdir(parents=True, exist_ok=True)
        print(f"[BUS-BRA] Extracting {zip_path} -> {extract_dir}", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    png_files = list(extract_dir.rglob("*.png"))
    img_files = [p for p in png_files if p.parent.name.lower() == "images" or p.name.startswith("bus_")]
    mask_files = [p for p in png_files if p.parent.name.lower() == "masks" or p.name.startswith("mask_")]
    csv_files = [str(p.relative_to(extract_dir)) for p in extract_dir.rglob("*.csv")]

    res = {
        "ok": len(img_files) >= 1875 and len(mask_files) >= 1875,
        "source": BUSBRA_ZENODO_URL,
        "zip_path": str(zip_path),
        "zip_size": zip_path.stat().st_size,
        "md5": hash_file(zip_path, "md5"),
        "md5_match": hash_file(zip_path, "md5") == BUSBRA_EXPECTED_MD5,
        "extract_dir": str(extract_dir),
        "total_pngs": len(png_files),
        "num_images": len(img_files),
        "num_masks": len(mask_files),
        "csv_files": csv_files,
    }
    print(f"[BUS-BRA] Audit: {res}", flush=True)
    return res


def download_and_audit_bus_uclm(us_root: pathlib.Path) -> Dict[str, Any]:
    dest = us_root / "bus_uclm" / "data" / "train-00000-of-00001.parquet"
    aria_ctrl = pathlib.Path(str(dest) + ".aria2")
    need = True
    if dest.exists() and not aria_ctrl.exists() and dest.stat().st_size == BUS_UCLM_EXPECTED_SIZE:
        if hash_file(dest, "sha256") == BUS_UCLM_EXPECTED_SHA256:
            need = False
            print(f"[BUS-UCLM] Existing full parquet SHA-256 verified.", flush=True)

    if need:
        aria2_download(BUS_UCLM_PARQUET_URL, dest, env=no_proxy_env(), conns=16)

    got_sha = hash_file(dest, "sha256")
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(dest))
    cols = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
    # Read lightweight metadata columns (skip binary image/mask payloads)
    meta_cols = [c for c in ("image_id", "patient_id", "class_label") if c in cols]
    tbl = pf.read(columns=meta_cols)
    num_patients = len(set(tbl["patient_id"].to_pylist())) if "patient_id" in meta_cols else None
    class_counts: Dict[str, int] = {}
    if "class_label" in meta_cols:
        for lbl in tbl["class_label"].to_pylist():
            class_counts[str(lbl)] = class_counts.get(str(lbl), 0) + 1

    res = {
        "ok": got_sha == BUS_UCLM_EXPECTED_SHA256 and pf.metadata.num_rows == 683 and "mask" in cols,
        "source": BUS_UCLM_PARQUET_URL,
        "path": str(dest),
        "size": dest.stat().st_size,
        "sha256": got_sha,
        "sha256_match": got_sha == BUS_UCLM_EXPECTED_SHA256,
        "num_rows": pf.metadata.num_rows,
        "num_patients": num_patients,
        "columns": cols,
        "class_counts": class_counts,
    }
    print(f"[BUS-UCLM] Audit: {res}", flush=True)
    return res


def verify_torch_checkpoint(path: pathlib.Path, min_bytes: int) -> Dict[str, Any]:
    import torch

    if not path.exists():
        return {"ok": False, "error": "missing"}
    size = path.stat().st_size
    if size < min_bytes:
        head = path.read_bytes()[:200]
        return {"ok": False, "size": size, "error": f"too small (<{min_bytes}), head={head!r}"}
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    info: Dict[str, Any] = {"ok": True, "size": size, "type": type(ckpt).__name__}
    if isinstance(ckpt, dict):
        keys = list(ckpt.keys())
        info["num_top_keys"] = len(keys)
        info["sample_keys"] = keys[:8]
        for cand in ("model", "state_dict", "model_state_dict"):
            if cand in ckpt and isinstance(ckpt[cand], dict):
                info["nested_state_dict_key"] = cand
                info["num_tensors"] = len(ckpt[cand])
                break
        else:
            info["num_tensors"] = sum(1 for v in ckpt.values() if hasattr(v, "shape"))
    return info


def download_sam_vit_b(dest: pathlib.Path) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    aria_ctrl = pathlib.Path(str(dest) + ".aria2")
    if dest.exists() and not aria_ctrl.exists() and dest.stat().st_size >= SAM_EXPECTED_MIN_BYTES:
        res = verify_torch_checkpoint(dest, SAM_EXPECTED_MIN_BYTES)
        if res.get("ok"):
            print(f"[SAM] Verified existing checkpoint: {res}", flush=True)
            return res

    attempts = [
        ("hf-endpoint", SAM_URLS[1], no_proxy_env()),
        ("meta-turbo", SAM_URLS[0], turbo_proxy_env()),
        ("meta-direct", SAM_URLS[0], no_proxy_env()),
    ]
    last_err: Optional[str] = None
    for label, url, env in attempts:
        try:
            print(f"[SAM] Trying {label}: {url}", flush=True)
            aria2_download(url, dest, env=env, conns=16)
            res = verify_torch_checkpoint(dest, SAM_EXPECTED_MIN_BYTES)
            if res.get("ok"):
                res["source"] = label
                res["sha256"] = hash_file(dest, "sha256")
                print(f"[SAM] Verified ({label}): {res}", flush=True)
                return res
            last_err = f"{label}: invalid checkpoint {res}"
            dest.unlink(missing_ok=True)
        except Exception as exc:
            last_err = f"{label}: {exc}"
            print(f"[SAM] Attempt {label} failed: {exc}", flush=True)
    return {"ok": False, "error": last_err or "all attempts failed"}


def download_medsegx_vit_b(dest: pathlib.Path) -> Dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size >= MEDSEGX_EXPECTED_MIN_BYTES:
        res = verify_torch_checkpoint(dest, MEDSEGX_EXPECTED_MIN_BYTES)
        if res.get("ok"):
            print(f"[MedSegX] Verified existing checkpoint: {res}", flush=True)
            return res

    attempts = [
        ("gdrive-turbo", turbo_proxy_env()),
        ("gdrive-direct", no_proxy_env()),
    ]
    last_err: Optional[str] = None
    for label, env in attempts:
        try:
            cmd = [sys.executable, "-m", "gdown", "--continue", MEDSEGX_GDRIVE_ID, "-O", str(dest)]
            print(f"[MedSegX] Trying {label}: {' '.join(cmd)}", flush=True)
            subprocess.run(cmd, check=True, env=env)
            res = verify_torch_checkpoint(dest, MEDSEGX_EXPECTED_MIN_BYTES)
            if res.get("ok"):
                res["source"] = label
                res["sha256"] = hash_file(dest, "sha256")
                print(f"[MedSegX] Verified ({label}): {res}", flush=True)
                return res
            last_err = f"{label}: invalid checkpoint {res}"
            dest.unlink(missing_ok=True)
        except Exception as exc:
            last_err = f"{label}: {exc}"
            print(f"[MedSegX] Attempt {label} failed: {exc}", flush=True)
    return {"ok": False, "error": last_err or "all attempts failed"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=str, required=True)
    args = parser.parse_args()

    root = pathlib.Path(args.project_root)
    us_root = root / "data" / "us_2d"
    us_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    playground = root / "external_baselines" / "medsegx_nbe2026" / "playground"
    print(
        "=== Parallel Zero-GPU Download: [1] BUS-BRA (Zenodo 16-split) | "
        "[2] BUS-UCLM audit | [3] SAM (hf-endpoint 16-split) | [4] MedSegX (gdrive) ===",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        fut_bra = pool.submit(download_and_audit_bus_bra, us_root)
        fut_uclm = pool.submit(download_and_audit_bus_uclm, us_root)
        fut_sam = pool.submit(download_sam_vit_b, playground / "SAM" / "sam_vit_b_01ec64.pth")
        fut_medsegx = pool.submit(download_medsegx_vit_b, playground / "MedSegX" / "medsegx_vit_b.pth")
        bus_bra_res = fut_bra.result()
        bus_uclm_res = fut_uclm.result()
        sam_res = fut_sam.result()
        medsegx_res = fut_medsegx.result()

    us_audit = {
        "bus_bra_official": bus_bra_res,
        "bus_uclm_official": bus_uclm_res,
        "all_ok": bool(bus_bra_res.get("ok") and bus_uclm_res.get("ok")),
    }
    us_audit_path = root / "data" / "us_2d_download_audit.json"
    us_audit_path.write_text(json.dumps(us_audit, indent=2), encoding="utf-8")

    weights_audit = {
        "sam_vit_b_01ec64": sam_res,
        "medsegx_vit_b": medsegx_res,
        "all_ok": bool(sam_res.get("ok") and medsegx_res.get("ok")),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    weights_audit_path = playground / "weights_audit.json"
    weights_audit_path.write_text(json.dumps(weights_audit, indent=2), encoding="utf-8")
    print(
        f"[DONE] BUS-BRA ok={bus_bra_res.get('ok')} | BUS-UCLM ok={bus_uclm_res.get('ok')} | "
        f"SAM ok={sam_res.get('ok')} | MedSegX ok={medsegx_res.get('ok')} | "
        f"elapsed={weights_audit['elapsed_sec']}s",
        flush=True,
    )
    if not (us_audit["all_ok"] and weights_audit["all_ok"]):
        sys.exit(1)


if __name__ == "__main__":
    main()
