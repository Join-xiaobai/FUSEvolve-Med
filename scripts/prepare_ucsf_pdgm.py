"""Preprocess UCSF-PDGM 100-patient pilot into 2.0 mm isotropic brain-cropped .npz + clinical tabular features.

Outputs:
- <out-dir>/preprocessed/<pid>.npz with keys:
    t1, t1c, t2, flair (float32, brain z-scored),
    mask (uint8, remapped 0=bg, 1=NCR/NET, 2=ED, 3=ET),
    clin_preop (float32, 4 dims: age_norm, sex_m, sex_f, biopsy_prior),
    clin_full (float32, 8 dims: preop + who_grade, idh_mut, mgmt_pos, codeletion_1p19q),
    meta_t1/t1c/t2/flair (float32, 8 dims modality + volume stats)
- <out-dir>/splits/splits_5seed.json with patient-level 60/20/20 splits for seeds 42, 123, 2026, 777, 999
  plus BraTS21 cohort overlap audit.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import time
from typing import Any, Dict, List, Tuple

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage


def norm_pid_num(pid_str: str) -> int:
    return int(str(pid_str).strip().split("-")[-1])


def zscore_brain(vol: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(vol, dtype=np.float32)
    vals = vol[brain_mask]
    if vals.size < 10:
        return out
    lo, hi = np.percentile(vals, [0.5, 99.5])
    clipped = np.clip(vol, lo, hi)
    cvals = clipped[brain_mask]
    mean = float(cvals.mean())
    std = float(cvals.std())
    if std < 1e-6:
        std = 1.0
    out[brain_mask] = (clipped[brain_mask] - mean) / std
    return out


def encode_clinical(row: pd.Series | None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if row is None:
        return np.zeros(4, dtype=np.float32), np.zeros(8, dtype=np.float32), {"matched": False}
    age = float(row.get("Age at MRI", np.nan))
    age_norm = 0.0 if np.isnan(age) else float(np.clip((age - 55.0) / 15.0, -3.0, 3.0))
    sex = str(row.get("Sex", "")).strip().upper()
    sex_m = 1.0 if sex == "M" else 0.0
    sex_f = 1.0 if sex == "F" else 0.0
    biopsy = 1.0 if str(row.get("Biopsy prior to imaging", "")).strip().lower() == "yes" else 0.0

    grade = float(row.get("WHO CNS Grade", np.nan))
    grade_norm = 0.0 if np.isnan(grade) else float(np.clip((grade - 2.0) / 2.0, 0.0, 1.0))
    idh_s = str(row.get("IDH", "")).strip().lower()
    idh_mut = 1.0 if ("mut" in idh_s) else (0.0 if "wild" in idh_s else 0.5)
    mgmt_s = str(row.get("MGMT status", "")).strip().lower()
    mgmt_pos = 1.0 if mgmt_s == "positive" else (0.0 if mgmt_s == "negative" else 0.5)
    p19_s = str(row.get("1p/19q", "")).strip().lower()
    p19_codel = 1.0 if ("co-del" in p19_s or "codel" in p19_s) else (0.0 if "intact" in p19_s else 0.5)

    preop = np.array([age_norm, sex_m, sex_f, biopsy], dtype=np.float32)
    full = np.array([age_norm, sex_m, sex_f, biopsy, grade_norm, idh_mut, mgmt_pos, p19_codel], dtype=np.float32)
    brats_id = row.get("BraTS21 ID", None)
    brats_seg = row.get("BraTS21 Segmentation Cohort", None)
    info = {
        "matched": True,
        "who_grade": None if np.isnan(grade) else int(grade),
        "idh": idh_s,
        "brats21_id": None if pd.isna(brats_id) else str(brats_id),
        "brats21_seg_cohort": None if pd.isna(brats_seg) else str(brats_seg),
    }
    return preop, full, info


def process_one(task: Tuple[pathlib.Path, pathlib.Path, Dict[str, Any] | None, float]) -> Dict[str, Any]:
    case_dir, out_dir, row_dict, target_spacing = task
    pid = case_dir.name
    mods = ["T1", "T1c", "T2", "FLAIR"]
    raws: Dict[str, np.ndarray] = {}
    zooms = None
    for m in mods:
        img = nib.load(str(case_dir / f"{pid}_{m}.nii.gz"))
        if zooms is None:
            zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        raws[m] = np.asarray(img.get_fdata(), dtype=np.float32)

    seg_img = nib.load(str(case_dir / f"{pid}_tumor_segmentation.nii.gz"))
    seg_raw = np.asarray(seg_img.get_fdata(), dtype=np.int16)
    seg_raw = np.where(seg_raw == 4, 3, seg_raw).astype(np.uint8)

    # Tight brain bounding box with 6mm margin before resampling to 2.0 mm iso
    brain = (raws["FLAIR"] > 0) | (raws["T1c"] > 0) | (raws["T1"] > 0) | (raws["T2"] > 0)
    coords = np.argwhere(brain)
    if coords.size > 0:
        mins = np.maximum(coords.min(axis=0) - 6, 0)
        maxs = np.minimum(coords.max(axis=0) + 7, np.array(seg_raw.shape))
        sl = tuple(slice(int(mins[k]), int(maxs[k])) for k in range(3))
    else:
        sl = (slice(None), slice(None), slice(None))

    scale = tuple(float(zooms[k]) / target_spacing for k in range(3))
    seg_crop = seg_raw[sl]
    seg_iso = ndimage.zoom(seg_crop, zoom=scale, order=0).astype(np.uint8)
    brain_iso = ndimage.zoom(brain[sl].astype(np.uint8), zoom=scale, order=0) > 0

    proc: Dict[str, np.ndarray] = {}
    metas: Dict[str, np.ndarray] = {}
    for idx, m in enumerate(mods):
        vol_iso = ndimage.zoom(raws[m][sl], zoom=scale, order=1).astype(np.float32)
        vol_z = zscore_brain(vol_iso, brain_iso)
        proc[m.lower()] = vol_z
        onehot = [1.0 if idx == k else 0.0 for k in range(4)]
        metas[f"meta_{m.lower()}"] = np.array(
            onehot + [target_spacing / 4.0, float(brain_iso.mean()), float(vol_z[brain_iso].std()) if brain_iso.any() else 0.0, 1.0],
            dtype=np.float32,
        )

    row_s = pd.Series(row_dict) if row_dict is not None else None
    clin_preop, clin_full, clin_info = encode_clinical(row_s)

    out_path = out_dir / f"{pid}.npz"
    np.savez_compressed(
        out_path,
        t1=proc["t1"],
        t1c=proc["t1c"],
        t2=proc["t2"],
        flair=proc["flair"],
        mask=seg_iso,
        clin_preop=clin_preop,
        clin_full=clin_full,
        meta_t1=metas["meta_t1"],
        meta_t1c=metas["meta_t1c"],
        meta_t2=metas["meta_t2"],
        meta_flair=metas["meta_flair"],
    )
    return {
        "case_id": pid,
        "shape": list(seg_iso.shape),
        "wt_voxels": int((seg_iso > 0).sum()),
        "tc_voxels": int(((seg_iso == 1) | (seg_iso == 3)).sum()),
        "et_voxels": int((seg_iso == 3).sum()),
        **clin_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--spacing", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    t0 = time.time()
    raw_dir = pathlib.Path(args.raw_dir)
    out_dir = pathlib.Path(args.out_dir)
    prep_dir = out_dir / "preprocessed"
    splits_dir = out_dir / "splits"
    prep_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_dir / "UCSF-PDGM-metadata_v5.csv")
    row_by_num: Dict[int, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        try:
            row_by_num[norm_pid_num(row["ID"])] = row.to_dict()
        except Exception:
            continue

    case_dirs = sorted([p for p in raw_dir.iterdir() if p.is_dir() and p.name.startswith("UCSF-PDGM-")])
    tasks = [(cd, prep_dir, row_by_num.get(norm_pid_num(cd.name)), args.spacing) for cd in case_dirs]

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(process_one, tasks):
            records.append(rec)

    records.sort(key=lambda r: r["case_id"])
    case_ids = [r["case_id"] for r in records]
    matched = sum(1 for r in records if r["matched"])
    brats_overlap = sum(1 for r in records if r.get("brats21_id") is not None)
    grades: Dict[str, int] = {}
    for r in records:
        g = str(r.get("who_grade"))
        grades[g] = grades.get(g, 0) + 1

    # 5-seed patient-level splits (60% train, 20% gate_val, 20% test)
    seeds = [42, 123, 2026, 777, 999]
    seed_splits: Dict[str, Dict[str, List[str]]] = {}
    n_total = len(case_ids)
    n_train = int(round(n_total * 0.60))
    n_val = int(round(n_total * 0.20))
    for s in seeds:
        rng = np.random.default_rng(s)
        perm = rng.permutation(case_ids).tolist()
        seed_splits[str(s)] = {
            "train": sorted(perm[:n_train]),
            "gate_val": sorted(perm[n_train : n_train + n_val]),
            "test": sorted(perm[n_train + n_val :]),
        }

    # Also build a strict BraTS21-non-overlapping OOD test split (for zero-overlap MedSegX/foundation audit)
    non_brats = [r["case_id"] for r in records if r.get("brats21_id") is None]
    in_brats = [r["case_id"] for r in records if r.get("brats21_id") is not None]

    manifest = {
        "dataset": "UCSF-PDGM-Pilot-100",
        "spacing_mm": args.spacing,
        "num_cases": n_total,
        "clinical_matched": matched,
        "brats21_overlap_count": brats_overlap,
        "brats21_non_overlap_count": len(non_brats),
        "who_grade_dist": grades,
        "random_seeds": seed_splits,
        "non_brats21_case_ids": sorted(non_brats),
        "brats21_case_ids": sorted(in_brats),
        "cases": records,
    }
    (splits_dir / "splits_5seed.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    elapsed = round(time.time() - t0, 1)
    print(
        f"[DONE] Preprocessed {n_total} UCSF-PDGM cases in {elapsed}s | matched_csv={matched}/{n_total} "
        f"| brats21_overlap={brats_overlap} non_overlap={len(non_brats)} | grades={grades}",
        flush=True,
    )


if __name__ == "__main__":
    main()
