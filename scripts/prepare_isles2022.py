"""Preprocess ISLES 2022 (250 cases) on remote GPU server and generate patient-level splits.

Performs affine-exact SimpleITK resampling (FLAIR/ADC/mask -> DWI physical space -> 2.0 mm isotropic),
brain-foreground robust z-score normalization, BIDS JSON acquisition metadata extraction, and
deterministic 3-seed train/gate_val/test splits + cross-protocol OOD split.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
from typing import Any, Dict, List, Tuple

import numpy as np
import SimpleITK as sitk


def resample_to_reference(
    moving: sitk.Image,
    reference: sitk.Image,
    is_label: bool = False,
) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    resampler.SetTransform(sitk.Transform())
    return resampler.Execute(moving)


def resample_isotropic(
    image: sitk.Image,
    target_spacing: Tuple[float, float, float] = (2.0, 2.0, 2.0),
    is_label: bool = False,
) -> sitk.Image:
    orig_spacing = image.GetSpacing()
    orig_size = image.GetSize()
    new_size = [
        max(1, int(round(osz * osp / tsp)))
        for osz, osp, tsp in zip(orig_size, orig_spacing, target_spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    resampler.SetDefaultPixelValue(0)
    resampler.SetTransform(sitk.Transform())
    return resampler.Execute(image)


def robust_zscore(vol: np.ndarray, brain_mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(vol, dtype=np.float32)
    fg = vol[brain_mask]
    if fg.size < 16:
        return out
    lo, hi = np.percentile(fg, [0.5, 99.5])
    clipped = np.clip(vol, lo, hi)
    fg_clip = clipped[brain_mask]
    mean = float(fg_clip.mean())
    std = float(fg_clip.std())
    if std < 1e-6:
        std = 1.0
    out[brain_mask] = (clipped[brain_mask] - mean) / std
    return out


def parse_meta_vector(json_path: pathlib.Path, orig_spacing: Tuple[float, float, float]) -> np.ndarray:
    has_json = 0.0
    is_philips = 0.0
    is_siemens = 0.0
    field_strength = 0.0
    if json_path.exists():
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
            has_json = 1.0
            man = str(data.get("Manufacturer", "")).lower()
            if "philips" in man:
                is_philips = 1.0
            elif "siemens" in man:
                is_siemens = 1.0
            fs = data.get("MagneticFieldStrength", 0.0)
            field_strength = float(fs) / 3.0 if fs else 0.0
        except Exception:
            pass
    sx, sy, sz = [float(v) for v in orig_spacing[:3]]
    anisotropy = max(sx, sy, sz) / max(min(sx, sy, sz), 1e-3)
    return np.array(
        [
            sx / 5.0,
            sy / 5.0,
            sz / 5.0,
            min(anisotropy, 10.0) / 10.0,
            has_json,
            is_philips,
            is_siemens,
            field_strength,
        ],
        dtype=np.float32,
    )


def process_case(args_tuple: Tuple[str, str, str, float]) -> Dict[str, Any]:
    case_id, raw_root_str, out_dir_str, iso_mm = args_tuple
    raw_root = pathlib.Path(raw_root_str)
    out_dir = pathlib.Path(out_dir_str)

    dwi_path = raw_root / case_id / "ses-0001" / "dwi" / f"{case_id}_ses-0001_dwi.nii.gz"
    adc_path = raw_root / case_id / "ses-0001" / "dwi" / f"{case_id}_ses-0001_adc.nii.gz"
    flair_path = raw_root / case_id / "ses-0001" / "anat" / f"{case_id}_ses-0001_FLAIR.nii.gz"
    msk_path = raw_root / "derivatives" / case_id / "ses-0001" / f"{case_id}_ses-0001_msk.nii.gz"

    dwi_img = sitk.ReadImage(str(dwi_path), sitk.sitkFloat32)
    adc_img = sitk.ReadImage(str(adc_path), sitk.sitkFloat32)
    flair_img = sitk.ReadImage(str(flair_path), sitk.sitkFloat32)
    msk_img = sitk.ReadImage(str(msk_path), sitk.sitkUInt8)

    dwi_orig_sp = dwi_img.GetSpacing()
    adc_orig_sp = adc_img.GetSpacing()
    flair_orig_sp = flair_img.GetSpacing()

    # Align ADC, FLAIR, and mask strictly into DWI physical space first
    adc_in_dwi = resample_to_reference(adc_img, dwi_img, is_label=False)
    flair_in_dwi = resample_to_reference(flair_img, dwi_img, is_label=False)
    msk_in_dwi = resample_to_reference(msk_img, dwi_img, is_label=True)

    # Resample all modalities onto unified isotropic grid
    target_sp = (iso_mm, iso_mm, iso_mm)
    dwi_iso = resample_isotropic(dwi_img, target_sp, is_label=False)
    adc_iso = resample_to_reference(adc_in_dwi, dwi_iso, is_label=False)
    flair_iso = resample_to_reference(flair_in_dwi, dwi_iso, is_label=False)
    msk_iso = resample_to_reference(msk_in_dwi, dwi_iso, is_label=True)

    dwi_arr = sitk.GetArrayFromImage(dwi_iso)  # (D, H, W)
    adc_arr = sitk.GetArrayFromImage(adc_iso)
    flair_arr = sitk.GetArrayFromImage(flair_iso)
    msk_arr = (sitk.GetArrayFromImage(msk_iso) > 0).astype(np.uint8)

    brain_mask = (dwi_arr > 1e-4) | (flair_arr > 1e-4) | (adc_arr > 1e-4)
    if brain_mask.sum() > 0:
        coords = np.argwhere(brain_mask)
        z0, y0, x0 = np.maximum(coords.min(axis=0) - 4, 0)
        z1, y1, x1 = np.minimum(coords.max(axis=0) + 5, dwi_arr.shape)
        dwi_arr = dwi_arr[z0:z1, y0:y1, x0:x1]
        adc_arr = adc_arr[z0:z1, y0:y1, x0:x1]
        flair_arr = flair_arr[z0:z1, y0:y1, x0:x1]
        msk_arr = msk_arr[z0:z1, y0:y1, x0:x1]
        brain_mask = brain_mask[z0:z1, y0:y1, x0:x1]

    dwi_norm = robust_zscore(dwi_arr, brain_mask).astype(np.float16)
    adc_norm = robust_zscore(adc_arr, brain_mask).astype(np.float16)
    flair_norm = robust_zscore(flair_arr, brain_mask).astype(np.float16)

    meta_dwi = parse_meta_vector(dwi_path.with_suffix("").with_suffix(".json"), dwi_orig_sp)
    meta_adc = parse_meta_vector(adc_path.with_suffix("").with_suffix(".json"), adc_orig_sp)
    meta_flair = parse_meta_vector(flair_path.with_suffix("").with_suffix(".json"), flair_orig_sp)

    out_path = out_dir / f"{case_id}.npz"
    np.savez_compressed(
        out_path,
        dwi=dwi_norm,
        adc=adc_norm,
        flair=flair_norm,
        mask=msk_arr,
        meta_dwi=meta_dwi,
        meta_adc=meta_adc,
        meta_flair=meta_flair,
    )

    lesion_voxels = int(msk_arr.sum())
    lesion_ml = float(lesion_voxels * (iso_mm ** 3) / 1000.0)
    domain = "iso2mm" if max(dwi_orig_sp[:3]) <= 2.5 else "thickslice"
    return {
        "case_id": case_id,
        "npz_file": out_path.name,
        "shape_dhw": list(dwi_norm.shape),
        "orig_dwi_spacing": [round(float(v), 3) for v in dwi_orig_sp[:3]],
        "orig_flair_spacing": [round(float(v), 3) for v in flair_orig_sp[:3]],
        "lesion_voxels": lesion_voxels,
        "lesion_ml": round(lesion_ml, 3),
        "domain": domain,
    }


def make_stratified_splits(
    records: List[Dict[str, Any]],
    seeds: List[int],
    n_train: int = 150,
    n_gate_val: int = 50,
) -> Dict[str, Any]:
    vols = np.array([r["lesion_ml"] for r in records])
    q_edges = np.quantile(vols, [0.25, 0.50, 0.75])
    strata: Dict[str, List[str]] = {}
    for rec in records:
        q = int(np.digitize(rec["lesion_ml"], q_edges))
        key = f"{rec['domain']}_q{q}"
        strata.setdefault(key, []).append(rec["case_id"])

    splits: Dict[str, Any] = {"random_seeds": {}, "ood_iso_to_thick": {}}
    total = len(records)
    val_frac = n_gate_val / float(total)
    train_frac = n_train / float(total)

    for seed in seeds:
        rng = np.random.default_rng(seed)
        train_ids: List[str] = []
        val_ids: List[str] = []
        test_ids: List[str] = []
        for key in sorted(strata.keys()):
            ids = list(strata[key])
            rng.shuffle(ids)
            n_k = len(ids)
            k_tr = int(round(n_k * train_frac))
            k_va = int(round(n_k * val_frac))
            train_ids.extend(ids[:k_tr])
            val_ids.extend(ids[k_tr : k_tr + k_va])
            test_ids.extend(ids[k_tr + k_va :])
        # Verify disjointness
        assert len(set(train_ids) & set(val_ids)) == 0
        assert len(set(train_ids) & set(test_ids)) == 0
        assert len(set(val_ids) & set(test_ids)) == 0
        assert len(train_ids) + len(val_ids) + len(test_ids) == total
        splits["random_seeds"][str(seed)] = {
            "train": sorted(train_ids),
            "gate_val": sorted(val_ids),
            "test": sorted(test_ids),
        }

    # Cross-protocol / cross-center OOD split: train & gate_val on iso2mm, OOD test on thickslice
    iso_ids = [r["case_id"] for r in records if r["domain"] == "iso2mm"]
    thick_ids = sorted([r["case_id"] for r in records if r["domain"] == "thickslice"])
    rng_ood = np.random.default_rng(2026)
    rng_ood.shuffle(iso_ids)
    n_iso = len(iso_ids)
    n_id_test = 30
    n_id_val = 30
    splits["ood_iso_to_thick"] = {
        "train": sorted(iso_ids[: n_iso - n_id_val - n_id_test]),
        "gate_val": sorted(iso_ids[n_iso - n_id_val - n_id_test : n_iso - n_id_test]),
        "id_test": sorted(iso_ids[n_iso - n_id_test :]),
        "ood_test": thick_ids,
    }
    return splits


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iso-mm", type=float, default=2.0)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out-subdir", type=str, default="preprocessed")
    parser.add_argument("--splits-name", type=str, default="splits_v1.json")
    parser.add_argument("--five-seeds", action="store_true", help="Generate 5-seed splits (42,123,2026,777,999)")
    args = parser.parse_args()

    project_root = pathlib.Path(__file__).resolve().parents[1]
    raw_root = project_root / "data" / "isles2022" / "raw" / "ISLES-2022"
    out_dir = project_root / "data" / "isles2022" / args.out_subdir
    split_dir = project_root / "data" / "isles2022" / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    split_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted([p.name for p in raw_root.glob("sub-strokecase*") if p.is_dir()])
    print(f"[INFO] Preprocessing {len(cases)} ISLES 2022 cases -> {out_dir} ({args.workers} workers)", flush=True)
    tasks = [(c, str(raw_root), str(out_dir), args.iso_mm) for c in cases]

    records: List[Dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for idx, rec in enumerate(pool.map(process_case, tasks), start=1):
            records.append(rec)
            if idx % 50 == 0 or idx == len(cases):
                print(f"[PROGRESS] {idx}/{len(cases)} cases preprocessed", flush=True)

    records.sort(key=lambda r: r["case_id"])
    seed_list = [42, 123, 2026, 777, 999] if args.five_seeds else [42, 123, 2026]
    splits = make_stratified_splits(records, seeds=seed_list)

    manifest = {
        "dataset": "ISLES-2022",
        "iso_spacing_mm": args.iso_mm,
        "num_cases": len(records),
        "domain_counts": {
            "iso2mm": sum(1 for r in records if r["domain"] == "iso2mm"),
            "thickslice": sum(1 for r in records if r["domain"] == "thickslice"),
        },
        "cases": records,
    }
    manifest_name = "manifest.json" if args.out_subdir == "preprocessed" else f"manifest_{args.out_subdir}.json"
    (split_dir / manifest_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (split_dir / args.splits_name).write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(
        f"[DONE] Saved manifest & splits to {split_dir} | domains={manifest['domain_counts']} "
        f"| ood_test={len(splits['ood_iso_to_thick']['ood_test'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
