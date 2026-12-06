"""Zero-GPU preprocessor & 5-seed patient-level split builder for 2D Breast Ultrasound (BUS-BRA -> BUS-UCLM).

Prepares:
1. Official BUS-BRA (Zenodo 8231412): 1,875 scans with masks + BIRADS / Device / Side / Pathology metadata
   - Patient-level 5-seed splits (42, 123, 2026, 777, 999): 60% train / 20% gate_val / 20% test
   - Leave-One-Device OOD split (per CIDeR Sec. 5.5.3) using the official `Device` scanner column!
2. Official BUS-UCLM (MedOtter/BUS-UCLM): 683 scans across 38 patients (external domain adaptation & test)
   - Patient-level 5-seed few-shot adaptation / external test splits

Saves compact 256x256 uint8 arrays into data/us_2d/preprocessed/{bus_bra.npz, bus_uclm.npz, splits_5seed.json}.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import pathlib
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

SEEDS = [42, 123, 2026, 777, 999]


def resize_img_mask(img_arr: np.ndarray, mask_arr: np.ndarray, size: int = 256) -> Tuple[np.ndarray, np.ndarray]:
    if img_arr.ndim == 3:
        img_gray = Image.fromarray(img_arr).convert("L")
    else:
        img_gray = Image.fromarray(img_arr)
    img_r = np.asarray(img_gray.resize((size, size), Image.BILINEAR), dtype=np.uint8)

    if mask_arr.dtype == bool:
        mask_u8 = mask_arr.astype(np.uint8) * 255
    else:
        mask_u8 = mask_arr.astype(np.uint8)
        if mask_u8.ndim == 3:
            mask_u8 = np.asarray(Image.fromarray(mask_u8).convert("L"), dtype=np.uint8)
        if mask_u8.max() <= 1:
            mask_u8 = mask_u8 * 255
    mask_r = (np.asarray(Image.fromarray(mask_u8).resize((size, size), Image.NEAREST), dtype=np.uint8) > 127).astype(np.uint8)
    return img_r, mask_r


def split_patients_5seed(patient_ids: List[str], train_frac: float = 0.6, val_frac: float = 0.2) -> Dict[str, Dict[str, List[str]]]:
    uniq = sorted(set(patient_ids))
    out: Dict[str, Dict[str, List[str]]] = {}
    for s in SEEDS:
        rng = np.random.default_rng(s)
        perm = list(uniq)
        rng.shuffle(perm)
        n = len(perm)
        n_tr = int(round(n * train_frac))
        n_va = int(round(n * val_frac))
        out[str(s)] = {
            "train_patients": sorted(perm[:n_tr]),
            "gate_val_patients": sorted(perm[n_tr : n_tr + n_va]),
            "test_patients": sorted(perm[n_tr + n_va :]),
        }
    return out


def prepare_bus_bra(us_root: pathlib.Path, out_dir: pathlib.Path, size: int = 256) -> Dict[str, Any]:
    base = us_root / "bus_bra_official" / "extracted" / "BUSBRA"
    csv_path = base / "bus_data.csv"
    img_dir = base / "Images"
    mask_dir = base / "Masks"

    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        for r in csv.DictReader(f):
            rows.append(r)

    devices = sorted({r.get("Device", "unknown").strip() for r in rows})
    dev_to_idx = {d: i for i, d in enumerate(devices)}

    imgs, masks, metas = [], [], []
    meta_records: List[Dict[str, Any]] = []
    skipped = 0

    for r in rows:
        img_id = r["ID"].strip()
        mask_id = img_id.replace("bus_", "mask_", 1)
        img_fp = img_dir / f"{img_id}.png"
        mask_fp = mask_dir / f"{mask_id}.png"
        if not img_fp.exists() or not mask_fp.exists():
            skipped += 1
            continue
        im = np.asarray(Image.open(img_fp))
        mk = np.asarray(Image.open(mask_fp))
        im_r, mk_r = resize_img_mask(im, mk, size=size)

        birads_raw = r.get("BIRADS", "3").strip()
        try:
            birads_val = float("".join(ch for ch in birads_raw if ch.isdigit() or ch == ".") or 3.0)
        except ValueError:
            birads_val = 3.0
        dev_name = r.get("Device", "unknown").strip()
        dev_idx = dev_to_idx.get(dev_name, 0)
        side_val = 1.0 if r.get("Side", "").strip().lower().startswith("r") else 0.0
        patho = r.get("Pathology", "").strip().lower()
        is_malig = 1.0 if "malign" in patho else 0.0
        w_norm = float(r.get("Width", 300) or 300) / 1000.0
        h_norm = float(r.get("Height", 300) or 300) / 1000.0

        # 8-dim clinical/device metadata vector (matches FUSEvolveSeg tabular_dim=8!)
        dev_oh = [1.0 if dev_idx == k else 0.0 for k in range(4)]
        meta_vec = np.array(
            [birads_val / 5.0, side_val, w_norm, h_norm] + dev_oh,
            dtype=np.float32,
        )

        imgs.append(im_r)
        masks.append(mk_r)
        metas.append(meta_vec)
        meta_records.append(
            {
                "idx": len(meta_records),
                "image_id": img_id,
                "patient_id": f"BRA_{r['Case'].strip()}",
                "pathology": patho,
                "is_malignant": int(is_malig),
                "birads": birads_raw,
                "device": dev_name,
                "side": r.get("Side", "").strip(),
                "has_fg": bool(mk_r.any()),
            }
        )

    masks_stack = np.stack(masks, axis=0)
    nonzero_masks = int((masks_stack.sum(axis=(1, 2)) > 0).sum())
    assert nonzero_masks >= 1800, f"BUS-BRA mask sanity check failed: only {nonzero_masks}/{len(masks)} non-empty!"
    print(f"[BUS-BRA] Mask sanity check PASS: {nonzero_masks}/{len(masks)} non-empty lesion masks", flush=True)
    np.savez_compressed(
        out_dir / "bus_bra_256.npz",
        images=np.stack(imgs, axis=0),
        masks=masks_stack,
        metas=np.stack(metas, axis=0),
    )

    dev_counts: Dict[str, int] = {}
    for rec in meta_records:
        dev_counts[rec["device"]] = dev_counts.get(rec["device"], 0) + 1
    # Leave-One-Device OOD: hold out the second largest scanner device (balanced ~20-35% OOD)
    sorted_devs = sorted(dev_counts.items(), key=lambda kv: kv[1], reverse=True)
    ood_device = sorted_devs[1][0] if len(sorted_devs) >= 2 else sorted_devs[0][0]

    pt_splits = split_patients_5seed([r["patient_id"] for r in meta_records], train_frac=0.6, val_frac=0.2)
    index_splits: Dict[str, Dict[str, List[int]]] = {}
    for s, sp in pt_splits.items():
        tr_set, va_set, te_set = set(sp["train_patients"]), set(sp["gate_val_patients"]), set(sp["test_patients"])
        index_splits[s] = {
            "train": [r["idx"] for r in meta_records if r["patient_id"] in tr_set],
            "gate_val": [r["idx"] for r in meta_records if r["patient_id"] in va_set],
            "test": [r["idx"] for r in meta_records if r["patient_id"] in te_set],
        }

    ood_test_idx = [r["idx"] for r in meta_records if r["device"] == ood_device]
    ood_in_pts = sorted({r["patient_id"] for r in meta_records if r["device"] != ood_device})
    rng = np.random.default_rng(42)
    rng.shuffle(ood_in_pts)
    n_va = max(1, int(round(len(ood_in_pts) * 0.2)))
    ood_va_pts = set(ood_in_pts[:n_va])
    ood_tr_pts = set(ood_in_pts[n_va:])
    leave_one_device = {
        "held_out_device": ood_device,
        "device_counts": dev_counts,
        "train": [r["idx"] for r in meta_records if r["device"] != ood_device and r["patient_id"] in ood_tr_pts],
        "gate_val": [r["idx"] for r in meta_records if r["device"] != ood_device and r["patient_id"] in ood_va_pts],
        "test_ood": ood_test_idx,
    }

    return {
        "num_images": len(meta_records),
        "num_patients": len({r["patient_id"] for r in meta_records}),
        "skipped": skipped,
        "device_counts": dev_counts,
        "random_seeds": index_splits,
        "leave_one_device_ood": leave_one_device,
    }


def prepare_bus_uclm(us_root: pathlib.Path, out_dir: pathlib.Path, size: int = 256) -> Dict[str, Any]:
    import pyarrow.parquet as pq

    pq_path = us_root / "bus_uclm" / "data" / "train-00000-of-00001.parquet"
    tbl = pq.read_table(str(pq_path))
    rows = tbl.to_pylist()

    imgs, masks, metas = [], [], []
    meta_records: List[Dict[str, Any]] = []

    for r in rows:
        im_bytes = r["image"]["bytes"] if isinstance(r["image"], dict) else r["image"]
        mk_bytes = r["mask"]["bytes"] if isinstance(r["mask"], dict) else r["mask"]
        im = np.asarray(Image.open(io.BytesIO(im_bytes)))
        mk = np.asarray(Image.open(io.BytesIO(mk_bytes)))
        im_r, mk_r = resize_img_mask(im, mk, size=size)

        cls_lbl = str(r.get("class_label", "normal")).lower()
        has_doppler = float(bool(r.get("has_doppler", False)))
        has_marks = float(bool(r.get("has_marks", False)))
        has_comb = float(bool(r.get("has_combined", False)))
        # 8-dim compatible metadata vector (unknown BI-RADS=0.5 prior, UCLM scanner indicator)
        meta_vec = np.array([0.5, 0.5, has_doppler, has_marks, has_comb, 0.0, 0.0, 1.0], dtype=np.float32)

        imgs.append(im_r)
        masks.append(mk_r)
        metas.append(meta_vec)
        meta_records.append(
            {
                "idx": len(meta_records),
                "image_id": str(r.get("image_id", len(meta_records))),
                "patient_id": f"UCLM_{r.get('patient_id', len(meta_records))}",
                "class_label": cls_lbl,
                "has_fg": bool(mk_r.any()),
            }
        )

    np.savez_compressed(
        out_dir / "bus_uclm_256.npz",
        images=np.stack(imgs, axis=0),
        masks=np.stack(masks, axis=0),
        metas=np.stack(metas, axis=0),
    )

    # Lesion-positive subset for segmentation metrics + full patient-level splits for few-shot Adapt / External Test
    pt_splits = split_patients_5seed([r["patient_id"] for r in meta_records], train_frac=0.3, val_frac=0.2)
    index_splits: Dict[str, Dict[str, List[int]]] = {}
    for s, sp in pt_splits.items():
        tr_set, va_set, te_set = set(sp["train_patients"]), set(sp["gate_val_patients"]), set(sp["test_patients"])
        index_splits[s] = {
            "adapt_train": [r["idx"] for r in meta_records if r["patient_id"] in tr_set],
            "gate_val": [r["idx"] for r in meta_records if r["patient_id"] in va_set],
            "external_test": [r["idx"] for r in meta_records if r["patient_id"] in te_set],
            "external_test_lesion_only": [
                r["idx"] for r in meta_records if r["patient_id"] in te_set and r["has_fg"]
            ],
        }

    return {
        "num_images": len(meta_records),
        "num_lesion_images": sum(1 for r in meta_records if r["has_fg"]),
        "num_patients": len({r["patient_id"] for r in meta_records}),
        "random_seeds": index_splits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=str, required=True)
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    t0 = time.time()
    root = pathlib.Path(args.project_root)
    us_root = root / "data" / "us_2d"
    out_dir = us_root / "preprocessed"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[US-2D] Preprocessing official BUS-BRA (1,875 scans)...", flush=True)
    bra_info = prepare_bus_bra(us_root, out_dir, size=args.size)
    print(
        f"[US-2D] BUS-BRA done: {bra_info['num_images']} imgs / {bra_info['num_patients']} pts | "
        f"devices={bra_info['device_counts']} | OOD device={bra_info['leave_one_device_ood']['held_out_device']}",
        flush=True,
    )

    print("[US-2D] Preprocessing official BUS-UCLM (683 scans)...", flush=True)
    uclm_info = prepare_bus_uclm(us_root, out_dir, size=args.size)
    print(
        f"[US-2D] BUS-UCLM done: {uclm_info['num_images']} imgs ({uclm_info['num_lesion_images']} lesion+) / "
        f"{uclm_info['num_patients']} pts",
        flush=True,
    )

    splits_out = {
        "size": args.size,
        "seeds": SEEDS,
        "bus_bra": bra_info,
        "bus_uclm": uclm_info,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "splits_5seed.json").write_text(json.dumps(splits_out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved 2D US preprocessed cache & 5-seed splits -> {out_dir} ({splits_out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
