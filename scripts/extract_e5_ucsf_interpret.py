#!/usr/bin/env python3
"""Extract E5 interpretability diagnostics (voxel uncertainty u, Dempster conflict K,
uncertainty-error calibration, patient-level deferral correlation, and axial MRI slices)
from frozen UCSF-PDGM V2.4.3 seed=42 checkpoint."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy import ndimage
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fusevolve_med.seg3d import FUSEvolveSeg3D
from train_ucsf_pdgm import apply_perturbation, dice_binary


def load_ucsf_case(data_dir: pathlib.Path, cid: str) -> Dict[str, Any]:
    z = np.load(data_dir / f"{cid}.npz")
    return {
        "case_id": cid,
        "t1": z["t1"].astype(np.float32),
        "t1c": z["t1c"].astype(np.float32),
        "t2": z["t2"].astype(np.float32),
        "flair": z["flair"].astype(np.float32),
        "clinical": z["clin_full"].astype(np.float32),
        "mask": z["mask"].astype(np.uint8),
        "meta_t1": z["meta_t1"].astype(np.float32),
        "meta_t1c": z["meta_t1c"].astype(np.float32),
        "meta_t2": z["meta_t2"].astype(np.float32),
        "meta_flair": z["meta_flair"].astype(np.float32),
    }


@torch.no_grad()
def predict_full_maps(
    model: FUSEvolveSeg3D,
    vols: Dict[str, np.ndarray],
    metas: Dict[str, np.ndarray],
    patch_size: Tuple[int, int, int],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Return full-volume (probs [4,D,H,W], uncertainty [D,H,W], mean_conflict_K)."""
    spatial_keys = [k for k in vols.keys() if vols[k].ndim == 3]
    ref_name = spatial_keys[0]
    orig_shape = vols[ref_name].shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - orig_shape[0])
    pad_h = max(0, ph - orig_shape[1])
    pad_w = max(0, pw - orig_shape[2])

    padded = {
        k: np.pad(vols[k], ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        for k in spatial_keys
    }
    D, H, W = padded[ref_name].shape
    prob_acc = np.zeros((4, D, H, W), dtype=np.float32)
    unc_acc = np.zeros((D, H, W), dtype=np.float32)
    cnt_acc = np.zeros((D, H, W), dtype=np.float32)
    k_vals: List[float] = []

    def starts(length: int, win: int) -> List[int]:
        if length <= win:
            return [0]
        step = max(1, win // 2)
        pts = list(range(0, length - win + 1, step))
        if pts[-1] != length - win:
            pts.append(length - win)
        return pts

    meta_t = {k: torch.from_numpy(metas[k][None, ...]).to(device) for k in vols.keys()}
    clin_t = torch.from_numpy(vols["clinical"][None, ...]).to(device) if "clinical" in vols else None

    for z0 in starts(D, pd):
        for y0 in starts(H, ph):
            for x0 in starts(W, pw):
                patch_np = {k: padded[k][z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] for k in spatial_keys}
                brain_frac = float(np.mean(np.abs(patch_np[ref_name]) > 1e-4))
                mod_t = {k: torch.from_numpy(patch_np[k][None, None, ...]).to(device) for k in spatial_keys}
                if clin_t is not None:
                    mod_t["clinical"] = clin_t
                out = model(mod_t, meta_vecs=meta_t, hard_topology=True)
                p = out.probs[0].float().cpu().numpy()
                u = out.uncertainty[0, 0].float().cpu().numpy()
                prob_acc[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += p
                unc_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += u
                cnt_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0
                if brain_frac > 0.05 and out.conflicts:
                    for cv in out.conflicts.values():
                        k_vals.append(float(cv.float().mean().item()))

    prob_acc /= np.maximum(cnt_acc[None, ...], 1.0)
    unc_acc /= np.maximum(cnt_acc, 1.0)
    d0, h0, w0 = orig_shape
    return prob_acc[:, :d0, :h0, :w0], unc_acc[:d0, :h0, :w0], float(np.mean(k_vals)) if k_vals else 0.0


def brats_mean_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    wt = dice_binary(pred > 0, gt > 0)
    tc = dice_binary((pred == 1) | (pred == 3), (gt == 1) | (gt == 3))
    et = dice_binary(pred == 3, gt == 3)
    return float((wt + tc + et) / 3.0)


def extract_slice_bundle(
    cid: str,
    cond: str,
    vols: Dict[str, np.ndarray],
    gt: np.ndarray,
    pred: np.ndarray,
    unc: np.ndarray,
    dice: float,
    mean_k: float,
) -> Dict[str, Any]:
    # Choose axial slice (axis 2 or 0? UCSF volumes are (D,H,W) -> pick axis with max tumor slice along axis 2 or 0)
    # Check slice areas along axis 2 (axial in RAS) and axis 0
    areas_z = (gt > 0).sum(axis=(0, 1))
    z_idx = int(np.argmax(areas_z))
    bg_key = "t1c" if "t1c" in vols else "flair"
    img2d = vols[bg_key][:, :, z_idx].astype(np.float32)
    gt2d = gt[:, :, z_idx].astype(np.int32)
    pr2d = pred[:, :, z_idx].astype(np.int32)
    u2d = unc[:, :, z_idx].astype(np.float32)
    err2d = ((pr2d > 0) != (gt2d > 0)).astype(np.int32)
    return {
        "case_id": cid,
        "condition": cond,
        "bg_modality": bg_key,
        "slice_idx": z_idx,
        "dice": round(dice, 4),
        "mean_k": round(mean_k, 5),
        "mean_u_roi": round(float(unc[ndimage.binary_dilation(gt > 0, iterations=3)].mean()), 4),
        "img": np.round(img2d, 3).tolist(),
        "gt": gt2d.tolist(),
        "pred": pr2d.tolist(),
        "unc": np.round(u2d, 4).tolist(),
        "err": err2d.tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/ucsf_pdgm_full")
    parser.add_argument("--ckpt", type=str, default="experiments/runs/ucsf_full495_v243_fusevolve_med_seed42/best.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="experiments/runs/e5_ucsf_interpret/fig6_e5_payload.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ROOT / args.data_root
    data_dir = next((p for p in sorted(data_root.glob("preprocessed*")) if p.is_dir()), data_root / "preprocessed_2mm")
    splits = json.loads((data_root / "splits" / "splits_5seed.json").read_text(encoding="utf-8"))
    test_ids: List[str] = list(splits["random_seeds"][str(args.seed)]["test"])
    case_meta = {c["case_id"]: c for c in splits["cases"]}

    model = FUSEvolveSeg3D(
        mode="fusevolve_med",
        num_classes=4,
        base_ch=24,
        tabular_dim=8,
        aux_mod_cap=0.60,
        conflict_damping=0.02,
        rel_floor=0.65,
    ).to(device)
    with torch.no_grad():
        dummy_m = {m: torch.zeros((1, 1, 16, 16, 16), device=device) for m in ("t1", "t1c", "t2", "flair")}
        dummy_m["clinical"] = torch.zeros((1, 8), device=device)
        dummy_meta = {m: torch.zeros((1, 8), device=device) for m in dummy_m}
        model(dummy_m, meta_vecs=dummy_meta, hard_topology=True)
    ckpt = torch.load(ROOT / args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    print(f"[LOADED] {args.ckpt} (epoch={ckpt.get('epoch')}) on {device}")

    patch_size = (64, 64, 64)
    conditions = ["clean", "misalign_flair", "noise_t1c", "drop_t1c"]

    cond_summaries: Dict[str, Any] = {}
    slice_bundles: Dict[str, Any] = {}

    # Pick representative success case (Grade IV with strong Dice ~0.88-0.93 and clear WT/TC/ET)
    # and failure cases (UCSF-PDGM-0443 on misalign_flair, UCSF-PDGM-0148 on drop_t1c)
    target_cases_for_slices = {
        "clean": None,  # pick dynamically: Grade IV with ET>1500 and Dice in [0.86, 0.93]
        "misalign_flair": "UCSF-PDGM-0443",
        "drop_t1c": "UCSF-PDGM-0148",
        "noise_t1c": "UCSF-PDGM-0333",
    }

    for cond in conditions:
        rng = np.random.default_rng(args.seed + 1000 + conditions.index(cond))
        u_roi_all: List[np.ndarray] = []
        err_roi_all: List[np.ndarray] = []
        pt_dices: List[float] = []
        pt_u_mean: List[float] = []
        pt_k_mean: List[float] = []
        pt_cids: List[str] = []

        best_vis_candidate = None  # (abs(dice-0.90), bundle)

        for cid in test_ids:
            case = load_ucsf_case(data_dir, cid)
            vols = {m: case[m] for m in ["t1", "t1c", "t2", "flair"]}
            vols["clinical"] = case["clinical"]
            metas = {m: case[f"meta_{m}"] for m in ["t1", "t1c", "t2", "flair"]}
            metas["clinical"] = np.array([0, 0, 0, 0, 1, 1, 0, 1], dtype=np.float32)
            gt = case["mask"]

            pert_vols = apply_perturbation(vols, cond, rng)
            probs, unc, mean_k = predict_full_maps(model, pert_vols, metas, patch_size, device)
            pred = np.argmax(probs, axis=0)
            dice = brats_mean_dice(pred, gt)

            # Evaluate voxel uncertainty vs error on tumor+margin ROI (4-voxel dilated union of GT and pred)
            roi = ndimage.binary_dilation((gt > 0) | (pred > 0), iterations=4)
            if not roi.any():
                roi = np.abs(vols["t1"]) > 1e-4
            err = (pred != gt).astype(np.uint8)
            u_roi = unc[roi]
            e_roi = err[roi]
            # Subsample uniformly if huge to keep memory tiny
            if len(u_roi) > 2500:
                step = max(1, len(u_roi) // 2500)
                u_roi_all.append(u_roi[::step])
                err_roi_all.append(e_roi[::step])
            else:
                u_roi_all.append(u_roi)
                err_roi_all.append(e_roi)

            pt_dices.append(dice)
            pt_u_mean.append(float(u_roi.mean()))
            pt_k_mean.append(mean_k)
            pt_cids.append(cid)

            if cond == "clean":
                cm = case_meta[cid]
                if int(cm.get("who_grade", 0)) == 4 and int(cm.get("et_voxels", 0)) >= 1200 and 0.85 <= dice <= 0.93:
                    score = abs(dice - 0.895)
                    if best_vis_candidate is None or score < best_vis_candidate[0]:
                        best_vis_candidate = (score, extract_slice_bundle(cid, cond, pert_vols, gt, pred, unc, dice, mean_k))
            elif cid == target_cases_for_slices.get(cond):
                slice_bundles[f"{cond}_{cid}"] = extract_slice_bundle(cid, cond, pert_vols, gt, pred, unc, dice, mean_k)
                # Also grab clean slice of the same success case if needed

        if cond == "clean" and best_vis_candidate is not None:
            slice_bundles["clean_success"] = best_vis_candidate[1]

        u_cat = np.concatenate(u_roi_all)
        e_cat = np.concatenate(err_roi_all)
        auroc = float(roc_auc_score(e_cat, u_cat))

        # 10 quantile bins of epistemic uncertainty u
        qs = np.linspace(0.0, 1.0, 11)
        edges = np.quantile(u_cat, qs)
        u_bins, err_rates, counts = [], [], []
        for b in range(10):
            if b < 9:
                m = (u_cat >= edges[b]) & (u_cat < edges[b + 1])
            else:
                m = (u_cat >= edges[b]) & (u_cat <= edges[b + 1])
            if m.sum() == 0:
                continue
            u_bins.append(float(u_cat[m].mean()))
            err_rates.append(float(e_cat[m].mean()))
            counts.append(int(m.sum()))

        rho_bin, p_bin = spearmanr(u_bins, err_rates)
        rho_pt, p_pt = spearmanr(pt_u_mean, pt_dices)
        cond_summaries[cond] = {
            "n_cases": len(test_ids),
            "mean_dice": round(float(np.mean(pt_dices)), 4),
            "mean_conflict_k": round(float(np.mean(pt_k_mean)), 5),
            "voxel_error_auroc": round(auroc, 4),
            "bin_spearman_rho": round(float(rho_bin), 4),
            "patient_u_dice_spearman_rho": round(float(rho_pt), 4),
            "patient_u_dice_p": float(p_pt),
            "u_bin": [round(x, 4) for x in u_bins],
            "err_rate": [round(x, 4) for x in err_rates],
            "quantile_centers": [round(0.05 + 0.1 * i, 2) for i in range(len(u_bins))],
            "patient_u_mean": [round(x, 4) for x in pt_u_mean],
            "patient_dices": [round(x, 4) for x in pt_dices],
            "patient_cids": pt_cids,
        }
        print(
            f"[{cond:14s}] Dice={np.mean(pt_dices):.4f} | K={np.mean(pt_k_mean):.5f} | "
            f"Voxel-Err AUROC={auroc:.4f} | Bin rho={rho_bin:.4f} | Pt(u,Dice) rho={rho_pt:.4f} (p={p_pt:.2e})"
        )

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "seed": args.seed,
        "conditions": cond_summaries,
        "slices": slice_bundles,
    }, indent=2), encoding="utf-8")
    print(f"[DONE] Saved E5 payload -> {out_path}")


if __name__ == "__main__":
    main()
