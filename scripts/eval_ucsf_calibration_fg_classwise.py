#!/usr/bin/env python3
"""Foreground-ROI, Strict-Lesion, and Class-Wise ECE & AURC Calibration Audit on UCSF-PDGM.

Eliminates background-voxel dilution concerns by stratifying 15-bin Expected Calibration Error (ECE)
and Area Under the Risk-Coverage curve (AURC) across:
  1. Global 3D volume (all voxels)
  2. Foreground-ROI (4-voxel dilated union of GT and predicted lesion)
  3. Strict Ground-Truth Tumor Region (GT > 0)
  4. Per-class 15-bin binary ECE: Background (0), NCR (1), Edema (2), Enhancing Tumor (3)
  5. Clinical BraTS compartment binary ECE: Whole Tumor (WT), Tumor Core (TC), Enhancing Tumor (ET)

Evaluates all 5 frozen unified-track seed=42 checkpoints across Clean, Noise-T1c, Misalign-FLAIR,
and Drop-T1c (all N=99 sealed-test patients), with patient-level paired Wilcoxon significance tests.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import ndimage, stats
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from fusevolve_med.evidential import compute_aurc, compute_ece
from fusevolve_med.seg3d import FUSEvolveSeg3D
from train_ucsf_pdgm import apply_perturbation


def compute_binary_ece(probs_pos: np.ndarray, labels_bin: np.ndarray, num_bins: int = 15) -> float:
    """15-bin binary calibration error comparing predicted class probability p_c vs I[y == c]."""
    p = np.asarray(probs_pos, dtype=np.float64)
    y = np.asarray(labels_bin, dtype=np.float64)
    n = float(len(y))
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p <= hi) if i == num_bins - 1 else (p >= lo) & (p < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return float(ece)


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
def predict_probs_and_unc(
    model: FUSEvolveSeg3D,
    vols: Dict[str, np.ndarray],
    metas: Dict[str, np.ndarray],
    patch_size: Tuple[int, int, int],
    device: torch.device,
    is_evidential: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    spatial_keys = [k for k in vols.keys() if vols[k].ndim == 3]
    ref_key = spatial_keys[0]
    orig_shape = vols[ref_key].shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - orig_shape[0])
    pad_h = max(0, ph - orig_shape[1])
    pad_w = max(0, pw - orig_shape[2])

    padded = {
        k: np.pad(vols[k], ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        for k in spatial_keys
    }
    D, H, W = padded[ref_key].shape
    prob_acc = np.zeros((4, D, H, W), dtype=np.float32)
    unc_acc = np.zeros((D, H, W), dtype=np.float32)
    cnt_acc = np.zeros((D, H, W), dtype=np.float32)

    def starts(length: int, win: int) -> List[int]:
        if length <= win:
            return [0]
        step = max(1, win // 2)
        pts = list(range(0, length - win + 1, step))
        if pts[-1] != length - win:
            pts.append(length - win)
        return pts

    meta_t = {k: torch.from_numpy(metas[k][None, ...]).to(device) for k in vols.keys()}
    clin_t = torch.from_numpy(vols["clinical"][None, ...]).to(device)

    for z0 in starts(D, pd):
        for y0 in starts(H, ph):
            for x0 in starts(W, pw):
                patch_np = {k: padded[k][z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] for k in spatial_keys}
                mod_t = {k: torch.from_numpy(patch_np[k][None, None, ...]).to(device) for k in spatial_keys}
                mod_t["clinical"] = clin_t
                out = model(mod_t, meta_vecs=meta_t, hard_topology=True)
                p = out.probs[0].float().cpu().numpy()
                if is_evidential:
                    u = out.uncertainty[0, 0].float().cpu().numpy()
                else:
                    u = 1.0 - p.max(axis=0)
                prob_acc[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += p
                unc_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += u
                cnt_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0

    prob_acc /= np.maximum(cnt_acc[None, ...], 1.0)
    unc_acc /= np.maximum(cnt_acc, 1.0)
    d0, h0, w0 = orig_shape
    return prob_acc[:, :d0, :h0, :w0], unc_acc[:d0, :h0, :w0]


def load_model(mode: str, ckpt_path: pathlib.Path, device: torch.device) -> FUSEvolveSeg3D:
    kwargs: Dict[str, Any] = dict(mode=mode, num_classes=4, base_ch=24, tabular_dim=8)
    if mode == "fusevolve_med":
        kwargs.update(aux_mod_cap=0.60, conflict_damping=0.02, rel_floor=0.65)
    model = FUSEvolveSeg3D(**kwargs).to(device)
    with torch.no_grad():
        dummy_m = {m: torch.zeros((1, 1, 16, 16, 16), device=device) for m in ("t1", "t1c", "t2", "flair")}
        dummy_m["clinical"] = torch.zeros((1, 8), device=device)
        dummy_meta = {m: torch.zeros((1, 8), device=device) for m in dummy_m}
        model(dummy_m, meta_vecs=dummy_meta, hard_topology=True)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def subsample_arrays(p: np.ndarray, u: np.ndarray, y: np.ndarray, max_n: int = 8000) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(y) <= max_n:
        return p, u, y
    step = max(1, len(y) // max_n)
    return p[::step], u[::step], y[::step]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/ucsf_pdgm_full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="experiments/runs/calibration_fg_classwise/ucsf_seed42_fg_classwise.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = PROJECT_ROOT / args.data_root
    data_dir = next((p for p in sorted(data_root.glob("preprocessed*")) if p.is_dir()), data_root / "preprocessed")
    splits = json.loads((data_root / "splits" / "splits_5seed.json").read_text(encoding="utf-8"))
    test_ids: List[str] = list(splits["random_seeds"][str(args.seed)]["test"])
    cases = [load_ucsf_case(data_dir, cid) for cid in test_ids]
    print(f"[CALIBRATION AUDIT] N={len(cases)} sealed-test patients on {device}", flush=True)

    model_specs = [
        ("fusevolve_med", "fusevolve_med", "experiments/runs/ucsf_full495_v243_fusevolve_med_seed42/best.pt", True),
        ("static_evidential", "static_evidential", "experiments/runs/ucsf_full495_static_evidential_seed42/best.pt", True),
        ("fixed_gated", "fixed_gated", "experiments/runs/ucsf_full495_fixed_gated_seed42/best.pt", False),
        ("smmf_style", "smmf_style", "experiments/runs/ucsf_full495_smmf_style_seed42/best.pt", True),
        ("fixed_early", "fixed_early", "experiments/runs/ucsf_full495_fixed_early_seed42/best.pt", False),
    ]
    conditions = ["clean", "noise_t1c", "misalign_flair", "drop_t1c"]

    # Pre-generate deterministic perturbed volumes per condition (identical across all 5 models)
    pert_by_cond: Dict[str, List[Dict[str, np.ndarray]]] = {}
    for c_idx, cond in enumerate(conditions):
        rng = np.random.default_rng(args.seed + 500 + c_idx)
        plist = []
        for c in cases:
            vols = {m: c[m] for m in ("t1", "t1c", "t2", "flair")}
            vols["clinical"] = c["clinical"]
            plist.append(apply_perturbation(vols, cond, rng))
        pert_by_cond[cond] = plist

    results: Dict[str, Any] = {}
    pt_fg_ece: Dict[str, Dict[str, List[float]]] = {}
    pt_fg_aurc: Dict[str, Dict[str, List[float]]] = {}

    for mname, mode, rel_ckpt, is_evid in model_specs:
        ckpt_path = PROJECT_ROOT / rel_ckpt
        if not ckpt_path.exists():
            print(f"  [SKIP] Missing {ckpt_path}", flush=True)
            continue
        tm = time.time()
        model = load_model(mode, ckpt_path, device)
        results[mname] = {}
        pt_fg_ece[mname] = {}
        pt_fg_aurc[mname] = {}

        for cond in conditions:
            g_p, g_u, g_y = [], [], []
            r_p, r_u, r_y = [], [], []
            f_p, f_u, f_y = [], [], []
            per_pt_re, per_pt_ra = [], []

            for p_idx, c in enumerate(cases):
                metas = {m: c[f"meta_{m}"] for m in ("t1", "t1c", "t2", "flair")}
                metas["clinical"] = np.array([0, 0, 0, 0, 1, 1, 0, 1], dtype=np.float32)
                probs, unc = predict_probs_and_unc(model, pert_by_cond[cond][p_idx], metas, (64, 64, 64), device, is_evid)
                gt = c["mask"]
                pred = np.argmax(probs, axis=0)
                p_flat = np.moveaxis(probs, 0, -1)  # (D, H, W, 4)

                # 1. Global (brain+margin subsampled uniformly)
                gp, gu, gy = subsample_arrays(p_flat.reshape(-1, 4), unc.reshape(-1), gt.reshape(-1), max_n=6000)
                g_p.append(gp); g_u.append(gu); g_y.append(gy)

                # 2. Foreground-ROI (4-voxel dilated union of GT and Pred lesion)
                roi = ndimage.binary_dilation((gt > 0) | (pred > 0), iterations=4)
                if not roi.any():
                    roi = np.abs(c["t1"]) > 1e-4
                rp, ru, ry = p_flat[roi], unc[roi], gt[roi]
                per_pt_re.append(compute_ece(rp, ry, num_bins=15))
                per_pt_ra.append(compute_aurc(ru, (rp.argmax(axis=-1) != ry).astype(np.float64)))
                rp_s, ru_s, ry_s = subsample_arrays(rp, ru, ry, max_n=6000)
                r_p.append(rp_s); r_u.append(ru_s); r_y.append(ry_s)

                # 3. Strict GT foreground (GT > 0)
                fg = gt > 0
                if fg.any():
                    fp, fu, fy = subsample_arrays(p_flat[fg], unc[fg], gt[fg], max_n=4000)
                    f_p.append(fp); f_u.append(fu); f_y.append(fy)

            gp_all, gu_all, gy_all = np.concatenate(g_p), np.concatenate(g_u), np.concatenate(g_y)
            rp_all, ru_all, ry_all = np.concatenate(r_p), np.concatenate(r_u), np.concatenate(r_y)
            fp_all, fu_all, fy_all = np.concatenate(f_p), np.concatenate(f_u), np.concatenate(f_y)

            # Class-wise 15-bin binary ECE evaluated inside Foreground-ROI (avoids 96% BG domination)
            class_ece_roi = {
                "BG": round(compute_binary_ece(rp_all[:, 0], (ry_all == 0).astype(np.float64)), 4),
                "NCR": round(compute_binary_ece(rp_all[:, 1], (ry_all == 1).astype(np.float64)), 4),
                "ED": round(compute_binary_ece(rp_all[:, 2], (ry_all == 2).astype(np.float64)), 4),
                "ET": round(compute_binary_ece(rp_all[:, 3], (ry_all == 3).astype(np.float64)), 4),
                "WT": round(compute_binary_ece(1.0 - rp_all[:, 0], (ry_all > 0).astype(np.float64)), 4),
                "TC": round(compute_binary_ece(rp_all[:, 1] + rp_all[:, 3], ((ry_all == 1) | (ry_all == 3)).astype(np.float64)), 4),
            }
            class_ece_roi["macro_fg_classes"] = round(float(np.mean([class_ece_roi["NCR"], class_ece_roi["ED"], class_ece_roi["ET"]])), 4)
            class_ece_roi["macro_brats"] = round(float(np.mean([class_ece_roi["WT"], class_ece_roi["TC"], class_ece_roi["ET"]])), 4)

            results[mname][cond] = {
                "global_ece": round(compute_ece(gp_all, gy_all, num_bins=15), 4),
                "global_aurc": round(compute_aurc(gu_all, (gp_all.argmax(axis=-1) != gy_all).astype(np.float64)), 4),
                "fg_roi_ece": round(compute_ece(rp_all, ry_all, num_bins=15), 4),
                "fg_roi_aurc": round(compute_aurc(ru_all, (rp_all.argmax(axis=-1) != ry_all).astype(np.float64)), 4),
                "fg_roi_pt_ece_mean": round(float(np.mean(per_pt_re)), 4),
                "fg_roi_pt_aurc_mean": round(float(np.mean(per_pt_ra)), 4),
                "strict_gt_fg_ece": round(compute_ece(fp_all, fy_all, num_bins=15), 4),
                "strict_gt_fg_aurc": round(compute_aurc(fu_all, (fp_all.argmax(axis=-1) != fy_all).astype(np.float64)), 4),
                "class_ece_roi": class_ece_roi,
            }
            pt_fg_ece[mname][cond] = per_pt_re
            pt_fg_aurc[mname][cond] = per_pt_ra

        print(
            f"  [MODEL {mname:18s}] Clean: GlobECE={results[mname]['clean']['global_ece']:.4f} "
            f"ROI_ECE={results[mname]['clean']['fg_roi_ece']:.4f} ROI_AURC={results[mname]['clean']['fg_roi_aurc']:.4f} "
            f"MacroFG_ECE={results[mname]['clean']['class_ece_roi']['macro_fg_classes']:.4f} | "
            f"NoiseT1c ROI_ECE={results[mname]['noise_t1c']['fg_roi_ece']:.4f} ({time.time() - tm:.1f}s)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Patient-level paired Wilcoxon tests (lower ECE / AURC is better)
    sig_tests: Dict[str, Any] = {}
    if "fusevolve_med" in pt_fg_ece:
        for mname in pt_fg_ece:
            if mname == "fusevolve_med":
                continue
            sig_tests[mname] = {}
            for cond in conditions:
                de = np.asarray(pt_fg_ece[mname][cond]) - np.asarray(pt_fg_ece["fusevolve_med"][cond])
                da = np.asarray(pt_fg_aurc[mname][cond]) - np.asarray(pt_fg_aurc["fusevolve_med"][cond])
                sig_tests[mname][cond] = {
                    "fg_roi_ece_reduction": round(float(de.mean()), 4),
                    "fg_roi_ece_wilcoxon_p": float(stats.wilcoxon(de).pvalue),
                    "fg_roi_aurc_reduction": round(float(da.mean()), 4),
                    "fg_roi_aurc_wilcoxon_p": float(stats.wilcoxon(da).pvalue),
                }

    out_path = PROJECT_ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "UCSF-PDGM (Seed 42 Sealed Test N=99)",
        "conditions": conditions,
        "models": results,
        "paired_wilcoxon_vs_ours": sig_tests,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved foreground/class-wise calibration audit -> {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
