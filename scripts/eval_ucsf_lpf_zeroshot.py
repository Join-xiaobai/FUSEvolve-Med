#!/usr/bin/env python3
"""Zero-shot downstream verification of A_ij^LPF on frozen trained UCSF-PDGM V2.4.3 models.

Evaluates frozen seed=42 models (zero retraining!) across all N=99 sealed-test UCSF-PDGM
patients under 5 UNSEEN realistic perturbation regimes never encountered during training:
  1. rician_t1c       : True MRI magnitude Rician noise on T1c (sigma=1.5)
  2. laplace_t1c      : Heavy-tailed impulsive Laplace noise on T1c (sigma=1.5)
  3. speckle_t1c      : Multiplicative signal-dependent Speckle noise on T1c (sigma=1.0)
  4. local_elastic_fl : Zero-global-shift smooth 3D non-rigid elastic deformation on FLAIR (RMS=5 vox)
  5. rigid_rot_tr_fl  : 3D rigid head motion on FLAIR (10 deg rotation + 4 vox border-padded shift)

Compares:
  - FUSEvolve-Med (V2.4.3, use_lpf=True)
  - FUSEvolve-Med (use_lpf=False toggle at inference -> directly isolates LPF contribution!)
  - fixed_gated, smmf_style, static_evidential, fixed_early (frozen seed=42 checkpoints)

Records per-patient BraTS Mean Dice, paired Wilcoxon p-values, measured A_ij^LPF vs A_ij^raw
on perturbed edges, and dominant discrete topology operator transitions.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats
import torch
import torch.nn.functional as F

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from fusevolve_med.seg3d import FUSEvolveSeg3D
from train_ucsf_pdgm import dice_binary
from eval_lpf_alignment_validation import (
    apply_geometric_warp,
    apply_noise,
    make_base_grid,
)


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


def brats_mean_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    wt = dice_binary(pred > 0, gt > 0)
    tc = dice_binary((pred == 1) | (pred == 3), (gt == 1) | (gt == 3))
    et = dice_binary(pred == 3, gt == 3)
    return float((wt + tc + et) / 3.0)


def apply_unseen_ucsf_perturbation(
    vols: Dict[str, np.ndarray],
    cond: str,
    device: torch.device,
    seed: int,
) -> Dict[str, np.ndarray]:
    out = {k: v.copy() for k, v in vols.items()}
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    if cond in ("rician_t1c", "laplace_t1c", "speckle_t1c"):
        arr = out["t1c"]
        t_z = torch.from_numpy(arr[None, None, ...]).to(device)
        # Reconstruct non-negative magnitude proxy on foreground for physically consistent Rician noise
        fg = np.abs(arr) > 1e-4
        if np.any(fg):
            min_v = float(arr[fg].min())
            mag = np.where(fg, np.maximum(arr - min_v + 0.5, 0.0), 0.0).astype(np.float32)
        else:
            mag = np.maximum(arr, 0.0).astype(np.float32)
        t_mag = torch.from_numpy(mag[None, None, ...]).to(device)
        if cond == "rician_t1c":
            pert = apply_noise(t_z, t_mag, "rician", 1.5, g)
            # Zero-out background outside brain support to match skull-stripped UCSF preprocessing
            pert_np = pert[0, 0].cpu().numpy()
            pert_np[~fg] = 0.0
            out["t1c"] = pert_np.astype(np.float32)
        elif cond == "laplace_t1c":
            pert = apply_noise(t_z, t_mag, "laplace", 1.5, g)
            out["t1c"] = pert[0, 0].cpu().numpy().astype(np.float32)
        elif cond == "speckle_t1c":
            pert = apply_noise(t_z, t_mag, "speckle", 1.0, g)
            out["t1c"] = pert[0, 0].cpu().numpy().astype(np.float32)

    elif cond in ("local_elastic_flair", "rigid_rot_trans_flair"):
        arr = out["flair"]
        t_z = torch.from_numpy(arr[None, None, ...]).to(device)
        grid = make_base_grid(arr.shape, device)
        if cond == "local_elastic_flair":
            pert = apply_geometric_warp(t_z, grid, "local_elastic", 5.0, g)
        else:
            pert = apply_geometric_warp(t_z, grid, "rigid_rot_trans", 5.5, g)
        out["flair"] = pert[0, 0].cpu().numpy().astype(np.float32)

    return out


@torch.no_grad()
def eval_case(
    model: FUSEvolveSeg3D,
    vols: Dict[str, np.ndarray],
    metas: Dict[str, np.ndarray],
    patch_size: Tuple[int, int, int],
    device: torch.device,
    target_mod: str,
) -> Dict[str, Any]:
    spatial_keys = ["t1", "t1c", "t2", "flair"]
    orig_shape = vols["t1"].shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - orig_shape[0])
    pad_h = max(0, ph - orig_shape[1])
    pad_w = max(0, pw - orig_shape[2])

    padded = {
        k: np.pad(vols[k], ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        for k in spatial_keys
    }
    D, H, W = padded["t1"].shape
    prob_acc = np.zeros((4, D, H, W), dtype=np.float32)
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

    align_vals: List[float] = []
    op_counter: Counter = Counter()

    for z0 in starts(D, pd):
        for y0 in starts(H, ph):
            for x0 in starts(W, pw):
                patch_np = {k: padded[k][z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] for k in spatial_keys}
                brain_frac = float(np.mean(np.abs(patch_np["t1"]) > 1e-4))
                mod_t = {k: torch.from_numpy(patch_np[k][None, None, ...]).to(device) for k in spatial_keys}
                mod_t["clinical"] = clin_t
                out = model(mod_t, meta_vecs=meta_t, hard_topology=True)
                prob_acc[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += out.probs[0].float().cpu().numpy()
                cnt_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0
                if brain_frac > 0.10:
                    for (m1, m2), aval in out.alignments.items():
                        if target_mod in (m1, m2) and "clinical" not in (m1, m2):
                            align_vals.append(float(aval.float().mean().item()))
                    if out.topology is not None and out.topology.readable_graph:
                        for edge_str, op_name in out.topology.readable_graph.items():
                            parts = edge_str.split("<->")
                            if len(parts) == 2 and target_mod in parts and "clinical" not in parts:
                                op_counter[op_name] += 1

    prob_acc /= np.maximum(cnt_acc[None, ...], 1.0)
    d0, h0, w0 = orig_shape
    pred = np.argmax(prob_acc[:, :d0, :h0, :w0], axis=0)
    return {
        "pred": pred,
        "mean_align": float(np.mean(align_vals)) if align_vals else 0.0,
        "op_counts": dict(op_counter),
    }


def load_model(mode: str, ckpt_path: pathlib.Path, device: torch.device, use_lpf: bool = True) -> FUSEvolveSeg3D:
    kwargs: Dict[str, Any] = dict(
        mode=mode,
        num_classes=4,
        base_ch=24,
        tabular_dim=8,
    )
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
    if hasattr(model, "alignment_estimator"):
        model.alignment_estimator.use_lpf = bool(use_lpf)
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/ucsf_pdgm_full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="experiments/runs/lpf_alignment_validation/ucsf_zeroshot.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = PROJECT_ROOT / args.data_root
    data_dir = next((p for p in sorted(data_root.glob("preprocessed*")) if p.is_dir()), data_root / "preprocessed")
    splits = json.loads((data_root / "splits" / "splits_5seed.json").read_text(encoding="utf-8"))
    test_ids: List[str] = list(splits["random_seeds"][str(args.seed)]["test"])
    print(f"[UCSF ZERO-SHOT] N={len(test_ids)} sealed-test patients on {device}", flush=True)

    model_specs = [
        ("fusevolve_med_lpf", "fusevolve_med", "experiments/runs/ucsf_full495_v243_fusevolve_med_seed42/best.pt", True),
        ("fusevolve_med_raw_toggle", "fusevolve_med", "experiments/runs/ucsf_full495_v243_fusevolve_med_seed42/best.pt", False),
        ("fixed_gated", "fixed_gated", "experiments/runs/ucsf_full495_fixed_gated_seed42/best.pt", True),
        ("smmf_style", "smmf_style", "experiments/runs/ucsf_full495_smmf_style_seed42/best.pt", True),
        ("static_evidential", "static_evidential", "experiments/runs/ucsf_full495_static_evidential_seed42/best.pt", True),
        ("fixed_early", "fixed_early", "experiments/runs/ucsf_full495_fixed_early_seed42/best.pt", True),
    ]

    conditions = [
        ("rician_t1c", "t1c"),
        ("laplace_t1c", "t1c"),
        ("speckle_t1c", "t1c"),
        ("local_elastic_flair", "flair"),
        ("rigid_rot_trans_flair", "flair"),
    ]

    # Preload cases into RAM (99 npz files ~300 MB total -> ultra fast!)
    cases = [load_ucsf_case(data_dir, cid) for cid in test_ids]
    print(f"  [LOADED] {len(cases)} UCSF cases in {time.time() - t0:.1f}s", flush=True)

    # Pre-generate exact deterministic perturbed volumes per condition so every model sees identical inputs
    pert_by_cond: Dict[str, List[Dict[str, np.ndarray]]] = {}
    for c_idx, (cond, _) in enumerate(conditions):
        plist = []
        for p_idx, c in enumerate(cases):
            vols = {m: c[m] for m in ("t1", "t1c", "t2", "flair")}
            vols["clinical"] = c["clinical"]
            plist.append(apply_unseen_ucsf_perturbation(vols, cond, device, seed=args.seed * 10000 + c_idx * 1000 + p_idx))
        pert_by_cond[cond] = plist

    results: Dict[str, Any] = {}
    per_patient_dices: Dict[str, Dict[str, List[float]]] = {}

    for mname, mode, rel_ckpt, use_lpf in model_specs:
        ckpt_path = PROJECT_ROOT / rel_ckpt
        if not ckpt_path.exists():
            print(f"  [SKIP] Missing {ckpt_path}", flush=True)
            continue
        tm = time.time()
        model = load_model(mode, ckpt_path, device, use_lpf=use_lpf)
        results[mname] = {}
        per_patient_dices[mname] = {}

        for cond, target_mod in conditions:
            dices: List[float] = []
            aligns: List[float] = []
            op_tot: Counter = Counter()
            for p_idx, c in enumerate(cases):
                metas = {m: c[f"meta_{m}"] for m in ("t1", "t1c", "t2", "flair")}
                metas["clinical"] = np.array([0, 0, 0, 0, 1, 1, 0, 1], dtype=np.float32)
                ev = eval_case(model, pert_by_cond[cond][p_idx], metas, (64, 64, 64), device, target_mod)
                dices.append(brats_mean_dice(ev["pred"], c["mask"]))
                aligns.append(ev["mean_align"])
                op_tot.update(ev["op_counts"])

            tot_ops = max(sum(op_tot.values()), 1)
            op_pct = {k: round(100.0 * v / tot_ops, 1) for k, v in op_tot.most_common()}
            results[mname][cond] = {
                "mean_dice": round(float(np.mean(dices)), 4),
                "std_dice": round(float(np.std(dices)), 4),
                "mean_target_align": round(float(np.mean(aligns)), 4),
                "op_pct": op_pct,
            }
            per_patient_dices[mname][cond] = dices
        all_means = [results[mname][c]["mean_dice"] for c, _ in conditions]
        results[mname]["unseen_5cond_mean_dice"] = round(float(np.mean(all_means)), 4)
        print(
            f"  [MODEL {mname:24s}] 5-unseen mean={results[mname]['unseen_5cond_mean_dice']:.4f} | "
            + " ".join(f"{c[:6]}={results[mname][c]['mean_dice']:.4f}(A={results[mname][c]['mean_target_align']:.3f})" for c, _ in conditions)
            + f" ({time.time() - tm:.1f}s)",
            flush=True,
        )
        del model
        torch.cuda.empty_cache()

    # Paired Wilcoxon significance tests vs fusevolve_med_lpf (patient-level N=99)
    sig_tests: Dict[str, Any] = {}
    if "fusevolve_med_lpf" in per_patient_dices:
        ours_5 = np.mean([per_patient_dices["fusevolve_med_lpf"][c] for c, _ in conditions], axis=0)
        for mname in per_patient_dices:
            if mname == "fusevolve_med_lpf":
                continue
            comp_5 = np.mean([per_patient_dices[mname][c] for c, _ in conditions], axis=0)
            diff = ours_5 - comp_5
            w = stats.wilcoxon(diff)
            sig_tests[mname] = {
                "overall_5cond_delta_mean": round(float(diff.mean()), 4),
                "overall_5cond_wilcoxon_p": float(w.pvalue),
                "per_cond": {},
            }
            for c, _ in conditions:
                d_c = np.asarray(per_patient_dices["fusevolve_med_lpf"][c]) - np.asarray(per_patient_dices[mname][c])
                wc = stats.wilcoxon(d_c)
                sig_tests[mname]["per_cond"][c] = {
                    "delta_mean": round(float(d_c.mean()), 4),
                    "wilcoxon_p": float(wc.pvalue),
                }

    out_path = pathlib.Path(args.out_json)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "UCSF-PDGM (Zero-Shot Unseen Perturbations, Seed 42 Sealed Test N=99)",
        "n_patients": len(test_ids),
        "conditions": [c for c, _ in conditions],
        "models": results,
        "paired_wilcoxon_vs_ours": sig_tests,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved UCSF zero-shot results -> {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
