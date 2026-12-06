"""Export lightweight 2D axial slice comparisons across 5 UCSF-PDGM models for Fig. 7.

Runs on CPU or GPU using sealed-test seed=42 checkpoints and exact
evaluate_split perturbation RNG so exported predictions match Table 4 metrics.json.
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from fusevolve_med.seg3d import FUSEvolveSeg3D
from train_ucsf_pdgm import apply_perturbation, dice_binary, sliding_window_predict


CASES: List[Tuple[str, str]] = [
    ("UCSF-PDGM-0160", "misalign_flair"),
    ("UCSF-PDGM-0207", "drop_t1c"),
    ("UCSF-PDGM-0048", "noise_t1c"),
]

MODELS: List[Tuple[str, str, str, Dict[str, Any]]] = [
    ("fixed_early", "fixed_early", "ucsf_full495_fixed_early_seed42", {}),
    ("fixed_gated", "fixed_gated", "ucsf_full495_fixed_gated_seed42", {}),
    ("smmf_style", "smmf_style", "ucsf_full495_smmf_style_seed42", {}),
    ("static_evidential", "static_evidential", "ucsf_full495_static_evidential_seed42", {}),
    (
        "fusevolve_med",
        "fusevolve_med",
        "ucsf_full495_v243_fusevolve_med_seed42",
        {"aux_mod_cap": 0.60, "conflict_damping": 0.02, "rel_floor": 0.65},
    ),
]


def load_perturbed_case(
    data_dir: pathlib.Path, test_ids: List[str], target_cid: str, cond: str, seed: int = 42
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray]:
    """Advance RNG identically to evaluate_split so stochastic noise matches metrics.json."""
    rng = np.random.default_rng(seed)
    for cid in test_ids:
        z = np.load(data_dir / f"{cid}.npz")
        raw_vols = {
            "t1": z["t1"].astype(np.float32),
            "t1c": z["t1c"].astype(np.float32),
            "t2": z["t2"].astype(np.float32),
            "flair": z["flair"].astype(np.float32),
            "clinical": z["clin_full"].astype(np.float32),
        }
        gt = z["mask"].astype(np.uint8)
        pert = apply_perturbation(raw_vols, cond, rng)
        if cid == target_cid:
            metas = {
                "t1": z["meta_t1"].astype(np.float32),
                "t1c": z["meta_t1c"].astype(np.float32),
                "t2": z["meta_t2"].astype(np.float32),
                "flair": z["meta_flair"].astype(np.float32),
                "clinical": np.array([0, 0, 0, 0, 1, 1, 0, 1], dtype=np.float32),
            }
            return raw_vols, pert, metas, gt
        # Advance ROI subsample RNG draw identically to evaluate_split (size=4000)
        # Note: evaluate_split uses rng.choice AFTER inference, only needed for exact match on noise_t1c
        roi_n = int(((gt > 0) | (raw_vols["t1"] != 0)).sum())
        if roi_n > 4000:
            _ = rng.choice(roi_n, size=4000, replace=False)
    raise ValueError(f"Case {target_cid} not found in test_ids")


def choose_best_axial_slice(gt: np.ndarray) -> int:
    # Favor slices with rich ET + TC + WT representation
    scores = (
        (gt > 0).sum(axis=(1, 2)).astype(np.float64)
        + 2.0 * ((gt == 1) | (gt == 3)).sum(axis=(1, 2)).astype(np.float64)
        + 3.0 * (gt == 3).sum(axis=(1, 2)).astype(np.float64)
    )
    return int(np.argmax(scores))


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(12, max(4, torch.get_num_threads())))
    print(f"[Fig7 Export] device={device} threads={torch.get_num_threads()}", flush=True)

    data_root = PROJECT_ROOT / "data" / "ucsf_pdgm_full"
    data_dir = data_root / "preprocessed"
    splits = json.loads((data_root / "splits" / "splits_5seed.json").read_text(encoding="utf-8"))
    test_ids: List[str] = splits["random_seeds"]["42"]["test"]

    out_dir = PROJECT_ROOT / "experiments" / "runs" / "fig7_qualitative"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Preload 3 perturbed volumes
    case_payloads: Dict[str, Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], np.ndarray, int]] = {}
    for cid, cond in CASES:
        raw_vols, pert, metas, gt = load_perturbed_case(data_dir, test_ids, cid, cond, seed=42)
        z_idx = choose_best_axial_slice(gt)
        case_payloads[f"{cid}__{cond}"] = (raw_vols, pert, metas, gt, z_idx)
        print(f"  Loaded {cid} [{cond}] shape={gt.shape} z_star={z_idx} tumor_px={(gt[z_idx]>0).sum()}", flush=True)

    arrays: Dict[str, np.ndarray] = {}
    meta_out: Dict[str, Any] = {"cases": []}

    for cid, cond in CASES:
        key = f"{cid}__{cond}"
        raw_vols, pert, metas, gt, z_idx = case_payloads[key]
        arrays[f"{key}__t1c_clean"] = raw_vols["t1c"][z_idx].astype(np.float32)
        arrays[f"{key}__flair_clean"] = raw_vols["flair"][z_idx].astype(np.float32)
        arrays[f"{key}__t2_clean"] = raw_vols["t2"][z_idx].astype(np.float32)
        if "t1c" in pert:
            arrays[f"{key}__t1c_pert"] = pert["t1c"][z_idx].astype(np.float32)
        if "flair" in pert:
            arrays[f"{key}__flair_pert"] = pert["flair"][z_idx].astype(np.float32)
        arrays[f"{key}__gt"] = gt[z_idx].astype(np.uint8)
        meta_out["cases"].append({"case_id": cid, "condition": cond, "key": key, "z_idx": z_idx, "models": {}})

    for m_key, mode, run_dir, extra_kw in MODELS:
        ckpt_path = PROJECT_ROOT / "experiments" / "runs" / run_dir / "best.pt"
        model = FUSEvolveSeg3D(mode=mode, num_classes=4, base_ch=24, tabular_dim=8, **extra_kw).to(device)
        for mk in ("t1", "t1c", "t2", "flair"):
            model.encoder._get_adapter(mk, device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state)
        model.eval()
        print(f"[Model] Loaded {m_key} from {run_dir}", flush=True)

        for idx_c, (cid, cond) in enumerate(CASES):
            t_c = time.time()
            key = f"{cid}__{cond}"
            _, pert, metas, gt, z_idx = case_payloads[key]
            probs, unc, graph, prof = sliding_window_predict(model, pert, metas, (64, 64, 64), device)
            pred = probs.argmax(axis=0).astype(np.uint8)
            wt = dice_binary(pred > 0, gt > 0)
            tc = dice_binary((pred == 1) | (pred == 3), (gt == 1) | (gt == 3))
            et = dice_binary(pred == 3, gt == 3)
            mean_d = (wt + tc + et) / 3.0
            arrays[f"{key}__pred__{m_key}"] = pred[z_idx].astype(np.uint8)
            arrays[f"{key}__unc__{m_key}"] = unc[z_idx].astype(np.float32)
            meta_out["cases"][idx_c]["models"][m_key] = {
                "dice_mean": round(float(mean_d), 4),
                "wt_dice": round(float(wt), 4),
                "tc_dice": round(float(tc), 4),
                "et_dice": round(float(et), 4),
                "slice_unc_mean": round(float(unc[z_idx].mean()), 4),
                "slice_unc_max": round(float(unc[z_idx].max()), 4),
                "graph": graph,
                "reliability": prof.get("reliability", {}),
            }
            print(
                f"  {m_key:18s} | {cid} [{cond:14s}] Dice={mean_d:.4f} (WT={wt:.3f}/TC={tc:.3f}/ET={et:.3f}) "
                f"u_max={unc[z_idx].max():.3f} | {time.time()-t_c:.1f}s",
                flush=True,
            )

    np.savez_compressed(out_dir / "fig7_slices.npz", **arrays)
    (out_dir / "fig7_meta.json").write_text(json.dumps(meta_out, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_dir / 'fig7_slices.npz'} & fig7_meta.json in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
