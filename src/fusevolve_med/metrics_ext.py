"""Extended medical segmentation, topology Policy Regret, and clinical subgroup metrics.

Implements clinical segmentation and reliability benchmark metrics:
- 3D/2D Lesion-wise F1 (connected-component detection Precision/Recall/F1, ISLES/BraTS standard)
- Policy Regret relative to per-condition brute-force oracle topology
- Clinical subgroup stratification (WHO Grade II/III/IV, IDH status, BraTS21 vs strict non_brats21)
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy import ndimage


def compute_lesion_f1(
    pred_bin: np.ndarray,
    gt_bin: np.ndarray,
    min_voxels: int = 3,
    iou_threshold: float = 0.05,
) -> Dict[str, float]:
    """Compute connected-component lesion-wise Precision, Recall, and F1 (2D or 3D).

    Matches each ground-truth connected lesion with overlapping predicted components
    using one-to-one greedy IoU matching (ISLES 2022 / lesion-detection standard).
    """
    pred_b = np.asarray(pred_bin, dtype=bool)
    gt_b = np.asarray(gt_bin, dtype=bool)
    structure = np.ones((3,) * pred_b.ndim, dtype=int)

    gt_lbl, n_gt_raw = ndimage.label(gt_b, structure=structure)
    pred_lbl, n_pred_raw = ndimage.label(pred_b, structure=structure)

    gt_ids = [i for i in range(1, n_gt_raw + 1) if int((gt_lbl == i).sum()) >= min_voxels]
    pred_ids = [j for j in range(1, n_pred_raw + 1) if int((pred_lbl == j).sum()) >= min_voxels]

    if not gt_ids and not pred_ids:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if not gt_ids:
        return {"f1": 0.0, "precision": 0.0, "recall": 1.0, "tp": 0, "fp": len(pred_ids), "fn": 0}
    if not pred_ids:
        return {"f1": 0.0, "precision": 1.0, "recall": 0.0, "tp": 0, "fp": 0, "fn": len(gt_ids)}

    gt_sizes = {i: int((gt_lbl == i).sum()) for i in gt_ids}
    pred_sizes = {j: int((pred_lbl == j).sum()) for j in pred_ids}

    # Fast overlap extraction only on foreground intersection voxels
    both = (gt_lbl > 0) & (pred_lbl > 0)
    pairs: Dict[Tuple[int, int], int] = {}
    if both.any():
        g_vals = gt_lbl[both]
        p_vals = pred_lbl[both]
        stacked = np.stack([g_vals, p_vals], axis=1)
        uniq, counts = np.unique(stacked, axis=0, return_counts=True)
        for (gi, pj), cnt in zip(uniq.tolist(), counts.tolist()):
            if gi in gt_sizes and pj in pred_sizes:
                pairs[(gi, pj)] = int(cnt)

    candidates: List[Tuple[float, int, int]] = []
    for (gi, pj), inter in pairs.items():
        union = gt_sizes[gi] + pred_sizes[pj] - inter
        iou = inter / max(union, 1)
        if iou >= iou_threshold:
            candidates.append((iou, gi, pj))
    candidates.sort(reverse=True)

    matched_g = set()
    matched_p = set()
    for _, gi, pj in candidates:
        if gi not in matched_g and pj not in matched_p:
            matched_g.add(gi)
            matched_p.add(pj)

    tp = len(matched_g)
    fp = len(pred_ids) - tp
    fn = len(gt_ids) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "f1": float(f1),
        "precision": float(prec),
        "recall": float(rec),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def compute_policy_regret(
    model_scores: Mapping[str, Mapping[str, float]],
    conditions: Sequence[str],
    oracle_candidates: Sequence[str],
) -> Dict[str, Any]:
    """Compute per-condition and mean Policy Regret against per-condition brute-force oracle.

    Regret(model, c) = max_{b in oracle_candidates} score(b, c) - score(model, c).
    Lower is better (0.0 means model matches or beats the per-condition oracle; negative means it
    exceeds all fixed candidate topologies via adaptive sample-level rewiring).
    """
    oracle_best: Dict[str, Tuple[str, float]] = {}
    for cond in conditions:
        best_name = ""
        best_val = -1e9
        for cand in oracle_candidates:
            if cand in model_scores and cond in model_scores[cand]:
                v = float(model_scores[cand][cond])
                if v > best_val:
                    best_val = v
                    best_name = cand
        oracle_best[cond] = (best_name, best_val)

    out_models: Dict[str, Dict[str, Any]] = {}
    for m_name, cond_map in model_scores.items():
        per_cond_raw: Dict[str, float] = {}
        per_cond_clipped: Dict[str, float] = {}
        for cond in conditions:
            if cond not in cond_map or not oracle_best[cond][0]:
                continue
            gap = oracle_best[cond][1] - float(cond_map[cond])
            per_cond_raw[cond] = round(gap, 4)
            per_cond_clipped[cond] = round(max(0.0, gap), 4)
        out_models[m_name] = {
            "mean_regret_clipped": round(float(np.mean(list(per_cond_clipped.values()))), 4) if per_cond_clipped else None,
            "mean_regret_signed": round(float(np.mean(list(per_cond_raw.values()))), 4) if per_cond_raw else None,
            "per_condition_clipped": per_cond_clipped,
            "per_condition_signed": per_cond_raw,
        }
    return {
        "oracle_candidates": list(oracle_candidates),
        "oracle_per_condition": {c: {"best_candidate": b, "score": round(v, 4)} for c, (b, v) in oracle_best.items()},
        "models": out_models,
    }


def compute_subgroup_breakdown(
    patient_dices: Sequence[float],
    case_ids: Sequence[str],
    case_meta: Mapping[str, Mapping[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Stratify patient-level Dice by WHO Grade, IDH status, and BraTS21 overlap."""
    groups: Dict[str, List[float]] = {
        "WHO_Grade_4": [],
        "WHO_Grade_3": [],
        "WHO_Grade_2": [],
        "IDH_wildtype": [],
        "IDH_mutant": [],
        "BraTS21_overlap": [],
        "Non_BraTS21_zero_overlap": [],
    }
    for cid, score in zip(case_ids, patient_dices):
        meta = case_meta.get(cid, {})
        g = meta.get("who_grade")
        if g == 4:
            groups["WHO_Grade_4"].append(float(score))
        elif g == 3:
            groups["WHO_Grade_3"].append(float(score))
        elif g == 2:
            groups["WHO_Grade_2"].append(float(score))

        idh = str(meta.get("idh", "")).lower()
        if "wildtype" in idh:
            groups["IDH_wildtype"].append(float(score))
        elif "mut" in idh:
            groups["IDH_mutant"].append(float(score))

        if meta.get("brats21_id"):
            groups["BraTS21_overlap"].append(float(score))
        else:
            groups["Non_BraTS21_zero_overlap"].append(float(score))

    summary: Dict[str, Dict[str, Any]] = {}
    for k, vals in groups.items():
        if vals:
            summary[k] = {
                "n": len(vals),
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }
        else:
            summary[k] = {"n": 0, "mean": None, "std": None}
    return summary
