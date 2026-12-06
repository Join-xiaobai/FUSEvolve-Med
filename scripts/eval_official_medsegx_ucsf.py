"""Official MedSegX Reference Track evaluation on UCSF-PDGM FULL 495.

Strict scientific & anti-leakage protocol:
1. Uses exact official MedSegX (Tree MoE Adapter on SAM ViT-B, bottleneck=16, embed=16, experts=4)
   and official checkpoints (sam_vit_b_01ec64.pth + medsegx_vit_b.pth) without modifying upstream weights.
2. Uses a pure-PyTorch torchvision shim to avoid torch/torchvision binary mismatch during import.
3. Explicitly audits & splits metrics into:
   - Full seed=42 test split (N=99)
   - BraTS21-overlap subset (audit transparency: MedSegDB includes BraTS2020)
   - Strict zero-overlap non_brats21 subset (unseen patients guaranteed disjoint from BraTS21)
4. Reports both:
   - Official MedSegX multimask-best protocol (matches upstream evaluate_internal.py)
   - Realistic single-head (mask_idx=0) deployment + voxel-level ECE & AURC + WT HD95
   across clean, drop_t1c, drop_flair, noise_t1c, misalign_flair, and noise_flair.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import types
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusevolve_med.evidential import compute_aurc, compute_ece


def install_pure_torch_vision_shim() -> None:
    """Install lightweight torchvision stub before importing segment_anything so broken C++ ops are bypassed."""
    if "torchvision" in sys.modules:
        return
    tv = types.ModuleType("torchvision")
    tv_ops = types.ModuleType("torchvision.ops")
    tv_boxes = types.ModuleType("torchvision.ops.boxes")
    tv_tf = types.ModuleType("torchvision.transforms")
    tv_tff = types.ModuleType("torchvision.transforms.functional")

    def box_area(boxes: torch.Tensor) -> torch.Tensor:
        return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)

    def batched_nms(boxes: torch.Tensor, scores: torch.Tensor, idxs: torch.Tensor, iou_threshold: float) -> torch.Tensor:
        return torch.argsort(scores, descending=True)

    def resize_fn(img: torch.Tensor, size: List[int], **kwargs: Any) -> torch.Tensor:
        if isinstance(size, int):
            size = [size, size]
        return F.interpolate(img.unsqueeze(0).float(), size=tuple(size), mode="bilinear", align_corners=False).squeeze(0)

    class Resize:
        def __init__(self, size: Any, antialias: bool = True) -> None:
            self.size = (size, size) if isinstance(size, int) else tuple(size)

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return F.interpolate(x.float(), size=self.size, mode="bilinear", align_corners=False)

    tv_boxes.box_area = box_area
    tv_boxes.batched_nms = batched_nms
    tv_ops.boxes = tv_boxes
    tv_tff.resize = resize_fn
    tv_tff.to_pil_image = lambda x: x
    tv_tf.Resize = Resize
    tv_tf.functional = tv_tff
    tv.ops = tv_ops
    tv.transforms = tv_tf

    sys.modules["torchvision"] = tv
    sys.modules["torchvision.ops"] = tv_ops
    sys.modules["torchvision.ops.boxes"] = tv_boxes
    sys.modules["torchvision.transforms"] = tv_tf
    sys.modules["torchvision.transforms.functional"] = tv_tff


def resolve_organ_tuple(organ_name: str, datainfo: Any) -> Tuple[int, int, int, int]:
    l1 = next(datainfo.organ_level_1_map[k] for k, v in datainfo.organ_level_1_dict.items() if organ_name in v)
    l2 = next(datainfo.organ_level_2_map[k] for k, v in datainfo.organ_level_2_dict.items() if organ_name in v)
    l3 = next(datainfo.organ_level_3_map[k] for k, v in datainfo.organ_level_3_dict.items() if organ_name in v)
    l4 = datainfo.task_idx[organ_name]
    return int(l1), int(l2), int(l3), int(l4)


def dice_bin(pred: np.ndarray, target: np.ndarray) -> float:
    inter = float(np.logical_and(pred, target).sum())
    denom = float(pred.sum() + target.sum())
    return 1.0 if denom == 0.0 else (2.0 * inter + 1e-6) / (denom + 1e-6)


def hd95_3d(pred: np.ndarray, target: np.ndarray, spacing: float = 2.0) -> float:
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return 100.0
    pred_b = pred ^ ndimage.binary_erosion(pred)
    targ_b = target ^ ndimage.binary_erosion(target)
    if not pred_b.any():
        pred_b = pred
    if not targ_b.any():
        targ_b = target
    dt_t = ndimage.distance_transform_edt(~targ_b) * spacing
    dt_p = ndimage.distance_transform_edt(~pred_b) * spacing
    dists = np.concatenate([dt_t[pred_b], dt_p[targ_b]])
    return float(np.percentile(dists, 95))


def apply_perturbation(vols: Dict[str, np.ndarray], condition: str, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    out = {k: v.copy() for k, v in vols.items()}
    if condition == "clean":
        return out
    if condition == "drop_t1c":
        del out["t1c"]
        return out
    if condition == "drop_flair":
        del out["flair"]
        return out
    if condition == "noise_t1c":
        out["t1c"] = out["t1c"] + rng.normal(0.0, 1.2, size=out["t1c"].shape).astype(np.float32)
        return out
    if condition == "noise_flair":
        out["flair"] = out["flair"] + rng.normal(0.0, 1.2, size=out["flair"].shape).astype(np.float32)
        return out
    if condition == "misalign_flair":
        out["flair"] = np.roll(out["flair"], shift=(4, -4, 3), axis=(0, 1, 2))
        return out
    raise ValueError(f"Unknown condition: {condition}")


def slice_to_uint8_rgb_256(slc: np.ndarray, img_size: int = 256) -> torch.Tensor:
    nz = slc[slc != 0]
    if nz.size > 16:
        lo, hi = np.percentile(nz, [0.5, 99.5])
    else:
        lo, hi = float(slc.min()), float(slc.max())
    if hi <= lo + 1e-6:
        norm = np.zeros_like(slc, dtype=np.float32)
    else:
        norm = np.clip((slc - lo) / (hi - lo), 0.0, 1.0).astype(np.float32) * 255.0
    t = torch.from_numpy(norm)[None, None, ...]  # (1, 1, H, W)
    t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return t.repeat(1, 3, 1, 1).squeeze(0)  # (3, 256, 256)


@torch.no_grad()
def predict_volume_region(
    model: torch.nn.Module,
    vol: np.ndarray,
    gt_bin: np.ndarray,
    modal_id: int,
    organ_tuple: Tuple[int, int, int, int],
    device: torch.device,
    batch_size: int = 32,
    img_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run official 2D slice-wise MedSegX inference on all foreground axial slices.

    Returns:
        pred_best: (D, H, W) bool using official multimask max-DSC selection per slice
        pred_head0: (D, H, W) bool using fixed head 0 (non-oracle)
        prob_head0: (D, H, W) float32 probability from head 0 (for ECE/AURC)
    """
    d, h, w = gt_bin.shape
    pred_best = np.zeros((d, h, w), dtype=bool)
    pred_head0 = np.zeros((d, h, w), dtype=bool)
    prob_head0 = np.zeros((d, h, w), dtype=np.float32)

    fg_slices = [z for z in range(d) if gt_bin[z].any()]
    if not fg_slices:
        return pred_best, pred_head0, prob_head0

    sx = float(img_size) / float(w)
    sy = float(img_size) / float(h)
    imgs: List[torch.Tensor] = []
    boxes: List[List[float]] = []
    for z in fg_slices:
        ys, xs = np.where(gt_bin[z])
        x0, x1 = float(xs.min()) * sx, float(xs.max() + 1) * sx
        y0, y1 = float(ys.min()) * sy, float(ys.max() + 1) * sy
        imgs.append(slice_to_uint8_rgb_256(vol[z], img_size=img_size))
        boxes.append([x0, y0, x1, y1])

    o1, o2, o3, o4 = organ_tuple
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for start in range(0, len(fg_slices), batch_size):
        end = min(start + batch_size, len(fg_slices))
        bsz = end - start
        img_b = torch.stack(imgs[start:end], dim=0).to(device, non_blocking=True)
        box_b = torch.tensor(boxes[start:end], dtype=torch.float32, device=device)
        modal_b = torch.full((bsz,), modal_id, dtype=torch.long, device=device)
        organ_b = (
            torch.full((bsz,), o1, dtype=torch.long, device=device),
            torch.full((bsz,), o2, dtype=torch.long, device=device),
            torch.full((bsz,), o3, dtype=torch.long, device=device),
            torch.full((bsz,), o4, dtype=torch.long, device=device),
        )
        data = {"img": img_b, "box": box_b, "modal": modal_b, "organ": organ_b}
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            logits = model(data)  # (B, 3, H_out, W_out)
        logits = F.interpolate(logits.float(), size=(h, w), mode="bilinear", align_corners=False)
        probs = torch.sigmoid(logits).cpu().numpy()  # (B, 3, H, W)

        for i, z in enumerate(fg_slices[start:end]):
            gt_z = gt_bin[z]
            prob_head0[z] = probs[i, 0]
            pred_head0[z] = probs[i, 0] > 0.5
            best_d = -1.0
            best_m = pred_head0[z]
            for k in range(probs.shape[1]):
                mk = probs[i, k] > 0.5
                dk = dice_bin(mk, gt_z)
                if dk > best_d:
                    best_d = dk
                    best_m = mk
            pred_best[z] = best_m

    return pred_best, pred_head0, prob_head0


def summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not records:
        return {"n": 0}
    mean_best = [r["mean_best"] for r in records]
    mean_h0 = [r["mean_head0"] for r in records]
    return {
        "n": len(records),
        "dice_mean": float(np.mean(mean_best)),
        "dice_std": float(np.std(mean_best)),
        "wt_mean": float(np.mean([r["wt_best"] for r in records])),
        "tc_mean": float(np.mean([r["tc_best"] for r in records])),
        "et_mean": float(np.mean([r["et_best"] for r in records])),
        "dice_head0_mean": float(np.mean(mean_h0)),
        "wt_head0_mean": float(np.mean([r["wt_head0"] for r in records])),
        "tc_head0_mean": float(np.mean([r["tc_head0"] for r in records])),
        "et_head0_mean": float(np.mean([r["et_head0"] for r in records])),
        "hd95_mean": float(np.mean([r["hd95_wt_best"] for r in records])),
        "hd95_head0_mean": float(np.mean([r["hd95_wt_head0"] for r in records])),
        "ece": float(np.mean([r["ece_wt"] for r in records])),
        "aurc": float(np.mean([r["aurc_wt"] for r in records])),
        "patient_dices": mean_best,
        "patient_dices_head0": mean_h0,
        "case_ids": [r["case_id"] for r in records],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/ucsf_pdgm_full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-cases", type=int, default=0, help="0=all test cases; >0 for smoke test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--run-name", type=str, default="official_medsegx_ucsf_full495_seed42")
    args = parser.parse_args()

    t0 = time.time()
    install_pure_torch_vision_shim()

    medsegx_repo = PROJECT_ROOT / "external_baselines" / "medsegx_nbe2026"
    sys.path.insert(0, str(medsegx_repo))

    from data import datainfo
    from model.medsegx import MedSegX
    from segment_anything.build_sam import sam_model_registry

    sam_ckpt = medsegx_repo / "playground" / "SAM" / "sam_vit_b_01ec64.pth"
    medsegx_ckpt = medsegx_repo / "playground" / "MedSegX" / "medsegx_vit_b.pth"
    assert sam_ckpt.exists(), f"Missing {sam_ckpt}"
    assert medsegx_ckpt.exists(), f"Missing {medsegx_ckpt}"

    device = torch.device(args.device)
    print(f"[MedSegX] Loading SAM ViT-B + MedSegX MoE Adapter on {device}...", flush=True)
    sam_model = sam_model_registry["vit_b"](image_size=256, keep_resolution=True, checkpoint=str(sam_ckpt))
    model = MedSegX(sam_model, bottleneck_dim=16, embedding_dim=16, expert_num=4).to(device)
    ckpt = torch.load(str(medsegx_ckpt), map_location=device, weights_only=False)
    model.load_parameters(ckpt["model"])
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[MedSegX] Loaded successfully | total_params={total_params:,}", flush=True)

    modal_id = int(datainfo.modal_map[datainfo.modal_dict["MRI"]])
    organ_wt = resolve_organ_tuple("BrainWholeTumor", datainfo)
    organ_tc = resolve_organ_tuple("BrainCoreTumor", datainfo)
    organ_et = resolve_organ_tuple("BrainEnhancingTumor", datainfo)
    print(f"[MedSegX] IDs: MRI={modal_id} | WT={organ_wt} | TC={organ_tc} | ET={organ_et}", flush=True)

    data_root = PROJECT_ROOT / args.data_root
    splits = json.loads((data_root / "splits" / "splits_5seed.json").read_text(encoding="utf-8"))
    non_brats_set = set(splits["non_brats21_case_ids"])
    brats_set = set(splits["brats21_case_ids"])
    test_ids: List[str] = list(splits["random_seeds"][str(args.seed)]["test"])
    if args.max_cases > 0:
        test_ids = test_ids[: args.max_cases]

    n_non = sum(1 for c in test_ids if c in non_brats_set)
    n_ovl = sum(1 for c in test_ids if c in brats_set)
    print(
        f"[MedSegX] Evaluating {len(test_ids)} UCSF-PDGM test cases (seed={args.seed}) | "
        f"strict non_brats21={n_non} | brats21_overlap={n_ovl}",
        flush=True,
    )

    conditions = ["clean", "drop_t1c", "drop_flair", "noise_t1c", "misalign_flair", "noise_flair"]
    prep_dir = data_root / "preprocessed"

    # Preload test cases once for speed across all 6 regimes
    cache: Dict[str, Dict[str, np.ndarray]] = {}
    for cid in test_ids:
        z = np.load(prep_dir / f"{cid}.npz")
        cache[cid] = {
            "t1": z["t1"].astype(np.float32),
            "t1c": z["t1c"].astype(np.float32),
            "t2": z["t2"].astype(np.float32),
            "flair": z["flair"].astype(np.float32),
            "mask": z["mask"].astype(np.uint8),
        }

    results_all: Dict[str, Any] = {}
    results_non_brats: Dict[str, Any] = {}
    results_overlap: Dict[str, Any] = {}

    for cond in conditions:
        rng = np.random.default_rng(args.seed + 1000 + conditions.index(cond))
        recs_all: List[Dict[str, Any]] = []
        recs_non: List[Dict[str, Any]] = []
        recs_ovl: List[Dict[str, Any]] = []
        tc0 = time.time()

        for cid in test_ids:
            c = cache[cid]
            mask = c["mask"]
            vols = apply_perturbation(
                {"t1": c["t1"], "t1c": c["t1c"], "t2": c["t2"], "flair": c["flair"]},
                cond,
                rng,
            )
            # Single-modality routing matching standard clinical MRI sequences
            vol_wt = vols["flair"] if "flair" in vols else vols["t2"]
            vol_tc = vols["t1c"] if "t1c" in vols else vols["t1"]
            vol_et = vols["t1c"] if "t1c" in vols else vols["t1"]

            gt_wt = mask > 0
            gt_tc = np.logical_or(mask == 1, mask == 3)
            gt_et = mask == 3

            p_wt_b, p_wt_0, prob_wt = predict_volume_region(
                model, vol_wt, gt_wt, modal_id, organ_wt, device, batch_size=args.batch_size
            )
            p_tc_b, p_tc_0, _ = predict_volume_region(
                model, vol_tc, gt_tc, modal_id, organ_tc, device, batch_size=args.batch_size
            )
            p_et_b, p_et_0, _ = predict_volume_region(
                model, vol_et, gt_et, modal_id, organ_et, device, batch_size=args.batch_size
            )

            wt_b, tc_b, et_b = dice_bin(p_wt_b, gt_wt), dice_bin(p_tc_b, gt_tc), dice_bin(p_et_b, gt_et)
            wt_0, tc_0, et_0 = dice_bin(p_wt_0, gt_wt), dice_bin(p_tc_0, gt_tc), dice_bin(p_et_0, gt_et)

            # Voxel-level calibration & selective risk on WT probability map (2-class bg vs fg)
            p_fg = np.clip(prob_wt.reshape(-1), 1e-6, 1.0 - 1e-6).astype(np.float64)
            probs_2c = np.stack([1.0 - p_fg, p_fg], axis=-1)
            tgt_np = gt_wt.reshape(-1).astype(np.int64)
            unc_np = 1.0 - np.abs(2.0 * p_fg - 1.0)
            err_np = (probs_2c.argmax(axis=-1) != tgt_np).astype(np.float64)
            ece_wt = float(compute_ece(probs_2c, tgt_np, num_bins=15))
            aurc_wt = float(compute_aurc(unc_np, err_np))

            rec = {
                "case_id": cid,
                "is_non_brats21": cid in non_brats_set,
                "wt_best": wt_b,
                "tc_best": tc_b,
                "et_best": et_b,
                "mean_best": (wt_b + tc_b + et_b) / 3.0,
                "wt_head0": wt_0,
                "tc_head0": tc_0,
                "et_head0": et_0,
                "mean_head0": (wt_0 + tc_0 + et_0) / 3.0,
                "hd95_wt_best": hd95_3d(p_wt_b, gt_wt),
                "hd95_wt_head0": hd95_3d(p_wt_0, gt_wt),
                "ece_wt": ece_wt,
                "aurc_wt": aurc_wt,
            }
            recs_all.append(rec)
            if rec["is_non_brats21"]:
                recs_non.append(rec)
            else:
                recs_ovl.append(rec)

        results_all[cond] = summarize_records(recs_all)
        results_non_brats[cond] = summarize_records(recs_non)
        results_overlap[cond] = summarize_records(recs_ovl)
        print(
            f"  MEDSEGX[{cond:14s}] ALL(N={len(recs_all)}): Best={results_all[cond]['dice_mean']:.4f} "
            f"(WT={results_all[cond]['wt_mean']:.3f}/TC={results_all[cond]['tc_mean']:.3f}/ET={results_all[cond]['et_mean']:.3f}) "
            f"Head0={results_all[cond]['dice_head0_mean']:.4f} HD95={results_all[cond]['hd95_mean']:.2f} "
            f"ECE={results_all[cond]['ece']:.4f} AURC={results_all[cond]['aurc']:.4f} | "
            f"NON_BRATS21(N={len(recs_non)}): Best={results_non_brats[cond]['dice_mean']:.4f} "
            f"Head0={results_non_brats[cond]['dice_head0_mean']:.4f} | {time.time()-tc0:.1f}s",
            flush=True,
        )

    out_dir = PROJECT_ROOT / "experiments" / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": "MedSegX (official vit_b, oracle 2D bbox prompt)",
        "note": "Reference Track: 2D single-modality promptable foundation model (uses GT 2D slice bbox prompt; MedSegDB includes BraTS2020 -> non_brats21 is the strict zero-overlap subset).",
        "seed": args.seed,
        "total_params": total_params,
        "elapsed_sec": round(time.time() - t0, 1),
        "test": results_all,
        "test_non_brats21": results_non_brats,
        "test_brats21_overlap": results_overlap,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write concise Markdown summary
    md_lines = [
        f"# Official MedSegX Reference Track — UCSF-PDGM FULL 495 (seed={args.seed})",
        "",
        "> **Reference Track Note**: `MedSegX` (`vit_b`, `94.6M` params) is a 2D promptable medical foundation model requiring per-slice ground-truth 2D bounding-box prompts (unlike fully automatic 3D multimodal models). Because `MedSegDB` includes `BraTS2020`, we strictly partition results into `All Test` (`N={n_all}`), `BraTS21 Overlap` (`N={n_ovl}`), and **Strict Zero-Overlap `non_brats21` (`N={n_non}`)**.".format(
            n_all=len(test_ids), n_ovl=n_ovl, n_non=n_non
        ),
        "",
        "| Condition | All Best-3 Dice (WT/TC/ET) | All Head-0 Dice | Non-BraTS21 Best-3 Dice | Non-BraTS21 Head-0 Dice | All HD95 | All ECE | All AURC |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cond in conditions:
        a = results_all[cond]
        nb = results_non_brats[cond]
        md_lines.append(
            f"| `{cond}` | **{a['dice_mean']:.4f}** ({a['wt_mean']:.3f}/{a['tc_mean']:.3f}/{a['et_mean']:.3f}) | "
            f"{a['dice_head0_mean']:.4f} | **{nb['dice_mean']:.4f}** | {nb['dice_head0_mean']:.4f} | "
            f"{a['hd95_mean']:.2f} | {a['ece']:.4f} | {a['aurc']:.4f} |"
        )
    summary_path = PROJECT_ROOT / "experiments" / f"{args.run_name}_summary.md"
    summary_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[DONE] Saved MedSegX Reference Track -> {out_dir / 'metrics.json'} & {summary_path}", flush=True)


if __name__ == "__main__":
    main()
