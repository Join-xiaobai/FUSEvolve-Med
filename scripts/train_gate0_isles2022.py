"""Gate 0 ISLES 2022 3D multimodal segmentation pilot trainer & stress-test evaluator.

Trains a selected fusion mode on ISLES 2022 preprocessed volumes and evaluates full-volume
sliding-window inference across 6 clinical perturbation regimes:
  clean, drop_flair, drop_dwi, noise_flair, misalign_flair, noise_dwi
Reporting patient-level Dice, HD95, Lesion-F1, voxel-level ECE, AURC, and learned topology stats.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import ndimage
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusevolve_med.evidential import compute_aurc, compute_ece
from fusevolve_med.seg3d import FUSEvolveSeg3D, evidential_seg3d_loss


def pad_or_crop_3d(arr: np.ndarray, target: Tuple[int, int, int], center: Tuple[int, int, int] | None = None) -> np.ndarray:
    d, h, w = arr.shape
    td, th, tw = target
    pad_d = max(0, td - d)
    pad_h = max(0, th - h)
    pad_w = max(0, tw - w)
    if pad_d or pad_h or pad_w:
        arr = np.pad(
            arr,
            ((pad_d // 2, pad_d - pad_d // 2), (pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2)),
            mode="constant",
            constant_values=0,
        )
        d, h, w = arr.shape
    if center is None:
        z0 = (d - td) // 2
        y0 = (h - th) // 2
        x0 = (w - tw) // 2
    else:
        cz, cy, cx = center
        z0 = int(np.clip(cz - td // 2, 0, d - td))
        y0 = int(np.clip(cy - th // 2, 0, h - th))
        x0 = int(np.clip(cx - tw // 2, 0, w - tw))
    return arr[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw]


class ISLESPatchDataset(Dataset):
    """Loads preprocessed ISLES 2022 .npz volumes into RAM (~300 MB total) and samples 3D patches."""

    def __init__(
        self,
        data_dir: pathlib.Path,
        case_ids: List[str],
        patch_size: Tuple[int, int, int] = (64, 64, 48),
        patches_per_epoch_mult: int = 2,
        augment_corruptions: bool = True,
        seed: int = 42,
    ) -> None:
        self.patch_size = patch_size
        self.mult = patches_per_epoch_mult
        self.augment_corruptions = augment_corruptions
        self.rng = np.random.default_rng(seed)
        self.cases: List[Dict[str, Any]] = []
        for cid in case_ids:
            z = np.load(data_dir / f"{cid}.npz")
            mask = z["mask"].astype(np.uint8)
            pos = np.argwhere(mask > 0)
            self.cases.append(
                {
                    "case_id": cid,
                    "dwi": z["dwi"].astype(np.float32),
                    "adc": z["adc"].astype(np.float32),
                    "flair": z["flair"].astype(np.float32),
                    "mask": mask,
                    "pos": pos,
                    "meta_dwi": z["meta_dwi"].astype(np.float32),
                    "meta_adc": z["meta_adc"].astype(np.float32),
                    "meta_flair": z["meta_flair"].astype(np.float32),
                }
            )

    def __len__(self) -> int:
        return len(self.cases) * self.mult

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        c = self.cases[idx % len(self.cases)]
        shape = c["mask"].shape
        if len(c["pos"]) > 0 and self.rng.random() < 0.7:
            pt = c["pos"][self.rng.integers(0, len(c["pos"]))]
            jitter = self.rng.integers(-8, 9, size=3)
            center = tuple(int(np.clip(pt[k] + jitter[k], 0, shape[k] - 1)) for k in range(3))
        else:
            center = tuple(int(self.rng.integers(0, shape[k])) for k in range(3))

        dwi = pad_or_crop_3d(c["dwi"], self.patch_size, center)
        adc = pad_or_crop_3d(c["adc"], self.patch_size, center)
        flair = pad_or_crop_3d(c["flair"], self.patch_size, center)
        mask = pad_or_crop_3d(c["mask"], self.patch_size, center)

        # Random 3D axis flips
        for axis in (0, 1, 2):
            if self.rng.random() < 0.5:
                dwi = np.flip(dwi, axis=axis).copy()
                adc = np.flip(adc, axis=axis).copy()
                flair = np.flip(flair, axis=axis).copy()
                mask = np.flip(mask, axis=axis).copy()

        # Mild corruption exposure during training so reliability & alignment estimators see degraded signals
        qual_dwi = 0.90
        qual_adc = 0.90
        qual_flair = 0.90
        if self.augment_corruptions:
            roll = self.rng.random()
            if roll < 0.15:
                flair = flair + self.rng.normal(0.0, 1.0, size=flair.shape).astype(np.float32)
                qual_flair = 0.20
            elif roll < 0.30:
                shift = tuple(int(v) for v in self.rng.integers(-6, 7, size=3))
                flair = np.roll(flair, shift=shift, axis=(0, 1, 2))
                qual_flair = 0.85
            elif roll < 0.40:
                dwi = dwi + self.rng.normal(0.0, 1.0, size=dwi.shape).astype(np.float32)
                qual_dwi = 0.20
            elif roll < 0.45:
                adc = adc + self.rng.normal(0.0, 1.0, size=adc.shape).astype(np.float32)
                qual_adc = 0.20

        return {
            "dwi": torch.from_numpy(dwi[None, ...]),
            "adc": torch.from_numpy(adc[None, ...]),
            "flair": torch.from_numpy(flair[None, ...]),
            "mask": torch.from_numpy(mask.astype(np.int64)),
            "meta_dwi": torch.from_numpy(c["meta_dwi"]),
            "meta_adc": torch.from_numpy(c["meta_adc"]),
            "meta_flair": torch.from_numpy(c["meta_flair"]),
            "qual_dwi": torch.tensor(qual_dwi, dtype=torch.float32),
            "qual_adc": torch.tensor(qual_adc, dtype=torch.float32),
            "qual_flair": torch.tensor(qual_flair, dtype=torch.float32),
        }


def apply_perturbation(
    vols: Dict[str, np.ndarray],
    condition: str,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray]:
    out = {k: v.copy() for k, v in vols.items()}
    if condition == "clean":
        return out
    if condition == "drop_flair":
        del out["flair"]
        return out
    if condition == "drop_dwi":
        del out["dwi"]
        return out
    if condition == "noise_flair":
        out["flair"] = out["flair"] + rng.normal(0.0, 1.5, size=out["flair"].shape).astype(np.float32)
        return out
    if condition == "misalign_flair":
        out["flair"] = np.roll(out["flair"], shift=(6, 6, 4), axis=(0, 1, 2))
        return out
    if condition == "noise_dwi":
        out["dwi"] = out["dwi"] + rng.normal(0.0, 1.5, size=out["dwi"].shape).astype(np.float32)
        return out
    raise ValueError(f"Unknown condition: {condition}")


def compute_hd95_mm(pred: np.ndarray, gt: np.ndarray, spacing: float = 2.0) -> float:
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    if not pred_b.any() and not gt_b.any():
        return 0.0
    if not pred_b.any() or not gt_b.any():
        return 100.0
    pred_surf = pred_b ^ ndimage.binary_erosion(pred_b)
    gt_surf = gt_b ^ ndimage.binary_erosion(gt_b)
    dt_gt = ndimage.distance_transform_edt(~gt_surf, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~pred_surf, sampling=spacing)
    d1 = dt_gt[pred_surf]
    d2 = dt_pred[gt_surf]
    all_d = np.concatenate([d1, d2])
    return float(np.percentile(all_d, 95))


def compute_lesion_f1(pred: np.ndarray, gt: np.ndarray) -> float:
    gt_lbl, n_gt = ndimage.label(gt > 0)
    pr_lbl, n_pr = ndimage.label(pred > 0)
    if n_gt == 0 and n_pr == 0:
        return 1.0
    if n_gt == 0 or n_pr == 0:
        return 0.0
    tp_gt = 0
    for idx in range(1, n_gt + 1):
        if np.any(pred[gt_lbl == idx] > 0):
            tp_gt += 1
    tp_pr = 0
    for idx in range(1, n_pr + 1):
        if np.any(gt[pr_lbl == idx] > 0):
            tp_pr += 1
    rec = tp_gt / float(n_gt)
    prec = tp_pr / float(n_pr)
    return float(2.0 * prec * rec / (prec + rec + 1e-8))


def resolve_amp_dtype(device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def sliding_window_predict(
    model: FUSEvolveSeg3D,
    vols: Dict[str, np.ndarray],
    metas: Dict[str, np.ndarray],
    patch_size: Tuple[int, int, int],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, str], Dict[str, Dict[str, float]]]:
    ref_name = next(iter(vols.keys()))
    orig_shape = vols[ref_name].shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - orig_shape[0])
    pad_h = max(0, ph - orig_shape[1])
    pad_w = max(0, pw - orig_shape[2])

    padded = {
        k: np.pad(v, ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        for k, v in vols.items()
    }
    D, H, W = padded[ref_name].shape
    prob_acc = np.zeros((2, D, H, W), dtype=np.float32)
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

    amp_enabled, amp_dtype, _ = resolve_amp_dtype(device)
    meta_t = {k: torch.from_numpy(metas[k][None, ...]).to(device) for k in vols.keys()}
    fg_votes: Dict[str, Dict[str, float]] = {}
    all_votes: Dict[str, Dict[str, float]] = {}
    rel_acc: Dict[str, List[float]] = {}
    align_acc: Dict[str, List[float]] = {}
    conf_acc: Dict[str, List[float]] = {}

    for z0 in starts(D, pd):
        for y0 in starts(H, ph):
            for x0 in starts(W, pw):
                patch_np = {
                    k: padded[k][z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw]
                    for k in vols.keys()
                }
                brain_frac = float(np.mean(np.abs(patch_np[ref_name]) > 1e-4))
                mod_t = {
                    k: torch.from_numpy(patch_np[k][None, None, ...]).to(device)
                    for k in vols.keys()
                }
                with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                    out = model(mod_t, meta_vecs=meta_t, hard_topology=True)
                p = out.probs[0].float().cpu().numpy()
                u = out.uncertainty[0, 0].float().cpu().numpy()
                prob_acc[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += p
                unc_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += u
                cnt_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0

                patch_w = max(brain_frac, 0.01)
                if out.topology is not None:
                    for edge, op in out.topology.readable_graph.items():
                        all_votes.setdefault(edge, {})
                        all_votes[edge][op] = all_votes[edge].get(op, 0.0) + patch_w
                        if brain_frac > 0.05:
                            fg_votes.setdefault(edge, {})
                            fg_votes[edge][op] = fg_votes[edge].get(op, 0.0) + patch_w
                if brain_frac > 0.05:
                    for m_k, r_v in out.reliabilities.items():
                        rel_acc.setdefault(m_k, []).append(float(r_v.float().mean().item()))
                    for (a_k, b_k), al_v in out.alignments.items():
                        align_acc.setdefault(f"{a_k}<->{b_k}", []).append(float(al_v.float().mean().item()))
                    for (a_k, b_k), cf_v in out.conflicts.items():
                        conf_acc.setdefault(f"{a_k}<->{b_k}", []).append(float(cf_v.float().mean().item()))

    prob_acc /= np.maximum(cnt_acc[None, ...], 1.0)
    unc_acc /= np.maximum(cnt_acc, 1.0)
    d0, h0, w0 = orig_shape
    vote_src = fg_votes if fg_votes else all_votes
    agg_graph = {
        edge: max(op_counts.items(), key=lambda kv: kv[1])[0]
        for edge, op_counts in vote_src.items()
    }
    profiler_summary = {
        "reliability": {k: float(np.mean(v)) for k, v in rel_acc.items()},
        "alignment": {k: float(np.mean(v)) for k, v in align_acc.items()},
        "conflict": {k: float(np.mean(v)) for k, v in conf_acc.items()},
    }
    return prob_acc[:, :d0, :h0, :w0], unc_acc[:d0, :h0, :w0], agg_graph, profiler_summary


def evaluate_split(
    model: FUSEvolveSeg3D,
    data_dir: pathlib.Path,
    case_ids: List[str],
    conditions: List[str],
    patch_size: Tuple[int, int, int],
    device: torch.device,
    seed: int = 42,
    spacing_mm: float = 2.0,
) -> Dict[str, Any]:
    model.eval()
    results: Dict[str, Any] = {}
    for cond in conditions:
        rng = np.random.default_rng(seed)
        dices: List[float] = []
        hd95s: List[float] = []
        lf1s: List[float] = []
        sample_probs: List[np.ndarray] = []
        sample_targets: List[np.ndarray] = []
        sample_uncs: List[np.ndarray] = []
        graph_counts: Dict[str, Dict[str, int]] = {}
        prof_rel: Dict[str, List[float]] = {}
        prof_align: Dict[str, List[float]] = {}
        prof_conf: Dict[str, List[float]] = {}

        for cid in case_ids:
            z = np.load(data_dir / f"{cid}.npz")
            raw_vols = {
                "dwi": z["dwi"].astype(np.float32),
                "adc": z["adc"].astype(np.float32),
                "flair": z["flair"].astype(np.float32),
            }
            metas = {
                "dwi": z["meta_dwi"].astype(np.float32),
                "adc": z["meta_adc"].astype(np.float32),
                "flair": z["meta_flair"].astype(np.float32),
            }
            gt = z["mask"].astype(np.uint8)
            pert_vols = apply_perturbation(raw_vols, cond, rng)
            probs, unc, graph, prof = sliding_window_predict(model, pert_vols, metas, patch_size, device)
            pred = (probs[1] >= 0.5).astype(np.uint8)

            inter = float((pred & gt).sum())
            denom = float(pred.sum() + gt.sum())
            dice = (2.0 * inter + 1e-6) / (denom + 1e-6)
            dices.append(dice)
            hd95s.append(compute_hd95_mm(pred, gt, spacing=spacing_mm))
            lf1s.append(compute_lesion_f1(pred, gt))

            for edge, op in graph.items():
                graph_counts.setdefault(edge, {})
                graph_counts[edge][op] = graph_counts[edge].get(op, 0) + 1
            for k, v in prof["reliability"].items():
                prof_rel.setdefault(k, []).append(v)
            for k, v in prof["alignment"].items():
                prof_align.setdefault(k, []).append(v)
            for k, v in prof["conflict"].items():
                prof_conf.setdefault(k, []).append(v)

            # Subsample brain + lesion voxels for fast exact ECE & AURC
            roi = (gt > 0) | (probs[1] > 0.05) | (raw_vols["dwi"] != 0)
            idx_roi = np.flatnonzero(roi)
            if idx_roi.size > 4000:
                idx_roi = rng.choice(idx_roi, size=4000, replace=False)
            p_flat = probs.reshape(2, -1)[:, idx_roi].T
            sample_probs.append(p_flat)
            sample_targets.append(gt.reshape(-1)[idx_roi])
            sample_uncs.append(unc.reshape(-1)[idx_roi])

        all_p = np.concatenate(sample_probs, axis=0)
        all_t = np.concatenate(sample_targets, axis=0)
        all_u = np.concatenate(sample_uncs, axis=0)
        ece = compute_ece(all_p, all_t, num_bins=15)
        aurc = compute_aurc(all_u, (all_p.argmax(axis=-1) != all_t).astype(np.float64))

        results[cond] = {
            "dice_mean": round(float(np.mean(dices)), 4),
            "dice_std": round(float(np.std(dices)), 4),
            "hd95_mean": round(float(np.mean(hd95s)), 3),
            "lesion_f1_mean": round(float(np.mean(lf1s)), 4),
            "ece": round(float(ece), 4),
            "aurc": round(float(aurc), 4),
            "patient_dices": [round(float(x), 4) for x in dices],
            "topology_hist": graph_counts,
            "profiler_stats": {
                "reliability": {k: round(float(np.mean(v)), 4) for k, v in prof_rel.items()},
                "alignment": {k: round(float(np.mean(v)), 4) for k, v in prof_align.items()},
                "conflict": {k: round(float(np.mean(v)), 4) for k, v in prof_conf.items()},
            },
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(FUSEvolveSeg3D.VALID_MODES), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-type", choices=["random", "ood"], default="random")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps for 11GB 2080 Ti")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--data-subdir", type=str, default="preprocessed")
    parser.add_argument("--splits-file", type=str, default="splits_v1.json")
    parser.add_argument("--spacing-mm", type=float, default=2.0)
    parser.add_argument("--patch-size", type=str, default="64,64,48")
    parser.add_argument("--patches-per-epoch-mult", type=int, default=2)
    parser.add_argument("--no-amp", action="store_true", help="Force pure fp32 on Turing GPUs to prevent fp16 NaN")
    parser.add_argument("--run-name", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = PROJECT_ROOT / "data" / "isles2022" / args.data_subdir
    splits_path = PROJECT_ROOT / "data" / "isles2022" / "splits" / args.splits_file
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    if args.split_type == "random":
        sp = splits["random_seeds"][str(args.seed)]
        train_ids, val_ids, test_ids = sp["train"], sp["gate_val"], sp["test"]
    else:
        sp = splits["ood_iso_to_thick"]
        train_ids, val_ids, test_ids = sp["train"], sp["gate_val"], sp["ood_test"]

    run_name = args.run_name or f"gate0_{args.split_type}_{args.mode}_seed{args.seed}"
    out_dir = PROJECT_ROOT / "experiments" / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    ps_vals = tuple(int(v) for v in args.patch_size.split(","))
    assert len(ps_vals) == 3, f"Expected 3D patch-size D,H,W, got {args.patch_size}"
    patch_size = (ps_vals[0], ps_vals[1], ps_vals[2])
    train_ds = ISLESPatchDataset(
        data_dir,
        train_ids,
        patch_size=patch_size,
        patches_per_epoch_mult=args.patches_per_epoch_mult,
        seed=args.seed,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    model = FUSEvolveSeg3D(mode=args.mode, num_classes=2, base_ch=args.base_ch).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    if args.no_amp:
        amp_enabled, amp_dtype, use_scaler = False, torch.float32, False
    else:
        amp_enabled, amp_dtype, use_scaler = resolve_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    warmup_epochs = max(1, args.epochs // 4)

    print(
        f"[START] {run_name} | mode={args.mode} | params={n_params:,} | device={device} "
        f"| amp={amp_dtype} | train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}",
        flush=True,
    )

    best_val_dice = -1.0
    best_ckpt = out_dir / "best.pt"
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        steps = 0
        if epoch <= warmup_epochs:
            hard_topo = False
            gumbel_tau = 2.0 - 1.0 * ((epoch - 1) / max(warmup_epochs - 1, 1))
            sp_weight = 0.0
            div_weight = 0.02
        else:
            hard_topo = True
            progress = (epoch - warmup_epochs) / max(args.epochs - warmup_epochs, 1)
            gumbel_tau = max(0.5, 1.0 - 0.5 * progress)
            sp_weight = 0.02 * progress
            div_weight = 0.01

        grad_accum = max(1, int(args.grad_accum))
        optimizer.zero_grad(set_to_none=True)
        total_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader, start=1):
            mods = {
                "dwi": batch["dwi"].to(device, non_blocking=True),
                "adc": batch["adc"].to(device, non_blocking=True),
                "flair": batch["flair"].to(device, non_blocking=True),
            }
            metas = {
                "dwi": batch["meta_dwi"].to(device, non_blocking=True),
                "adc": batch["meta_adc"].to(device, non_blocking=True),
                "flair": batch["meta_flair"].to(device, non_blocking=True),
            }
            mask = batch["mask"].to(device, non_blocking=True)

            # Random modality dropout during training (20% drop 1 modality) so arbitrary-subset inference works fairly
            drop_r = np.random.random()
            if drop_r < 0.10:
                del mods["flair"]
                del metas["flair"]
            elif drop_r < 0.20:
                del mods["dwi"]
                del metas["dwi"]

            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                out = model(
                    mods,
                    meta_vecs=metas,
                    hard_topology=hard_topo,
                    gumbel_tau=gumbel_tau,
                    sparsity_weight=sp_weight,
                    diversity_weight=div_weight,
                )
                loss = evidential_seg3d_loss(out.belief, out.uncertainty, mask) + out.aux_loss
                if args.mode == "fusevolve_med":
                    if out.dec_opinion is not None:
                        dec_b, dec_u = out.dec_opinion
                        loss = loss + 0.20 * evidential_seg3d_loss(dec_b, dec_u, mask)
                    if out.raw_opinions is not None:
                        mod_losses = [
                            evidential_seg3d_loss(rb, ru, mask)
                            for rb, ru in out.raw_opinions.values()
                        ]
                        if mod_losses:
                            loss = loss + 0.10 * torch.stack(mod_losses).mean()
                    rel_cal_losses = [
                        torch.nn.functional.mse_loss(
                            out.reliabilities[m_name].squeeze(-1).float(),
                            batch[f"qual_{m_name}"].to(device, non_blocking=True).float(),
                        )
                        for m_name in mods.keys()
                    ]
                    loss = loss + 1.0 * torch.stack(rel_cal_losses).mean()
                scaled_loss = loss / grad_accum
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            if batch_idx % grad_accum == 0 or batch_idx == total_batches:
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            ep_loss += float(loss.item())
            steps += 1
        scheduler.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            val_res = evaluate_split(
                model,
                data_dir,
                val_ids,
                ["clean", "misalign_flair"],
                patch_size,
                device,
                seed=args.seed,
                spacing_mm=args.spacing_mm,
            )
            val_score = 0.5 * (val_res["clean"]["dice_mean"] + val_res["misalign_flair"]["dice_mean"])
            if val_score > best_val_dice:
                best_val_dice = val_score
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_score": val_score}, best_ckpt)
            elapsed = time.time() - t0
            print(
                f"[E{epoch:03d}/{args.epochs}] loss={ep_loss/max(steps,1):.4f} "
                f"| val_clean_dice={val_res['clean']['dice_mean']:.4f} "
                f"| val_misalign_dice={val_res['misalign_flair']['dice_mean']:.4f} "
                f"| best={best_val_dice:.4f} | {elapsed:.1f}s",
                flush=True,
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])

    conditions = ["clean", "drop_flair", "drop_dwi", "noise_flair", "misalign_flair", "noise_dwi"]
    gate_val_results = evaluate_split(
        model, data_dir, val_ids, conditions, patch_size, device, seed=args.seed, spacing_mm=args.spacing_mm
    )
    test_results = evaluate_split(
        model, data_dir, test_ids, conditions, patch_size, device, seed=args.seed, spacing_mm=args.spacing_mm
    )

    summary = {
        "run_name": run_name,
        "mode": args.mode,
        "split_type": args.split_type,
        "seed": args.seed,
        "epochs": args.epochs,
        "best_epoch": ckpt["epoch"],
        "trainable_params": n_params,
        "elapsed_sec": round(time.time() - t0, 1),
        "gate_val": gate_val_results,
        "test": test_results,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved metrics -> {out_dir / 'metrics.json'}", flush=True)
    for cond in conditions:
        m = test_results[cond]
        topo_str = ""
        if m["topology_hist"]:
            topo_str = " | topo=" + json.dumps(m["topology_hist"], separators=(",", ":"))
        print(
            f"  TEST[{cond:14s}] Dice={m['dice_mean']:.4f}±{m['dice_std']:.4f} "
            f"HD95={m['hd95_mean']:.2f} LF1={m['lesion_f1_mean']:.4f} "
            f"ECE={m['ece']:.4f} AURC={m['aurc']:.4f}{topo_str}",
            flush=True,
        )


if __name__ == "__main__":
    main()
