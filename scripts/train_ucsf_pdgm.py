"""UCSF-PDGM 5-node heterogeneous multimodal segmentation benchmark (4x3D MRI + Clinical Tabular, 10 edges).

Evaluates 4-class glioma segmentation (0=bg, 1=NCR/NET, 2=ED, 3=ET) with BraTS WT/TC/ET Dice,
WT HD95, voxel-level ECE, AURC, and 10-edge learned topology transitions across 7 clinical regimes:
  clean, drop_t1c, drop_flair, drop_clinical, noise_t1c, misalign_flair, noise_flair
"""

from __future__ import annotations

import argparse
import json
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
from fusevolve_med.metrics_ext import compute_lesion_f1
from fusevolve_med.seg3d import FUSEvolveSeg3D, evidential_seg3d_loss


def resolve_amp_dtype(device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    # Turing (e.g., RTX 2080 Ti) lacks hardware bf16 and fp16 overflows 3D gated norms;
    # pure fp32 uses only ~6.8 GiB VRAM at base_ch=24, bs=2x2 with zero NaN risk.
    return False, torch.float32, False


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
        z0, y0, x0 = (d - td) // 2, (h - th) // 2, (w - tw) // 2
    else:
        cz, cy, cx = center
        z0 = int(np.clip(cz - td // 2, 0, d - td))
        y0 = int(np.clip(cy - th // 2, 0, h - th))
        x0 = int(np.clip(cx - tw // 2, 0, w - tw))
    return arr[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw]


class UCSFPatchDataset(Dataset):
    """Loads preprocessed UCSF-PDGM .npz volumes + clinical tabular vectors into RAM."""

    MRI_KEYS = ("t1", "t1c", "t2", "flair")

    def __init__(
        self,
        data_dir: pathlib.Path,
        case_ids: List[str],
        patch_size: Tuple[int, int, int] = (64, 64, 64),
        patches_per_epoch_mult: int = 3,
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
                    "t1": z["t1"].astype(np.float32),
                    "t1c": z["t1c"].astype(np.float32),
                    "t2": z["t2"].astype(np.float32),
                    "flair": z["flair"].astype(np.float32),
                    "clinical": z["clin_full"].astype(np.float32),
                    "mask": mask,
                    "pos": pos,
                    "meta_t1": z["meta_t1"].astype(np.float32),
                    "meta_t1c": z["meta_t1c"].astype(np.float32),
                    "meta_t2": z["meta_t2"].astype(np.float32),
                    "meta_flair": z["meta_flair"].astype(np.float32),
                }
            )

    def __len__(self) -> int:
        return len(self.cases) * self.mult

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        c = self.cases[idx % len(self.cases)]
        shape = c["mask"].shape
        if len(c["pos"]) > 0 and self.rng.random() < 0.75:
            pt = c["pos"][self.rng.integers(0, len(c["pos"]))]
            jitter = self.rng.integers(-8, 9, size=3)
            center = tuple(int(np.clip(pt[k] + jitter[k], 0, shape[k] - 1)) for k in range(3))
        else:
            center = tuple(int(self.rng.integers(0, shape[k])) for k in range(3))

        vols = {m: pad_or_crop_3d(c[m], self.patch_size, center) for m in self.MRI_KEYS}
        mask = pad_or_crop_3d(c["mask"], self.patch_size, center)
        clin = c["clinical"].copy()

        for axis in (0, 1, 2):
            if self.rng.random() < 0.5:
                for m in self.MRI_KEYS:
                    vols[m] = np.flip(vols[m], axis=axis).copy()
                mask = np.flip(mask, axis=axis).copy()

        quals = {"t1": 0.90, "t1c": 0.90, "t2": 0.90, "flair": 0.90, "clinical": 0.85}
        if self.augment_corruptions:
            roll = self.rng.random()
            if roll < 0.12:
                vols["flair"] = vols["flair"] + self.rng.normal(0.0, 1.0, size=vols["flair"].shape).astype(np.float32)
                quals["flair"] = 0.20
            elif roll < 0.24:
                shift = tuple(int(v) for v in self.rng.integers(-6, 7, size=3))
                vols["flair"] = np.roll(vols["flair"], shift=shift, axis=(0, 1, 2))
                quals["flair"] = 0.85
            elif roll < 0.36:
                vols["t1c"] = vols["t1c"] + self.rng.normal(0.0, 1.0, size=vols["t1c"].shape).astype(np.float32)
                quals["t1c"] = 0.20
            elif roll < 0.42:
                vols["t2"] = vols["t2"] + self.rng.normal(0.0, 1.0, size=vols["t2"].shape).astype(np.float32)
                quals["t2"] = 0.20

        out: Dict[str, Any] = {
            "mask": torch.from_numpy(mask.astype(np.int64)),
            "clinical": torch.from_numpy(clin),
            "meta_clinical": torch.tensor([0, 0, 0, 0, 1, 1, 0, 1], dtype=torch.float32),
            "qual_clinical": torch.tensor(quals["clinical"], dtype=torch.float32),
        }
        for m in self.MRI_KEYS:
            out[m] = torch.from_numpy(vols[m][None, ...])
            out[f"meta_{m}"] = torch.from_numpy(c[f"meta_{m}"])
            out[f"qual_{m}"] = torch.tensor(quals[m], dtype=torch.float32)
        return out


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
    if condition == "drop_clinical":
        del out["clinical"]
        return out
    if condition == "noise_t1c":
        out["t1c"] = out["t1c"] + rng.normal(0.0, 1.5, size=out["t1c"].shape).astype(np.float32)
        return out
    if condition == "misalign_flair":
        out["flair"] = np.roll(out["flair"], shift=(6, 6, 4), axis=(0, 1, 2))
        return out
    if condition == "noise_flair":
        out["flair"] = out["flair"] + rng.normal(0.0, 1.5, size=out["flair"].shape).astype(np.float32)
        return out
    raise ValueError(f"Unknown condition: {condition}")


def dice_binary(pred_b: np.ndarray, gt_b: np.ndarray) -> float:
    inter = float((pred_b & gt_b).sum())
    denom = float(pred_b.sum() + gt_b.sum())
    if denom == 0:
        return 1.0
    return float((2.0 * inter + 1e-6) / (denom + 1e-6))


def compute_hd95_mm(pred_b: np.ndarray, gt_b: np.ndarray, spacing: float = 2.0) -> float:
    if not pred_b.any() and not gt_b.any():
        return 0.0
    if not pred_b.any() or not gt_b.any():
        return 100.0
    pred_surf = pred_b ^ ndimage.binary_erosion(pred_b)
    gt_surf = gt_b ^ ndimage.binary_erosion(gt_b)
    dt_gt = ndimage.distance_transform_edt(~gt_surf, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~pred_surf, sampling=spacing)
    all_d = np.concatenate([dt_gt[pred_surf], dt_pred[gt_surf]])
    return float(np.percentile(all_d, 95))


@torch.no_grad()
def sliding_window_predict(
    model: FUSEvolveSeg3D,
    vols: Dict[str, np.ndarray],
    metas: Dict[str, np.ndarray],
    patch_size: Tuple[int, int, int],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, str], Dict[str, Dict[str, float]]]:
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
    clin_t = torch.from_numpy(vols["clinical"][None, ...]).to(device) if "clinical" in vols else None

    fg_votes: Dict[str, Dict[str, float]] = {}
    all_votes: Dict[str, Dict[str, float]] = {}
    align_acc: Dict[str, List[float]] = {}
    rel_acc: Dict[str, List[float]] = {}

    for z0 in starts(D, pd):
        for y0 in starts(H, ph):
            for x0 in starts(W, pw):
                patch_np = {k: padded[k][z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] for k in spatial_keys}
                brain_frac = float(np.mean(np.abs(patch_np[ref_name]) > 1e-4))
                mod_t = {k: torch.from_numpy(patch_np[k][None, None, ...]).to(device) for k in spatial_keys}
                if clin_t is not None:
                    mod_t["clinical"] = clin_t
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

    prob_acc /= np.maximum(cnt_acc[None, ...], 1.0)
    unc_acc /= np.maximum(cnt_acc, 1.0)
    d0, h0, w0 = orig_shape
    vote_src = fg_votes if fg_votes else all_votes
    agg_graph = {edge: max(ops.items(), key=lambda kv: kv[1])[0] for edge, ops in vote_src.items()}
    prof = {
        "reliability": {k: float(np.mean(v)) for k, v in rel_acc.items()},
        "alignment": {k: float(np.mean(v)) for k, v in align_acc.items()},
    }
    return prob_acc[:, :d0, :h0, :w0], unc_acc[:d0, :h0, :w0], agg_graph, prof


def evaluate_split(
    model: FUSEvolveSeg3D,
    data_dir: pathlib.Path,
    case_ids: List[str],
    conditions: List[str],
    patch_size: Tuple[int, int, int],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    model.eval()
    results: Dict[str, Any] = {}
    for cond in conditions:
        rng = np.random.default_rng(seed)
        wt_dices, tc_dices, et_dices, mean_dices, hd95s, lesion_f1s = [], [], [], [], [], []
        sample_probs, sample_targets, sample_uncs = [], [], []
        graph_counts: Dict[str, Dict[str, int]] = {}
        prof_align: Dict[str, List[float]] = {}
        prof_rel: Dict[str, List[float]] = {}

        for cid in case_ids:
            z = np.load(data_dir / f"{cid}.npz")
            raw_vols = {
                "t1": z["t1"].astype(np.float32),
                "t1c": z["t1c"].astype(np.float32),
                "t2": z["t2"].astype(np.float32),
                "flair": z["flair"].astype(np.float32),
                "clinical": z["clin_full"].astype(np.float32),
            }
            metas = {
                "t1": z["meta_t1"].astype(np.float32),
                "t1c": z["meta_t1c"].astype(np.float32),
                "t2": z["meta_t2"].astype(np.float32),
                "flair": z["meta_flair"].astype(np.float32),
                "clinical": np.array([0, 0, 0, 0, 1, 1, 0, 1], dtype=np.float32),
            }
            gt = z["mask"].astype(np.uint8)
            pert = apply_perturbation(raw_vols, cond, rng)
            probs, unc, graph, prof = sliding_window_predict(model, pert, metas, patch_size, device)
            pred = probs.argmax(axis=0).astype(np.uint8)

            wt_d = dice_binary(pred > 0, gt > 0)
            tc_d = dice_binary((pred == 1) | (pred == 3), (gt == 1) | (gt == 3))
            et_d = dice_binary(pred == 3, gt == 3)
            wt_dices.append(wt_d)
            tc_dices.append(tc_d)
            et_dices.append(et_d)
            mean_dices.append((wt_d + tc_d + et_d) / 3.0)
            hd95s.append(compute_hd95_mm(pred > 0, gt > 0, spacing=2.0))
            lesion_f1s.append(compute_lesion_f1(pred > 0, gt > 0)["f1"])

            for edge, op in graph.items():
                graph_counts.setdefault(edge, {})
                graph_counts[edge][op] = graph_counts[edge].get(op, 0) + 1
            for k, v in prof["alignment"].items():
                prof_align.setdefault(k, []).append(v)
            for k, v in prof["reliability"].items():
                prof_rel.setdefault(k, []).append(v)

            roi = (gt > 0) | (pred > 0) | (raw_vols["t1"] != 0)
            idx_roi = np.flatnonzero(roi)
            if idx_roi.size > 4000:
                idx_roi = rng.choice(idx_roi, size=4000, replace=False)
            sample_probs.append(probs.reshape(4, -1)[:, idx_roi].T)
            sample_targets.append(gt.reshape(-1)[idx_roi])
            sample_uncs.append(unc.reshape(-1)[idx_roi])

        all_p = np.concatenate(sample_probs, axis=0)
        all_t = np.concatenate(sample_targets, axis=0)
        all_u = np.concatenate(sample_uncs, axis=0)
        ece = compute_ece(all_p, all_t, num_bins=15)
        aurc = compute_aurc(all_u, (all_p.argmax(axis=-1) != all_t).astype(np.float64))

        results[cond] = {
            "dice_mean": round(float(np.mean(mean_dices)), 4),
            "dice_std": round(float(np.std(mean_dices)), 4),
            "wt_dice": round(float(np.mean(wt_dices)), 4),
            "tc_dice": round(float(np.mean(tc_dices)), 4),
            "et_dice": round(float(np.mean(et_dices)), 4),
            "hd95_mean": round(float(np.mean(hd95s)), 3),
            "lesion_f1": round(float(np.mean(lesion_f1s)), 4),
            "ece": round(float(ece), 4),
            "aurc": round(float(aurc), 4),
            "case_ids": list(case_ids),
            "patient_dices": [round(float(x), 4) for x in mean_dices],
            "topology_hist": graph_counts,
            "profiler_stats": {
                "reliability": {k: round(float(np.mean(v)), 4) for k, v in prof_rel.items()},
                "alignment": {k: round(float(np.mean(v)), 4) for k, v in prof_align.items()},
            },
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=list(FUSEvolveSeg3D.VALID_MODES), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (e.g. 2 with bs=2 for 11GB 2080 Ti)")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-ch", type=int, default=16)
    parser.add_argument("--data-root", type=str, default="data/ucsf_pdgm_pilot")
    parser.add_argument("--patches-per-epoch-mult", type=int, default=3)
    parser.add_argument("--eval-split", choices=["both", "gate_val"], default="both")
    parser.add_argument("--aux-mod-cap", type=float, default=0.35)
    parser.add_argument("--conflict-damping", type=float, default=0.10)
    parser.add_argument("--rel-floor", type=float, default=0.65)
    parser.add_argument("--kl-weight", type=float, default=0.05)
    parser.add_argument("--aux-dec-weight", type=float, default=0.40)
    parser.add_argument("--aux-mod-weight", type=float, default=0.15)
    parser.add_argument("--rel-cal-weight", type=float, default=1.0)
    parser.add_argument("--sparsity-weight", type=float, default=0.02)
    parser.add_argument("--no-lpf", action="store_true", help="Ablation: disable LPF smoothing in alignment profiler (raw gradient)")
    parser.add_argument("--no-semantic-prompt", action="store_true", help="Ablation: mask out Semantic Prompt operator (o=3)")
    parser.add_argument("--no-conflict-aware", action="store_true", help="Ablation: disable Conflict-Aware Fusion (o=4 and conflict-damped Dempster combination)")
    parser.add_argument("--no-topology", action="store_true", help="Ablation: bypass sparse topology controller / operator bank")
    parser.add_argument("--clinical-mode", choices=["semantic_prompt", "none", "early_concat"], default="semantic_prompt")
    parser.add_argument("--no-amp", action="store_true", help="Force pure fp32 for full 23-bit mantissa precision")
    parser.add_argument("--run-name", type=str, default="")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = pathlib.Path(args.data_root)
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    data_dir = data_root / "preprocessed"
    splits_path = data_root / "splits" / "splits_5seed.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    sp = splits["random_seeds"][str(args.seed)]
    train_ids, val_ids, test_ids = sp["train"], sp["gate_val"], sp["test"]

    run_name = args.run_name or f"ucsf_e1_{args.mode}_seed{args.seed}"
    out_dir = PROJECT_ROOT / "experiments" / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    patch_size = (64, 64, 64)
    train_ds = UCSFPatchDataset(
        data_dir,
        train_ids,
        patch_size=patch_size,
        patches_per_epoch_mult=args.patches_per_epoch_mult,
        seed=args.seed,
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    model = FUSEvolveSeg3D(
        mode=args.mode,
        num_classes=4,
        base_ch=args.base_ch,
        tabular_dim=8,
        aux_mod_cap=args.aux_mod_cap,
        conflict_damping=args.conflict_damping,
        rel_floor=args.rel_floor,
        use_lpf=not args.no_lpf,
        disable_semantic_prompt=args.no_semantic_prompt,
        disable_conflict_aware=args.no_conflict_aware,
        disable_topology=args.no_topology,
        clinical_mode=args.clinical_mode,
    ).to(device)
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
        f"[START] {run_name} | mode={args.mode} | params={n_params:,} | amp={amp_dtype} "
        f"| train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}",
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
            sp_weight = float(args.sparsity_weight) * progress
            div_weight = 0.01

        grad_accum = max(1, int(args.grad_accum))
        optimizer.zero_grad(set_to_none=True)
        total_batches = len(train_loader)
        for batch_idx, batch in enumerate(train_loader, start=1):
            mods = {
                "t1": batch["t1"].to(device, non_blocking=True),
                "t1c": batch["t1c"].to(device, non_blocking=True),
                "t2": batch["t2"].to(device, non_blocking=True),
                "flair": batch["flair"].to(device, non_blocking=True),
                "clinical": batch["clinical"].to(device, non_blocking=True),
            }
            metas = {k: batch[f"meta_{k}"].to(device, non_blocking=True) for k in mods.keys()}
            mask = batch["mask"].to(device, non_blocking=True)

            drop_r = np.random.random()
            if drop_r < 0.08:
                del mods["t1c"], metas["t1c"]
            elif drop_r < 0.16:
                del mods["flair"], metas["flair"]
            elif drop_r < 0.22:
                del mods["clinical"], metas["clinical"]

            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                out = model(
                    mods,
                    meta_vecs=metas,
                    hard_topology=hard_topo,
                    gumbel_tau=gumbel_tau,
                    sparsity_weight=sp_weight,
                    diversity_weight=div_weight,
                )
                loss = evidential_seg3d_loss(out.belief, out.uncertainty, mask, kl_weight=args.kl_weight) + out.aux_loss
                if args.mode == "fusevolve_med":
                    if out.dec_opinion is not None and args.aux_dec_weight > 0.0:
                        dec_b, dec_u = out.dec_opinion
                        loss = loss + args.aux_dec_weight * evidential_seg3d_loss(dec_b, dec_u, mask, kl_weight=args.kl_weight)
                    if out.raw_opinions is not None and args.aux_mod_weight > 0.0:
                        mod_losses = [
                            evidential_seg3d_loss(rb, ru, mask, kl_weight=args.kl_weight)
                            for rb, ru in out.raw_opinions.values()
                        ]
                        if mod_losses:
                            loss = loss + args.aux_mod_weight * torch.stack(mod_losses).mean()
                    rel_cal = [
                        torch.nn.functional.mse_loss(
                            out.reliabilities[mk].squeeze(-1).float(),
                            batch[f"qual_{mk}"].to(device, non_blocking=True).float(),
                        )
                        for mk in mods.keys()
                        if mk in out.reliabilities
                    ]
                    if rel_cal:
                        loss = loss + args.rel_cal_weight * torch.stack(rel_cal).mean()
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
                model, data_dir, val_ids, ["clean", "misalign_flair"], patch_size, device, seed=args.seed
            )
            val_score = 0.5 * (val_res["clean"]["dice_mean"] + val_res["misalign_flair"]["dice_mean"])
            if val_score > best_val_dice:
                best_val_dice = val_score
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_score": val_score}, best_ckpt)
            elapsed = time.time() - t0
            print(
                f"[E{epoch:03d}/{args.epochs}] loss={ep_loss/max(steps,1):.4f} "
                f"| val_clean={val_res['clean']['dice_mean']:.4f} (WT={val_res['clean']['wt_dice']:.3f}/TC={val_res['clean']['tc_dice']:.3f}/ET={val_res['clean']['et_dice']:.3f}) "
                f"| val_misalign={val_res['misalign_flair']['dice_mean']:.4f} | best={best_val_dice:.4f} | {elapsed:.1f}s",
                flush=True,
            )

    ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])

    conditions = ["clean", "drop_t1c", "drop_flair", "drop_clinical", "noise_t1c", "misalign_flair", "noise_flair"]
    gate_val_results = evaluate_split(model, data_dir, val_ids, conditions, patch_size, device, seed=args.seed)
    test_results = (
        evaluate_split(model, data_dir, test_ids, conditions, patch_size, device, seed=args.seed)
        if args.eval_split == "both"
        else {}
    )

    summary = {
        "run_name": run_name,
        "dataset": splits.get("dataset", data_root.name),
        "data_root": str(data_root),
        "mode": args.mode,
        "seed": args.seed,
        "epochs": args.epochs,
        "best_epoch": ckpt["epoch"],
        "trainable_params": n_params,
        "elapsed_sec": round(time.time() - t0, 1),
        "eval_split": args.eval_split,
        "gate_val": gate_val_results,
        "test": test_results,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved metrics -> {out_dir / 'metrics.json'}", flush=True)
    report_tag = "TEST" if test_results else "GATE_VAL"
    report_map = test_results if test_results else gate_val_results
    for cond in conditions:
        m = report_map[cond]
        print(
            f"  {report_tag}[{cond:14s}] Mean={m['dice_mean']:.4f} (WT={m['wt_dice']:.3f}/TC={m['tc_dice']:.3f}/ET={m['et_dice']:.3f}) "
            f"HD95={m['hd95_mean']:.2f} ECE={m['ece']:.4f} AURC={m['aurc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
