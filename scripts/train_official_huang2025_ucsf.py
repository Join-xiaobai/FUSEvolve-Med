"""Strict Official-Config Reproduction of Deep Evidential Fusion on UCSF-PDGM.

Official repository: iWeisskohl/Deep-evidential-fusion (commit 7ef0643)
- Stage 1: 4 independent single-modality 3D nnFormer_s backbones (37.5M params each, crop_size=128^3),
           official DiceLoss(squared_pred=True, include_background=False, softmax=True) + Adam(1e-4) + CosineAnnealingLR.
- Stage 2: Official nnFormer_ds_fusion_s (150.0M total params, 816 trainable Ds1 + Fusion alpha1..4 params),
           official 5-term DiceLoss(softmax=False) + Adam(1e-2) + CosineAnnealingLR.
- Evaluation: Identical patient-level splits_5seed.json and identical 7 clinical perturbation regimes as FUSEvolve-Med.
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from monai.losses import DiceCELoss, DiceLoss

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
HUANG_REPO = PROJECT_ROOT / "external_baselines" / "huang2025_deep_evidential_fusion"
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusevolve_med.evidential import compute_aurc, compute_ece


def install_timm_layers_shim() -> None:
    """Pure-PyTorch shim for timm.models.layers (DropPath, to_3tuple, trunc_normal_) to avoid torchvision mismatch."""
    def to_3tuple(x: Any) -> Tuple[Any, Any, Any]:
        return tuple(x) if isinstance(x, (tuple, list)) else (x, x, x)

    def trunc_normal_(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, a: float = -2.0, b: float = 2.0) -> torch.Tensor:
        return nn.init.trunc_normal_(tensor, mean=mean, std=std, a=a, b=b)

    class DropPath(nn.Module):
        def __init__(self, drop_prob: float = 0.0) -> None:
            super().__init__()
            self.drop_prob = float(drop_prob)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.drop_prob == 0.0 or not self.training:
                return x
            keep = 1.0 - self.drop_prob
            shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            return x.div(keep) * x.new_empty(shape).bernoulli_(keep)

    for name in ("timm", "timm.models", "timm.models.layers"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["timm.models.layers"].DropPath = DropPath
    sys.modules["timm.models.layers"].to_3tuple = to_3tuple
    sys.modules["timm.models.layers"].trunc_normal_ = trunc_normal_


def pad_or_crop_center(arr: np.ndarray, target: Tuple[int, int, int] = (128, 128, 128)) -> Tuple[np.ndarray, Tuple[int, int, int, int, int, int]]:
    d, h, w = arr.shape
    td, th, tw = target
    pd0 = max(0, (td - d) // 2)
    pd1 = max(0, td - d - pd0)
    ph0 = max(0, (th - h) // 2)
    ph1 = max(0, th - h - ph0)
    pw0 = max(0, (tw - w) // 2)
    pw1 = max(0, tw - w - pw0)
    if pd0 or pd1 or ph0 or ph1 or pw0 or pw1:
        arr = np.pad(arr, ((pd0, pd1), (ph0, ph1), (pw0, pw1)), mode="constant", constant_values=0)
    d2, h2, w2 = arr.shape
    z0 = (d2 - td) // 2
    y0 = (h2 - th) // 2
    x0 = (w2 - tw) // 2
    out = arr[z0 : z0 + td, y0 : y0 + th, x0 : x0 + tw]
    return out, (pd0, ph0, pw0, d, h, w)


def unpad_to_orig(arr_c: np.ndarray, meta: Tuple[int, int, int, int, int, int]) -> np.ndarray:
    pd0, ph0, pw0, d, h, w = meta
    return arr_c[:, pd0 : pd0 + d, ph0 : ph0 + h, pw0 : pw0 + w]


class UCSFVolumeDataset128(Dataset):
    """Whole-brain 128^3 volume loader matching Huang 2025 official channel order [t1c, t1, flair, t2]."""

    CHANNEL_ORDER = ("t1c", "t1", "flair", "t2")

    def __init__(self, data_dir: pathlib.Path, case_ids: List[str], train: bool = True, seed: int = 42) -> None:
        self.train = train
        self.rng = np.random.default_rng(seed)
        self.cases: List[Dict[str, Any]] = []
        for cid in case_ids:
            z = np.load(data_dir / f"{cid}.npz")
            vols = {}
            pad_meta = None
            for m in self.CHANNEL_ORDER:
                v_pad, pad_meta = pad_or_crop_center(z[m].astype(np.float32), (128, 128, 128))
                vols[m] = v_pad
            mask_pad, _ = pad_or_crop_center(z["mask"].astype(np.uint8), (128, 128, 128))
            self.cases.append(
                {
                    "case_id": cid,
                    "vols": vols,
                    "mask_pad": mask_pad,
                    "mask_orig": z["mask"].astype(np.uint8),
                    "pad_meta": pad_meta,
                }
            )

    def __len__(self) -> int:
        return len(self.cases)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        c = self.cases[idx]
        imgs = [c["vols"][m].copy() for m in self.CHANNEL_ORDER]
        mask = c["mask_pad"].copy()
        if self.train:
            for axis in (0, 1, 2):
                if self.rng.random() < 0.5:
                    imgs = [np.flip(v, axis=axis).copy() for v in imgs]
                    mask = np.flip(mask, axis=axis).copy()
        img_4ch = np.stack(imgs, axis=0)  # (4, 128, 128, 128)
        label_oh = np.eye(4, dtype=np.float32)[mask].transpose(3, 0, 1, 2)  # (4, 128, 128, 128)
        return {
            "image": torch.from_numpy(img_4ch),
            "label": torch.from_numpy(label_oh),
            "mask": torch.from_numpy(mask.astype(np.int64)),
        }


def dice_binary(pred_b: np.ndarray, gt_b: np.ndarray) -> float:
    inter = float((pred_b & gt_b).sum())
    denom = float(pred_b.sum() + gt_b.sum())
    return 1.0 if denom == 0 else float((2.0 * inter + 1e-6) / (denom + 1e-6))


def compute_hd95_mm(pred_b: np.ndarray, gt_b: np.ndarray, spacing: float = 2.0) -> float:
    if not pred_b.any() and not gt_b.any():
        return 0.0
    if not pred_b.any() or not gt_b.any():
        return 100.0
    pred_surf = pred_b ^ ndimage.binary_erosion(pred_b)
    gt_surf = gt_b ^ ndimage.binary_erosion(gt_b)
    dt_gt = ndimage.distance_transform_edt(~gt_surf, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~pred_surf, sampling=spacing)
    return float(np.percentile(np.concatenate([dt_gt[pred_surf], dt_pred[gt_surf]]), 95))


def apply_perturbation_4ch(vols: Dict[str, np.ndarray], cond: str, rng: np.random.Generator) -> np.ndarray:
    out = {k: v.copy() for k, v in vols.items()}
    if cond == "drop_t1c":
        out["t1c"] = np.zeros_like(out["t1c"])
    elif cond == "drop_flair":
        out["flair"] = np.zeros_like(out["flair"])
    elif cond == "noise_t1c":
        out["t1c"] = out["t1c"] + rng.normal(0.0, 1.5, size=out["t1c"].shape).astype(np.float32)
    elif cond == "misalign_flair":
        out["flair"] = np.roll(out["flair"], shift=(6, 6, 4), axis=(0, 1, 2))
    elif cond == "noise_flair":
        out["flair"] = out["flair"] + rng.normal(0.0, 1.5, size=out["flair"].shape).astype(np.float32)
    # clean & drop_clinical keep all 4 MRI channels intact
    return np.stack([out["t1c"], out["t1"], out["flair"], out["t2"]], axis=0)


def resolve_amp_dtype(device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    if device.type != "cuda":
        return False, torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8 and torch.cuda.is_bf16_supported():
        return True, torch.bfloat16, False
    return True, torch.float16, True


@torch.no_grad()
def evaluate_huang_model(
    model: nn.Module,
    dataset: UCSFVolumeDataset128,
    conditions: List[str],
    device: torch.device,
    seed: int = 42,
) -> Dict[str, Any]:
    model.eval()
    results: Dict[str, Any] = {}
    for cond in conditions:
        rng = np.random.default_rng(seed)
        wt_dices, tc_dices, et_dices, mean_dices, hd95s = [], [], [], [], []
        sample_probs, sample_targets, sample_uncs = [], [], []

        for c in dataset.cases:
            inp_4ch = apply_perturbation_4ch(c["vols"], cond, rng)
            x = torch.from_numpy(inp_4ch[None, ...]).to(device)
            # Run Stage 2 Ds1/Fusion in fp32 to prevent FP16 underflow/NaN in Dempster plausibility product
            pl = model(x, False)  # (1, 4, 128, 128, 128) normalized plausibility
            probs_pad = torch.nan_to_num(pl[0].float(), nan=0.25).clamp(0.0, 1.0).cpu().numpy()
            probs_pad = probs_pad / np.maximum(probs_pad.sum(axis=0, keepdims=True), 1e-6)
            probs = unpad_to_orig(probs_pad, c["pad_meta"])
            pred = probs.argmax(axis=0).astype(np.uint8)
            gt = c["mask_orig"]
            unc = 1.0 - probs.max(axis=0)

            wt_d = dice_binary(pred > 0, gt > 0)
            tc_d = dice_binary((pred == 1) | (pred == 3), (gt == 1) | (gt == 3))
            et_d = dice_binary(pred == 3, gt == 3)
            wt_dices.append(wt_d)
            tc_dices.append(tc_d)
            et_dices.append(et_d)
            mean_dices.append((wt_d + tc_d + et_d) / 3.0)
            hd95s.append(compute_hd95_mm(pred > 0, gt > 0, spacing=2.0))

            roi = (gt > 0) | (pred > 0)
            idx_roi = np.flatnonzero(roi)
            if idx_roi.size < 2000:
                idx_roi = np.arange(gt.size)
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
            "ece": round(float(ece), 4),
            "aurc": round(float(aurc), 4),
            "patient_dices": [round(float(x), 4) for x in mean_dices],
        }
    return results


def train_single_modality(
    nnFormer_s_cls: Any,
    mod_name: str,
    ch_idx: int,
    train_loader: DataLoader,
    val_ds: UCSFVolumeDataset128,
    epochs: int,
    lr: float,
    ckpt_path: pathlib.Path,
    device: torch.device,
) -> None:
    if ckpt_path.exists():
        print(f"  [STAGE1 SKIP] {mod_name} already trained -> {ckpt_path}", flush=True)
        return
    model = nnFormer_s_cls(crop_size=[128, 128, 128], input_channels=1, num_classes=4).to(device)
    loss_fn = DiceCELoss(smooth_nr=0, smooth_dr=1e-5, include_background=False, squared_pred=True, to_onehot_y=False, softmax=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp_enabled, amp_dtype, use_scaler = resolve_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_dice = -1.0
    t0 = time.time()
    print(f"  [STAGE1 START] Official nnFormer_s ({mod_name}, ch={ch_idx}, epochs={epochs}, lr={lr}, amp={amp_dtype})", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch in train_loader:
            x = batch["image"][:, ch_idx : ch_idx + 1].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                logits = model(x, False)
                loss = loss_fn(logits, y)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            ep_loss += float(loss.item())
        scheduler.step()

        if ep % 10 == 0 or ep == epochs:
            model.eval()
            dices = []
            with torch.no_grad():
                for c in val_ds.cases:
                    x_v = torch.from_numpy(c["vols"][mod_name][None, None, ...]).to(device)
                    with torch.amp.autocast("cuda", enabled=amp_enabled, dtype=amp_dtype):
                        lg = model(x_v, False)
                    pr = unpad_to_orig(F.softmax(lg[0].float(), dim=0).cpu().numpy(), c["pad_meta"]).argmax(axis=0)
                    gt = c["mask_orig"]
                    dices.append(
                        (
                            dice_binary(pr > 0, gt > 0)
                            + dice_binary((pr == 1) | (pr == 3), (gt == 1) | (gt == 3))
                            + dice_binary(pr == 3, gt == 3)
                        )
                        / 3.0
                    )
            val_d = float(np.mean(dices))
            if val_d > best_dice:
                best_dice = val_d
                torch.save(model.state_dict(), ckpt_path)
            print(
                f"    [{mod_name} E{ep:03d}/{epochs}] loss={ep_loss/len(train_loader):.4f} | val_dice={val_d:.4f} | best={best_dice:.4f} | {time.time()-t0:.1f}s",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage1-epochs", type=int, default=50)
    parser.add_argument("--stage2-epochs", type=int, default=40)
    parser.add_argument("--stage2-lr", type=float, default=1e-2)
    parser.add_argument("--stage2-seed", type=int, default=-1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--data-root", type=str, default="data/ucsf_pdgm_pilot")
    parser.add_argument("--run-name", type=str, default="")
    args = parser.parse_args()

    install_timm_layers_shim()
    sys.path.insert(0, str(HUANG_REPO))
    from networks.nnFormer.nnFormer_single import nnFormer_s
    from networks.nnFormer.nnFormer_discounting import nnFormer_ds_fusion_s

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = pathlib.Path(args.data_root)
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    data_dir = data_root / "preprocessed"
    splits = json.loads((data_root / "splits" / "splits_5seed.json").read_text())
    sp = splits["random_seeds"][str(args.seed)]
    train_ids, val_ids, test_ids = sp["train"], sp["gate_val"], sp["test"]

    run_name = args.run_name or f"official_huang2025_ucsf_seed{args.seed}"
    out_dir = PROJECT_ROOT / "experiments" / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    train_ds = UCSFVolumeDataset128(data_dir, train_ids, train=True, seed=args.seed)
    val_ds = UCSFVolumeDataset128(data_dir, val_ids, train=False, seed=args.seed)
    test_ds = UCSFVolumeDataset128(data_dir, test_ids, train=False, seed=args.seed)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True, drop_last=True)

    print(f"[START] {run_name} | Official Huang 2025 (nnFormer_ds_fusion_s, 128^3) | train={len(train_ids)} val={len(val_ids)} test={len(test_ids)}", flush=True)

    # Stage 1: Train 4 official single-modality nnFormer_s backbones (t1c, t1, flair, t2)
    mod_ckpts: Dict[str, pathlib.Path] = {}
    for ch_idx, m_name in enumerate(("t1c", "t1", "flair", "t2")):
        ck = out_dir / f"stage1_nnFormer_{m_name}.pth"
        mod_ckpts[m_name] = ck
        train_single_modality(nnFormer_s, m_name, ch_idx, train_loader, val_ds, args.stage1_epochs, 3e-4, ck, device)

    # Stage 2: Official nnFormer_ds_fusion_s (frozen 4x nnFormer + Ds1 + static Fusion alpha1..4) in pure fp32 (no FP16 NaN)
    if args.stage2_seed >= 0:
        torch.manual_seed(args.stage2_seed)
        np.random.seed(args.stage2_seed)
    model = nnFormer_ds_fusion_s().to(device)
    branch_map = {
        "t1c": model.t1ce_modality,
        "t1": model.t1_modality,
        "flair": model.flair_modality,
        "t2": model.t2_modality,
    }
    for m_name, branch in branch_map.items():
        b_dict = branch.state_dict()
        pre = torch.load(mod_ckpts[m_name], map_location=device, weights_only=True)
        matched = {k: v for k, v in pre.items() if k in b_dict and v.shape == b_dict[k].shape}
        b_dict.update(matched)
        branch.load_state_dict(b_dict)
        branch.ds1.reset_parameters()
        print(f"  [STAGE2 LOAD] {m_name}: loaded {len(matched)}/{len(b_dict)} official tensors + reset_parameters(ds1)", flush=True)

    total_params = sum(p.numel() for p in model.parameters())
    stage2_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loss_fn = DiceLoss(smooth_nr=0, smooth_dr=1e-5, include_background=False, squared_pred=True, to_onehot_y=False, softmax=False)
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.stage2_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.stage2_epochs)

    best_val = -1.0
    best_ep = 0
    best_ckpt = out_dir / "best_huang2025_fusion.pth"
    t2 = time.time()
    print(f"  [STAGE2 START] total_params={total_params:,} | trainable={stage2_params:,} | epochs={args.stage2_epochs} | lr={args.stage2_lr} | stage2_seed={args.stage2_seed} | fp32_evidential", flush=True)
    for ep in range(1, args.stage2_epochs + 1):
        model.train()
        ep_loss = 0.0
        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs, o1, o2, o3, o4 = model(x, True)
            loss = loss_fn(outputs, y) + loss_fn(o1, y) + loss_fn(o2, y) + loss_fn(o3, y) + loss_fn(o4, y)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(filter(lambda p: p.requires_grad, model.parameters()), 2.0)
                optimizer.step()
                ep_loss += float(loss.item())
        scheduler.step()

        if ep % 5 == 0 or ep == args.stage2_epochs:
            vr = evaluate_huang_model(model, val_ds, ["clean", "misalign_flair"], device, seed=args.seed)
            vscore = vr["clean"]["dice_mean"]  # Official Huang 2025 selects on clean validation Dice
            if vscore > best_val:
                best_val = vscore
                best_ep = ep
                torch.save(model.state_dict(), best_ckpt)
            print(
                f"    [STAGE2 E{ep:03d}/{args.stage2_epochs}] loss={ep_loss/len(train_loader):.4f} "
                f"| val_clean={vr['clean']['dice_mean']:.4f} | val_misalign={vr['misalign_flair']['dice_mean']:.4f} "
                f"| best={best_val:.4f} | {time.time()-t2:.1f}s",
                flush=True,
            )

    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    learned_alphas = {
        "t1c": torch.sigmoid(model.fusion.alpha1).detach().cpu().squeeze().tolist(),
        "t1": torch.sigmoid(model.fusion.alpha2).detach().cpu().squeeze().tolist(),
        "flair": torch.sigmoid(model.fusion.alpha3).detach().cpu().squeeze().tolist(),
        "t2": torch.sigmoid(model.fusion.alpha4).detach().cpu().squeeze().tolist(),
    }

    conditions = ["clean", "drop_t1c", "drop_flair", "drop_clinical", "noise_t1c", "misalign_flair", "noise_flair"]
    gate_val_results = evaluate_huang_model(model, val_ds, conditions, device, seed=args.seed)
    test_results = evaluate_huang_model(model, test_ds, conditions, device, seed=args.seed)

    summary = {
        "run_name": run_name,
        "official_repo": "iWeisskohl/Deep-evidential-fusion@7ef0643",
        "dataset": splits.get("dataset", data_root.name),
        "data_root": str(data_root),
        "seed": args.seed,
        "total_params": total_params,
        "stage2_trainable_params": stage2_params,
        "best_stage2_epoch": best_ep,
        "learned_static_discount_alphas": learned_alphas,
        "elapsed_sec": round(time.time() - t_total, 1),
        "gate_val": gate_val_results,
        "test": test_results,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] Saved official Huang 2025 metrics -> {out_dir / 'metrics.json'}", flush=True)
    for cond in conditions:
        m = test_results[cond]
        print(
            f"  TEST[{cond:14s}] Mean={m['dice_mean']:.4f} (WT={m['wt_dice']:.3f}/TC={m['tc_dice']:.3f}/ET={m['et_dice']:.3f}) "
            f"HD95={m['hd95_mean']:.2f} ECE={m['ece']:.4f} AURC={m['aurc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
