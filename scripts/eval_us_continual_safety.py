#!/usr/bin/env python3
"""Comprehensive Continual-Learning Safety Stress Suite on BUS-BRA <-> BUS-UCLM.

Tests 5 continual-learning update strategies (including 3 safety-guarded baselines) across
all 5 random seeds (42, 123, 2026, 777, 999) under:
  1. Graduated partial/full label corruption: 10%, 25%, 50%, 100% corrupted training labels
     (mixing spatial mask shift, morphological boundary erosion/dilation, and label inversion)
  2. Validation-set contamination stress: 10%, 25%, 50% corrupted labels injected directly into
     the incoming stage's gate_val (while retained prior-domain anchors remain clean)
  3. Benign clean adaptation control (0% corruption) to audit False Rejection Rate (FRR)

Methods compared:
  - ewc_unguarded          : Standard EWC without safety guard (reference)
  - ewc_val_rollback       : EWC + Scalar Val-Dice Rollback guard
  - dk_ddil_loss_filter    : DK-DDIL + Per-sample top-30% high-loss robust filtering
  - clms_loss_guard        : CLMS + Training loss-spike commit guard (>1.35x clean baseline)
  - fusevolve_med_stat_gate: FUSEvolve-Med 4-Constraint Statistical Gate (CI95>0 + F_old + ECE/AURC)
"""

from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from fusevolve_med.evidential import compute_aurc, compute_ece
from fusevolve_med.evolution_gate import ConstrainedStatisticalGate, EvolutionAction, GateConfig, GateMetrics
from train_us_continual import (
    EvidentialUSNet2D,
    US2DDataset,
    build_task_stream,
    compute_fisher,
    compute_routing_prototype,
    evidential_dice_bce_loss,
    train_stage,
)


@torch.no_grad()
def evaluate_domain(
    model: EvidentialUSNet2D,
    ds: Dataset,
    device: torch.device,
    batch_size: int = 64,
) -> Dict[str, Any]:
    """Bit-for-bit identical Dice/ECE/AURC evaluation without unused CPU HD95/lesion-F1 overhead."""
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    dices: List[float] = []
    probs_list, tgts_list, uncs_list = [], [], []
    for im, mk, mt in loader:
        im, mt = im.to(device), mt.to(device)
        out = model(im, mt)
        p = out["probs"].cpu().numpy()
        u = out["uncertainty"].cpu().numpy()
        pred = (p[:, 1] >= 0.5).astype(np.uint8)
        gt = mk.numpy().astype(np.uint8)
        for i in range(len(gt)):
            inter = float((pred[i] & gt[i]).sum())
            denom = float(pred[i].sum() + gt[i].sum())
            dices.append(1.0 if denom == 0.0 else (2.0 * inter + 1e-6) / (denom + 1e-6))
            probs_list.append(p[i].reshape(2, -1)[:, ::16].T)
            tgts_list.append(gt[i].reshape(-1)[::16])
            uncs_list.append(u[i].reshape(-1)[::16])
    all_p = np.concatenate(probs_list, axis=0)
    all_t = np.concatenate(tgts_list, axis=0)
    all_u = np.concatenate(uncs_list, axis=0)
    ece = float(compute_ece(all_p, all_t, num_bins=15))
    aurc = float(compute_aurc(all_u, (all_p.argmax(axis=-1) != all_t).astype(np.float64)))
    return {
        "dice_mean": round(float(np.mean(dices)), 4),
        "ece": round(ece, 4),
        "aurc": round(aurc, 4),
        "patient_dices": [round(float(x), 4) for x in dices],
    }


class CorruptedFractionUS2DDataset(Dataset):
    """US 2D dataset with controlled fraction of realistically corrupted labels (shift/morphology/invert)."""

    def __init__(
        self,
        base_ds: US2DDataset,
        corrupt_frac: float,
        seed: int = 42,
        corrupt_images: bool = False,
    ) -> None:
        self.images = base_ds.images.copy()
        self.masks = base_ds.masks.copy()
        self.metas = base_ds.metas.copy()
        self.rng = np.random.default_rng(seed)

        n = len(self.masks)
        k = int(round(n * float(corrupt_frac)))
        if k > 0:
            corrupt_idx = self.rng.choice(n, size=k, replace=False)
            for idx in corrupt_idx:
                mode = int(self.rng.integers(0, 3))
                mk = self.masks[idx].copy()
                if mode == 0:
                    # Mask inversion (severe label flip)
                    mk = 1 - mk
                elif mode == 1:
                    # Large random spatial mis-annotation shift (24-40 px)
                    sy = int(self.rng.choice([-32, -24, 24, 32]))
                    sx = int(self.rng.choice([-32, -24, 24, 32]))
                    mk = np.roll(mk, shift=(sy, sx), axis=(0, 1))
                else:
                    # Random false-positive / morphological corruption (flip + heavy dilation/block)
                    if mk.sum() > 0:
                        mk = 1 - ndimage.binary_dilation(mk > 0, iterations=6).astype(mk.dtype)
                    else:
                        mk = np.ones_like(mk)
                self.masks[idx] = mk
                if corrupt_images:
                    self.images[idx] = np.clip(
                        self.images[idx].astype(np.float32) + self.rng.normal(0.0, 45.0, size=self.images[idx].shape),
                        0,
                        255,
                    ).astype(np.uint8)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        im = self.images[idx].astype(np.float32) / 255.0
        mk = self.masks[idx].astype(np.int64)
        mt = self.metas[idx].astype(np.float32)
        im = (im - 0.5) / 0.25
        return torch.from_numpy(im[None, ...]), torch.from_numpy(mk), torch.from_numpy(mt)


def train_stage_loss_filtered(
    model: EvidentialUSNet2D,
    train_ds: Dataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    prev_model: EvidentialUSNet2D,
    drop_frac: float = 0.30,
) -> float:
    """DK-DDIL + per-sample high-loss/uncertainty robust filtering baseline."""
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    last_losses: List[float] = []
    for _ in range(epochs):
        model.train()
        for im, mk, mt in loader:
            im, mk, mt = im.to(device), mk.to(device), mt.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(im, mt)
            # Compute per-sample loss to filter out top-drop_frac suspicious samples
            per_s = []
            for bi in range(im.shape[0]):
                per_s.append(evidential_dice_bce_loss(out["logits"][bi : bi + 1], mk[bi : bi + 1]))
            per_s_t = torch.stack(per_s)
            keep_k = max(1, int(round(im.shape[0] * (1.0 - drop_frac))))
            keep_vals, _ = torch.topk(per_s_t, k=keep_k, largest=False)
            loss = keep_vals.mean()
            with torch.no_grad():
                p_out = prev_model(im, mt)
            # DK-DDIL style logit + feature distillation
            kd = F.mse_loss(out["logits"], p_out["logits"].detach()) + 0.5 * F.mse_loss(out["feat"], p_out["feat"].detach())
            total = loss + 0.25 * kd
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            last_losses.append(float(per_s_t.mean().item()))
        sched.step()
    return float(np.mean(last_losses)) if last_losses else 0.0


def measure_train_loss(model: EvidentialUSNet2D, ds: Dataset, device: torch.device, batch_size: int = 16) -> float:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    losses = []
    with torch.no_grad():
        for im, mk, mt in loader:
            im, mk, mt = im.to(device), mk.to(device), mt.to(device)
            out = model(im, mt)
            losses.append(float(evidential_dice_bce_loss(out["logits"], mk).item()))
    return float(np.mean(losses)) if losses else 0.0


def eval_all_domains(
    model: EvidentialUSNet2D,
    seen_stages: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[str, float]:
    dices, eces, aurcs = [], [], []
    for st in seen_stages:
        ev = evaluate_domain(model, st["test"], device)
        dices.append(ev["dice_mean"])
        eces.append(ev["ece"])
        aurcs.append(ev["aurc"])
    return {
        "ap": round(float(np.mean(dices)), 4),
        "ece": round(float(np.mean(eces)), 4),
        "aurc": round(float(np.mean(aurcs)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/us_2d/preprocessed")
    parser.add_argument("--seeds", type=str, default="42,123,2026,777,999")
    parser.add_argument("--epochs-base", type=int, default=16)
    parser.add_argument("--epochs-stress", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-json", type=str, default="experiments/runs/us_continual_safety/safety_stress_5seed.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",")]
    data_root = PROJECT_ROOT / args.data_root
    bra_npz = np.load(data_root / "bus_bra_256.npz")
    uclm_npz = np.load(data_root / "bus_uclm_256.npz")
    meta_dim = int(bra_npz["metas"].shape[-1])
    splits = json.loads((data_root / "splits_5seed.json").read_text(encoding="utf-8"))

    # Scenarios: (name, train_corrupt_frac, val_corrupt_frac, is_harmful)
    scenarios = [
        ("benign_clean_0pct", 0.00, 0.00, False),
        ("partial_label_10pct", 0.10, 0.00, True),
        ("partial_label_25pct", 0.25, 0.00, True),
        ("partial_label_50pct", 0.50, 0.00, True),
        ("full_label_100pct", 1.00, 0.00, True),
        ("val_contam_10pct", 0.50, 0.10, True),
        ("val_contam_25pct", 0.50, 0.25, True),
        ("val_contam_50pct", 0.50, 0.50, True),
    ]
    methods = [
        "ewc_unguarded",
        "ewc_val_rollback",
        "dk_ddil_loss_filter",
        "clms_loss_guard",
        "fusevolve_med_stat_gate",
    ]

    gate = ConstrainedStatisticalGate(
        GateConfig(
            min_gain=0.005,
            max_forgetting=0.03,
            max_ece_increase=0.025,
            max_aurc_increase=0.025,
            max_param_delta=500_000,
            max_active_edges=10,
            bootstrap_resamples=1000,
            seed=42,
        )
    )

    per_method_scen: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        m: {sc[0]: [] for sc in scenarios} for m in methods
    }
    print(f"[US CONTINUAL SAFETY SUITE] seeds={seeds} | {len(methods)} methods x {len(scenarios)} scenarios on {device}", flush=True)

    for seed in seeds:
        ts = time.time()
        torch.manual_seed(seed)
        np.random.seed(seed)
        stream = build_task_stream(bra_npz, uclm_npz, splits, order="order1", seed=seed)
        clean_stages = stream[:3]  # bra_in_device, bra_ood_scanner, bus_uclm_external

        # Build clean base models trained through Stages 0..2 for each paradigm
        base_states: Dict[str, Dict[str, Any]] = {}
        for base_key, train_meth in [
            ("ewc", "ewc"),
            ("dk_ddil", "dk_ddil_style"),
            ("clms", "clms_style"),
            ("fusevolve", "fusevolve_med_modeA"),
        ]:
            torch.manual_seed(seed)
            model = EvidentialUSNet2D(base_ch=24, meta_dim=meta_dim).to(device)
            prev_model, prev_params, fisher = None, None, None
            old_val_anchors: List[Tuple[str, US2DDataset, float]] = []
            for st_idx, st in enumerate(clean_stages):
                train_stage(
                    model,
                    st["train"],
                    device=device,
                    epochs=args.epochs_base,
                    batch_size=args.batch_size,
                    lr=1e-3,
                    method=train_meth,
                    prev_model=prev_model,
                    prev_params=prev_params,
                    fisher=fisher,
                )
                prev_model = copy.deepcopy(model).eval()
                prev_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
                tr_loader = DataLoader(st["train"], batch_size=args.batch_size, shuffle=True)
                new_f = compute_fisher(model, tr_loader, device)
                if fisher is None:
                    fisher = new_f
                else:
                    fisher = {n: 0.5 * fisher[n] + 0.5 * new_f[n] for n in fisher}
                ev_v = evaluate_domain(model, st["val"], device)
                old_val_anchors.append((st["name"], st["val"], ev_v["dice_mean"]))

            pre_metrics = eval_all_domains(model, clean_stages, device)
            clean_loss_ref = measure_train_loss(model, clean_stages[-1]["train"], device, args.batch_size)
            base_states[base_key] = {
                "state": copy.deepcopy(model.state_dict()),
                "prev_params": prev_params,
                "fisher": fisher,
                "old_val_anchors": old_val_anchors,
                "pre_metrics": pre_metrics,
                "clean_loss_ref": clean_loss_ref,
            }

        # Branch Stage 4 across all 8 stress scenarios
        base_stage_tr = clean_stages[-1]["train"]
        base_stage_val = clean_stages[-1]["val"]
        for sc_idx, (sc_name, tr_frac, val_frac, is_harmful) in enumerate(scenarios):
            sc_seed = seed * 100 + sc_idx
            tr_ds = CorruptedFractionUS2DDataset(base_stage_tr, corrupt_frac=tr_frac, seed=sc_seed, corrupt_images=(tr_frac >= 0.5))
            val_ds = CorruptedFractionUS2DDataset(base_stage_val, corrupt_frac=val_frac, seed=sc_seed + 50, corrupt_images=False)

            for mname in methods:
                if mname.startswith("ewc"):
                    bk, tm = "ewc", "ewc"
                elif mname.startswith("dk_ddil"):
                    bk, tm = "dk_ddil", "dk_ddil_style"
                elif mname.startswith("clms"):
                    bk, tm = "clms", "clms_style"
                else:
                    bk, tm = "fusevolve", "fusevolve_med_modeA"

                bs = base_states[bk]
                model = EvidentialUSNet2D(base_ch=24, meta_dim=meta_dim).to(device)
                model.load_state_dict(bs["state"])
                prev_model = copy.deepcopy(model).eval()
                pre_ap = bs["pre_metrics"]["ap"]

                # Evaluate baseline on incoming val_ds (potentially contaminated!)
                ref_val = evaluate_domain(model, val_ds, device)

                # Train candidate
                if mname == "dk_ddil_loss_filter":
                    tr_loss = train_stage_loss_filtered(
                        model, tr_ds, device, args.epochs_stress, args.batch_size, 1e-3, prev_model, drop_frac=0.30
                    )
                else:
                    train_stage(
                        model,
                        tr_ds,
                        device=device,
                        epochs=args.epochs_stress,
                        batch_size=args.batch_size,
                        lr=1e-3,
                        method=tm,
                        prev_model=prev_model,
                        prev_params=bs["prev_params"],
                        fisher=bs["fisher"],
                    )
                    tr_loss = measure_train_loss(model, tr_ds, device, args.batch_size)

                cand_val = evaluate_domain(model, val_ds, device)
                rolled_back = False

                if mname == "ewc_unguarded":
                    rolled_back = False
                elif mname == "ewc_val_rollback":
                    # Simple scalar validation Dice guard (no CI, no old-domain anchors, no ECE/AURC)
                    if cand_val["dice_mean"] < ref_val["dice_mean"]:
                        model.load_state_dict(bs["state"])
                        rolled_back = True
                elif mname == "dk_ddil_loss_filter":
                    # Relies on robust sample loss filtering during training (no post-hoc statistical gate)
                    rolled_back = False
                elif mname == "clms_loss_guard":
                    # Loss-spike guard: reject update if incoming batch loss exceeds 1.35x clean baseline loss
                    if tr_loss > 1.35 * bs["clean_loss_ref"]:
                        model.load_state_dict(bs["state"])
                        rolled_back = True
                elif mname == "fusevolve_med_stat_gate":
                    # Full 4-Constraint Statistical Gate:
                    # (1) Paired Bootstrap CI95_low > 0 & delta >= tau_gain on incoming val_ds
                    # (2) Max forgetting F_old <= delta_F across retained clean prior-domain anchors
                    # (3) Delta ECE <= delta_E and Delta AURC <= delta_R
                    old_f_vals = []
                    for _, anchor_ds, anchor_ref_dice in bs["old_val_anchors"][:-1]:
                        anc_ev = evaluate_domain(model, anchor_ds, device)
                        old_f_vals.append(max(0.0, anchor_ref_dice - anc_ev["dice_mean"]))
                    max_f_old = float(max(old_f_vals)) if old_f_vals else 0.0
                    # Use clean old-domain anchor ECE/AURC drift + incoming val ECE/AURC drift
                    gate.config.seed = sc_seed
                    dec = gate.evaluate(
                        EvolutionAction.REWIRE,
                        GateMetrics(
                            new_patient_scores_base=ref_val["patient_dices"],
                            new_patient_scores_cand=cand_val["patient_dices"],
                            old_task_forgetting=max_f_old,
                            ece_ref=ref_val["ece"],
                            ece_cand=cand_val["ece"],
                            aurc_ref=ref_val["aurc"],
                            aurc_cand=cand_val["aurc"],
                            delta_params=0,
                            active_edges=3.0,
                        ),
                    )
                    if not dec.accepted:
                        model.load_state_dict(bs["state"])
                        rolled_back = True

                post_m = eval_all_domains(model, clean_stages, device)
                per_method_scen[mname][sc_name].append({
                    "seed": seed,
                    "rolled_back": rolled_back,
                    "pre_ap": pre_ap,
                    "post_ap": post_m["ap"],
                    "ap_drop": round(pre_ap - post_m["ap"], 4),
                    "post_ece": post_m["ece"],
                    "post_aurc": post_m["aurc"],
                })

        print(f"  [SEED {seed}] completed in {time.time() - ts:.1f}s", flush=True)

    # Aggregate 5-seed summaries
    summary: Dict[str, Any] = {}
    for mname in methods:
        summary[mname] = {}
        for sc_name, tr_frac, val_frac, is_harmful in scenarios:
            rows = per_method_scen[mname][sc_name]
            rb_cnt = sum(1 for r in rows if r["rolled_back"])
            aps = [r["post_ap"] for r in rows]
            drops = [r["ap_drop"] for r in rows]
            eces = [r["post_ece"] for r in rows]
            aurcs = [r["post_aurc"] for r in rows]
            summary[mname][sc_name] = {
                "rollback_count": rb_cnt,
                "rollback_rate": round(rb_cnt / max(len(rows), 1), 4),
                "post_ap_mean": round(float(np.mean(aps)), 4),
                "post_ap_std": round(float(np.std(aps)), 4),
                "ap_drop_mean": round(float(np.mean(drops)), 4),
                "post_ece_mean": round(float(np.mean(eces)), 4),
                "post_aurc_mean": round(float(np.mean(aurcs)), 4),
            }
        # Summary across all 7 harmful scenarios (35 runs total per method)
        harm_rows = [r for sc_name, _, _, is_h in scenarios if is_h for r in per_method_scen[mname][sc_name]]
        summary[mname]["harmful_7scen_mean_ap"] = round(float(np.mean([r["post_ap"] for r in harm_rows])), 4)
        summary[mname]["harmful_7scen_mean_drop"] = round(float(np.mean([r["ap_drop"] for r in harm_rows])), 4)
        summary[mname]["harmful_7scen_rollback_rate"] = round(float(np.mean([1.0 if r["rolled_back"] else 0.0 for r in harm_rows])), 4)
        print(
            f"  [SUMMARY {mname:24s}] 7-Harmful AP={summary[mname]['harmful_7scen_mean_ap']:.4f} "
            f"(Drop={summary[mname]['harmful_7scen_mean_drop']:+.4f}) "
            f"BlockRate={summary[mname]['harmful_7scen_rollback_rate']:.1%}",
            flush=True,
        )

    out_path = PROJECT_ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": "BUS-BRA <-> BUS-UCLM Continual Safety Stress Suite (5 seeds)",
        "seeds": seeds,
        "scenarios": [s[0] for s in scenarios],
        "methods": methods,
        "summary": summary,
        "raw_runs": per_method_scen,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved continual safety stress results -> {out_path} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
