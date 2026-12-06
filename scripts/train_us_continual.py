"""E2 / E3 Continual Evolution Benchmark on 2D Breast Ultrasound (BUS-BRA Multi-Scanner -> BUS-UCLM).

Evaluates 3 task orders + 1 adversarial corrupted-label stress batch across 7 continual methods:
  - finetune            : naive sequential fine-tuning
  - ewc                 : Elastic Weight Consolidation
  - lwf                 : Learning without Forgetting (logit distillation)
  - clms_style          : Source-Free prototype & feature-alignment retention (CLMS, MedIA 2025)
  - dk_ddil_style       : Dynamic low-rank domain adapter + retention (DK-DDIL, CVPR 2026)
  - fusevolve_med_modeA : Source-Free prototype distillation + reliability/conflict Adapt/Rewire + ConstrainedStatisticalGate
  - fusevolve_med_modeB : Bounded episodic buffer (8 samples/stage) + Adapt/Rewire + ConstrainedStatisticalGate

Reports Table 2 & 3 metrics: per-stage Dice, HD95, Lesion-F1, ECE, AURC, Average Performance (AP),
Average Forgetting (AF), Backward Transfer (BWT), Forward Transfer (FWT), Corrupted-Batch Rollback Accuracy,
and Evolution Action Trace. Designed for < 4 GB VRAM (runs effortlessly on RTX 2080 Ti).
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusevolve_med.evidential import compute_aurc, compute_ece
from fusevolve_med.evolution_gate import (
    ConstrainedStatisticalGate,
    EvolutionAction,
    GateConfig,
    GateMetrics,
    recommend_evolution_action,
)
from fusevolve_med.metrics_ext import compute_lesion_f1


class ConvBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, out_ch), out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LowRankAdapter2D(nn.Module):
    """Lightweight domain-specific bottleneck adapter (used by Adapt / DK-DDIL)."""

    def __init__(self, ch: int, rank: int = 8) -> None:
        super().__init__()
        self.down = nn.Conv2d(ch, rank, 1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.up = nn.Conv2d(rank, ch, 1, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.down(x)))


class DomainAdapterBranch2D(nn.Module):
    """Lightweight multi-scale domain-specific residual branch (~25K params) for non-destructive EXPAND."""

    def __init__(self, base_ch: int, num_classes: int = 2) -> None:
        super().__init__()
        self.bot_adapter = LowRankAdapter2D(base_ch * 4, rank=16)
        self.meta_film = nn.Linear(base_ch * 4, base_ch * 8)
        nn.init.zeros_(self.meta_film.weight)
        nn.init.zeros_(self.meta_film.bias)
        self.dec3_adapter = LowRankAdapter2D(base_ch * 2, rank=8)
        self.dec2_adapter = LowRankAdapter2D(base_ch, rank=8)
        self.dec1_adapter = LowRankAdapter2D(base_ch, rank=8)
        self.head_residual = nn.Conv2d(base_ch, num_classes, 1)
        nn.init.zeros_(self.head_residual.weight)
        nn.init.zeros_(self.head_residual.bias)


class EvidentialUSNet2D(nn.Module):
    """2D Multimodal Ultrasound (Image + Clinical/Device Metadata) Evidential Segmentation Network."""

    def __init__(self, base_ch: int = 24, meta_dim: int = 8, num_classes: int = 2, use_dynamic_topology: bool = True) -> None:
        super().__init__()
        self.base_ch = base_ch
        self.num_classes = num_classes
        self.use_dynamic_topology = use_dynamic_topology
        self.enc1 = ConvBlock2D(1, base_ch)
        self.enc2 = ConvBlock2D(base_ch, base_ch * 2)
        self.enc3 = ConvBlock2D(base_ch * 2, base_ch * 4)
        self.bot = ConvBlock2D(base_ch * 4, base_ch * 4)

        self.meta_enc = nn.Sequential(
            nn.Linear(meta_dim, base_ch * 2),
            nn.SiLU(inplace=True),
            nn.Linear(base_ch * 2, base_ch * 4),
        )
        # Operator bank for Ultrasound <-> Clinical/Device metadata edge:
        # 0: reliability_gated FiLM, 1: semantic_prompt cross-modulation, 2: prune (metadata dropped)
        self.film_op = nn.Linear(base_ch * 4, base_ch * 8)
        self.prompt_op = nn.Sequential(
            nn.Linear(base_ch * 4, base_ch * 4),
            nn.SiLU(inplace=True),
            nn.Linear(base_ch * 4, base_ch * 4),
        )
        self.edge_router = nn.Sequential(
            nn.Linear(base_ch * 8 + 2, 32),
            nn.SiLU(inplace=True),
            nn.Linear(32, 3),
        )
        self.rel_head = nn.Sequential(
            nn.Linear(base_ch * 4, 16),
            nn.SiLU(inplace=True),
            nn.Linear(16, 1),
            nn.Sigmoid(),
        )
        self.adapters = nn.ModuleList([DomainAdapterBranch2D(base_ch, num_classes=num_classes)])
        self.domain_prototypes: List[Tuple[torch.Tensor, int]] = []

        self.up3 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 2, stride=2)
        self.dec3 = ConvBlock2D(base_ch * 6, base_ch * 2)
        self.up2 = nn.ConvTranspose2d(base_ch * 2, base_ch, 2, stride=2)
        self.dec2 = ConvBlock2D(base_ch * 3, base_ch)
        self.up1 = nn.ConvTranspose2d(base_ch, base_ch, 2, stride=2)
        self.dec1 = ConvBlock2D(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, num_classes, 1)

    def add_domain_adapter(self) -> int:
        adp = DomainAdapterBranch2D(self.base_ch, num_classes=self.num_classes).to(next(self.parameters()).device)
        self.adapters.append(adp)
        return sum(p.numel() for p in adp.parameters())

    @staticmethod
    def build_routing_signature(
        img_pool_raw: torch.Tensor,
        meta: torch.Tensor,
        meta_available: bool = True,
    ) -> torch.Tensor:
        v_norm = F.normalize(img_pool_raw.float(), p=2, dim=-1, eps=1e-6)
        if meta_available:
            m_norm = F.normalize(meta.float(), p=2, dim=-1, eps=1e-6) * 1.5
        else:
            m_norm = torch.zeros_like(meta.float())
        return F.normalize(torch.cat([v_norm, m_norm], dim=-1), p=2, dim=-1, eps=1e-6)

    def _route_branch_indices(self, sig: torch.Tensor) -> torch.Tensor:
        if len(self.adapters) <= 1 or not self.domain_prototypes:
            return torch.zeros(sig.size(0), dtype=torch.long, device=sig.device)
        protos = torch.stack([p.to(sig.device, dtype=sig.dtype) for p, _ in self.domain_prototypes], dim=0)
        br_ids = torch.tensor([b for _, b in self.domain_prototypes], dtype=torch.long, device=sig.device)
        sims = torch.matmul(sig, protos.t())
        best_proto = sims.argmax(dim=-1)
        return br_ids[best_proto]

    def _forward_single_branch(
        self,
        e1: torch.Tensor,
        e2: torch.Tensor,
        e3: torch.Tensor,
        b_raw: torch.Tensor,
        meta: torch.Tensor,
        meta_available: bool,
        branch_idx: int,
    ) -> Dict[str, torch.Tensor]:
        branch = self.adapters[branch_idx]
        b = branch.bot_adapter(b_raw)

        img_pool = b.mean(dim=(2, 3))
        rel_img = self.rel_head(img_pool)  # (B, 1)
        m_feat = self.meta_enc(meta) if meta_available else torch.zeros_like(img_pool)
        cos_align = F.cosine_similarity(img_pool, m_feat, dim=-1, eps=1e-6).unsqueeze(-1)
        conflict_proxy = (1.0 - cos_align.clamp(-1.0, 1.0)) * 0.5

        if self.use_dynamic_topology:
            r_in = torch.cat([img_pool, m_feat, rel_img, conflict_proxy], dim=-1)
            op_probs = F.softmax(self.edge_router(r_in), dim=-1)  # (B, 3)
            gamma, beta = self.film_op(m_feat).chunk(2, dim=-1)
            out_film = b * (1.0 + 0.25 * torch.tanh(gamma)[:, :, None, None]) + 0.25 * beta[:, :, None, None]
            out_prompt = b + 0.25 * self.prompt_op(m_feat)[:, :, None, None]
            out_prune = b
            fused = (
                op_probs[:, 0:1, None, None] * out_film
                + op_probs[:, 1:2, None, None] * out_prompt
                + op_probs[:, 2:3, None, None] * out_prune
            )
            dg, db = branch.meta_film(m_feat).chunk(2, dim=-1)
            fused = fused * (1.0 + 0.25 * torch.tanh(dg)[:, :, None, None]) + 0.25 * db[:, :, None, None]
        else:
            op_probs = torch.zeros(b.size(0), 3, device=b.device, dtype=b.dtype)
            op_probs[:, 0] = 1.0
            gamma, beta = self.film_op(m_feat).chunk(2, dim=-1)
            fused = b * (1.0 + 0.25 * torch.tanh(gamma)[:, :, None, None]) + 0.25 * beta[:, :, None, None]

        d3 = branch.dec3_adapter(self.dec3(torch.cat([self.up3(fused), e3], dim=1)))
        d2 = branch.dec2_adapter(self.dec2(torch.cat([self.up2(d3), e2], dim=1)))
        d1 = branch.dec1_adapter(self.dec1(torch.cat([self.up1(d2), e1], dim=1)))
        logits = self.head(d1) + branch.head_residual(d1)

        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=1, keepdim=True)
        probs = alpha / strength
        uncertainty = float(logits.size(1)) / strength.squeeze(1)
        return {
            "logits": logits,
            "probs": probs,
            "uncertainty": uncertainty,
            "feat": img_pool,
            "rel_img": rel_img,
            "conflict": conflict_proxy,
            "op_probs": op_probs,
        }

    def forward(
        self,
        img: torch.Tensor,
        meta: torch.Tensor,
        meta_available: bool = True,
        adapter_idx: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        e1 = self.enc1(img)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b_raw = self.bot(F.max_pool2d(e3, 2))
        img_pool_raw = b_raw.mean(dim=(2, 3))
        sig = self.build_routing_signature(img_pool_raw, meta, meta_available=meta_available)

        if adapter_idx is not None:
            resolved = adapter_idx if adapter_idx >= 0 else len(self.adapters) + adapter_idx
            out = self._forward_single_branch(e1, e2, e3, b_raw, meta, meta_available, resolved)
            out["routing_sig"] = sig
            return out

        if not self.use_dynamic_topology:
            out = self._forward_single_branch(e1, e2, e3, b_raw, meta, meta_available, len(self.adapters) - 1)
            out["routing_sig"] = sig
            return out

        branch_ids = self._route_branch_indices(sig)
        unique_ids = branch_ids.unique(sorted=True)
        if len(unique_ids) == 1:
            out = self._forward_single_branch(e1, e2, e3, b_raw, meta, meta_available, int(unique_ids[0].item()))
            out["routing_sig"] = sig
            return out

        bsz = img.size(0)
        merged: Dict[str, Optional[torch.Tensor]] = {
            k: None for k in ("logits", "probs", "uncertainty", "feat", "rel_img", "conflict", "op_probs")
        }
        for uid in unique_ids.tolist():
            mask = branch_ids == uid
            sub = self._forward_single_branch(
                e1[mask], e2[mask], e3[mask], b_raw[mask], meta[mask], meta_available, int(uid)
            )
            for k, v in sub.items():
                if merged[k] is None:
                    merged[k] = torch.empty((bsz,) + v.shape[1:], dtype=v.dtype, device=v.device)
                merged[k][mask] = v
        out = {k: v for k, v in merged.items() if v is not None}
        out["routing_sig"] = sig
        return out


def evidential_dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    evidence = F.softplus(logits)
    alpha = evidence + 1.0
    s = alpha.sum(dim=1, keepdim=True)
    probs = alpha / s
    y_oh = F.one_hot(target.long(), num_classes=logits.size(1)).permute(0, 3, 1, 2).float()
    # Evidential MSE + Soft Dice on foreground class
    err = (y_oh - probs) ** 2
    var = probs * (1.0 - probs) / (s + 1.0)
    edl = (err + var).sum(dim=1).mean()
    p_fg = probs[:, 1]
    t_fg = (target == 1).float()
    inter = (p_fg * t_fg).sum(dim=(1, 2))
    denom = p_fg.sum(dim=(1, 2)) + t_fg.sum(dim=(1, 2))
    dice_loss = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return edl + dice_loss


class US2DDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        masks: np.ndarray,
        metas: np.ndarray,
        indices: List[int],
        augment: bool = False,
        corrupt_labels: bool = False,
        seed: int = 42,
    ) -> None:
        self.images = images[indices]
        self.masks = masks[indices].copy()
        self.metas = metas[indices]
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        if corrupt_labels:
            # Adversarial corrupted batch: randomly invert/shift masks & inject heavy speckle noise
            self.masks = 1 - self.masks
            self.images = np.clip(
                self.images.astype(np.float32) + self.rng.normal(0.0, 65.0, size=self.images.shape),
                0,
                255,
            ).astype(np.uint8)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        im = self.images[idx].astype(np.float32) / 255.0
        mk = self.masks[idx].astype(np.int64)
        mt = self.metas[idx].astype(np.float32)
        if self.augment:
            if self.rng.random() < 0.5:
                im = np.fliplr(im).copy()
                mk = np.fliplr(mk).copy()
            if self.rng.random() < 0.25:
                im = np.clip(im + self.rng.normal(0.0, 0.05, size=im.shape).astype(np.float32), 0.0, 1.0)
        im = (im - 0.5) / 0.25
        return torch.from_numpy(im[None, ...]), torch.from_numpy(mk), torch.from_numpy(mt)


def hd95_2d(pred: np.ndarray, target: np.ndarray) -> float:
    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return 128.0
    pb = pred ^ ndimage.binary_erosion(pred)
    tb = target ^ ndimage.binary_erosion(target)
    if not pb.any():
        pb = pred
    if not tb.any():
        tb = target
    dt_t = ndimage.distance_transform_edt(~tb)
    dt_p = ndimage.distance_transform_edt(~pb)
    return float(np.percentile(np.concatenate([dt_t[pb], dt_p[tb]]), 95))


@torch.no_grad()
def evaluate_domain(
    model: EvidentialUSNet2D,
    ds: US2DDataset,
    device: torch.device,
    batch_size: int = 32,
) -> Dict[str, Any]:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    dices, hd95s, lf1s = [], [], []
    probs_list, tgts_list, uncs_list = [], [], []
    conflicts, feats = [], []
    op_counts = np.zeros(3, dtype=np.float64)

    for im, mk, mt in loader:
        im, mt = im.to(device), mt.to(device)
        out = model(im, mt)
        p = out["probs"].cpu().numpy()
        u = out["uncertainty"].cpu().numpy()
        pred = (p[:, 1] >= 0.5).astype(np.uint8)
        gt = mk.numpy().astype(np.uint8)
        conflicts.append(float(out["conflict"].mean().item()))
        feats.append(out["feat"].cpu().numpy())
        op_counts += out["op_probs"].sum(dim=0).cpu().numpy()

        for i in range(len(gt)):
            inter = float((pred[i] & gt[i]).sum())
            denom = float(pred[i].sum() + gt[i].sum())
            d = 1.0 if denom == 0.0 else (2.0 * inter + 1e-6) / (denom + 1e-6)
            dices.append(d)
            hd95s.append(hd95_2d(pred[i].astype(bool), gt[i].astype(bool)))
            lf1s.append(compute_lesion_f1(pred[i], gt[i])["f1"])
            # Subsample pixels for fast exact ECE/AURC
            probs_list.append(p[i].reshape(2, -1)[:, ::16].T)
            tgts_list.append(gt[i].reshape(-1)[::16])
            uncs_list.append(u[i].reshape(-1)[::16])

    all_p = np.concatenate(probs_list, axis=0)
    all_t = np.concatenate(tgts_list, axis=0)
    all_u = np.concatenate(uncs_list, axis=0)
    ece = float(compute_ece(all_p, all_t, num_bins=15))
    aurc = float(compute_aurc(all_u, (all_p.argmax(axis=-1) != all_t).astype(np.float64)))
    op_freq = (op_counts / max(op_counts.sum(), 1.0)).round(4).tolist()
    proto = np.concatenate(feats, axis=0).mean(axis=0)
    return {
        "dice_mean": round(float(np.mean(dices)), 4),
        "dice_std": round(float(np.std(dices)), 4),
        "hd95_mean": round(float(np.mean(hd95s)), 3),
        "lesion_f1": round(float(np.mean(lf1s)), 4),
        "ece": round(ece, 4),
        "aurc": round(aurc, 4),
        "mean_conflict": round(float(np.mean(conflicts)), 4),
        "op_freq": {"film": op_freq[0], "semantic_prompt": op_freq[1], "prune": op_freq[2]},
        "patient_dices": [round(float(x), 4) for x in dices],
        "prototype": proto.tolist(),
    }


def compute_fisher(model: nn.Module, loader: DataLoader, device: torch.device, max_batches: int = 8) -> Dict[str, torch.Tensor]:
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    cnt = 0
    for im, mk, mt in loader:
        im, mk, mt = im.to(device), mk.to(device), mt.to(device)
        model.zero_grad(set_to_none=True)
        out = model(im, mt)
        loss = evidential_dice_bce_loss(out["logits"], mk)
        loss.backward()
        for n, p in model.named_parameters():
            if p.requires_grad and p.grad is not None:
                fisher[n] += p.grad.detach().pow(2)
        cnt += 1
        if cnt >= max_batches:
            break
    for n in fisher:
        fisher[n] /= max(cnt, 1)
    return fisher


@torch.no_grad()
def compute_routing_prototype(
    model: EvidentialUSNet2D,
    ds: US2DDataset,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    model.eval()
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    sigs = []
    for im, _, mt in loader:
        im, mt = im.to(device), mt.to(device)
        e1 = model.enc1(im)
        e2 = model.enc2(F.max_pool2d(e1, 2))
        e3 = model.enc3(F.max_pool2d(e2, 2))
        b_raw = model.bot(F.max_pool2d(e3, 2))
        sig = model.build_routing_signature(b_raw.mean(dim=(2, 3)), mt, meta_available=True)
        sigs.append(sig.cpu())
    proto = torch.cat(sigs, dim=0).mean(dim=0)
    return F.normalize(proto, p=2, dim=-1, eps=1e-6)


def train_stage(
    model: EvidentialUSNet2D,
    train_ds: US2DDataset,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    method: str,
    prev_model: Optional[EvidentialUSNet2D] = None,
    prev_params: Optional[Dict[str, torch.Tensor]] = None,
    fisher: Optional[Dict[str, torch.Tensor]] = None,
    prev_protos: Optional[List[torch.Tensor]] = None,
    replay_samples: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None,
    adapter_idx: Optional[int] = None,
    adapter_only: bool = False,
) -> None:
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    use_amp = device.type == "cuda"
    major = torch.cuda.get_device_capability(device)[0] if use_amp else 0
    amp_dtype = torch.bfloat16 if (use_amp and major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    for _ in range(epochs):
        model.train()
        for im, mk, mt in loader:
            im, mk, mt = im.to(device), mk.to(device), mt.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(im, mt, adapter_idx=adapter_idx)
                loss = evidential_dice_bce_loss(out["logits"], mk)

                if prev_model is not None and not adapter_only:
                    if method == "ewc" and fisher is not None and prev_params is not None:
                        ewc_pen = 0.0
                        for n, p in model.named_parameters():
                            if p.requires_grad and n in fisher:
                                ewc_pen = ewc_pen + (fisher[n] * (p - prev_params[n]).pow(2)).sum()
                        loss = loss + 15.0 * ewc_pen
                    elif method in ("lwf", "clms_style", "dk_ddil_style", "fusevolve_med_modeA", "fusevolve_med_modeB"):
                        with torch.no_grad():
                            old_out = prev_model(im, mt)
                        kd = F.mse_loss(out["probs"], old_out["probs"])
                        feat_kd = F.mse_loss(out["feat"], old_out["feat"])
                        w_kd = 1.5 if method in ("lwf", "clms_style", "fusevolve_med_modeA", "fusevolve_med_modeB") else 1.0
                        loss = loss + w_kd * kd + (0.25 * feat_kd if method != "lwf" else 0.0)
                        if method in ("fusevolve_med_modeA", "fusevolve_med_modeB") and fisher is not None and prev_params is not None:
                            ewc_pen = 0.0
                            for n, p in model.named_parameters():
                                if p.requires_grad and n in fisher and n in prev_params:
                                    ewc_pen = ewc_pen + (fisher[n] * (p - prev_params[n]).pow(2)).sum()
                            loss = loss + 20.0 * ewc_pen
                        if prev_protos and method in ("clms_style", "fusevolve_med_modeA"):
                            # Source-Free prototype stability anchor
                            cur_proto = out["feat"].mean(dim=0)
                            p_reg = torch.stack([1.0 - F.cosine_similarity(cur_proto.unsqueeze(0), pr.unsqueeze(0)).mean() for pr in prev_protos]).mean()
                            loss = loss + 0.1 * p_reg

                if replay_samples and method == "fusevolve_med_modeB" and not adapter_only:
                    r_im = torch.stack([s[0] for s in replay_samples]).to(device)
                    r_mk = torch.stack([s[1] for s in replay_samples]).to(device)
                    r_mt = torch.stack([s[2] for s in replay_samples]).to(device)
                    r_out = model(r_im, r_mt)
                    loss = loss + 0.75 * evidential_dice_bce_loss(r_out["logits"], r_mk)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sched.step()


def build_task_stream(
    bra_npz: Any,
    uclm_npz: Any,
    splits: Dict[str, Any],
    order: str,
    seed: int,
    max_per_stage: int = 0,
) -> List[Dict[str, Any]]:
    lod = splits["bus_bra"]["leave_one_device_ood"]
    u_sp = splits["bus_uclm"]["random_seeds"][str(seed)]

    # Split OOD device indices into train / gate_val / test (60/20/20) deterministically
    rng = np.random.default_rng(seed)
    ood_all = list(lod["test_ood"])
    rng.shuffle(ood_all)
    n_ood = len(ood_all)
    ood_tr = ood_all[: int(0.6 * n_ood)]
    ood_va = ood_all[int(0.6 * n_ood) : int(0.8 * n_ood)]
    ood_te = ood_all[int(0.8 * n_ood) :]

    # Split In-Device BUS-BRA train/val/test
    in_tr = list(lod["train"])
    in_va = list(lod["gate_val"])
    rng.shuffle(in_tr)
    n_te_in = max(16, int(0.2 * len(in_tr)))
    in_te = in_tr[:n_te_in]
    in_tr = in_tr[n_te_in:]

    u_tr = list(u_sp["adapt_train"])
    u_va_all = list(u_sp["gate_val"])
    u_va_lesion = [i for i in u_va_all if int(uclm_npz["masks"][i].sum()) > 0]
    u_va = u_va_lesion if u_va_lesion else u_va_all
    u_te = list(u_sp["external_test_lesion_only"])

    if max_per_stage > 0:
        in_tr, in_va, in_te = in_tr[:max_per_stage], in_va[:max_per_stage], in_te[:max_per_stage]
        ood_tr, ood_va, ood_te = ood_tr[:max_per_stage], ood_va[:max_per_stage], ood_te[:max_per_stage]
        u_tr, u_va, u_te = u_tr[:max_per_stage], u_va[:max_per_stage], u_te[:max_per_stage]

    doms = {
        "bra_in_device": {
            "name": "bra_in_device",
            "train": US2DDataset(bra_npz["images"], bra_npz["masks"], bra_npz["metas"], in_tr, augment=True, seed=seed),
            "val": US2DDataset(bra_npz["images"], bra_npz["masks"], bra_npz["metas"], in_va, seed=seed),
            "test": US2DDataset(bra_npz["images"], bra_npz["masks"], bra_npz["metas"], in_te, seed=seed),
            "is_new_center": False,
        },
        "bra_ood_scanner": {
            "name": "bra_ood_scanner",
            "train": US2DDataset(bra_npz["images"], bra_npz["masks"], bra_npz["metas"], ood_tr, augment=True, seed=seed + 1),
            "val": US2DDataset(bra_npz["images"], bra_npz["masks"], bra_npz["metas"], ood_va, seed=seed + 1),
            "test": US2DDataset(bra_npz["images"], bra_npz["masks"], bra_npz["metas"], ood_te, seed=seed + 1),
            "is_new_center": False,
        },
        "bus_uclm_external": {
            "name": "bus_uclm_external",
            "train": US2DDataset(uclm_npz["images"], uclm_npz["masks"], uclm_npz["metas"], u_tr, augment=True, seed=seed + 2),
            "val": US2DDataset(uclm_npz["images"], uclm_npz["masks"], uclm_npz["metas"], u_va, seed=seed + 2),
            "test": US2DDataset(uclm_npz["images"], uclm_npz["masks"], uclm_npz["metas"], u_te, seed=seed + 2),
            "is_new_center": True,
        },
    }

    order_map = {
        "order1": ["bra_in_device", "bra_ood_scanner", "bus_uclm_external"],
        "order2": ["bra_ood_scanner", "bra_in_device", "bus_uclm_external"],
        "order3": ["bus_uclm_external", "bra_in_device", "bra_ood_scanner"],
    }
    stream = [doms[k] for k in order_map[order]]
    # Append adversarial corrupted batch stress test (Stage 4)
    corrupt_ds = US2DDataset(
        uclm_npz["images"],
        uclm_npz["masks"],
        uclm_npz["metas"],
        u_tr,
        augment=False,
        corrupt_labels=True,
        seed=seed + 99,
    )
    stream.append(
        {
            "name": "corrupted_stress_batch",
            "train": corrupt_ds,
            "val": doms["bus_uclm_external"]["val"],
            "test": doms["bus_uclm_external"]["test"],
            "is_corrupted": True,
            "is_new_center": False,
        }
    )
    return stream


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--method",
        choices=["finetune", "ewc", "lwf", "clms_style", "dk_ddil_style", "fusevolve_med_modeA", "fusevolve_med_modeB"],
        required=True,
    )
    parser.add_argument("--order", choices=["order1", "order2", "order3"], default="order1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs-per-stage", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--base-ch", type=int, default=24)
    parser.add_argument("--max-per-stage", type=int, default=0, help=">0 for fast CPU smoke test")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--disable-expand-escalation", action="store_true", help="Ablation: disable autonomous Rewire-to-Expand escalation")
    parser.add_argument("--run-name", type=str, default="")
    args = parser.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    prep_dir = PROJECT_ROOT / "data" / "us_2d" / "preprocessed"
    bra_npz = np.load(prep_dir / "bus_bra_256.npz")
    uclm_npz = np.load(prep_dir / "bus_uclm_256.npz")
    splits = json.loads((prep_dir / "splits_5seed.json").read_text(encoding="utf-8"))

    stream = build_task_stream(bra_npz, uclm_npz, splits, args.order, args.seed, max_per_stage=args.max_per_stage)
    use_dyn = args.method in ("fusevolve_med_modeA", "fusevolve_med_modeB")
    model = EvidentialUSNet2D(base_ch=args.base_ch, meta_dim=8, num_classes=2, use_dynamic_topology=use_dyn).to(device)
    gate = ConstrainedStatisticalGate(
        GateConfig(min_gain=0.005, max_forgetting=0.03, max_ece_increase=0.025, max_aurc_increase=0.025, seed=args.seed)
    )

    n_real = 3
    perf_matrix = np.zeros((n_real, n_real), dtype=np.float64)  # perf_matrix[t, j] = test dice on domain j after stage t
    zero_shot_fwt = np.zeros(n_real, dtype=np.float64)
    stage_logs: List[Dict[str, Any]] = []
    prev_model: Optional[EvidentialUSNet2D] = None
    prev_params: Optional[Dict[str, torch.Tensor]] = None
    fisher: Optional[Dict[str, torch.Tensor]] = None
    prev_protos: List[torch.Tensor] = []
    replay_samples: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    seen_val_sets: List[Tuple[str, US2DDataset, float]] = []

    for stage_idx, stage in enumerate(stream):
        sname = stage["name"]
        is_corrupt = bool(stage.get("is_corrupted", False))

        # Evaluate zero-shot baseline before adapting to stage >= 1
        pre_val = evaluate_domain(model, stage["val"], device)
        if not is_corrupt and stage_idx > 0:
            zero_shot_fwt[stage_idx] = evaluate_domain(model, stage["test"], device)["dice_mean"]

        delta_params = 0
        chosen_action = EvolutionAction.ADAPT
        if stage_idx > 0:
            prev_proto = prev_protos[-1].cpu().numpy() if prev_protos else np.array(pre_val["prototype"])
            cur_proto = np.array(pre_val["prototype"])
            cos_shift = float(
                1.0
                - np.dot(prev_proto, cur_proto)
                / max(float(np.linalg.norm(prev_proto) * np.linalg.norm(cur_proto)), 1e-6)
            )
            chosen_action = recommend_evolution_action(
                has_new_modality_family_or_task=bool(stage.get("is_new_center", False)),
                mean_conflict=pre_val["mean_conflict"],
                mean_alignment_drop=cos_shift,
                domain_shift_score=cos_shift,
            )

        backup_state = copy.deepcopy(model.state_dict())
        backup_n_adapters = len(model.adapters)
        backup_protos = [(p.clone(), b) for p, b in model.domain_prototypes]

        if stage_idx > 0 and args.method == "dk_ddil_style":
            delta_params = model.add_domain_adapter()

        # First attempt: plastic adaptation (REWIRE / regularized shared update)
        active_branch_idx = 0 if use_dyn else (len(model.adapters) - 1)
        train_stage(
            model,
            stage["train"],
            device=device,
            epochs=args.epochs_per_stage,
            batch_size=args.batch_size,
            lr=args.lr if stage_idx == 0 else args.lr * 0.5,
            method=args.method,
            prev_model=prev_model,
            prev_params=prev_params,
            fisher=fisher,
            prev_protos=prev_protos,
            replay_samples=replay_samples if replay_samples else None,
            adapter_idx=active_branch_idx if use_dyn else None,
            adapter_only=False,
        )

        post_val = evaluate_domain(model, stage["val"], device)
        old_forgetting = 0.0
        if seen_val_sets:
            drops = []
            for _, vds, ref_d in seen_val_sets:
                cur_d = evaluate_domain(model, vds, device)["dice_mean"]
                drops.append(max(0.0, ref_d - cur_d))
            old_forgetting = float(np.mean(drops))

        rolled_back = False
        accepted_branch_idx = active_branch_idx
        gate_info: Dict[str, Any] = {"gated": False}
        if use_dyn and stage_idx > 0:
            gm = GateMetrics(
                new_patient_scores_base=pre_val["patient_dices"],
                new_patient_scores_cand=post_val["patient_dices"],
                old_task_forgetting=old_forgetting,
                ece_ref=pre_val["ece"],
                ece_cand=post_val["ece"],
                aurc_ref=pre_val["aurc"],
                aurc_cand=post_val["aurc"],
                delta_params=delta_params,
                active_edges=1.0,
            )
            dec = gate.evaluate(chosen_action, gm)
            escalated_to_expand = False
            # Autonomous gate-driven escalation: if plastic update gained significantly on the new domain
            # (strictly on gate_val) yet violated old-domain forgetting or calibration trade-off, escalate to
            # non-destructive EXPAND with frozen shared backbone + task-ID-free prototype-routed residual branch.
            if (
                not args.disable_expand_escalation
                and dec.rollback
                and dec.summary["mean_gain"] >= gate.config.min_gain
                and dec.summary["ci_low"] > 0.0
            ):
                while len(model.adapters) > backup_n_adapters:
                    model.adapters.pop(-1)
                model.load_state_dict(backup_state)
                model.domain_prototypes = [(p.clone(), b) for p, b in backup_protos]

                delta_params = model.add_domain_adapter()
                new_branch_idx = len(model.adapters) - 1
                for p in model.parameters():
                    p.requires_grad_(False)
                for p in model.adapters[new_branch_idx].parameters():
                    p.requires_grad_(True)

                train_stage(
                    model,
                    stage["train"],
                    device=device,
                    epochs=args.epochs_per_stage,
                    batch_size=args.batch_size,
                    lr=args.lr * 2.0,
                    method=args.method,
                    adapter_idx=new_branch_idx,
                    adapter_only=True,
                )
                for p in model.parameters():
                    p.requires_grad_(True)

                cand_proto = compute_routing_prototype(model, stage["train"], device)
                model.domain_prototypes.append((cand_proto, new_branch_idx))

                post_val_exp = evaluate_domain(model, stage["val"], device)
                old_forgetting_exp = 0.0
                if seen_val_sets:
                    drops_exp = []
                    for _, vds, ref_d in seen_val_sets:
                        cur_d = evaluate_domain(model, vds, device)["dice_mean"]
                        drops_exp.append(max(0.0, ref_d - cur_d))
                    old_forgetting_exp = float(np.mean(drops_exp))

                gm_exp = GateMetrics(
                    new_patient_scores_base=pre_val["patient_dices"],
                    new_patient_scores_cand=post_val_exp["patient_dices"],
                    old_task_forgetting=old_forgetting_exp,
                    ece_ref=pre_val["ece"],
                    ece_cand=post_val_exp["ece"],
                    aurc_ref=pre_val["aurc"],
                    aurc_cand=post_val_exp["aurc"],
                    delta_params=delta_params,
                    active_edges=1.0,
                )
                dec_exp = gate.evaluate(EvolutionAction.EXPAND, gm_exp)
                if dec_exp.accepted:
                    dec = dec_exp
                    post_val = post_val_exp
                    chosen_action = EvolutionAction.EXPAND
                    accepted_branch_idx = new_branch_idx
                    escalated_to_expand = True
                else:
                    while len(model.adapters) > backup_n_adapters:
                        model.adapters.pop(-1)
                    model.load_state_dict(backup_state)
                    model.domain_prototypes = [(p.clone(), b) for p, b in backup_protos]
                    dec = dec_exp

            gate_info = {
                "gated": True,
                "action": chosen_action.value,
                "escalated_to_expand": escalated_to_expand,
                "accepted": dec.accepted,
                "rollback": dec.rollback,
                "failed_constraints": dec.failed_constraints,
                "summary": dec.summary,
            }
            if dec.rollback:
                while len(model.adapters) > backup_n_adapters:
                    model.adapters.pop(-1)
                model.load_state_dict(backup_state)
                model.domain_prototypes = [(p.clone(), b) for p, b in backup_protos]
                rolled_back = True

        stage_eval: Dict[str, Any] = {}
        for j in range(n_real):
            res_j = evaluate_domain(model, stream[j]["test"], device)
            stage_eval[stream[j]["name"]] = {
                k: res_j[k] for k in ("dice_mean", "hd95_mean", "lesion_f1", "ece", "aurc", "op_freq")
            }
            if not is_corrupt:
                perf_matrix[stage_idx, j] = res_j["dice_mean"]

        stage_logs.append(
            {
                "stage": stage_idx,
                "name": sname,
                "is_corrupted": is_corrupt,
                "chosen_action": chosen_action.value,
                "rolled_back": rolled_back,
                "gate": gate_info,
                "eval_all_domains": stage_eval,
            }
        )
        print(
            f"[STAGE {stage_idx}:{sname:22s}] method={args.method} action={chosen_action.value:6s} "
            f"rollback={rolled_back} | dices="
            + ", ".join(f"{k}:{v['dice_mean']:.4f}" for k, v in stage_eval.items()),
            flush=True,
        )

        # Update continual memory ONLY if update was accepted (not rolled back) and not corrupted
        if not rolled_back and not is_corrupt:
            if use_dyn and (stage_idx == 0 or not gate_info.get("escalated_to_expand", False)):
                stage_proto = compute_routing_prototype(model, stage["train"], device)
                model.domain_prototypes.append((stage_proto, accepted_branch_idx))
            prev_model = copy.deepcopy(model).eval()
            for p in prev_model.parameters():
                p.requires_grad_(False)
            prev_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            if args.method in ("ewc", "fusevolve_med_modeA", "fusevolve_med_modeB"):
                f_loader = DataLoader(stage["train"], batch_size=args.batch_size, shuffle=True, num_workers=0)
                fisher = compute_fisher(model, f_loader, device)
            prev_protos.append(torch.tensor(post_val["prototype"], dtype=torch.float32, device=device))
            seen_val_sets.append((sname, stage["val"], post_val["dice_mean"]))
            if args.method == "fusevolve_med_modeB":
                # Keep bounded 8 representative lesion-bearing samples per seen stage
                pos_indices = [bi for bi in range(len(stage["train"])) if int(stage["train"].masks[bi].sum()) > 0]
                pick = pos_indices[:8] if len(pos_indices) >= 8 else list(range(min(8, len(stage["train"]))))
                for bi in pick:
                    replay_samples.append(stage["train"][bi])

    # Continual learning summary metrics over the 3 clean clinical stages
    ap = float(np.mean(perf_matrix[-1, :]))
    bwt = float(np.mean([perf_matrix[-1, j] - perf_matrix[j, j] for j in range(n_real - 1)]))
    af = float(np.mean([max(0.0, np.max(perf_matrix[: n_real - 1, j]) - perf_matrix[-1, j]) for j in range(n_real - 1)]))
    fwt = float(np.mean(zero_shot_fwt[1:]))
    corrupt_rollback = bool(stage_logs[-1]["rolled_back"])
    post_corrupt_ap = float(np.mean([v["dice_mean"] for v in stage_logs[-1]["eval_all_domains"].values()]))
    post_corrupt_ece = float(np.mean([v["ece"] for v in stage_logs[-1]["eval_all_domains"].values()]))
    post_corrupt_aurc = float(np.mean([v["aurc"] for v in stage_logs[-1]["eval_all_domains"].values()]))

    run_name = args.run_name or f"us_continual_{args.order}_{args.method}_seed{args.seed}"
    out_dir = PROJECT_ROOT / "experiments" / "runs" / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": run_name,
        "method": args.method,
        "order": args.order,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "summary": {
            "average_performance_AP": round(ap, 4),
            "average_forgetting_AF": round(af, 4),
            "backward_transfer_BWT": round(bwt, 4),
            "forward_transfer_FWT": round(fwt, 4),
            "corrupted_batch_rolled_back": corrupt_rollback,
            "post_corrupt_AP": round(post_corrupt_ap, 4),
            "post_corrupt_ECE": round(post_corrupt_ece, 4),
            "post_corrupt_AURC": round(post_corrupt_aurc, 4),
        },
        "perf_matrix": np.round(perf_matrix, 4).tolist(),
        "stages": stage_logs,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] {run_name} | summary={payload['summary']}", flush=True)


if __name__ == "__main__":
    main()
