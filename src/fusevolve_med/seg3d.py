"""3D dense voxel-level evidential segmentation models for Gate 0 multimodal fusion benchmarks.

Provides a fair, unified 3D multi-scale backbone supporting 6 fusion paradigms:
- fixed_early: Concatenated/averaged multi-modality feature maps + 3D U-Net decoder
- fixed_gated: Fixed reliability-gated feature fusion + 3D decoder
- fixed_cross_attn: Fixed bottleneck spatial cross-attention + 3D decoder
- static_evidential: Per-modality 3D evidential segmentation + source reliability discounting + Dempster fusion (static evidential baseline)
- smmf_style: Arbitrary-modality symmetric consistency + epistemic uncertainty-weighted fusion (SMMF-style baseline)
- fusevolve_med: Reliability-, alignment-, and Dempster-conflict-driven dynamic sparse fusion topology controller
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .evidential import (
    EvidentialHead,
    conflict_aware_evidential_fuse,
    contextual_discount,
    dempster_combine_pair,
    dirichlet_kl_divergence,
    opinion_to_probs,
)
from .operators import FusionOperatorBank
from .profiler import LabelFreeAlignmentEstimator, SourceReliabilityEstimator
from .topology_controller import FusionTopologyController, TopologyDecision


class ConvBlock3D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ModalityAdapter3D(nn.Module):
    """Lightweight per-modality bottleneck residual adapter (LoRA-style channel projection)."""

    def __init__(self, channels: int, rank: int = 8) -> None:
        super().__init__()
        self.down = nn.Conv3d(channels, rank, kernel_size=1, bias=False)
        self.up = nn.Conv3d(rank, channels, kernel_size=1, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(F.gelu(self.down(x)))


class SharedEncoder3D(nn.Module):
    """Shared 3D multi-scale encoder with per-modality lightweight adapters."""

    def __init__(self, base_ch: int = 16, adapter_rank: int = 8) -> None:
        super().__init__()
        self.chs = (base_ch, base_ch * 2, base_ch * 4, base_ch * 8)
        self.enc1 = ConvBlock3D(1, self.chs[0])
        self.enc2 = ConvBlock3D(self.chs[0], self.chs[1])
        self.enc3 = ConvBlock3D(self.chs[1], self.chs[2])
        self.enc4 = ConvBlock3D(self.chs[2], self.chs[3])
        self.pool = nn.MaxPool3d(2)
        self.adapter_rank = adapter_rank
        self.adapters = nn.ModuleDict()

    def _get_adapter(self, modality: str, device: torch.device) -> nn.Module:
        if modality not in self.adapters:
            self.adapters[modality] = ModalityAdapter3D(self.chs[3], rank=self.adapter_rank)
        return self.adapters[modality].to(device)

    def forward(self, volume: torch.Tensor, modality: str) -> Tuple[torch.Tensor, ...]:
        f1 = self.enc1(volume)
        f2 = self.enc2(self.pool(f1))
        f3 = self.enc3(self.pool(f2))
        f4 = self.enc4(self.pool(f3))
        f4 = self._get_adapter(modality, f4.device)(f4)
        return f1, f2, f3, f4


class EvidentialDecoder3D(nn.Module):
    """3D U-Net decoder outputting dense voxel-level Dirichlet evidence (B, C, D, H, W)."""

    def __init__(self, chs: Tuple[int, int, int, int], num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.up3 = nn.ConvTranspose3d(chs[3], chs[2], kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(chs[2] * 2, chs[2])
        self.up2 = nn.ConvTranspose3d(chs[2], chs[1], kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(chs[1] * 2, chs[1])
        self.up1 = nn.ConvTranspose3d(chs[1], chs[0], kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(chs[0] * 2, chs[0])
        self.out_conv = nn.Conv3d(chs[0], num_classes, kernel_size=1)

    def forward(
        self,
        f1: torch.Tensor,
        f2: torch.Tensor,
        f3: torch.Tensor,
        f4: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.up3(f4)
        if x.shape[2:] != f3.shape[2:]:
            x = F.interpolate(x, size=f3.shape[2:], mode="trilinear", align_corners=False)
        x = self.dec3(torch.cat([x, f3], dim=1))

        x = self.up2(x)
        if x.shape[2:] != f2.shape[2:]:
            x = F.interpolate(x, size=f2.shape[2:], mode="trilinear", align_corners=False)
        x = self.dec2(torch.cat([x, f2], dim=1))

        x = self.up1(x)
        if x.shape[2:] != f1.shape[2:]:
            x = F.interpolate(x, size=f1.shape[2:], mode="trilinear", align_corners=False)
        x = self.dec1(torch.cat([x, f1], dim=1))

        logits = self.out_conv(x).float()
        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=1, keepdim=True).clamp_min(1e-6)
        belief = evidence / strength  # (B, C, D, H, W)
        uncertainty = float(self.num_classes) / strength  # (B, 1, D, H, W)
        return belief, uncertainty, alpha


@dataclass
class Seg3DOutput:
    belief: torch.Tensor  # (B, C, D, H, W)
    uncertainty: torch.Tensor  # (B, 1, D, H, W)
    probs: torch.Tensor  # (B, C, D, H, W)
    aux_loss: torch.Tensor
    reliabilities: Dict[str, torch.Tensor]
    alignments: Dict[Tuple[str, str], torch.Tensor]
    conflicts: Dict[Tuple[str, str], torch.Tensor]
    topology: TopologyDecision | None
    raw_opinions: Dict[str, Tuple[torch.Tensor, torch.Tensor]] | None = None
    dec_opinion: Tuple[torch.Tensor, torch.Tensor] | None = None


def _voxel_to_channels_last(b: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return b.permute(0, 2, 3, 4, 1).contiguous(), u.permute(0, 2, 3, 4, 1).contiguous()


def _channels_last_to_voxel(b: torch.Tensor, u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return b.permute(0, 4, 1, 2, 3).contiguous(), u.permute(0, 4, 1, 2, 3).contiguous()


class FUSEvolveSeg3D(nn.Module):
    """Unified 3D multimodal evidential segmentation benchmark supporting 6 fusion modes."""

    VALID_MODES = (
        "fixed_early",
        "fixed_gated",
        "fixed_cross_attn",
        "static_evidential",
        "smmf_style",
        "fusevolve_med",
    )

    def __init__(
        self,
        mode: str = "fusevolve_med",
        num_classes: int = 2,
        base_ch: int = 16,
        meta_dim: int = 8,
        context_dim: int = 8,
        adapter_rank: int = 8,
        tabular_dim: int = 8,
        aux_mod_cap: float = 0.60,
        conflict_damping: float = 0.02,
        rel_floor: float = 0.65,
        use_lpf: bool = True,
        disable_semantic_prompt: bool = False,
        disable_conflict_aware: bool = False,
        disable_topology: bool = False,
        clinical_mode: str = "semantic_prompt",
    ) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode {mode}; expected one of {self.VALID_MODES}")
        if clinical_mode not in ("semantic_prompt", "none", "early_concat"):
            raise ValueError(f"Unknown clinical_mode {clinical_mode}")
        self.mode = mode
        self.num_classes = num_classes
        self.aux_mod_cap = float(aux_mod_cap)
        self.conflict_damping = float(conflict_damping)
        self.rel_floor = float(rel_floor)
        self.use_lpf = bool(use_lpf)
        self.disable_semantic_prompt = bool(disable_semantic_prompt)
        self.disable_conflict_aware = bool(disable_conflict_aware)
        self.disable_topology = bool(disable_topology)
        self.clinical_mode = str(clinical_mode)
        self.encoder = SharedEncoder3D(base_ch=base_ch, adapter_rank=adapter_rank)
        self.chs = self.encoder.chs
        self.bottleneck_dim = self.chs[3]

        self.modality_decoder = EvidentialDecoder3D(self.chs, num_classes=num_classes)
        self.fused_decoder = EvidentialDecoder3D(self.chs, num_classes=num_classes)
        self.tabular_encoder = nn.Sequential(
            nn.Linear(tabular_dim, self.bottleneck_dim),
            nn.LayerNorm(self.bottleneck_dim),
            nn.GELU(),
            nn.Linear(self.bottleneck_dim, self.bottleneck_dim),
        )
        self.tabular_evidential_head = EvidentialHead(
            self.bottleneck_dim, num_classes=num_classes, hidden_dim=self.bottleneck_dim
        )

        self.reliability_estimator = SourceReliabilityEstimator(
            feature_dim=self.bottleneck_dim,
            meta_dim=meta_dim,
            hidden_dim=32,
        )
        self.alignment_estimator = LabelFreeAlignmentEstimator(use_lpf=self.use_lpf)

        self.cross_attn = nn.MultiheadAttention(self.bottleneck_dim, num_heads=4, batch_first=True)
        self.cross_norm = nn.LayerNorm(self.bottleneck_dim)

        self.operator_bank = FusionOperatorBank(
            embed_dim=self.bottleneck_dim,
            num_classes=num_classes,
            num_heads=4,
        )
        self.topology_controller = FusionTopologyController(
            num_operators=5,
            context_dim=context_dim,
            hidden_dim=32,
            disable_semantic_prompt=self.disable_semantic_prompt,
            disable_conflict_aware=self.disable_conflict_aware,
        )

    def forward(
        self,
        modalities: Dict[str, torch.Tensor],
        meta_vecs: Dict[str, torch.Tensor] | None = None,
        context_vec: torch.Tensor | None = None,
        hard_topology: bool = True,
        gumbel_tau: float | None = None,
        sparsity_weight: float = 0.02,
        diversity_weight: float = 0.01,
    ) -> Seg3DOutput:
        if not modalities:
            raise ValueError("modalities must be non-empty")

        names = list(modalities.keys())
        if self.clinical_mode == "none":
            names = [m for m in names if modalities[m].ndim == 5]
        is_spatial = {m: (modalities[m].ndim == 5) for m in names}
        spatial_names = [m for m in names if is_spatial[m]]
        tabular_names = [m for m in names if not is_spatial[m]]
        if not spatial_names:
            raise ValueError("FUSEvolveSeg3D requires at least one 3D spatial modality")

        device = modalities[spatial_names[0]].device
        feats: Dict[str, Tuple[torch.Tensor, ...]] = {}
        tokens: Dict[str, torch.Tensor] = {}
        rels: Dict[str, torch.Tensor] = {}
        voxel_b: Dict[str, torch.Tensor] = {}
        voxel_u: Dict[str, torch.Tensor] = {}
        raw_opinions: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        global_b: Dict[str, torch.Tensor] = {}
        global_u: Dict[str, torch.Tensor] = {}

        for m in names:
            raw = modalities[m]
            meta = meta_vecs[m] if (meta_vecs is not None and m in meta_vecs) else None
            if is_spatial[m]:
                f1, f2, f3, f4 = self.encoder(raw, m)
                feats[m] = (f1, f2, f3, f4)
                tok = f4.flatten(2).transpose(1, 2)  # (B, N, D)
                tokens[m] = tok
                pooled = tok.mean(dim=1)
                rel_feat = pooled.detach() if self.mode == "fusevolve_med" else pooled
                rel = self.reliability_estimator(raw, rel_feat, meta)  # (B, 1)
                rels[m] = rel

                b_m, u_m, _ = self.modality_decoder(f1, f2, f3, f4)
                raw_opinions[m] = (b_m, u_m)
                b_cl, u_cl = _voxel_to_channels_last(b_m, u_m)
                rel_for_disc = rel.detach() if self.mode == "fusevolve_med" else rel
                bd_cl, ud_cl = contextual_discount(b_cl, u_cl, rel_for_disc)
                bd_v, ud_v = _channels_last_to_voxel(bd_cl, ud_cl)
                voxel_b[m] = bd_v
                voxel_u[m] = ud_v

                fg_weight = (bd_v[:, 1:].sum(dim=1, keepdim=True).detach() + 0.05)
                fg_weight = fg_weight / fg_weight.sum(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)
                global_b[m] = (bd_v * fg_weight).sum(dim=(2, 3, 4))
                global_u[m] = (ud_v * fg_weight).sum(dim=(2, 3, 4))
            else:
                tok = self.tabular_encoder(raw).unsqueeze(1)  # (B, 1, D)
                tokens[m] = tok
                pooled = tok.mean(dim=1)
                rel_feat = pooled.detach() if self.mode == "fusevolve_med" else pooled
                rel = self.reliability_estimator(raw, rel_feat, meta)  # (B, 1)
                rels[m] = rel
                ev_tab = self.tabular_evidential_head(pooled)
                rel_for_disc = rel.detach() if self.mode == "fusevolve_med" else rel
                gb, gu = contextual_discount(ev_tab.belief, ev_tab.uncertainty, rel_for_disc)
                global_b[m] = gb
                global_u[m] = gu

        alignments: Dict[Tuple[str, str], torch.Tensor] = {}
        conflicts: Dict[Tuple[str, str], torch.Tensor] = {}
        complementarities: Dict[Tuple[str, str], torch.Tensor] = {}

        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                mi, mj = names[i], names[j]
                pair = (mi, mj)
                alignments[pair] = self.alignment_estimator.estimate_pair(
                    modalities[mi],
                    modalities[mj],
                    tokens[mi],
                    tokens[mj],
                    is_spatial[mi],
                    is_spatial[mj],
                )
                _, _, conf_ij, comp_ij = dempster_combine_pair(
                    global_b[mi], global_u[mi], global_b[mj], global_u[mj]
                )
                conflicts[pair] = conf_ij
                complementarities[pair] = comp_ij

        aux_loss = torch.tensor(0.0, device=device)
        topology: TopologyDecision | None = None
        tab_bias = (
            sum(tokens[m].mean(dim=1) for m in tabular_names) / float(len(tabular_names))
            if tabular_names
            else None
        )

        dec_opinion: Tuple[torch.Tensor, torch.Tensor] | None = None
        if self.mode == "static_evidential":
            b_list = [_voxel_to_channels_last(voxel_b[m], voxel_u[m])[0] for m in spatial_names]
            u_list = [_voxel_to_channels_last(voxel_b[m], voxel_u[m])[1] for m in spatial_names]
            fb_cl, fu_cl, _ = conflict_aware_evidential_fuse(b_list, u_list, reliabilities=None, conflict_damping=0.0)
            fb, fu = _channels_last_to_voxel(fb_cl, fu_cl)
            probs = _channels_last_to_voxel(opinion_to_probs(fb_cl, fu_cl), fu_cl)[0]
            return Seg3DOutput(fb, fu, probs, aux_loss, rels, alignments, conflicts, None, raw_opinions)

        if self.mode == "fixed_early":
            w = torch.full((len(spatial_names),), 1.0 / len(spatial_names), device=device)
            fused_levels = [
                sum(w[idx] * feats[m][lvl] for idx, m in enumerate(spatial_names))
                for lvl in range(4)
            ]
            if tab_bias is not None:
                fused_levels[3] = fused_levels[3] + 0.1 * tab_bias[:, :, None, None, None]
            fb, fu, _ = self.fused_decoder(*fused_levels)

        elif self.mode == "fixed_gated":
            rel_stack = torch.cat([rels[m] for m in spatial_names], dim=-1)  # (B, M_s)
            w = F.softmax(rel_stack * 3.0, dim=-1)
            fused_levels = [
                sum(w[:, idx].view(-1, 1, 1, 1, 1) * feats[m][lvl] for idx, m in enumerate(spatial_names))
                for lvl in range(4)
            ]
            if tab_bias is not None:
                fused_levels[3] = fused_levels[3] + 0.1 * tab_bias[:, :, None, None, None]
            fb, fu, _ = self.fused_decoder(*fused_levels)

        elif self.mode == "fixed_cross_attn":
            b_shape = feats[spatial_names[0]][3].shape
            updated = {m: tokens[m] for m in spatial_names}
            for mi in spatial_names:
                for mj in names:
                    if mi == mj:
                        continue
                    attn_out, _ = self.cross_attn(tokens[mi], tokens[mj], tokens[mj], need_weights=False)
                    updated[mi] = updated[mi] + self.cross_norm(attn_out) / max(len(names) - 1, 1)
            fused_f4 = sum(
                updated[m].transpose(1, 2).reshape(b_shape) for m in spatial_names
            ) / float(len(spatial_names))
            fused_skips = [
                sum(feats[m][lvl] for m in spatial_names) / float(len(spatial_names))
                for lvl in range(3)
            ]
            fb, fu, _ = self.fused_decoder(fused_skips[0], fused_skips[1], fused_skips[2], fused_f4)

        elif self.mode == "smmf_style":
            inv_u = torch.cat([1.0 / global_u[m].clamp_min(0.05) for m in spatial_names], dim=-1)
            w = inv_u / inv_u.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            fused_levels = [
                sum(w[:, idx].view(-1, 1, 1, 1, 1) * feats[m][lvl] for idx, m in enumerate(spatial_names))
                for lvl in range(4)
            ]
            if tab_bias is not None:
                fused_levels[3] = fused_levels[3] + 0.1 * tab_bias[:, :, None, None, None]
            sym_losses: List[torch.Tensor] = []
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    pi = tokens[names[i]].mean(dim=1)
                    pj = tokens[names[j]].mean(dim=1)
                    sym_losses.append(1.0 - F.cosine_similarity(pi, pj, dim=-1).mean())
            if sym_losses:
                aux_loss = 0.05 * torch.stack(sym_losses).mean()
            fb, fu, _ = self.fused_decoder(*fused_levels)

        else:  # fusevolve_med
            rel_d = {m: rels[m].detach() for m in names}
            b_shape = feats[spatial_names[0]][3].shape
            updated_tokens = {m: tokens[m] for m in names}
            graph_names = spatial_names if self.clinical_mode == "early_concat" else names
            if not self.disable_topology:
                topology = self.topology_controller(
                    modality_names=graph_names,
                    reliabilities=rel_d,
                    uncertainties=global_u,
                    alignments=alignments,
                    conflicts=conflicts,
                    complementarities=complementarities,
                    context_vec=context_vec,
                    hard=hard_topology,
                    tau=gumbel_tau,
                )
                msg_scale = 1.0 / float(max(len(graph_names) - 1, 1))
                for mi, mj in topology.edge_pairs:
                    op_w = topology.op_weights[(mi, mj)]
                    msg_j2i = self.operator_bank.apply_pair(
                        tokens[mi], tokens[mj], rel_d[mi], rel_d[mj],
                        global_b[mi], global_u[mi], global_b[mj], global_u[mj], op_w,
                    )
                    msg_i2j = self.operator_bank.apply_pair(
                        tokens[mj], tokens[mi], rel_d[mj], rel_d[mi],
                        global_b[mj], global_u[mj], global_b[mi], global_u[mi], op_w,
                    )
                    scale_j2i = (0.35 * msg_scale) if (is_spatial[mi] and not is_spatial[mj]) else msg_scale
                    scale_i2j = (0.35 * msg_scale) if (is_spatial[mj] and not is_spatial[mi]) else msg_scale
                    updated_tokens[mi] = updated_tokens[mi] + scale_j2i * msg_j2i
                    updated_tokens[mj] = updated_tokens[mj] + scale_i2j * msg_i2j

            # Spatial alignment consensus computed strictly over spatial-to-spatial MRI pairs
            align_factors: Dict[str, torch.Tensor] = {}
            for m in spatial_names:
                pair_scores = [
                    alignments[(a, b)]
                    for (a, b) in alignments.keys()
                    if (a == m or b == m) and is_spatial[a] and is_spatial[b]
                ]
                if pair_scores:
                    mean_a = torch.stack(pair_scores, dim=0).mean(dim=0)
                    align_factors[m] = (0.20 + 0.80 * mean_a).clamp(0.1, 1.0)
                else:
                    align_factors[m] = torch.ones_like(rel_d[m])

            # Scale-aware reliability & alignment fusion:
            # Shallow skip f1 filters raw pixel noise and spatial misalignment; deeper CNN-denoised
            # scales (f2, f3, f4) use a higher reliability floor and softer temperature so irreplaceable
            # contrast/diffusion modalities (e.g., noisy T1c/DWI) keep denoised signal while misaligned
            # modalities remain attenuated via LPF spatial alignment.
            rf = self.rel_floor
            rel_soft = {m: (rf + (1.0 - rf) * rel_d[m]).clamp(0.1, 1.0) for m in spatial_names}
            w_skip_shallow = F.softmax(
                torch.cat([rel_d[m] * align_factors[m] for m in spatial_names], dim=-1) * 3.0, dim=-1
            )
            w_skip_deep = F.softmax(
                torch.cat([rel_soft[m] * align_factors[m] for m in spatial_names], dim=-1) * 2.5, dim=-1
            )
            w_bot = F.softmax(
                torch.cat([rel_soft[m] for m in spatial_names], dim=-1) * 1.5, dim=-1
            )

            fused_skips = [
                sum(
                    (w_skip_shallow if lvl == 0 else w_skip_deep)[:, idx].view(-1, 1, 1, 1, 1) * feats[m][lvl]
                    for idx, m in enumerate(spatial_names)
                )
                for lvl in range(3)
            ]
            fused_f4 = sum(
                w_bot[:, idx].view(-1, 1, 1, 1, 1) * updated_tokens[m].transpose(1, 2).reshape(b_shape)
                for idx, m in enumerate(spatial_names)
            )
            if self.clinical_mode == "early_concat" and tab_bias is not None:
                fused_f4 = fused_f4 + 0.1 * tab_bias[:, :, None, None, None]
            dec_b, dec_u, _ = self.fused_decoder(fused_skips[0], fused_skips[1], fused_skips[2], fused_f4)
            dec_opinion = (dec_b, dec_u)

            # Calibrated residual evidential fusion: primary topology-evolved fused_decoder opinion
            # anchored by gently reliability*alignment-discounted per-modality opinions.
            ev_b_list = [_voxel_to_channels_last(dec_b, dec_u)[0]]
            ev_u_list = [_voxel_to_channels_last(dec_b, dec_u)[1]]
            cap = self.aux_mod_cap
            for m in spatial_names:
                raw_b, raw_u = raw_opinions[m]
                b_cl, u_cl = _voxel_to_channels_last(raw_b, raw_u)
                eff_disc = (cap * (0.45 + 0.55 * rel_d[m]) * align_factors[m]).clamp(0.05, cap)
                b_al, u_al = contextual_discount(b_cl, u_cl, eff_disc)
                ev_b_list.append(b_al)
                ev_u_list.append(u_al)
            if self.disable_conflict_aware:
                fb_cl = torch.stack(ev_b_list, dim=0).mean(dim=0)
                fu_cl = torch.stack(ev_u_list, dim=0).mean(dim=0)
            else:
                fb_cl, fu_cl, _ = conflict_aware_evidential_fuse(
                    ev_b_list, ev_u_list, reliabilities=None, conflict_damping=self.conflict_damping
                )
            fb, fu = _channels_last_to_voxel(fb_cl, fu_cl)
            if topology is not None:
                div_loss = topology.diversity_loss if topology.diversity_loss is not None else torch.tensor(0.0, device=device)
                aux_loss = sparsity_weight * topology.sparsity_loss + diversity_weight * div_loss

        fb_cl, fu_cl = _voxel_to_channels_last(fb, fu)
        probs = _channels_last_to_voxel(opinion_to_probs(fb_cl, fu_cl), fu_cl)[0]
        return Seg3DOutput(fb, fu, probs, aux_loss, rels, alignments, conflicts, topology, raw_opinions, dec_opinion)


def evidential_seg3d_loss(
    belief: torch.Tensor,
    uncertainty: torch.Tensor,
    target_mask: torch.Tensor,
    kl_weight: float = 0.05,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Combined Soft Dice + Evidential Expected Cross-Entropy + Dirichlet KL loss for 3D segmentation."""
    with torch.amp.autocast(device_type=belief.device.type, enabled=False):
        belief = belief.float()
        uncertainty = uncertainty.float()
        num_classes = belief.shape[1]
        probs = belief + uncertainty / float(num_classes)
        target_oh = F.one_hot(target_mask.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3).float()

        # Foreground Dice loss (class 1..C-1)
        p_fg = probs[:, 1:]
        t_fg = target_oh[:, 1:]
        inter = (p_fg * t_fg).sum(dim=(0, 2, 3, 4))
        denom = p_fg.sum(dim=(0, 2, 3, 4)) + t_fg.sum(dim=(0, 2, 3, 4))
        dice_loss = 1.0 - ((2.0 * inter + 1.0) / (denom + 1.0)).mean()

        # Evidential expected cross-entropy + KL on foreground + balanced background voxels
        strength = (float(num_classes) / uncertainty.clamp_min(eps)).clamp_max(500.0)
        alpha = (belief * strength + 1.0).clamp_min(1.0)
        sum_alpha = alpha.sum(dim=1, keepdim=True)
        expected_ce = (target_oh * (torch.digamma(sum_alpha) - torch.digamma(alpha))).sum(dim=1)

        tilde_alpha = target_oh + (1.0 - target_oh) * alpha
        kl_map = dirichlet_kl_divergence(tilde_alpha.permute(0, 2, 3, 4, 1))
        # Upweight lesion voxels slightly for class imbalance
        vox_w = torch.where(target_mask > 0, 4.0, 1.0)
        ev_term = ((expected_ce + kl_weight * kl_map) * vox_w).mean() / vox_w.mean()
        return dice_loss + 0.5 * ev_term
