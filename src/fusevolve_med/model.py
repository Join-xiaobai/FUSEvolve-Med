"""Unified FUSEvolve-Med V2.0 end-to-end model combining shared backbone, evidential profiler, and dynamic fusion graph."""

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
    opinion_to_probs,
)
from .operators import FusionOperatorBank
from .profiler import LabelFreeAlignmentEstimator, SourceReliabilityEstimator
from .topology_controller import FusionTopologyController, TopologyDecision


class SharedSpatialPatchEncoder3D(nn.Module):
    """Lightweight shared 3D patchified foundation-style encoder with per-modality low-rank adapter."""

    def __init__(self, embed_dim: int = 64, patch_size: int = 4, lora_rank: int = 8) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.stem = nn.Sequential(
            nn.Conv3d(1, embed_dim // 2, kernel_size=patch_size, stride=patch_size),
            nn.GroupNorm(4, embed_dim // 2),
            nn.GELU(),
            nn.Conv3d(embed_dim // 2, embed_dim, kernel_size=3, padding=1),
            nn.GroupNorm(8, embed_dim),
            nn.GELU(),
        )
        self.lora_rank = lora_rank
        self.adapters = nn.ModuleDict()

    def ensure_adapter(self, modality: str) -> nn.Module:
        if modality not in self.adapters:
            self.adapters[modality] = nn.Sequential(
                nn.Linear(self.embed_dim, self.lora_rank, bias=False),
                nn.Linear(self.lora_rank, self.embed_dim, bias=False),
            )
        return self.adapters[modality]

    def forward(self, volume: torch.Tensor, modality: str) -> torch.Tensor:
        feat = self.stem(volume)  # (B, D, d, h, w)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, N, D)
        adapter = self.ensure_adapter(modality).to(tokens.device)
        return tokens + adapter(tokens)


class ClinicalTabularEncoder(nn.Module):
    """Encodes non-spatial clinical tabular / metadata vectors into the shared token space."""

    def __init__(self, in_dim: int, embed_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, tabular: torch.Tensor) -> torch.Tensor:
        return self.net(tabular).unsqueeze(1)  # (B, 1, D)


@dataclass
class FUSEvolveOutput:
    fused_belief: torch.Tensor
    fused_uncertainty: torch.Tensor
    fused_probs: torch.Tensor
    mean_conflict: torch.Tensor
    reliabilities: Dict[str, torch.Tensor]
    alignments: Dict[Tuple[str, str], torch.Tensor]
    conflicts: Dict[Tuple[str, str], torch.Tensor]
    topology: TopologyDecision


class FUSEvolveMedModel(nn.Module):
    """End-to-end prototype of FUSEvolve-Med V2.0 supporting variable 3D spatial + clinical modalities."""

    def __init__(
        self,
        num_classes: int = 4,
        embed_dim: int = 64,
        tabular_dim: int = 8,
        meta_dim: int = 8,
        context_dim: int = 8,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        self.spatial_encoder = SharedSpatialPatchEncoder3D(embed_dim=embed_dim, patch_size=patch_size)
        self.tabular_encoder = ClinicalTabularEncoder(in_dim=tabular_dim, embed_dim=embed_dim)

        self.reliability_estimator = SourceReliabilityEstimator(feature_dim=embed_dim, meta_dim=meta_dim)
        self.alignment_estimator = LabelFreeAlignmentEstimator()
        self.modality_evidential_head = EvidentialHead(embed_dim, num_classes, hidden_dim=embed_dim)
        self.fused_evidential_head = EvidentialHead(embed_dim, num_classes, hidden_dim=embed_dim)

        self.operator_bank = FusionOperatorBank(embed_dim=embed_dim, num_classes=num_classes)
        self.topology_controller = FusionTopologyController(
            num_operators=5,
            context_dim=context_dim,
        )

    def forward(
        self,
        modalities: Dict[str, torch.Tensor],
        is_spatial: Dict[str, bool],
        meta_vecs: Dict[str, torch.Tensor] | None = None,
        context_vec: torch.Tensor | None = None,
        hard_topology: bool = True,
    ) -> FUSEvolveOutput:
        if not modalities:
            raise ValueError("modalities dict must be non-empty")

        modality_names = list(modalities.keys())
        tokens: Dict[str, torch.Tensor] = {}
        reliabilities: Dict[str, torch.Tensor] = {}
        disc_beliefs: Dict[str, torch.Tensor] = {}
        disc_uncs: Dict[str, torch.Tensor] = {}

        for name in modality_names:
            raw = modalities[name]
            tok = (
                self.spatial_encoder(raw, name)
                if is_spatial[name]
                else self.tabular_encoder(raw)
            )
            tokens[name] = tok
            pooled = tok.mean(dim=1)
            meta = meta_vecs[name] if (meta_vecs is not None and name in meta_vecs) else None
            rel = self.reliability_estimator(raw, pooled, meta)
            ev_out = self.modality_evidential_head(pooled)
            b_tilde, u_tilde = contextual_discount(ev_out.belief, ev_out.uncertainty, rel)

            reliabilities[name] = rel
            disc_beliefs[name] = b_tilde
            disc_uncs[name] = u_tilde

        alignments: Dict[Tuple[str, str], torch.Tensor] = {}
        conflicts: Dict[Tuple[str, str], torch.Tensor] = {}
        complementarities: Dict[Tuple[str, str], torch.Tensor] = {}

        for i_idx in range(len(modality_names)):
            for j_idx in range(i_idx + 1, len(modality_names)):
                m_i, m_j = modality_names[i_idx], modality_names[j_idx]
                pair = (m_i, m_j)
                alignments[pair] = self.alignment_estimator.estimate_pair(
                    modalities[m_i],
                    modalities[m_j],
                    tokens[m_i],
                    tokens[m_j],
                    is_spatial[m_i],
                    is_spatial[m_j],
                )
                _, _, conf_ij, comp_ij = dempster_combine_pair(
                    disc_beliefs[m_i],
                    disc_uncs[m_i],
                    disc_beliefs[m_j],
                    disc_uncs[m_j],
                )
                conflicts[pair] = conf_ij
                complementarities[pair] = comp_ij

        topology = self.topology_controller(
            modality_names=modality_names,
            reliabilities=reliabilities,
            uncertainties=disc_uncs,
            alignments=alignments,
            conflicts=conflicts,
            complementarities=complementarities,
            context_vec=context_vec,
            hard=hard_topology,
        )

        updated_tokens: Dict[str, torch.Tensor] = {m: tokens[m] for m in modality_names}
        for (m_i, m_j) in topology.edge_pairs:
            op_w = topology.op_weights[(m_i, m_j)]
            msg_j_to_i = self.operator_bank.apply_pair(
                tokens[m_i],
                tokens[m_j],
                reliabilities[m_i],
                reliabilities[m_j],
                disc_beliefs[m_i],
                disc_uncs[m_i],
                disc_beliefs[m_j],
                disc_uncs[m_j],
                op_w,
            )
            msg_i_to_j = self.operator_bank.apply_pair(
                tokens[m_j],
                tokens[m_i],
                reliabilities[m_j],
                reliabilities[m_i],
                disc_beliefs[m_j],
                disc_uncs[m_j],
                disc_beliefs[m_i],
                disc_uncs[m_i],
                op_w,
            )
            updated_tokens[m_i] = updated_tokens[m_i] + msg_j_to_i
            updated_tokens[m_j] = updated_tokens[m_j] + msg_i_to_j

        post_beliefs: List[torch.Tensor] = []
        post_uncs: List[torch.Tensor] = []
        post_rels: List[torch.Tensor] = []
        for name in modality_names:
            ev_post = self.fused_evidential_head(updated_tokens[name].mean(dim=1))
            post_beliefs.append(ev_post.belief)
            post_uncs.append(ev_post.uncertainty)
            post_rels.append(reliabilities[name])

        fused_b, fused_u, mean_conflict = conflict_aware_evidential_fuse(
            post_beliefs,
            post_uncs,
            post_rels,
        )
        fused_probs = opinion_to_probs(fused_b, fused_u)

        return FUSEvolveOutput(
            fused_belief=fused_b,
            fused_uncertainty=fused_u,
            fused_probs=fused_probs,
            mean_conflict=mean_conflict,
            reliabilities=reliabilities,
            alignments=alignments,
            conflicts=conflicts,
            topology=topology,
        )
