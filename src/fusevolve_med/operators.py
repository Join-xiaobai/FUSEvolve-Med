"""Structured cross-modal fusion operator bank (5 physically grounded operators)."""

from __future__ import annotations

from enum import IntEnum
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .evidential import dempster_combine_pair


class FusionOperatorId(IntEnum):
    PRUNE = 0
    SPATIAL_CROSS_ATTN = 1
    RELIABILITY_GATED = 2
    SEMANTIC_PROMPT = 3
    EVIDENTIAL_LATE = 4


OPERATOR_NAMES: Dict[int, str] = {
    FusionOperatorId.PRUNE: "prune",
    FusionOperatorId.SPATIAL_CROSS_ATTN: "spatial_cross_attn",
    FusionOperatorId.RELIABILITY_GATED: "reliability_gated",
    FusionOperatorId.SEMANTIC_PROMPT: "semantic_prompt",
    FusionOperatorId.EVIDENTIAL_LATE: "evidential_late",
}


class FusionOperatorBank(nn.Module):
    """Implements the 5 cross-modal edge operators selected by the FusionTopologyController."""

    def __init__(self, embed_dim: int, num_classes: int, num_heads: int = 4) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.spatial_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.spatial_norm = nn.LayerNorm(embed_dim)

        self.gate_mlp = nn.Sequential(
            nn.Linear(embed_dim * 2 + 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid(),
        )
        self.semantic_proj = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.evidence_to_feat = nn.Sequential(
            nn.Linear(num_classes + 1, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
        )
        self.op_scales = nn.Parameter(torch.full((4,), 0.15))

    def apply_pair(
        self,
        tokens_i: torch.Tensor,
        tokens_j: torch.Tensor,
        rel_i: torch.Tensor,
        rel_j: torch.Tensor,
        belief_i: torch.Tensor,
        unc_i: torch.Tensor,
        belief_j: torch.Tensor,
        unc_j: torch.Tensor,
        op_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted message from modality j to modality i under operator weights (B, 5)."""
        batch_size, n_tokens_i, dim = tokens_i.shape
        pooled_i = tokens_i.mean(dim=1)
        pooled_j = tokens_j.mean(dim=1)

        op0_prune = torch.zeros_like(tokens_i)

        attn_out, _ = self.spatial_attn(tokens_i, tokens_j, tokens_j, need_weights=False)
        op1_spatial = self.op_scales[0] * self.spatial_norm(attn_out)

        gate_in = torch.cat([pooled_i, pooled_j, rel_i, rel_j], dim=-1)
        gate = self.gate_mlp(gate_in).unsqueeze(1)
        if tokens_j.shape[1] == n_tokens_i:
            op2_gated = self.op_scales[1] * (gate * tokens_j)
        else:
            op2_gated = self.op_scales[1] * (gate * pooled_j.unsqueeze(1).expand(-1, n_tokens_i, -1))

        sem_msg = self.semantic_proj(torch.cat([pooled_i, pooled_j], dim=-1))
        op3_semantic = self.op_scales[2] * sem_msg.unsqueeze(1).expand(-1, n_tokens_i, -1)

        comb_b, comb_u, _, _ = dempster_combine_pair(belief_i, unc_i, belief_j, unc_j)
        ev_feat = self.evidence_to_feat(torch.cat([comb_b, comb_u], dim=-1))
        op4_evidential = self.op_scales[3] * ev_feat.unsqueeze(1).expand(-1, n_tokens_i, -1)

        stacked = torch.stack(
            [op0_prune, op1_spatial, op2_gated, op3_semantic, op4_evidential],
            dim=1,
        )  # (B, 5, N_i, D)
        weights = op_weights.view(batch_size, 5, 1, 1)
        return (stacked * weights).sum(dim=1)
