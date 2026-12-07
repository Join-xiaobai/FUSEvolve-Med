"""Differentiable sparse fusion topology controller driven by reliability, alignment, conflict, and complementarity."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .operators import FusionOperatorId, OPERATOR_NAMES


@dataclass
class TopologyDecision:
    edge_pairs: List[Tuple[str, str]]
    op_weights: Dict[Tuple[str, str], torch.Tensor]
    op_logits: Dict[Tuple[str, str], torch.Tensor]
    active_edge_count: torch.Tensor
    sparsity_loss: torch.Tensor
    readable_graph: Dict[str, str]
    diversity_loss: torch.Tensor | None = None


class FusionTopologyController(nn.Module):
    """Selects a sparse multimodal fusion graph G_t = (V_t, E_t, O_t).

    Edge feature vector s_ij = [gamma_i, gamma_j, u_i, u_j, A_ij, K_ij, I_ij] (7 dims)
    plus optional task/dataset context embedding. Combines a physically grounded
    reliability/alignment/conflict prior with a learned residual policy network.
    """

    def __init__(
        self,
        num_operators: int = 5,
        context_dim: int = 8,
        hidden_dim: int = 32,
        gumbel_tau: float = 1.0,
        target_active_ratio: float = 0.75,
        disable_semantic_prompt: bool = False,
        disable_conflict_aware: bool = False,
    ) -> None:
        super().__init__()
        self.num_operators = num_operators
        self.context_dim = context_dim
        self.gumbel_tau = gumbel_tau
        self.target_active_ratio = target_active_ratio
        self.disable_semantic_prompt = bool(disable_semantic_prompt)
        self.disable_conflict_aware = bool(disable_conflict_aware)
        self.edge_in_dim = 7 + context_dim
        self.policy_net = nn.Sequential(
            nn.Linear(self.edge_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_operators),
        )
        nn.init.zeros_(self.policy_net[-1].weight)
        nn.init.zeros_(self.policy_net[-1].bias)
        self.prior_scale = nn.Parameter(torch.tensor(1.5))

    @staticmethod
    def _compute_physics_prior(
        rel_i: torch.Tensor,
        rel_j: torch.Tensor,
        align_ij: torch.Tensor,
        conf_ij: torch.Tensor,
        comp_ij: torch.Tensor,
    ) -> torch.Tensor:
        r_min = torch.minimum(rel_i, rel_j)
        r_avg = 0.5 * (rel_i + rel_j)
        prior_prune = (1.0 - r_min) * 1.6 + (1.0 - align_ij) * (1.0 - comp_ij) * 0.7 - 0.85
        prior_spatial = r_min * align_ij * (1.0 - conf_ij) * 1.8
        prior_gated = r_avg * align_ij * (1.0 - 0.5 * conf_ij) * 1.35
        prior_semantic = r_avg * (1.0 - align_ij) * (0.75 + comp_ij) * 2.2
        prior_evidential = conf_ij * 3.5 + 0.8 * comp_ij * (1.0 - r_min)
        return torch.cat(
            [prior_prune, prior_spatial, prior_gated, prior_semantic, prior_evidential],
            dim=-1,
        )

    def forward(
        self,
        modality_names: List[str],
        reliabilities: Dict[str, torch.Tensor],
        uncertainties: Dict[str, torch.Tensor],
        alignments: Dict[Tuple[str, str], torch.Tensor],
        conflicts: Dict[Tuple[str, str], torch.Tensor],
        complementarities: Dict[Tuple[str, str], torch.Tensor],
        context_vec: torch.Tensor | None = None,
        hard: bool = True,
        tau: float | None = None,
    ) -> TopologyDecision:
        first_tensor = next(iter(reliabilities.values()))
        batch_size = first_tensor.shape[0]
        device = first_tensor.device
        dtype = first_tensor.dtype
        active_tau = self.gumbel_tau if tau is None else float(tau)

        if context_vec is None:
            context_vec = torch.zeros((batch_size, self.context_dim), device=device, dtype=dtype)

        edge_pairs: List[Tuple[str, str]] = []
        op_weights: Dict[Tuple[str, str], torch.Tensor] = {}
        op_logits: Dict[Tuple[str, str], torch.Tensor] = {}
        non_prune_probs: List[torch.Tensor] = []
        cond_sparsity_terms: List[torch.Tensor] = []
        soft_prob_list: List[torch.Tensor] = []
        readable_graph: Dict[str, str] = {}

        for i_idx in range(len(modality_names)):
            for j_idx in range(i_idx + 1, len(modality_names)):
                m_i = modality_names[i_idx]
                m_j = modality_names[j_idx]
                pair = (m_i, m_j)
                edge_pairs.append(pair)

                rel_i = reliabilities[m_i]
                rel_j = reliabilities[m_j]
                align_ij = alignments[pair]
                conf_ij = torch.zeros_like(conflicts[pair]) if self.disable_conflict_aware else conflicts[pair]
                comp_ij = complementarities[pair]

                edge_feat = torch.cat(
                    [
                        rel_i,
                        rel_j,
                        uncertainties[m_i],
                        uncertainties[m_j],
                        align_ij,
                        conf_ij,
                        comp_ij,
                        context_vec,
                    ],
                    dim=-1,
                )
                prior_logits = self._compute_physics_prior(rel_i, rel_j, align_ij, conf_ij, comp_ij)
                residual_logits = 0.8 * torch.tanh(self.policy_net(edge_feat))
                logits = residual_logits + self.prior_scale.clamp(0.8, 3.0) * prior_logits
                if self.disable_semantic_prompt:
                    logits = logits.clone()
                    logits[:, FusionOperatorId.SEMANTIC_PROMPT] = -1e4
                if self.disable_conflict_aware:
                    logits = logits.clone()
                    logits[:, FusionOperatorId.EVIDENTIAL_LATE] = -1e4
                op_logits[pair] = logits
                soft_probs = F.softmax(logits / max(active_tau, 0.25), dim=-1)
                soft_prob_list.append(soft_probs)

                if self.training:
                    weights = F.gumbel_softmax(logits, tau=active_tau, hard=hard, dim=-1)
                else:
                    probs = F.softmax(logits, dim=-1)
                    if hard:
                        idx = probs.argmax(dim=-1)
                        weights = F.one_hot(idx, num_classes=self.num_operators).to(dtype)
                    else:
                        weights = probs

                op_weights[pair] = weights
                non_prune = 1.0 - soft_probs[:, FusionOperatorId.PRUNE]
                non_prune_probs.append(non_prune)

                r_min = torch.minimum(rel_i, rel_j).squeeze(-1).detach()
                edge_deg = (0.6 * (1.0 - r_min) + 0.4 * (1.0 - align_ij.squeeze(-1).detach()))
                cond_sparsity_terms.append(F.relu(edge_deg - 0.35) * non_prune)

                dominant_op = int(weights.mean(dim=0).argmax().item())
                readable_graph[f"{m_i}<->{m_j}"] = OPERATOR_NAMES[dominant_op]

        if non_prune_probs:
            stacked_active = torch.stack(non_prune_probs, dim=-1)
            active_edge_count = stacked_active.sum(dim=-1).mean()
            sparsity_loss = torch.stack(cond_sparsity_terms, dim=-1).mean()

            mean_op_dist = torch.stack(soft_prob_list, dim=0).mean(dim=(0, 1)).clamp_min(1e-6)
            neg_entropy = (mean_op_dist * mean_op_dist.log()).sum()
            diversity_loss = (neg_entropy / torch.log(torch.tensor(float(self.num_operators), device=device, dtype=dtype))) + 1.0
        else:
            active_edge_count = torch.tensor(0.0, device=device, dtype=dtype)
            sparsity_loss = torch.tensor(0.0, device=device, dtype=dtype)
            diversity_loss = torch.tensor(0.0, device=device, dtype=dtype)

        return TopologyDecision(
            edge_pairs=edge_pairs,
            op_weights=op_weights,
            op_logits=op_logits,
            active_edge_count=active_edge_count,
            sparsity_loss=sparsity_loss,
            readable_graph=readable_graph,
            diversity_loss=diversity_loss,
        )
