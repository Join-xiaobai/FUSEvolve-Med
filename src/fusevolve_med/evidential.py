"""Evidential reasoning, contextual source reliability discounting, and Dempster-Shafer fusion utilities.

Implements mathematically faithful Subjective Logic / Dempster-Shafer operations:
- Dirichlet evidence -> belief mass + epistemic uncertainty
- Contextual source reliability discounting (Shafer / Pichon)
- Pairwise Dempster combination with explicit conflict mass K_ij and complementarity gain I_ij
- Conflict-aware multi-source evidential fusion
- Calibration (ECE), selective risk (AURC), and evidential segmentation losses
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EvidentialOutput:
    evidence: torch.Tensor
    alpha: torch.Tensor
    belief: torch.Tensor
    uncertainty: torch.Tensor
    probs: torch.Tensor


class EvidentialHead(nn.Module):
    """Maps modality features to non-negative Dirichlet evidence."""

    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int | None = None) -> None:
        super().__init__()
        self.num_classes = num_classes
        if hidden_dim is None:
            self.proj = nn.Linear(in_dim, num_classes)
        else:
            self.proj = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_classes),
            )

    def forward(self, features: torch.Tensor) -> EvidentialOutput:
        logits = self.proj(features).float()
        evidence = F.softplus(logits)
        alpha = evidence + 1.0
        strength = alpha.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        belief = evidence / strength
        uncertainty = float(self.num_classes) / strength
        probs = alpha / strength
        return EvidentialOutput(
            evidence=evidence,
            alpha=alpha,
            belief=belief,
            uncertainty=uncertainty,
            probs=probs,
        )


def contextual_discount(
    belief: torch.Tensor,
    uncertainty: torch.Tensor,
    reliability: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Shafer/Pichon contextual source reliability discounting.

    Given belief mass b (..., C), epistemic uncertainty u (..., 1) with sum(b) + u = 1,
    and source reliability gamma in [0, 1] broadcastable to u:
        b_tilde = gamma * b
        u_tilde = 1 - gamma + gamma * u
    Preserves sum(b_tilde) + u_tilde == 1 identically.
    """
    gamma = reliability.clamp(0.0, 1.0)
    while gamma.ndim < belief.ndim:
        gamma = gamma.unsqueeze(-1)
    discounted_belief = gamma * belief
    discounted_uncertainty = (1.0 - gamma) + gamma * uncertainty
    return discounted_belief, discounted_uncertainty


def dempster_combine_pair(
    belief_i: torch.Tensor,
    uncertainty_i: torch.Tensor,
    belief_j: torch.Tensor,
    uncertainty_j: torch.Tensor,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Dempster combination of two Subjective Logic opinions.

    Returns:
        combined_belief: (..., C)
        combined_uncertainty: (..., 1)
        conflict: (..., 1) Dempster conflict mass K_ij = sum_{c != c'} b_{i,c} b_{j,c'}
        complementarity: (..., 1) expected epistemic uncertainty reduction
    """
    belief_i = belief_i.float()
    uncertainty_i = uncertainty_i.float()
    belief_j = belief_j.float()
    uncertainty_j = uncertainty_j.float()
    sum_bi = belief_i.sum(dim=-1, keepdim=True)
    sum_bj = belief_j.sum(dim=-1, keepdim=True)
    agree = (belief_i * belief_j).sum(dim=-1, keepdim=True)
    conflict = (sum_bi * sum_bj - agree).clamp(0.0, 1.0 - eps)
    norm = (1.0 - conflict).clamp_min(eps)

    num_belief = (
        belief_i * belief_j
        + belief_i * uncertainty_j
        + belief_j * uncertainty_i
    )
    combined_belief = num_belief / norm
    combined_uncertainty = (uncertainty_i * uncertainty_j) / norm
    complementarity = 0.5 * (uncertainty_i + uncertainty_j) - combined_uncertainty
    return combined_belief, combined_uncertainty, conflict, complementarity


def conflict_aware_evidential_fuse(
    beliefs: List[torch.Tensor],
    uncertainties: List[torch.Tensor],
    reliabilities: List[torch.Tensor] | None = None,
    conflict_damping: float = 0.5,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse an arbitrary list of modality opinions using conflict-adaptive Dempster combination.

    When pairwise conflict K is high, applies additional conflict-proportional discounting
    so conflicting sources increase epistemic uncertainty instead of causing overconfidence.
    """
    if not beliefs:
        raise ValueError("beliefs must be a non-empty list")

    discounted_b: List[torch.Tensor] = []
    discounted_u: List[torch.Tensor] = []
    for idx, (b_m, u_m) in enumerate(zip(beliefs, uncertainties)):
        if reliabilities is not None:
            b_d, u_d = contextual_discount(b_m, u_m, reliabilities[idx])
        else:
            b_d, u_d = b_m, u_m
        discounted_b.append(b_d)
        discounted_u.append(u_d)

    fused_b = discounted_b[0]
    fused_u = discounted_u[0]
    conflicts: List[torch.Tensor] = []

    for m_idx in range(1, len(discounted_b)):
        cand_b, cand_u, conflict, _ = dempster_combine_pair(
            fused_b, fused_u, discounted_b[m_idx], discounted_u[m_idx], eps=eps
        )
        conflicts.append(conflict)
        if conflict_damping > 0.0:
            damp_factor = (1.0 - conflict_damping * conflict).clamp(0.1, 1.0)
            cand_b, cand_u = contextual_discount(cand_b, cand_u, damp_factor)
        fused_b, fused_u = cand_b, cand_u

    mean_conflict = (
        torch.stack(conflicts, dim=0).mean(dim=0)
        if conflicts
        else torch.zeros_like(fused_u)
    )
    return fused_b, fused_u, mean_conflict


def opinion_to_probs(belief: torch.Tensor, uncertainty: torch.Tensor) -> torch.Tensor:
    """Convert Subjective Logic opinion (b, u) to expected class probabilities under uniform base rate."""
    belief = belief.float()
    uncertainty = uncertainty.float()
    num_classes = belief.shape[-1]
    return belief + uncertainty / float(num_classes)


def dirichlet_kl_divergence(alpha: torch.Tensor) -> torch.Tensor:
    """KL(Dir(alpha) || Dir(1)) for regularizing misleading evidence."""
    alpha = alpha.float()
    num_classes = alpha.shape[-1]
    ones = torch.ones_like(alpha)
    sum_alpha = alpha.sum(dim=-1, keepdim=True)
    first_term = (
        torch.lgamma(sum_alpha)
        - torch.lgamma(alpha).sum(dim=-1, keepdim=True)
        - torch.lgamma(ones.sum(dim=-1, keepdim=True))
    )
    second_term = ((alpha - ones) * (torch.digamma(alpha) - torch.digamma(sum_alpha))).sum(
        dim=-1, keepdim=True
    )
    return (first_term + second_term).squeeze(-1)


def evidential_classification_loss(
    belief: torch.Tensor,
    uncertainty: torch.Tensor,
    targets: torch.Tensor,
    kl_weight: float = 0.1,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Expected cross-entropy + misleading-evidence KL penalty from fused opinion (b, u)."""
    belief = belief.float()
    uncertainty = uncertainty.float()
    num_classes = belief.shape[-1]
    strength = (float(num_classes) / uncertainty.clamp_min(eps)).clamp_max(1e4)
    alpha = (belief * strength + 1.0).clamp_min(1.0)
    sum_alpha = alpha.sum(dim=-1, keepdim=True)
    one_hot = F.one_hot(targets.long(), num_classes=num_classes).float()
    expected_ce = (one_hot * (torch.digamma(sum_alpha) - torch.digamma(alpha))).sum(dim=-1)

    tilde_alpha = one_hot + (1.0 - one_hot) * alpha
    kl_term = dirichlet_kl_divergence(tilde_alpha)
    return (expected_ce + kl_weight * kl_term).mean()


def compute_ece(probs: np.ndarray, targets: np.ndarray, num_bins: int = 15) -> float:
    """Expected Calibration Error on predicted class probabilities (N, C) and integer labels (N,)."""
    confidences = probs.max(axis=-1)
    predictions = probs.argmax(axis=-1)
    accuracies = (predictions == targets).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    total = float(len(targets))
    if total == 0:
        return 0.0
    for idx in range(num_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == num_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if np.any(mask):
            bin_acc = accuracies[mask].mean()
            bin_conf = confidences[mask].mean()
            ece += (mask.sum() / total) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_aurc(uncertainties: np.ndarray, errors: np.ndarray) -> float:
    """Area Under the Risk-Coverage curve (lower is better; evaluates selective risk)."""
    order = np.argsort(uncertainties)
    sorted_errors = errors[order].astype(np.float64)
    n = len(sorted_errors)
    if n == 0:
        return 0.0
    cum_errors = np.cumsum(sorted_errors)
    coverages = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_errors / coverages
    return float(risks.mean())


def compute_macro_dice(preds: np.ndarray, targets: np.ndarray, num_classes: int, eps: float = 1e-6) -> float:
    """Macro Dice across foreground classes (1..C-1), or all classes if binary/single."""
    start_c = 1 if num_classes > 1 else 0
    scores: List[float] = []
    for cls in range(start_c, num_classes):
        pred_c = (preds == cls).astype(np.float64)
        targ_c = (targets == cls).astype(np.float64)
        inter = (pred_c * targ_c).sum()
        denom = pred_c.sum() + targ_c.sum()
        scores.append(float((2.0 * inter + eps) / (denom + eps)))
    return float(np.mean(scores)) if scores else 0.0
