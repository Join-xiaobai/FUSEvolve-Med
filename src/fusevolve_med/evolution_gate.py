"""Evolution Manager and Constrained Statistical Validation Gate with automatic rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Sequence

import numpy as np


class EvolutionAction(str, Enum):
    REUSE = "reuse"
    ADAPT = "adapt"
    REWIRE = "rewire"
    EXPAND = "expand"


@dataclass
class GateConfig:
    min_gain: float = 0.005
    max_forgetting: float = 0.01
    max_ece_increase: float = 0.015
    max_aurc_increase: float = 0.015
    max_param_delta: int = 5_000_000
    max_active_edges: int = 16
    bootstrap_resamples: int = 1000
    ci_alpha: float = 0.05
    seed: int = 42


@dataclass
class GateMetrics:
    new_patient_scores_base: Sequence[float]
    new_patient_scores_cand: Sequence[float]
    old_task_forgetting: float
    ece_ref: float
    ece_cand: float
    aurc_ref: float
    aurc_cand: float
    delta_params: int
    active_edges: float


@dataclass
class GateDecision:
    accepted: bool
    action: EvolutionAction
    rollback: bool
    failed_constraints: List[str] = field(default_factory=list)
    summary: Dict[str, float] = field(default_factory=dict)


class ConstrainedStatisticalGate:
    """Accepts a structural evolution candidate iff all 4 statistical/budget constraints hold."""

    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()

    def _bootstrap_gain_ci(
        self,
        base_scores: Sequence[float],
        cand_scores: Sequence[float],
    ) -> tuple[float, float, float]:
        base = np.asarray(base_scores, dtype=np.float64)
        cand = np.asarray(cand_scores, dtype=np.float64)
        if base.shape != cand.shape or len(base) == 0:
            raise ValueError("base_scores and cand_scores must be non-empty arrays of identical shape")
        diffs = cand - base
        mean_gain = float(diffs.mean())
        rng = np.random.default_rng(self.config.seed)
        idx = rng.integers(0, len(diffs), size=(self.config.bootstrap_resamples, len(diffs)))
        boot_means = diffs[idx].mean(axis=1)
        lo = float(np.quantile(boot_means, self.config.ci_alpha / 2.0))
        hi = float(np.quantile(boot_means, 1.0 - self.config.ci_alpha / 2.0))
        return mean_gain, lo, hi

    def evaluate(self, action: EvolutionAction, metrics: GateMetrics) -> GateDecision:
        mean_gain, ci_low, ci_high = self._bootstrap_gain_ci(
            metrics.new_patient_scores_base,
            metrics.new_patient_scores_cand,
        )
        ece_delta = float(metrics.ece_cand - metrics.ece_ref)
        aurc_delta = float(metrics.aurc_cand - metrics.aurc_ref)

        failed: List[str] = []
        if action != EvolutionAction.REUSE:
            if mean_gain < self.config.min_gain:
                failed.append(f"gain_below_threshold ({mean_gain:.4f} < {self.config.min_gain:.4f})")
            if ci_low <= 0.0:
                failed.append(f"bootstrap_ci_not_positive (ci_low={ci_low:.4f})")

        if metrics.old_task_forgetting > self.config.max_forgetting:
            failed.append(
                f"forgetting_exceeded ({metrics.old_task_forgetting:.4f} > {self.config.max_forgetting:.4f})"
            )
        if ece_delta > self.config.max_ece_increase:
            failed.append(f"ece_degraded (+{ece_delta:.4f} > +{self.config.max_ece_increase:.4f})")
        if aurc_delta > self.config.max_aurc_increase:
            failed.append(f"aurc_degraded (+{aurc_delta:.4f} > +{self.config.max_aurc_increase:.4f})")
        if metrics.delta_params > self.config.max_param_delta:
            failed.append(f"param_budget_exceeded ({metrics.delta_params} > {self.config.max_param_delta})")
        if metrics.active_edges > self.config.max_active_edges:
            failed.append(f"edge_budget_exceeded ({metrics.active_edges:.2f} > {self.config.max_active_edges})")

        accepted = len(failed) == 0
        return GateDecision(
            accepted=accepted,
            action=action,
            rollback=not accepted,
            failed_constraints=failed,
            summary={
                "mean_gain": mean_gain,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "old_task_forgetting": float(metrics.old_task_forgetting),
                "ece_delta": ece_delta,
                "aurc_delta": aurc_delta,
                "delta_params": float(metrics.delta_params),
                "active_edges": float(metrics.active_edges),
            },
        )


def recommend_evolution_action(
    has_new_modality_family_or_task: bool,
    mean_conflict: float,
    mean_alignment_drop: float,
    domain_shift_score: float,
    conflict_threshold: float = 0.20,
    alignment_drop_threshold: float = 0.15,
    domain_shift_threshold: float = 0.15,
) -> EvolutionAction:
    """Select the lowest-cost candidate evolution action based on label-free profiler signals."""
    if has_new_modality_family_or_task:
        return EvolutionAction.EXPAND
    if mean_conflict >= conflict_threshold or mean_alignment_drop >= alignment_drop_threshold:
        return EvolutionAction.REWIRE
    if domain_shift_score >= domain_shift_threshold:
        return EvolutionAction.ADAPT
    return EvolutionAction.REUSE
