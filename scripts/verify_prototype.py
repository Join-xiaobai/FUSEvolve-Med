"""End-to-end CPU verification suite for FUSEvolve-Med V2.0 core modules."""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusevolve_med import (
    ConstrainedStatisticalGate,
    EvolutionAction,
    FUSEvolveMedModel,
    GateConfig,
    GateMetrics,
    LabelFreeAlignmentEstimator,
    compute_aurc,
    compute_ece,
    compute_macro_dice,
    conflict_aware_evidential_fuse,
    contextual_discount,
    dempster_combine_pair,
    evidential_classification_loss,
    recommend_evolution_action,
)


def test_evidential_invariants() -> None:
    b1 = torch.tensor([[0.7, 0.1, 0.0, 0.0]])
    u1 = torch.tensor([[0.2]])
    b2 = torch.tensor([[0.0, 0.8, 0.0, 0.0]])
    u2 = torch.tensor([[0.2]])

    # 1. Contextual discounting simplex conservation: sum(b_tilde) + u_tilde == 1
    rel = torch.tensor([[0.35]])
    bd1, ud1 = contextual_discount(b1, u1, rel)
    total = bd1.sum(dim=-1, keepdim=True) + ud1
    assert torch.allclose(total, torch.ones_like(total), atol=1e-6), f"Simplex violated: {total}"
    assert ud1.item() > u1.item(), "Discounting with reliability < 1 must increase epistemic uncertainty"

    # 2. High-conflict detection via Dempster conflict mass K_ij
    cb, cu, conflict, _ = dempster_combine_pair(b1, u1, b2, u2)
    assert conflict.item() > 0.5, f"Expected high conflict, got {conflict.item():.4f}"
    assert torch.allclose(cb.sum(dim=-1, keepdim=True) + cu, torch.ones_like(cu), atol=1e-5)

    # 3. Conflict-aware fusion must preserve simplex and increase uncertainty under conflict
    fb_hi, fu_hi, mc_hi = conflict_aware_evidential_fuse([b1, b2], [u1, u2])
    fb_lo, fu_lo, mc_lo = conflict_aware_evidential_fuse([b1, b1], [u1, u1])
    assert mc_hi.item() > mc_lo.item(), "Conflicting pair must have higher mean conflict"
    assert fu_hi.item() > fu_lo.item(), "Conflicting pair must yield higher epistemic uncertainty"
    assert torch.allclose(fb_hi.sum(dim=-1, keepdim=True) + fu_hi, torch.ones_like(fu_hi), atol=1e-5)
    print(
        f"[PASS] Evidential invariants | conflict_hi={mc_hi.item():.3f} vs conflict_lo={mc_lo.item():.3f} "
        f"| u_hi={fu_hi.item():.3f} vs u_lo={fu_lo.item():.3f}"
    )


def test_label_free_alignment() -> None:
    torch.manual_seed(0)
    est = LabelFreeAlignmentEstimator()
    base = torch.zeros((2, 1, 16, 16, 16))
    base[:, :, 4:12, 4:12, 4:12] = 1.0
    aligned = base * 0.8 + 0.02 * torch.randn_like(base)
    shifted = torch.roll(base, shifts=(5, 5, 5), dims=(2, 3, 4))
    tok_dummy = torch.randn((2, 8, 16))

    a_aligned = est.estimate_pair(base, aligned, tok_dummy, tok_dummy, True, True).mean().item()
    a_shifted = est.estimate_pair(base, shifted, tok_dummy, tok_dummy, True, True).mean().item()
    a_nonspatial = est.estimate_pair(base, torch.randn((2, 8)), tok_dummy, tok_dummy[:, :1, :], True, False).mean().item()

    assert a_aligned > a_shifted + 0.15, f"Alignment score failed: aligned={a_aligned:.3f}, shifted={a_shifted:.3f}"
    assert a_nonspatial == 0.0, f"Non-spatial alignment must be 0.0, got {a_nonspatial}"
    print(
        f"[PASS] Label-free alignment | aligned={a_aligned:.3f} > shifted={a_shifted:.3f} "
        f"| non_spatial={a_nonspatial:.1f}"
    )


def test_end_to_end_multimodal_forward_backward() -> None:
    torch.manual_seed(42)
    model = FUSEvolveMedModel(num_classes=4, embed_dim=32, tabular_dim=8, patch_size=4)
    model.train()

    batch_size = 2
    modalities = {
        "T1": torch.randn((batch_size, 1, 8, 8, 8)),
        "T1c": torch.randn((batch_size, 1, 8, 8, 8)),
        "T2": torch.randn((batch_size, 1, 8, 8, 8)),
        "FLAIR": torch.randn((batch_size, 1, 8, 8, 8)),
        "CLINICAL": torch.randn((batch_size, 8)),
    }
    is_spatial = {
        "T1": True,
        "T1c": True,
        "T2": True,
        "FLAIR": True,
        "CLINICAL": False,
    }
    targets = torch.tensor([1, 2], dtype=torch.long)

    out = model(modalities, is_spatial=is_spatial, hard_topology=True)
    assert out.fused_probs.shape == (batch_size, 4)
    assert len(out.topology.edge_pairs) == 10, f"5 nodes must yield 10 candidate pairs, got {len(out.topology.edge_pairs)}"
    assert torch.allclose(
        out.fused_belief.sum(dim=-1, keepdim=True) + out.fused_uncertainty,
        torch.ones_like(out.fused_uncertainty),
        atol=1e-5,
    )

    loss = evidential_classification_loss(out.fused_belief, out.fused_uncertainty, targets) + 0.05 * out.topology.sparsity_loss
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in model.topology_controller.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0, "Topology controller received zero gradients"

    model.eval()
    with torch.no_grad():
        eval_out = model(modalities, is_spatial=is_spatial, hard_topology=True)
    ece = compute_ece(eval_out.fused_probs.numpy(), targets.numpy())
    aurc = compute_aurc(eval_out.fused_uncertainty.squeeze(-1).numpy(), (eval_out.fused_probs.argmax(-1) != targets).numpy())
    dice = compute_macro_dice(eval_out.fused_probs.argmax(-1).numpy(), targets.numpy(), num_classes=4)
    print(
        f"[PASS] End-to-end 5-modality (4x3D MRI + Clinical) | loss={loss.item():.4f} "
        f"| active_edges={out.topology.active_edge_count.item():.2f}/10 | ECE={ece:.3f} | AURC={aurc:.3f} | Dice={dice:.3f}"
    )
    print("       Sample inferred topology:", eval_out.topology.readable_graph)


def test_statistical_validation_gate() -> None:
    gate = ConstrainedStatisticalGate(GateConfig(min_gain=0.01, max_forgetting=0.015, seed=7))
    rng = np.random.default_rng(7)
    base_scores = rng.uniform(0.72, 0.80, size=40)

    # Case A: Genuine improvement within all constraints -> ACCEPT
    good_cand = base_scores + rng.uniform(0.02, 0.05, size=40)
    action = recommend_evolution_action(
        has_new_modality_family_or_task=False,
        mean_conflict=0.31,
        mean_alignment_drop=0.05,
        domain_shift_score=0.10,
    )
    assert action == EvolutionAction.REWIRE
    dec_good = gate.evaluate(
        action,
        GateMetrics(
            new_patient_scores_base=base_scores,
            new_patient_scores_cand=good_cand,
            old_task_forgetting=0.004,
            ece_ref=0.05,
            ece_cand=0.042,
            aurc_ref=0.08,
            aurc_cand=0.071,
            delta_params=250_000,
            active_edges=6.0,
        ),
    )
    assert dec_good.accepted and not dec_good.rollback, f"Good candidate rejected: {dec_good}"

    # Case B: Corrupted/harmful update causing forgetting & calibration degradation -> ROLLBACK
    bad_cand = base_scores + rng.normal(0.002, 0.03, size=40)
    dec_bad = gate.evaluate(
        EvolutionAction.REWIRE,
        GateMetrics(
            new_patient_scores_base=base_scores,
            new_patient_scores_cand=bad_cand,
            old_task_forgetting=0.045,
            ece_ref=0.05,
            ece_cand=0.095,
            aurc_ref=0.08,
            aurc_cand=0.12,
            delta_params=250_000,
            active_edges=6.0,
        ),
    )
    assert not dec_bad.accepted and dec_bad.rollback, "Harmful candidate must trigger rollback"
    print(
        f"[PASS] Constrained Statistical Gate | good_accepted={dec_good.accepted} (gain=+{dec_good.summary['mean_gain']:.3f}, "
        f"CI=[{dec_good.summary['ci_low']:.3f},{dec_good.summary['ci_high']:.3f}]) "
        f"| bad_rollback={dec_bad.rollback} (reasons={len(dec_bad.failed_constraints)})"
    )


if __name__ == "__main__":
    test_evidential_invariants()
    test_label_free_alignment()
    test_end_to_end_multimodal_forward_backward()
    test_statistical_validation_gate()
    print("ALL FUSEvolve-Med V2.0 PROTOTYPE CHECKS PASSED.")
