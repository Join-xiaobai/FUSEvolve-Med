"""Unit tests for core FUSEvolve-Med invariants and model forward passes."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fusevolve_med import (
    ConstrainedStatisticalGate,
    EvolutionAction,
    FUSEvolveMedModel,
    GateConfig,
    GateMetrics,
    LabelFreeAlignmentEstimator,
    conflict_aware_evidential_fuse,
    contextual_discount,
    dempster_combine_pair,
    recommend_evolution_action,
)
from fusevolve_med.seg3d import FUSEvolveSeg3D


class TestFUSEvolveMedCore(unittest.TestCase):
    def test_evidential_simplex_and_conflict(self) -> None:
        b1 = torch.tensor([[0.7, 0.1, 0.0, 0.0]])
        u1 = torch.tensor([[0.2]])
        b2 = torch.tensor([[0.0, 0.8, 0.0, 0.0]])
        u2 = torch.tensor([[0.2]])

        bd1, ud1 = contextual_discount(b1, u1, torch.tensor([[0.4]]))
        self.assertAlmostEqual(float((bd1.sum() + ud1.sum()).item()), 1.0, places=5)

        cb, cu, k_hi, _ = dempster_combine_pair(b1, u1, b2, u2)
        _, _, k_lo, _ = dempster_combine_pair(b1, u1, b1, u1)
        self.assertGreater(float(k_hi.item()), float(k_lo.item()))
        self.assertAlmostEqual(float((cb.sum() + cu.sum()).item()), 1.0, places=5)

        bf, uf, _ = conflict_aware_evidential_fuse([b1, b2], [u1, u2])
        self.assertAlmostEqual(float((bf.sum() + uf.sum()).item()), 1.0, places=5)

    def test_low_pass_alignment_disentanglement(self) -> None:
        torch.manual_seed(0)
        est = LabelFreeAlignmentEstimator(use_lpf=True)
        base = torch.zeros((2, 1, 16, 16, 16))
        base[:, :, 4:12, 4:12, 4:12] = 1.0
        aligned = base * 0.8 + 0.02 * torch.randn_like(base)
        shifted = torch.roll(base, shifts=(5, 5, 5), dims=(2, 3, 4))
        tok = torch.randn((2, 8, 16))

        a_same = float(est.estimate_pair(base, aligned, tok, tok, True, True).mean().item())
        a_shift = float(est.estimate_pair(base, shifted, tok, tok, True, True).mean().item())
        a_nonspatial = float(est.estimate_pair(base, torch.randn((2, 8)), tok, tok[:, :1, :], True, False).mean().item())

        self.assertGreater(a_same, a_shift + 0.15)
        self.assertEqual(a_nonspatial, 0.0)

    def test_general_multimodal_forward(self) -> None:
        torch.manual_seed(0)
        model = FUSEvolveMedModel(num_classes=4, embed_dim=32, tabular_dim=6, patch_size=4)
        modalities = {
            "T1": torch.randn((2, 1, 8, 8, 8)),
            "T1c": torch.randn((2, 1, 8, 8, 8)),
            "CLINICAL": torch.randn((2, 6)),
        }
        is_spatial = {"T1": True, "T1c": True, "CLINICAL": False}
        out = model(modalities, is_spatial=is_spatial, hard_topology=True)
        self.assertEqual(tuple(out.fused_belief.shape), (2, 4))
        self.assertEqual(tuple(out.fused_uncertainty.shape), (2, 1))

    def test_seg3d_all_modes(self) -> None:
        torch.manual_seed(0)
        inputs = {
            "DWI": torch.randn((1, 1, 16, 16, 16)),
            "ADC": torch.randn((1, 1, 16, 16, 16)),
            "FLAIR": torch.randn((1, 1, 16, 16, 16)),
        }
        for mode in ["fixed_early", "fixed_gated", "fixed_cross_attn", "static_evidential", "fusevolve_med"]:
            net = FUSEvolveSeg3D(mode=mode, num_classes=2, base_ch=8)
            out = net(inputs)
            self.assertEqual(tuple(out.belief.shape), (1, 2, 16, 16, 16))
            self.assertEqual(tuple(out.uncertainty.shape), (1, 1, 16, 16, 16))

    def test_constrained_statistical_gate(self) -> None:
        gate = ConstrainedStatisticalGate(GateConfig(min_gain=0.01, max_forgetting=0.015, seed=7))
        rng = np.random.default_rng(7)
        base_scores = rng.uniform(0.72, 0.80, size=40)
        good_cand = base_scores + rng.uniform(0.02, 0.05, size=40)
        bad_cand = base_scores + rng.normal(0.002, 0.03, size=40)

        action = recommend_evolution_action(
            has_new_modality_family_or_task=False,
            mean_conflict=0.31,
            mean_alignment_drop=0.05,
            domain_shift_score=0.10,
        )
        self.assertEqual(action, EvolutionAction.REWIRE)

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
        self.assertTrue(dec_good.accepted)
        self.assertFalse(dec_good.rollback)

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
        self.assertFalse(dec_bad.accepted)
        self.assertTrue(dec_bad.rollback)


if __name__ == "__main__":
    unittest.main()
