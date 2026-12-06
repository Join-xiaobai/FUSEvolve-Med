#!/usr/bin/env python3
"""Pre-extract Fig. 4(a) (15-bin Reliability + 50-pt Risk-Coverage AURC) and
Fig. 4(b) (Exact Params, Analytical GFLOPs, Prune Sparse-Dispatch Savings & Latency Pareto)
on UCSF-PDGM sealed-test seed=42.

Outputs: experiments/runs/fig4_trust_pareto/fig4_ab_payload.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fusevolve_med.evidential import compute_aurc, compute_ece, dempster_combine_pair
from fusevolve_med.seg3d import FUSEvolveSeg3D
from train_ucsf_pdgm import apply_perturbation, dice_binary


def load_ucsf_case(data_dir: pathlib.Path, cid: str) -> Dict[str, Any]:
    z = np.load(data_dir / f"{cid}.npz")
    return {
        "case_id": cid,
        "t1": z["t1"].astype(np.float32),
        "t1c": z["t1c"].astype(np.float32),
        "t2": z["t2"].astype(np.float32),
        "flair": z["flair"].astype(np.float32),
        "clinical": z["clin_full"].astype(np.float32),
        "mask": z["mask"].astype(np.uint8),
        "meta_t1": z["meta_t1"].astype(np.float32),
        "meta_t1c": z["meta_t1c"].astype(np.float32),
        "meta_t2": z["meta_t2"].astype(np.float32),
        "meta_flair": z["meta_flair"].astype(np.float32),
    }


@torch.no_grad()
def predict_volume_fp32(
    model: FUSEvolveSeg3D,
    vols: Dict[str, np.ndarray],
    metas: Dict[str, np.ndarray],
    patch_size: Tuple[int, int, int],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Pure FP32 sliding-window inference matching train_ucsf_pdgm.py geometry."""
    spatial_keys = [k for k in vols.keys() if vols[k].ndim == 3]
    ref_name = spatial_keys[0]
    orig_shape = vols[ref_name].shape
    pd, ph, pw = patch_size
    pad_d = max(0, pd - orig_shape[0])
    pad_h = max(0, ph - orig_shape[1])
    pad_w = max(0, pw - orig_shape[2])

    padded = {
        k: np.pad(vols[k], ((0, pad_d), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
        for k in spatial_keys
    }
    D, H, W = padded[ref_name].shape
    prob_acc = np.zeros((4, D, H, W), dtype=np.float32)
    unc_acc = np.zeros((D, H, W), dtype=np.float32)
    cnt_acc = np.zeros((D, H, W), dtype=np.float32)

    def starts(length: int, win: int) -> List[int]:
        if length <= win:
            return [0]
        step = max(1, win // 2)
        pts = list(range(0, length - win + 1, step))
        if pts[-1] != length - win:
            pts.append(length - win)
        return pts

    meta_t = {k: torch.from_numpy(metas[k][None, ...]).to(device) for k in vols.keys()}
    clin_t = torch.from_numpy(vols["clinical"][None, ...]).to(device) if "clinical" in vols else None

    n_patches = 0
    for z0 in starts(D, pd):
        for y0 in starts(H, ph):
            for x0 in starts(W, pw):
                patch_np = {k: padded[k][z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] for k in spatial_keys}
                mod_t = {k: torch.from_numpy(patch_np[k][None, None, ...]).to(device) for k in spatial_keys}
                if clin_t is not None:
                    mod_t["clinical"] = clin_t
                out = model(mod_t, meta_vecs=meta_t, hard_topology=True)
                p = out.probs[0].float().cpu().numpy()
                u = out.uncertainty[0, 0].float().cpu().numpy()
                prob_acc[:, z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += p
                unc_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += u
                cnt_acc[z0 : z0 + pd, y0 : y0 + ph, x0 : x0 + pw] += 1.0
                n_patches += 1

    prob_acc /= np.maximum(cnt_acc[None, ...], 1.0)
    unc_acc /= np.maximum(cnt_acc, 1.0)
    d0, h0, w0 = orig_shape
    return prob_acc[:, :d0, :h0, :w0], unc_acc[:d0, :h0, :w0], n_patches


def compute_reliability_bins(probs: np.ndarray, targets: np.ndarray, num_bins: int = 15) -> Dict[str, Any]:
    confidences = probs.max(axis=-1)
    predictions = probs.argmax(axis=-1)
    accuracies = (predictions == targets).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    total = float(len(targets))
    confs, accs, fracs, counts, centers = [], [], [], [], []
    ece = 0.0
    for idx in range(num_bins):
        lo, hi = bin_edges[idx], bin_edges[idx + 1]
        if idx == num_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            b_conf = float(confidences[mask].mean())
            b_acc = float(accuracies[mask].mean())
            b_frac = float(cnt / total)
            ece += b_frac * abs(b_acc - b_conf)
            confs.append(round(b_conf, 5))
            accs.append(round(b_acc, 5))
            fracs.append(round(b_frac, 6))
            counts.append(cnt)
            centers.append(round(0.5 * (lo + hi), 4))
    return {
        "ece": round(float(ece), 5),
        "conf": confs,
        "acc": accs,
        "frac": fracs,
        "count": counts,
        "bin_center": centers,
        "num_bins": num_bins,
    }


def compute_risk_coverage_curve(uncertainties: np.ndarray, errors: np.ndarray, n_points: int = 50) -> Dict[str, Any]:
    order = np.argsort(uncertainties)
    sorted_errors = errors[order].astype(np.float64)
    n = len(sorted_errors)
    cum_errors = np.cumsum(sorted_errors)
    coverages = np.arange(1, n + 1, dtype=np.float64)
    risks = cum_errors / coverages
    aurc = float(risks.mean())

    # Subsample at 50 uniform coverage grid points in [0.02, 1.00]
    cov_grid = np.linspace(0.02, 1.0, n_points)
    idx_grid = np.clip(np.round(cov_grid * n).astype(int) - 1, 0, n - 1)
    return {
        "aurc": round(aurc, 5),
        "coverage": [round(float((i + 1) / n), 4) for i in idx_grid],
        "risk": [round(float(risks[i]), 6) for i in idx_grid],
        "full_risk": round(float(risks[-1]), 6),
    }


def count_flops_with_mode(fn) -> float | None:
    """Return exact analytical GFLOPs using PyTorch FlopCounterMode (hardware-independent)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return None
    with torch.no_grad():
        with FlopCounterMode(display=False) as fcm:
            fn()
        return float(fcm.get_total_flops()) / 1e9


def measure_operator_edge_flops(model: FUSEvolveSeg3D, device: torch.device) -> Dict[str, float]:
    """Measure exact bidirectional single-edge GFLOPs for each of the 5 fusion operators
    on UCSF bottleneck tokens (512 tokens x 192 dim for MRI-MRI, and 512 x 1 for MRI-Clin)."""
    bank = model.operator_bank
    D = model.bottleneck_dim
    tok_mri_a = torch.randn(1, 512, D, device=device)
    tok_mri_b = torch.randn(1, 512, D, device=device)
    tok_clin = torch.randn(1, 1, D, device=device)
    rel_a = torch.full((1, 1), 0.9, device=device)
    rel_b = torch.full((1, 1), 0.9, device=device)
    b_a = torch.full((1, 4), 0.2, device=device)
    u_a = torch.full((1, 1), 0.2, device=device)
    b_b = torch.full((1, 4), 0.2, device=device)
    u_b = torch.full((1, 1), 0.2, device=device)

    def run_single_op(ti: torch.Tensor, tj: torch.Tensor, op_idx: int) -> torch.Tensor:
        if op_idx == 0:  # prune
            return torch.zeros_like(ti)
        if op_idx == 1:  # spatial_cross_attn
            out, _ = bank.spatial_attn(ti, tj, tj, need_weights=False)
            return bank.op_scales[0] * bank.spatial_norm(out)
        if op_idx == 2:  # reliability_gated
            pi, pj = ti.mean(dim=1), tj.mean(dim=1)
            gate = bank.gate_mlp(torch.cat([pi, pj, rel_a, rel_b], dim=-1)).unsqueeze(1)
            if tj.shape[1] == ti.shape[1]:
                return bank.op_scales[1] * (gate * tj)
            return bank.op_scales[1] * (gate * pj.unsqueeze(1).expand(-1, ti.shape[1], -1))
        if op_idx == 3:  # semantic_prompt
            pi, pj = ti.mean(dim=1), tj.mean(dim=1)
            msg = bank.semantic_proj(torch.cat([pi, pj], dim=-1))
            return bank.op_scales[2] * msg.unsqueeze(1).expand(-1, ti.shape[1], -1)
        if op_idx == 4:  # evidential_late
            cb, cu, _, _ = dempster_combine_pair(b_a, u_a, b_b, u_b)
            ef = bank.evidence_to_feat(torch.cat([cb, cu], dim=-1))
            return bank.op_scales[3] * ef.unsqueeze(1).expand(-1, ti.shape[1], -1)
        raise ValueError(op_idx)

    op_names = ["prune", "spatial_cross_attn", "reliability_gated", "semantic_prompt", "evidential_late"]
    mri_mri_gflops: Dict[str, float] = {}
    mri_clin_gflops: Dict[str, float] = {}
    for idx, oname in enumerate(op_names):
        g_mm = count_flops_with_mode(lambda i=idx: (run_single_op(tok_mri_a, tok_mri_b, i), run_single_op(tok_mri_b, tok_mri_a, i)))
        g_mc = count_flops_with_mode(lambda i=idx: (run_single_op(tok_mri_a, tok_clin, i), run_single_op(tok_clin, tok_mri_a, i)))
        mri_mri_gflops[oname] = round(g_mm or 0.0, 6)
        mri_clin_gflops[oname] = round(g_mc or 0.0, 6)

    # Full dense-relaxed apply_pair (computing all 5 branches) vs sparse hard dispatch
    w_dummy = torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0]], device=device)
    g_dense_pair_mm = count_flops_with_mode(
        lambda: (
            bank.apply_pair(tok_mri_a, tok_mri_b, rel_a, rel_b, b_a, u_a, b_b, u_b, w_dummy),
            bank.apply_pair(tok_mri_b, tok_mri_a, rel_b, rel_a, b_b, u_b, b_a, u_a, w_dummy),
        )
    )
    g_dense_pair_mc = count_flops_with_mode(
        lambda: (
            bank.apply_pair(tok_mri_a, tok_clin, rel_a, rel_b, b_a, u_a, b_b, u_b, w_dummy),
            bank.apply_pair(tok_clin, tok_mri_a, rel_b, rel_a, b_b, u_b, b_a, u_a, w_dummy),
        )
    )
    return {
        "mri_mri_bidir_gflops": mri_mri_gflops,
        "mri_clin_bidir_gflops": mri_clin_gflops,
        "dense_relaxed_bidir_mri_mri_gflops": round(g_dense_pair_mm or 0.0, 6),
        "dense_relaxed_bidir_mri_clin_gflops": round(g_dense_pair_mc or 0.0, 6),
    }


def benchmark_latency_ms(fn, device: torch.device, warmup: int = 5, repeats: int = 20) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                fn()
            end.record()
            torch.cuda.synchronize(device)
            return float(start.elapsed_time(end)) / float(repeats)
        t0 = time.perf_counter()
        for _ in range(repeats):
            fn()
        return (time.perf_counter() - t0) * 1000.0 / float(repeats)


def build_unified_model(mode: str, device: torch.device, ckpt_path: pathlib.Path | None = None) -> FUSEvolveSeg3D:
    kwargs: Dict[str, Any] = dict(mode=mode, num_classes=4, base_ch=24, tabular_dim=8)
    if mode == "fusevolve_med":
        kwargs.update(aux_mod_cap=0.60, conflict_damping=0.02, rel_floor=0.65)
    model = FUSEvolveSeg3D(**kwargs).to(device)
    with torch.no_grad():
        dummy_m = {m: torch.zeros((1, 1, 16, 16, 16), device=device) for m in ("t1", "t1c", "t2", "flair")}
        dummy_m["clinical"] = torch.zeros((1, 8), device=device)
        dummy_meta = {m: torch.zeros((1, 8), device=device) for m in dummy_m}
        model(dummy_m, meta_vecs=dummy_meta, hard_topology=True)
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=True)
    model.eval()
    return model


def profile_huang2025(device: torch.device) -> Dict[str, Any] | None:
    try:
        from train_official_huang2025_ucsf import install_timm_layers_shim, HUANG_REPO
        install_timm_layers_shim()
        sys.path.insert(0, str(HUANG_REPO))
        from models.nnFormer.nnFormer_seg import nnFormer_ds_fusion_s  # type: ignore

        model = nnFormer_ds_fusion_s(
            crop_size=[128, 128, 128],
            embedding_dim=96,
            input_channels=1,
            num_classes=4,
            conv_op=nn.Conv3d,
            depths=[2, 2, 2, 2],
            num_heads=[3, 6, 12, 24],
            patch_size=[4, 4, 4],
            window_size=[4, 4, 8, 4],
            deep_supervision=False,
        ).to(device)
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())
        x = torch.zeros((1, 4, 128, 128, 128), device=device)
        gflops = count_flops_with_mode(lambda: model(x))
        lat_ms = benchmark_latency_ms(lambda: model(x), device, warmup=2, repeats=5)
        del model, x
        torch.cuda.empty_cache()
        return {
            "params_m": round(n_params / 1e6, 2),
            "gflops_per_volume": round(gflops or 0.0, 2),
            "latency_ms_per_volume": round(lat_ms, 2),
            "input_shape": "1x4x128x128x128 (single whole-brain pass)",
        }
    except Exception as exc:
        print(f"[WARN] Could not profile Official Huang2025: {exc}")
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/ucsf_pdgm_full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="experiments/runs/fig4_trust_pareto/fig4_ab_payload.json")
    args = parser.parse_args()

    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = ROOT / args.data_root
    data_dir = next((p for p in sorted(data_root.glob("preprocessed*")) if p.is_dir()), data_root / "preprocessed")
    splits = json.loads((data_root / "splits" / "splits_5seed.json").read_text(encoding="utf-8"))
    test_ids: List[str] = list(splits["random_seeds"][str(args.seed)]["test"])
    print(f"[INIT] Device={device}, data_dir={data_dir}, N_test={len(test_ids)}")

    # --- PART B: Exact Params, Analytical GFLOPs & Prune Sparse-Dispatch Savings ---
    print("\n=== PART B: EXACT PARAMS, ANALYTICAL GFLOPS & PRUNE SAVINGS ===")
    dummy_4mod = {m: torch.randn((1, 1, 64, 64, 64), device=device) for m in ("t1", "t1c", "t2", "flair")}
    dummy_4mod["clinical"] = torch.randn((1, 8), device=device)
    dummy_meta_4 = {m: torch.zeros((1, 8), device=device) for m in dummy_4mod}

    dummy_3mod = {m: torch.randn((1, 1, 64, 64, 64), device=device) for m in ("t1", "t2", "flair")}
    dummy_3mod["clinical"] = torch.randn((1, 8), device=device)
    dummy_meta_3 = {m: torch.zeros((1, 8), device=device) for m in dummy_3mod}

    # Measure average number of patches per UCSF volume from first 10 test cases
    patch_counts = []
    for cid in test_ids[:10]:
        shape = np.load(data_dir / f"{cid}.npz")["t1"].shape
        def _nstarts(L: int, w: int) -> int:
            if L <= w:
                return 1
            pts = list(range(0, L - w + 1, max(1, w // 2)))
            if pts[-1] != L - w:
                pts.append(L - w)
            return len(pts)
        patch_counts.append(_nstarts(shape[0], 64) * _nstarts(shape[1], 64) * _nstarts(shape[2], 64))
    avg_patches_per_vol = float(np.mean(patch_counts))
    print(f"[GEOM] Average 64^3 sliding-window patches per UCSF volume: {avg_patches_per_vol:.2f}")

    unified_modes_for_pareto = [
        ("fixed_early", "experiments/runs/ucsf_full495_fixed_early_seed42/best.pt"),
        ("fixed_gated", "experiments/runs/ucsf_full495_fixed_gated_seed42/best.pt"),
        ("static_evidential", "experiments/runs/ucsf_full495_static_evidential_seed42/best.pt"),
        ("smmf_style", "experiments/runs/ucsf_full495_smmf_style_seed42/best.pt"),
        ("fixed_cross_attn", None),
        ("fusevolve_med", "experiments/runs/ucsf_full495_v243_fusevolve_med_seed42/best.pt"),
    ]

    complexity_profiles: Dict[str, Any] = {}
    op_edge_flops: Dict[str, Any] = {}
    for mode, rel_ckpt in unified_modes_for_pareto:
        ckpt_p = (ROOT / rel_ckpt) if rel_ckpt is not None else None
        model = build_unified_model(mode, device, ckpt_p)
        n_params = sum(p.numel() for p in model.parameters())
        gflops_4 = count_flops_with_mode(lambda m=model: m(dummy_4mod, meta_vecs=dummy_meta_4, hard_topology=True))
        gflops_3 = count_flops_with_mode(lambda m=model: m(dummy_3mod, meta_vecs=dummy_meta_3, hard_topology=True))
        lat_4_ms = benchmark_latency_ms(lambda m=model: m(dummy_4mod, meta_vecs=dummy_meta_4, hard_topology=True), device)
        lat_3_ms = benchmark_latency_ms(lambda m=model: m(dummy_3mod, meta_vecs=dummy_meta_3, hard_topology=True), device)
        entry = {
            "params_m": round(n_params / 1e6, 3),
            "gflops_per_patch_4mod": round(gflops_4 or 0.0, 3),
            "gflops_per_patch_3mod": round(gflops_3 or 0.0, 3),
            "gflops_per_volume_4mod": round((gflops_4 or 0.0) * avg_patches_per_vol, 2),
            "gflops_per_volume_3mod": round((gflops_3 or 0.0) * avg_patches_per_vol, 2),
            "latency_ms_per_patch_4mod": round(lat_4_ms, 2),
            "latency_ms_per_patch_3mod": round(lat_3_ms, 2),
            "latency_ms_per_volume_4mod": round(lat_4_ms * avg_patches_per_vol, 1),
            "latency_ms_per_volume_3mod": round(lat_3_ms * avg_patches_per_vol, 1),
        }
        complexity_profiles[mode] = entry
        if mode == "fusevolve_med":
            op_edge_flops = measure_operator_edge_flops(model, device)
        print(f"  [{mode:18s}] Params={entry['params_m']:.2f}M | 4-mod={entry['gflops_per_patch_4mod']:.2f} GF/patch ({entry['gflops_per_volume_4mod']:.1f} GF/vol) | 3-mod={entry['gflops_per_patch_3mod']:.2f} GF/patch | lat={entry['latency_ms_per_patch_4mod']:.1f} ms/patch")
        del model
        torch.cuda.empty_cache()

    # Compute exact sparse hard-dispatch GFLOPs for FUSEvolve-Med under each empirical 5-seed topology regime
    # (subtracting unused training-relaxation branches in FusionOperatorBank.apply_pair)
    mm_dense = op_edge_flops["dense_relaxed_bidir_mri_mri_gflops"]
    mc_dense = op_edge_flops["dense_relaxed_bidir_mri_clin_gflops"]
    mm_ops = op_edge_flops["mri_mri_bidir_gflops"]
    mc_ops = op_edge_flops["mri_clin_bidir_gflops"]

    dense_fusion_overhead_10edges = 6 * mm_dense + 4 * mc_dense
    dense_all_ca_fusion_10edges = 6 * mm_ops["spatial_cross_attn"] + 4 * mc_ops["spatial_cross_attn"]
    base_fusevolve_no_opbank_4mod = complexity_profiles["fusevolve_med"]["gflops_per_patch_4mod"] - dense_fusion_overhead_10edges
    # 3-mod has 3 MRI-MRI + 3 MRI-Clin = 6 edges
    dense_fusion_overhead_6edges = 3 * mm_dense + 3 * mc_dense
    base_fusevolve_no_opbank_3mod = complexity_profiles["fusevolve_med"]["gflops_per_patch_3mod"] - dense_fusion_overhead_6edges

    # Empirical dominant topologies from locked 5-seed N=495 summary:
    # Clean: 6/6 MRI CA + 4/4 Clin SP
    # Misalign-FLAIR: 3 MRI CA + 3 FLAIR-MRI RG + 4 Clin SP
    # Noise-T1c: 3 MRI CA + 3 T1c-MRI PR + 3 Clin SP + 1 T1c-Clin PR (4/10 pruned)
    # Drop-T1c: 3 MRI CA + 3 Clin SP (3-mod, 4/10 pruned + 1 MRI encoder/aux-decoder skipped)
    fusion_clean = 6 * mm_ops["spatial_cross_attn"] + 4 * mc_ops["semantic_prompt"]
    fusion_misalign = 3 * mm_ops["spatial_cross_attn"] + 3 * mm_ops["reliability_gated"] + 4 * mc_ops["semantic_prompt"]
    fusion_noise_t1c = 3 * mm_ops["spatial_cross_attn"] + 3 * mm_ops["prune"] + 3 * mc_ops["semantic_prompt"] + 1 * mc_ops["prune"]
    fusion_drop_t1c = 3 * mm_ops["spatial_cross_attn"] + 3 * mc_ops["semantic_prompt"]

    sparse_dispatch_breakdown = {
        "fusion_graph_gflops_per_patch": {
            "dense_all_ca_10edges": round(dense_all_ca_fusion_10edges, 4),
            "fusevolve_clean": round(fusion_clean, 4),
            "fusevolve_misalign_flair": round(fusion_misalign, 4),
            "fusevolve_noise_t1c_4pruned": round(fusion_noise_t1c, 4),
            "fusevolve_drop_t1c_4pruned": round(fusion_drop_t1c, 4),
        },
        "fusion_graph_savings_vs_dense_ca_pct": {
            "clean": round(100.0 * (1.0 - fusion_clean / max(dense_all_ca_fusion_10edges, 1e-9)), 2),
            "misalign_flair": round(100.0 * (1.0 - fusion_misalign / max(dense_all_ca_fusion_10edges, 1e-9)), 2),
            "noise_t1c": round(100.0 * (1.0 - fusion_noise_t1c / max(dense_all_ca_fusion_10edges, 1e-9)), 2),
            "drop_t1c": round(100.0 * (1.0 - fusion_drop_t1c / max(dense_all_ca_fusion_10edges, 1e-9)), 2),
        },
        "full_model_sparse_gflops_per_patch": {
            "fusevolve_clean": round(base_fusevolve_no_opbank_4mod + fusion_clean, 3),
            "fusevolve_misalign_flair": round(base_fusevolve_no_opbank_4mod + fusion_misalign, 3),
            "fusevolve_noise_t1c": round(base_fusevolve_no_opbank_4mod + fusion_noise_t1c, 3),
            "fusevolve_drop_t1c": round(base_fusevolve_no_opbank_3mod + fusion_drop_t1c, 3),
        },
        "full_model_sparse_gflops_per_volume": {
            "fusevolve_clean": round((base_fusevolve_no_opbank_4mod + fusion_clean) * avg_patches_per_vol, 2),
            "fusevolve_misalign_flair": round((base_fusevolve_no_opbank_4mod + fusion_misalign) * avg_patches_per_vol, 2),
            "fusevolve_noise_t1c": round((base_fusevolve_no_opbank_4mod + fusion_noise_t1c) * avg_patches_per_vol, 2),
            "fusevolve_drop_t1c": round((base_fusevolve_no_opbank_3mod + fusion_drop_t1c) * avg_patches_per_vol, 2),
        },
        "drop_t1c_total_volume_savings_vs_clean_pct": round(
            100.0 * (1.0 - (base_fusevolve_no_opbank_3mod + fusion_drop_t1c) / (base_fusevolve_no_opbank_4mod + fusion_clean)), 2
        ),
    }
    print("[SPARSE DISPATCH]", json.dumps(sparse_dispatch_breakdown["fusion_graph_savings_vs_dense_ca_pct"]))
    print("[FULL VOLUME GF]", json.dumps(sparse_dispatch_breakdown["full_model_sparse_gflops_per_volume"]))

    huang_prof = profile_huang2025(device)
    if huang_prof is not None:
        complexity_profiles["official_huang2025"] = huang_prof
        print(f"  [official_huang2025] Params={huang_prof['params_m']:.2f}M | {huang_prof['gflops_per_volume']:.1f} GF/vol | lat={huang_prof['latency_ms_per_volume']:.1f} ms/vol")

    # --- PART A: 15-Bin Reliability Diagrams & 50-Point Selective Risk-Coverage (UCSF seed=42) ---
    print("\n=== PART A: 15-BIN RELIABILITY & RISK-COVERAGE CURVES (UCSF seed=42, N=99) ===")
    eval_models = [
        ("FUSEvolve-Med", "fusevolve_med", "experiments/runs/ucsf_full495_v243_fusevolve_med_seed42/best.pt"),
        ("fixed_gated", "fixed_gated", "experiments/runs/ucsf_full495_fixed_gated_seed42/best.pt"),
        ("static_evidential", "static_evidential", "experiments/runs/ucsf_full495_static_evidential_seed42/best.pt"),
        ("smmf_style", "smmf_style", "experiments/runs/ucsf_full495_smmf_style_seed42/best.pt"),
        ("fixed_early", "fixed_early", "experiments/runs/ucsf_full495_fixed_early_seed42/best.pt"),
    ]
    eval_conds = ["clean", "noise_t1c", "misalign_flair", "drop_t1c"]

    # Preload all 99 sealed-test cases once into RAM (~150 MB) for fast 5-model evaluation
    t_load = time.perf_counter()
    cases_cache = [load_ucsf_case(data_dir, cid) for cid in test_ids]
    print(f"[PRELOAD] Loaded {len(cases_cache)} UCSF test cases into RAM in {time.perf_counter() - t_load:.1f}s")

    calibration_by_cond: Dict[str, Dict[str, Any]] = {c: {} for c in eval_conds}
    calibration_degraded_pooled: Dict[str, Any] = {}

    for label, mode, rel_ckpt in eval_models:
        t0 = time.perf_counter()
        model = build_unified_model(mode, device, ROOT / rel_ckpt)
        deg_probs, deg_targets, deg_uncs = [], [], []
        for cond in eval_conds:
            rng = np.random.default_rng(args.seed)
            sample_probs, sample_targets, sample_uncs, mean_dices = [], [], [], []
            for case in cases_cache:
                vols = {m: case[m] for m in ("t1", "t1c", "t2", "flair")}
                vols["clinical"] = case["clinical"]
                metas = {m: case[f"meta_{m}"] for m in ("t1", "t1c", "t2", "flair")}
                metas["clinical"] = np.array([0, 0, 0, 0, 1, 1, 0, 1], dtype=np.float32)
                gt = case["mask"]
                pert = apply_perturbation(vols, cond, rng)
                probs, unc, _ = predict_volume_fp32(model, pert, metas, (64, 64, 64), device)
                pred = probs.argmax(axis=0).astype(np.uint8)
                wt = dice_binary(pred > 0, gt > 0)
                tc = dice_binary((pred == 1) | (pred == 3), (gt == 1) | (gt == 3))
                et = dice_binary(pred == 3, gt == 3)
                mean_dices.append((wt + tc + et) / 3.0)

                roi = (gt > 0) | (pred > 0) | (vols["t1"] != 0)
                idx_roi = np.flatnonzero(roi)
                if idx_roi.size > 4000:
                    idx_roi = rng.choice(idx_roi, size=4000, replace=False)
                sample_probs.append(probs.reshape(4, -1)[:, idx_roi].T)
                sample_targets.append(gt.reshape(-1)[idx_roi])
                sample_uncs.append(unc.reshape(-1)[idx_roi])

            all_p = np.concatenate(sample_probs, axis=0)
            all_t = np.concatenate(sample_targets, axis=0)
            all_u = np.concatenate(sample_uncs, axis=0)
            errs = (all_p.argmax(axis=-1) != all_t).astype(np.float64)
            rel_bins = compute_reliability_bins(all_p, all_t, num_bins=15)
            rc_curve = compute_risk_coverage_curve(all_u, errs, n_points=50)
            ece_ref = compute_ece(all_p, all_t, num_bins=15)
            aurc_ref = compute_aurc(all_u, errs)

            calibration_by_cond[cond][label] = {
                "dice_mean": round(float(np.mean(mean_dices)), 4),
                "ece": round(float(ece_ref), 5),
                "aurc": round(float(aurc_ref), 5),
                "reliability_15bin": rel_bins,
                "risk_coverage_50pt": rc_curve,
            }
            if cond in ("noise_t1c", "misalign_flair"):
                deg_probs.append(all_p)
                deg_targets.append(all_t)
                deg_uncs.append(all_u)
            print(
                f"  [{label:18s} | {cond:14s}] Dice={np.mean(mean_dices):.4f} | "
                f"ECE={ece_ref:.4f} | AURC={aurc_ref:.4f}"
            )

        # Pooled degraded (Noise-T1c + Misalign-FLAIR) curves for compact Fig. 4(a) view
        dp = np.concatenate(deg_probs, axis=0)
        dt = np.concatenate(deg_targets, axis=0)
        du = np.concatenate(deg_uncs, axis=0)
        de = (dp.argmax(axis=-1) != dt).astype(np.float64)
        calibration_degraded_pooled[label] = {
            "ece": round(float(compute_ece(dp, dt, num_bins=15)), 5),
            "aurc": round(float(compute_aurc(du, de)), 5),
            "reliability_15bin": compute_reliability_bins(dp, dt, num_bins=15),
            "risk_coverage_50pt": compute_risk_coverage_curve(du, de, n_points=50),
        }
        print(f"[DONE MODEL] {label} finished 4 conditions in {time.perf_counter() - t0:.1f}s")
        del model
        torch.cuda.empty_cache()

    out_path = ROOT / args.out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": args.seed,
        "n_test_cases": len(test_ids),
        "avg_patches_per_volume": round(avg_patches_per_vol, 2),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "complexity_profiles": complexity_profiles,
        "operator_edge_flops": op_edge_flops,
        "sparse_dispatch_breakdown": sparse_dispatch_breakdown,
        "calibration_by_condition": calibration_by_cond,
        "calibration_degraded_pooled_noise_misalign": calibration_degraded_pooled,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[SAVED] Fig. 4(a)(b) payload -> {out_path}")


if __name__ == "__main__":
    main()
