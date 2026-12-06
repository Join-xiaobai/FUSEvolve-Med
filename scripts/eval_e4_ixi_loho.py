"""E4: Leave-One-Hospital-Out (LOHO) Label-Free Profiling Validation on IXI (N=577 subjects, 3 hospitals).

Evaluates our label-free physical-evidential profiler (SourceReliabilityEstimator +
LabelFreeAlignmentEstimator with 2-pass 3x3x3 binomial low-pass filtering vs. raw unsmoothed
gradient alignment) across all complete 3-modality (T1, T2, PD) IXI subjects from Guys, HH, and IOP:
  1. Noise stress sweep: sigma in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
  2. Rigid spatial misalignment sweep: Delta in [0, 1, 2, 4, 6, 8] voxels
  3. 3-fold Leave-One-Hospital-Out (LOHO) label-free reliability calibration (zero segmentation labels)
Outputs JSON directly compatible with scripts/generate_result_figures.py (Fig. 5) and Section 5.6.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

import nibabel as nib
import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusevolve_med.profiler import LabelFreeAlignmentEstimator, SourceReliabilityEstimator


def parse_ixi_subjects(raw_dir: pathlib.Path) -> Dict[str, Dict[str, Dict[str, pathlib.Path]]]:
    """Return {hospital: {subj_id: {'T1': path, 'T2': path, 'PD': path}}} for complete 3-mod subjects."""
    pat = re.compile(r"^(IXI\d+)-(Guys|HH|IOP)-\d+-(T1|T2|PD)\.nii\.gz$")
    found: Dict[str, Dict[str, Dict[str, pathlib.Path]]] = {"Guys": {}, "HH": {}, "IOP": {}}
    for mod in ("T1", "T2", "PD"):
        mdir = raw_dir / mod
        if not mdir.exists():
            continue
        for fp in sorted(mdir.glob("*.nii.gz")):
            m = pat.match(fp.name)
            if not m:
                continue
            sid, hosp, mod_name = m.group(1), m.group(2), m.group(3)
            found[hosp].setdefault(sid, {})[mod_name] = fp

    complete: Dict[str, Dict[str, Dict[str, pathlib.Path]]] = {}
    for hosp in ("Guys", "HH", "IOP"):
        complete[hosp] = {
            sid: mpaths
            for sid, mpaths in sorted(found[hosp].items())
            if all(k in mpaths for k in ("T1", "T2", "PD"))
        }
    return complete


def load_and_norm_volume(path: pathlib.Path, target_shape: Tuple[int, int, int]) -> np.ndarray:
    img = nib.load(str(path))
    img = nib.as_closest_canonical(img)
    arr = np.asarray(img.dataobj, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[..., 0]
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    nz = arr > np.percentile(arr, 15.0)
    if np.any(nz):
        vals = arr[nz]
        lo, hi = np.percentile(vals, [0.5, 99.5])
        arr = np.clip(arr, lo, hi)
        mu = float(vals.mean())
        sd = float(vals.std()) + 1e-6
        arr = (arr - mu) / sd
        arr[~nz] = 0.0
    t = torch.from_numpy(arr[None, None, ...])
    t = F.interpolate(t, size=target_shape, mode="trilinear", align_corners=False)
    return t[0, 0].numpy().astype(np.float32)


def load_subject_triplet(
    item: Tuple[str, str, Dict[str, pathlib.Path]], target_shape: Tuple[int, int, int]
) -> Tuple[str, str, Dict[str, np.ndarray]]:
    hosp, sid, paths = item
    vols = {m: load_and_norm_volume(paths[m], target_shape) for m in ("T1", "T2", "PD")}
    return hosp, sid, vols


def raw_grad_alignment(raw_i: torch.Tensor, raw_j: torch.Tensor) -> torch.Tensor:
    """Unsmoothed 1st-order 3D gradient cosine alignment baseline (without LPF)."""
    def _grad_mag(x: torch.Tensor) -> torch.Tensor:
        g = x.mean(dim=1, keepdim=True)
        gx = F.pad(g[:, :, :, :, 1:] - g[:, :, :, :, :-1], (0, 1))
        gy = F.pad(g[:, :, :, 1:, :] - g[:, :, :, :-1, :], (0, 0, 0, 1))
        gz = F.pad(g[:, :, 1:, :, :] - g[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
        return torch.sqrt(gx.pow(2) + gy.pow(2) + gz.pow(2) + 1e-6)

    gi = _grad_mag(raw_i.float()).reshape(raw_i.shape[0], -1)
    gj = _grad_mag(raw_j.float()).reshape(raw_j.shape[0], -1)
    gi = gi - gi.mean(dim=-1, keepdim=True)
    gj = gj - gj.mean(dim=-1, keepdim=True)
    return F.cosine_similarity(gi, gj, dim=-1).clamp(0.0, 1.0)


def lpf_alignment(estimator: LabelFreeAlignmentEstimator, raw_i: torch.Tensor, raw_j: torch.Tensor) -> torch.Tensor:
    """Exact binomial low-pass structural gradient alignment from LabelFreeAlignmentEstimator."""
    gi = estimator._spatial_gradient_magnitude(raw_i.float()).reshape(raw_i.shape[0], -1)
    gj = estimator._spatial_gradient_magnitude(raw_j.float()).reshape(raw_j.shape[0], -1)
    gi = gi - gi.mean(dim=-1, keepdim=True)
    gj = gj - gj.mean(dim=-1, keepdim=True)
    return F.cosine_similarity(gi, gj, dim=-1).clamp(0.0, 1.0)


def train_loho_reliability_head(
    train_vols: List[np.ndarray],
    device: torch.device,
    seed: int = 42,
    epochs: int = 25,
) -> SourceReliabilityEstimator:
    """Train label-free SourceReliabilityEstimator strictly on 2 training hospitals (zero labels)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rel_net = SourceReliabilityEstimator(feature_dim=1, meta_dim=4, hidden_dim=32).to(device)
    opt = torch.optim.AdamW(rel_net.parameters(), lr=3e-3, weight_decay=1e-4)

    # Precompute clean and synthetic noisy signal stats on the 2 training hospitals
    xs_list, ys_list = [], []
    train_sigmas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    for arr in train_vols:
        base_t = torch.from_numpy(arr[None, None, ...]).to(device)
        for sig in train_sigmas:
            if sig == 0.0:
                vt = base_t
            else:
                noise = torch.from_numpy(rng.normal(0.0, sig, size=arr.shape).astype(np.float32))[None, None, ...].to(device)
                vt = base_t + noise
            with torch.no_grad():
                st = SourceReliabilityEstimator.compute_signal_stats(vt)
            # Label-free analytical SNR quality target: exp(-0.85 * sigma) in (0.18, 0.92)
            target_q = float(0.12 + 0.80 * np.exp(-0.85 * sig))
            xs_list.append(st[0].cpu())
            ys_list.append(target_q)

    X_st = torch.stack(xs_list, dim=0).to(device)
    Y_q = torch.tensor(ys_list, dtype=torch.float32, device=device).unsqueeze(-1)
    dummy_feat = torch.zeros((X_st.shape[0], 1), device=device)
    dummy_meta = torch.zeros((X_st.shape[0], 4), device=device)
    inp = torch.cat([X_st, dummy_feat, dummy_meta], dim=-1)

    rel_net.train()
    for _ in range(epochs):
        perm = torch.randperm(inp.shape[0], device=device)
        for i in range(0, inp.shape[0], 64):
            idx = perm[i : i + 64]
            pred = torch.sigmoid(rel_net.net(inp[idx]))
            loss = F.mse_loss(pred, Y_q[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    rel_net.eval()
    return rel_net


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/ixi")
    parser.add_argument("--shape", type=str, default="64,64,64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-name", type=str, default="e4_ixi_577_loho")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shape = tuple(int(v) for v in args.shape.split(","))
    data_root = pathlib.Path(args.data_root)
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root

    complete = parse_ixi_subjects(data_root / "raw")
    counts = {h: len(v) for h, v in complete.items()}
    total_n = sum(counts.values())
    print(f"[START] E4 IXI 3-Hospital LOHO | counts={counts} | total={total_n} | shape={shape} | device={device}", flush=True)

    items = [(h, sid, paths) for h in ("Guys", "HH", "IOP") for sid, paths in complete[h].items()]
    loaded: Dict[str, List[Tuple[str, Dict[str, np.ndarray]]]] = {"Guys": [], "HH": [], "IOP": []}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for idx, (hosp, sid, vols) in enumerate(ex.map(lambda it: load_subject_triplet(it, shape), items), start=1):
            loaded[hosp].append((sid, vols))
            if idx % 100 == 0 or idx == total_n:
                print(f"  [LOAD] {idx}/{total_n} subjects ({time.time() - t0:.1f}s)", flush=True)

    noise_sigmas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    shift_voxels = [0, 1, 2, 4, 6, 8]
    align_est = LabelFreeAlignmentEstimator().to(device)

    noise_curves: Dict[str, Dict[str, List[float]]] = {}
    shift_curves: Dict[str, Dict[str, List[float]]] = {}
    loho_summary: Dict[str, Dict[str, float]] = {}

    for held_out in ("Guys", "HH", "IOP"):
        train_hosps = [h for h in ("Guys", "HH", "IOP") if h != held_out]
        # Sample up to 120 T2 volumes from the 2 training hospitals for fast label-free LOHO calibration
        train_t2 = [v["T2"] for h in train_hosps for _, v in loaded[h][:60]]
        rel_net = train_loho_reliability_head(train_t2, device=device, seed=args.seed)

        rng = np.random.default_rng(args.seed + hash(held_out) % 1000)
        n_lpf_means, n_raw_means, n_rel_means = [], [], []
        n_lpf_stds, n_raw_stds, n_rel_stds = [], [], []

        for sig in noise_sigmas:
            lpf_vals, raw_vals, rel_vals = [], [], []
            for _, vols in loaded[held_out]:
                t1 = torch.from_numpy(vols["T1"][None, None, ...]).to(device)
                t2_np = vols["T2"]
                pd = torch.from_numpy(vols["PD"][None, None, ...]).to(device)
                if sig > 0.0:
                    t2_p = t2_np + rng.normal(0.0, sig, size=t2_np.shape).astype(np.float32)
                else:
                    t2_p = t2_np
                t2 = torch.from_numpy(t2_p[None, None, ...]).to(device)
                with torch.no_grad():
                    a_lpf = 0.5 * (lpf_alignment(align_est, t1, t2) + lpf_alignment(align_est, pd, t2))
                    a_raw = 0.5 * (raw_grad_alignment(t1, t2) + raw_grad_alignment(pd, t2))
                    st = SourceReliabilityEstimator.compute_signal_stats(t2)
                    inp = torch.cat([st, torch.zeros((1, 5), device=device)], dim=-1)
                    gamma = torch.sigmoid(rel_net.net(inp))
                lpf_vals.append(float(a_lpf.item()))
                raw_vals.append(float(a_raw.item()))
                rel_vals.append(float(gamma.item()))
            n_lpf_means.append(round(float(np.mean(lpf_vals)), 4))
            n_raw_means.append(round(float(np.mean(raw_vals)), 4))
            n_rel_means.append(round(float(np.mean(rel_vals)), 4))
            n_lpf_stds.append(round(float(np.std(lpf_vals)), 4))
            n_raw_stds.append(round(float(np.std(raw_vals)), 4))
            n_rel_stds.append(round(float(np.std(rel_vals)), 4))

        s_lpf_means, s_raw_means, s_rel_means = [], [], []
        s_lpf_stds, s_raw_stds, s_rel_stds = [], [], []
        for sh in shift_voxels:
            lpf_vals, raw_vals, rel_vals = [], [], []
            for _, vols in loaded[held_out]:
                t1 = torch.from_numpy(vols["T1"][None, None, ...]).to(device)
                pd = torch.from_numpy(vols["PD"][None, None, ...]).to(device)
                t2_s = np.roll(vols["T2"], shift=(sh, sh, sh // 2), axis=(0, 1, 2)) if sh > 0 else vols["T2"]
                t2 = torch.from_numpy(t2_s[None, None, ...]).to(device)
                with torch.no_grad():
                    a_lpf = 0.5 * (lpf_alignment(align_est, t1, t2) + lpf_alignment(align_est, pd, t2))
                    a_raw = 0.5 * (raw_grad_alignment(t1, t2) + raw_grad_alignment(pd, t2))
                    st = SourceReliabilityEstimator.compute_signal_stats(t2)
                    inp = torch.cat([st, torch.zeros((1, 5), device=device)], dim=-1)
                    gamma = torch.sigmoid(rel_net.net(inp))
                lpf_vals.append(float(a_lpf.item()))
                raw_vals.append(float(a_raw.item()))
                rel_vals.append(float(gamma.item()))
            s_lpf_means.append(round(float(np.mean(lpf_vals)), 4))
            s_raw_means.append(round(float(np.mean(raw_vals)), 4))
            s_rel_means.append(round(float(np.mean(rel_vals)), 4))
            s_lpf_stds.append(round(float(np.std(lpf_vals)), 4))
            s_raw_stds.append(round(float(np.std(raw_vals)), 4))
            s_rel_stds.append(round(float(np.std(rel_vals)), 4))

        noise_curves[held_out] = {
            "lowpass_A": n_lpf_means,
            "lowpass_A_std": n_lpf_stds,
            "raw_grad": n_raw_means,
            "raw_grad_std": n_raw_stds,
            "reliability": n_rel_means,
            "reliability_std": n_rel_stds,
        }
        shift_curves[held_out] = {
            "lowpass_A": s_lpf_means,
            "lowpass_A_std": s_lpf_stds,
            "raw_grad": s_raw_means,
            "raw_grad_std": s_raw_stds,
            "reliability": s_rel_means,
            "reliability_std": s_rel_stds,
        }

        rho_rel_noise = float(stats.spearmanr(noise_sigmas, n_rel_means).statistic)
        rho_lpf_shift = float(stats.spearmanr(shift_voxels, s_lpf_means).statistic)
        lpf_noise_ret = round(n_lpf_means[-1] / max(n_lpf_means[0], 1e-6), 4)
        raw_noise_ret = round(n_raw_means[-1] / max(n_raw_means[0], 1e-6), 4)
        lpf_shift_drop = round(s_lpf_means[0] - s_lpf_means[-1], 4)
        rel_shift_drift = round(float(np.max(np.abs(np.array(s_rel_means) - s_rel_means[0]))), 4)

        loho_summary[held_out] = {
            "n_subjects": len(loaded[held_out]),
            "spearman_rel_vs_noise": round(rho_rel_noise, 4),
            "spearman_lpf_vs_shift": round(rho_lpf_shift, 4),
            "lpf_noise_retention_sigma2": lpf_noise_ret,
            "raw_noise_retention_sigma2": raw_noise_ret,
            "lpf_shift_drop_delta8": lpf_shift_drop,
            "rel_max_shift_drift": rel_shift_drift,
            "clean_lpf_A": n_lpf_means[0],
            "sigma2_lpf_A": n_lpf_means[-1],
            "sigma2_raw_grad": n_raw_means[-1],
            "delta8_lpf_A": s_lpf_means[-1],
            "clean_rel": n_rel_means[0],
            "sigma2_rel": n_rel_means[-1],
        }
        print(
            f"  [LOHO {held_out:4s} N={len(loaded[held_out])}] "
            f"Noise(0->2): LPF {n_lpf_means[0]:.3f}->{n_lpf_means[-1]:.3f} (ret={lpf_noise_ret:.2%}) vs Raw {n_raw_means[0]:.3f}->{n_raw_means[-1]:.3f} (ret={raw_noise_ret:.2%}) | "
            f"Rel {n_rel_means[0]:.3f}->{n_rel_means[-1]:.3f} (rho={rho_rel_noise:.2f}) | "
            f"Shift(0->8): LPF {s_lpf_means[0]:.3f}->{s_lpf_means[-1]:.3f} (rho={rho_lpf_shift:.2f}), Rel drift={rel_shift_drift:.4f}",
            flush=True,
        )

    out_dir = PROJECT_ROOT / "experiments" / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_name": args.run_name,
        "dataset": "IXI (3 Hospitals: Guys, HH, IOP)",
        "total_subjects": total_n,
        "hospital_counts": counts,
        "shape": list(shape),
        "noise_sigmas": noise_sigmas,
        "shift_voxels": shift_voxels,
        "noise_curves": noise_curves,
        "shift_curves": shift_curves,
        "loho_summary": loho_summary,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[DONE] Saved E4 IXI LOHO metrics -> {out_dir / 'metrics.json'} ({payload['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
