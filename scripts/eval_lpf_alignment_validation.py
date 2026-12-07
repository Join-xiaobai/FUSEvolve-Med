#!/usr/bin/env python3
"""Comprehensive physical and statistical validation of Low-Pass Spatial Alignment (A_ij^LPF).

Directly proves that A_ij^LPF discriminates diverse sensor noise distributions from
genuine geometric misregistration (real clinical cross-sequence misregistration,
local non-rigid elastic deformation, strictly localized focal warping, and 3D rigid
rotation+translation without circular wrap-around), across:
  1. IXI multi-hospital MRI cohort (N=577 subjects across Guys, HH, IOP; 3-fold LOHO)
  2. ISLES 2022 multi-center acute stroke MRI cohort (N=250 subjects; DWI/ADC/FLAIR)

Compares A_ij^LPF against:
  - Raw unsmoothed gradient alignment (A_ij^raw)
  - 3D Normalized Cross-Correlation (NCC)
  - 3D Normalized Mutual Information (NMI, 32-bin)

Outputs comprehensive JSON including:
  - Real clinical misregistration distributions (dual-echo T2-PD vs real unreg/affine T1-T2;
    native EPI DWI-ADC vs real unreg/affine DWI-FLAIR)
  - 5 noise-distribution curves (Gaussian, Rician MRI magnitude, heavy-tailed Laplace,
    multiplicative Speckle, and low-frequency spatially correlated spectral-boundary stress)
  - 4 geometric misregistration curves (border-padded rigid shift, 3D rigid rotation+shift,
    zero-global-shift non-rigid elastic deformation, strictly localized focal ROI warp)
  - Complete Noise x Misregistration pairwise AUROC matrices + pooled AUROC/AUPRC with
    2,000-resample patient-level Bootstrap 95% CIs and paired Wilcoxon significance tests
  - 3-hospital LOHO 2D (gamma_m, A_ij^LPF) 3-class regime separability (Clean vs Noisy vs Misreg)
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from fusevolve_med.profiler import SourceReliabilityEstimator


# ---------------------------------------------------------------------------
# Data Loading Helpers (IXI N=577 & ISLES 2022 N=250)
# ---------------------------------------------------------------------------

def parse_ixi_subjects(raw_dir: pathlib.Path) -> Dict[str, Dict[str, Dict[str, pathlib.Path]]]:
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


def normalize_volume_np(arr: np.ndarray, target_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Return (z-normalized volume, non-negative magnitude volume scaled by foreground std)."""
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 4:
        arr = arr[..., 0]
    arr_pos = np.maximum(arr - float(np.percentile(arr, 1.0)), 0.0)
    nz = arr > np.percentile(arr, 15.0)
    if np.any(nz):
        vals = arr[nz]
        lo, hi = np.percentile(vals, [0.5, 99.5])
        arr_c = np.clip(arr, lo, hi)
        mu = float(vals.mean())
        sd = float(vals.std()) + 1e-6
        z_arr = (arr_c - mu) / sd
        z_arr[~nz] = 0.0
        mag_c = np.clip(arr_pos, 0.0, float(np.percentile(arr_pos[nz], 99.5)) + 1e-6)
        mag_arr = mag_c / sd
    else:
        z_arr = np.zeros_like(arr, dtype=np.float32)
        mag_arr = np.zeros_like(arr, dtype=np.float32)

    zt = F.interpolate(torch.from_numpy(z_arr[None, None, ...]), size=target_shape, mode="trilinear", align_corners=False)[0, 0].numpy()
    mt = F.interpolate(torch.from_numpy(mag_arr[None, None, ...]), size=target_shape, mode="trilinear", align_corners=False)[0, 0].numpy()
    return zt.astype(np.float32), np.maximum(mt, 0.0).astype(np.float32)


def load_ixi_subject(
    item: Tuple[str, str, Dict[str, pathlib.Path]], target_shape: Tuple[int, int, int]
) -> Tuple[str, str, Dict[str, np.ndarray]]:
    hosp, sid, paths = item
    img_t1 = nib.as_closest_canonical(nib.load(str(paths["T1"])))
    img_t2 = nib.as_closest_canonical(nib.load(str(paths["T2"])))
    img_pd = nib.as_closest_canonical(nib.load(str(paths["PD"])))

    # Resample T1 onto T2 physical RAS grid using scanner NIfTI world affine
    img_t1_aff = resample_from_to(img_t1, img_t2, order=1)

    t1_unreg, _ = normalize_volume_np(np.asarray(img_t1.dataobj), target_shape)
    t1_aff, _ = normalize_volume_np(np.asarray(img_t1_aff.dataobj), target_shape)
    t2_z, t2_mag = normalize_volume_np(np.asarray(img_t2.dataobj), target_shape)
    pd_z, _ = normalize_volume_np(np.asarray(img_pd.dataobj), target_shape)
    t2_pd_same_aff = bool(np.allclose(img_t2.affine, img_pd.affine, atol=1e-2))

    return hosp, sid, {
        "t1_unreg": t1_unreg,
        "t1_aff": t1_aff,
        "t2": t2_z,
        "t2_mag": t2_mag,
        "pd": pd_z,
        "t2_pd_same_aff": t2_pd_same_aff,
    }


def parse_isles_subjects(raw_dir: pathlib.Path) -> List[Tuple[str, Dict[str, pathlib.Path]]]:
    base = raw_dir / "ISLES-2022" if (raw_dir / "ISLES-2022").exists() else raw_dir
    out: List[Tuple[str, Dict[str, pathlib.Path]]] = []
    for sub_dir in sorted(base.glob("sub-strokecase*")):
        if not sub_dir.is_dir():
            continue
        ses = sub_dir / "ses-0001"
        dwi_f = sorted((ses / "dwi").glob("*dwi.nii*")) if (ses / "dwi").exists() else []
        adc_f = sorted((ses / "dwi").glob("*adc.nii*")) if (ses / "dwi").exists() else []
        fl_f = sorted((ses / "anat").glob("*FLAIR.nii*")) + sorted((ses / "anat").glob("*flair.nii*")) if (ses / "anat").exists() else []
        if dwi_f and adc_f and fl_f:
            out.append((sub_dir.name, {"dwi": dwi_f[0], "adc": adc_f[0], "flair": fl_f[0]}))
    return out


def load_isles_subject(
    item: Tuple[str, Dict[str, pathlib.Path]], target_shape: Tuple[int, int, int]
) -> Tuple[str, Dict[str, np.ndarray]]:
    sid, paths = item
    img_dwi = nib.as_closest_canonical(nib.load(str(paths["dwi"])))
    img_adc = nib.as_closest_canonical(nib.load(str(paths["adc"])))
    img_fl = nib.as_closest_canonical(nib.load(str(paths["flair"])))

    img_fl_aff = resample_from_to(img_fl, img_dwi, order=1)

    dwi_z, dwi_mag = normalize_volume_np(np.asarray(img_dwi.dataobj), target_shape)
    adc_z, _ = normalize_volume_np(np.asarray(img_adc.dataobj), target_shape)
    fl_unreg, _ = normalize_volume_np(np.asarray(img_fl.dataobj), target_shape)
    fl_aff, _ = normalize_volume_np(np.asarray(img_fl_aff.dataobj), target_shape)

    return sid, {
        "dwi": dwi_z,
        "dwi_mag": dwi_mag,
        "adc": adc_z,
        "flair_unreg": fl_unreg,
        "flair_aff": fl_aff,
    }


# ---------------------------------------------------------------------------
# Similarity / Alignment Metrics (Vectorized on GPU)
# ---------------------------------------------------------------------------

def _grad_mag(x: torch.Tensor, use_lpf: bool) -> torch.Tensor:
    """Exact 3D gradient magnitude from LabelFreeAlignmentEstimator."""
    g = x.mean(dim=1, keepdim=True)
    if use_lpf and min(g.shape[2:]) >= 3:
        g = F.avg_pool3d(g, kernel_size=3, stride=1, padding=1)
        g = F.avg_pool3d(g, kernel_size=3, stride=1, padding=1)
    gx = F.pad(g[:, :, :, :, 1:] - g[:, :, :, :, :-1], (0, 1))
    gy = F.pad(g[:, :, :, 1:, :] - g[:, :, :, :-1, :], (0, 0, 0, 1))
    gz = F.pad(g[:, :, 1:, :, :] - g[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
    return torch.sqrt(gx.pow(2) + gy.pow(2) + gz.pow(2) + 1e-6)


def compute_all_metrics(a: torch.Tensor, b: torch.Tensor, nmi_bins: int = 32) -> Dict[str, float]:
    """Compute A_LPF, A_raw, NCC, and NMI for a single (1,1,D,H,W) volume pair."""
    a_f = a.float()
    b_f = b.float()

    # 1. A_LPF
    gi_l = _grad_mag(a_f, use_lpf=True).reshape(1, -1)
    gj_l = _grad_mag(b_f, use_lpf=True).reshape(1, -1)
    gi_l = gi_l - gi_l.mean(dim=-1, keepdim=True)
    gj_l = gj_l - gj_l.mean(dim=-1, keepdim=True)
    a_lpf = float(F.cosine_similarity(gi_l, gj_l, dim=-1).clamp(0.0, 1.0).item())

    # 2. A_raw (unsmoothed gradient)
    gi_r = _grad_mag(a_f, use_lpf=False).reshape(1, -1)
    gj_r = _grad_mag(b_f, use_lpf=False).reshape(1, -1)
    gi_r = gi_r - gi_r.mean(dim=-1, keepdim=True)
    gj_r = gj_r - gj_r.mean(dim=-1, keepdim=True)
    a_raw = float(F.cosine_similarity(gi_r, gj_r, dim=-1).clamp(0.0, 1.0).item())

    # 3. 3D NCC (absolute correlation on intensity, since T1/T2 or DWI/ADC can be contrast-inverted)
    fa = a_f.reshape(1, -1)
    fb = b_f.reshape(1, -1)
    fa = fa - fa.mean(dim=-1, keepdim=True)
    fb = fb - fb.mean(dim=-1, keepdim=True)
    ncc = float(F.cosine_similarity(fa, fb, dim=-1).abs().clamp(0.0, 1.0).item())

    # 4. 3D NMI (32-bin joint histogram, contrast-invariant classic registration metric)
    va = a_f.reshape(-1)
    vb = b_f.reshape(-1)
    a_min, a_max = va.min(), va.max()
    b_min, b_max = vb.min(), vb.max()
    qa = ((va - a_min) / (a_max - a_min + 1e-6) * (nmi_bins - 1)).long().clamp(0, nmi_bins - 1)
    qb = ((vb - b_min) / (b_max - b_min + 1e-6) * (nmi_bins - 1)).long().clamp(0, nmi_bins - 1)
    joint = torch.bincount(qa * nmi_bins + qb, minlength=nmi_bins * nmi_bins).float().reshape(nmi_bins, nmi_bins)
    p_xy = joint / joint.sum().clamp_min(1.0)
    p_x = p_xy.sum(dim=1)
    p_y = p_xy.sum(dim=0)
    eps = 1e-12
    h_x = -(p_x[p_x > 0] * torch.log(p_x[p_x > 0] + eps)).sum()
    h_y = -(p_y[p_y > 0] * torch.log(p_y[p_y > 0] + eps)).sum()
    h_xy = -(p_xy[p_xy > 0] * torch.log(p_xy[p_xy > 0] + eps)).sum()
    nmi = float(((h_x + h_y) / h_xy.clamp_min(1e-6) - 1.0).clamp(0.0, 1.0).item())

    return {"lpf": a_lpf, "raw": a_raw, "ncc": ncc, "nmi": nmi}


# ---------------------------------------------------------------------------
# Noise & Geometric Perturbation Generators (GPU)
# ---------------------------------------------------------------------------

def _gaussian_kernel_1d(sigma: float, device: torch.device) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    xs = torch.arange(-radius, radius + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (xs / sigma) ** 2)
    return k / k.sum()


def smooth_3d_separable(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian smoothing on (B, C, D, H, W)."""
    if sigma <= 0.0:
        return x
    k = _gaussian_kernel_1d(sigma, x.device)
    c = x.shape[1]
    r = k.shape[0] // 2
    kd = k.view(1, 1, -1, 1, 1).expand(c, 1, -1, 1, 1)
    kh = k.view(1, 1, 1, -1, 1).expand(c, 1, 1, -1, 1)
    kw = k.view(1, 1, 1, 1, -1).expand(c, 1, 1, 1, -1)
    out = F.conv3d(F.pad(x, (0, 0, 0, 0, r, r), mode="replicate"), kd, groups=c)
    out = F.conv3d(F.pad(out, (0, 0, r, r, 0, 0), mode="replicate"), kh, groups=c)
    out = F.conv3d(F.pad(out, (r, r, 0, 0, 0, 0), mode="replicate"), kw, groups=c)
    return out


def apply_noise(
    z_vol: torch.Tensor,
    mag_vol: torch.Tensor,
    noise_type: str,
    sigma: float,
    gen: torch.Generator,
) -> torch.Tensor:
    """Apply physically faithful noise distributions on GPU."""
    if sigma <= 0.0:
        return z_vol
    if noise_type == "gaussian":
        eps = torch.randn(z_vol.shape, generator=gen, device=z_vol.device, dtype=torch.float32) * sigma
        return z_vol + eps
    elif noise_type == "rician":
        # True magnitude MRI Rician noise: sqrt((S + n1)^2 + n2^2), then z-standardize
        n1 = torch.randn(mag_vol.shape, generator=gen, device=mag_vol.device, dtype=torch.float32) * sigma
        n2 = torch.randn(mag_vol.shape, generator=gen, device=mag_vol.device, dtype=torch.float32) * sigma
        noisy_mag = torch.sqrt((mag_vol + n1).pow(2) + n2.pow(2) + 1e-8)
        # Re-standardize using clean foreground support (or whole volume z-score)
        fg = mag_vol > 0.05
        if fg.any():
            mu = noisy_mag[fg].mean()
            sd = noisy_mag[fg].std().clamp_min(1e-6)
            return (noisy_mag - mu) / sd
        return (noisy_mag - noisy_mag.mean()) / noisy_mag.std().clamp_min(1e-6)
    elif noise_type == "laplace":
        # Heavy-tailed Laplace noise with variance = sigma^2 (scale b = sigma / sqrt(2))
        u = torch.rand(z_vol.shape, generator=gen, device=z_vol.device, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6) - 0.5
        b = sigma / math.sqrt(2.0)
        eps = -b * torch.sign(u) * torch.log1p(-2.0 * u.abs())
        return z_vol + eps
    elif noise_type == "speckle":
        # Multiplicative signal-dependent Speckle noise
        eps = torch.randn(z_vol.shape, generator=gen, device=z_vol.device, dtype=torch.float32) * sigma
        return z_vol * (1.0 + eps)
    elif noise_type == "colored_lf":
        # Spectral-boundary stress test: spatially correlated low-frequency noise (sigma_blur=2.0)
        raw_n = torch.randn(z_vol.shape, generator=gen, device=z_vol.device, dtype=torch.float32)
        lf_n = smooth_3d_separable(raw_n, sigma=2.0)
        lf_n = lf_n / lf_n.std().clamp_min(1e-6) * sigma
        return z_vol + lf_n
    else:
        raise ValueError(f"Unknown noise_type: {noise_type}")


def make_base_grid(shape: Tuple[int, int, int], device: torch.device) -> torch.Tensor:
    D, H, W = shape
    zz = torch.linspace(-1.0, 1.0, D, device=device)
    yy = torch.linspace(-1.0, 1.0, H, device=device)
    xx = torch.linspace(-1.0, 1.0, W, device=device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    # grid_sample expects (x, y, z) ordering in last dim
    return torch.stack([gx, gy, gz], dim=-1).unsqueeze(0)  # (1, D, H, W, 3)


def apply_geometric_warp(
    vol: torch.Tensor,
    base_grid: torch.Tensor,
    warp_type: str,
    level: float,
    gen: torch.Generator,
) -> torch.Tensor:
    """Apply realistic geometric misregistration without circular wrap-around."""
    if level <= 0.0:
        return vol
    _, _, D, H, W = vol.shape
    device = vol.device

    if warp_type == "rigid_shift":
        # Border-padded 3D translation (dx, dy, dz) = (level, level, level/2) voxels
        dx = 2.0 * level / max(W - 1, 1)
        dy = 2.0 * level / max(H - 1, 1)
        dz = 2.0 * (0.5 * level) / max(D - 1, 1)
        grid = base_grid.clone()
        grid[..., 0] = grid[..., 0] - dx
        grid[..., 1] = grid[..., 1] - dy
        grid[..., 2] = grid[..., 2] - dz
        return F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)

    elif warp_type == "rigid_rot_trans":
        # Level maps to rotation (deg) and translation (voxels):
        # level in [1, 2, 4, 6, 8] -> angle = 1.8*level deg (max 14.4 deg), shift = 0.75*level vox
        deg = 1.8 * level
        shift_vox = 0.75 * level
        # Random 3D unit axis + random translation direction (deterministic per gen)
        angles = (torch.rand(3, generator=gen, device=device) * 2.0 - 1.0)
        angles = angles / angles.norm().clamp_min(1e-6) * math.radians(deg)
        ax, ay, az = float(angles[0]), float(angles[1]), float(angles[2])
        cx, sx = math.cos(ax), math.sin(ax)
        cy, sy = math.cos(ay), math.sin(ay)
        cz, sz = math.cos(az), math.sin(az)
        Rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], device=device, dtype=torch.float32)
        Ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], device=device, dtype=torch.float32)
        Rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], device=device, dtype=torch.float32)
        R = Rz @ Ry @ Rx
        t_dir = torch.randn(3, generator=gen, device=device)
        t_dir = t_dir / t_dir.norm().clamp_min(1e-6)
        tx = 2.0 * float(t_dir[0]) * shift_vox / max(W - 1, 1)
        ty = 2.0 * float(t_dir[1]) * shift_vox / max(H - 1, 1)
        tz = 2.0 * float(t_dir[2]) * shift_vox / max(D - 1, 1)
        theta = torch.zeros((1, 3, 4), device=device, dtype=torch.float32)
        theta[0, :, :3] = R
        theta[0, 0, 3] = tx
        theta[0, 1, 3] = ty
        theta[0, 2, 3] = tz
        grid = F.affine_grid(theta, vol.shape, align_corners=True)
        return F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)

    elif warp_type == "local_elastic":
        # Zero-global-shift smooth 3D non-rigid elastic deformation (RMS displacement = level voxels)
        raw_disp = torch.randn((1, 3, D, H, W), generator=gen, device=device, dtype=torch.float32)
        disp = smooth_3d_separable(raw_disp, sigma=6.0)
        # Enforce strictly zero global translation across foreground
        fg = (vol.abs() > 1e-3).expand_as(disp)
        if fg.any():
            for ch in range(3):
                m_ch = disp[0, ch][fg[0, ch]].mean()
                disp[0, ch] = disp[0, ch] - m_ch
            mag = torch.sqrt(disp.pow(2).sum(dim=1))  # (1, D, H, W)
            rms = mag[vol[:, 0].abs() > 1e-3].pow(2).mean().sqrt().clamp_min(1e-6)
        else:
            rms = torch.sqrt(disp.pow(2).sum(dim=1)).pow(2).mean().sqrt().clamp_min(1e-6)
        disp_vox = disp * (level / rms)
        grid = base_grid.clone()
        grid[..., 0] = grid[..., 0] + 2.0 * disp_vox[0, 0] / max(W - 1, 1)
        grid[..., 1] = grid[..., 1] + 2.0 * disp_vox[0, 1] / max(H - 1, 1)
        grid[..., 2] = grid[..., 2] + 2.0 * disp_vox[0, 2] / max(D - 1, 1)
        return F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)

    elif warp_type == "local_focal":
        # Strictly localized focal misregistration confined to a 3D Gaussian sub-region (radius ~14 vox)
        # Zero displacement outside the focal region; peak local displacement = 1.5 * level voxels
        fg_idx = torch.nonzero(vol[0, 0].abs() > 1e-3, as_tuple=False)
        if fg_idx.shape[0] > 0:
            center_vox = fg_idx[int(torch.randint(0, fg_idx.shape[0], (1,), generator=gen, device=device).item())].float()
        else:
            center_vox = torch.tensor([D / 2.0, H / 2.0, W / 2.0], device=device)
        zz = torch.arange(D, device=device, dtype=torch.float32)
        yy = torch.arange(H, device=device, dtype=torch.float32)
        xx = torch.arange(W, device=device, dtype=torch.float32)
        gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
        dist2 = (gz - center_vox[0]).pow(2) + (gy - center_vox[1]).pow(2) + (gx - center_vox[2]).pow(2)
        sigma_r = 14.0
        env = torch.exp(-0.5 * dist2 / (sigma_r ** 2))  # [0, 1], localized
        direction = torch.randn(3, generator=gen, device=device)
        direction = direction / direction.norm().clamp_min(1e-6)
        peak_vox = 1.5 * level
        dx_v = env * float(direction[0]) * peak_vox
        dy_v = env * float(direction[1]) * peak_vox
        dz_v = env * float(direction[2]) * peak_vox
        grid = base_grid.clone()
        grid[..., 0] = grid[..., 0] + 2.0 * dx_v / max(W - 1, 1)
        grid[..., 1] = grid[..., 1] + 2.0 * dy_v / max(H - 1, 1)
        grid[..., 2] = grid[..., 2] + 2.0 * dz_v / max(D - 1, 1)
        return F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)

    else:
        raise ValueError(f"Unknown warp_type: {warp_type}")


# ---------------------------------------------------------------------------
# LOHO Label-Free Reliability Head (same protocol as E4)
# ---------------------------------------------------------------------------

def train_loho_reliability_head(
    train_vols: List[np.ndarray],
    device: torch.device,
    seed: int = 42,
    epochs: int = 25,
) -> SourceReliabilityEstimator:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rel_net = SourceReliabilityEstimator(feature_dim=1, meta_dim=4, hidden_dim=32).to(device)
    opt = torch.optim.AdamW(rel_net.parameters(), lr=3e-3, weight_decay=1e-4)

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
            target_q = float(0.12 + 0.80 * np.exp(-0.85 * sig))
            xs_list.append(st[0].cpu())
            ys_list.append(target_q)

    X_st = torch.stack(xs_list, dim=0).to(device)
    Y_q = torch.tensor(ys_list, dtype=torch.float32, device=device).unsqueeze(-1)
    inp = torch.cat([X_st, torch.zeros((X_st.shape[0], 5), device=device)], dim=-1)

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


# ---------------------------------------------------------------------------
# Bootstrap & Discrimination Statistics
# ---------------------------------------------------------------------------

def paired_bootstrap_auroc(
    noise_scores: np.ndarray,
    misreg_scores: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute AUROC & AUPRC for distinguishing Noise (higher A, y=0) vs Misreg (lower A, y=1).

    Resamples subjects with replacement (patient-level bootstrap) to prevent pseudoreplication.
    noise_scores, misreg_scores: shape (N_subjects,) or (N_subjects, K_conditions).
    """
    ns = np.asarray(noise_scores, dtype=np.float64)
    ms = np.asarray(misreg_scores, dtype=np.float64)
    if ns.ndim == 1:
        ns = ns[:, None]
    if ms.ndim == 1:
        ms = ms[:, None]
    assert ns.shape[0] == ms.shape[0]
    n_subj = ns.shape[0]

    y_true = np.concatenate([np.zeros(ns.size, dtype=np.int32), np.ones(ms.size, dtype=np.int32)])
    # Lower alignment score => more likely Misregistration (y=1), so score = -A
    y_score = np.concatenate([-ns.reshape(-1), -ms.reshape(-1)])
    auroc = float(roc_auc_score(y_true, y_score))
    auprc = float(average_precision_score(y_true, y_score))

    rng = np.random.default_rng(seed)
    boot_aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_subj, size=n_subj)
        ys = np.concatenate([-ns[idx].reshape(-1), -ms[idx].reshape(-1)])
        boot_aucs[b] = roc_auc_score(y_true, ys)

    # Patient-level paired margin: mean_noise_i - mean_misreg_i (>0 means clean separation)
    margins = ns.mean(axis=1) - ms.mean(axis=1)
    d_cohen = float(margins.mean() / (margins.std(ddof=1) + 1e-12))
    w_res = stats.wilcoxon(margins, alternative="greater")

    return {
        "auroc": round(auroc, 4),
        "auroc_ci_low": round(float(np.percentile(boot_aucs, 2.5)), 4),
        "auroc_ci_high": round(float(np.percentile(boot_aucs, 97.5)), 4),
        "auprc": round(auprc, 4),
        "mean_noise": round(float(ns.mean()), 4),
        "mean_misreg": round(float(ms.mean()), 4),
        "margin": round(float(margins.mean()), 4),
        "cohen_d": round(d_cohen, 3),
        "wilcoxon_p": float(w_res.pvalue),
    }


def paired_auroc_diff_ci(
    ns_a: np.ndarray,
    ms_a: np.ndarray,
    ns_b: np.ndarray,
    ms_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Patient-level paired bootstrap test comparing AUROC(metric A) - AUROC(metric B)."""
    ns_a, ms_a = np.asarray(ns_a, dtype=np.float64), np.asarray(ms_a, dtype=np.float64)
    ns_b, ms_b = np.asarray(ns_b, dtype=np.float64), np.asarray(ms_b, dtype=np.float64)
    if ns_a.ndim == 1:
        ns_a, ms_a = ns_a[:, None], ms_a[:, None]
        ns_b, ms_b = ns_b[:, None], ms_b[:, None]
    n_subj = ns_a.shape[0]
    y_true = np.concatenate([np.zeros(ns_a.size, dtype=np.int32), np.ones(ms_a.size, dtype=np.int32)])
    auc_a = float(roc_auc_score(y_true, np.concatenate([-ns_a.reshape(-1), -ms_a.reshape(-1)])))
    auc_b = float(roc_auc_score(y_true, np.concatenate([-ns_b.reshape(-1), -ms_b.reshape(-1)])))
    diff = auc_a - auc_b

    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n_subj, size=n_subj)
        aa = roc_auc_score(y_true, np.concatenate([-ns_a[idx].reshape(-1), -ms_a[idx].reshape(-1)]))
        ab = roc_auc_score(y_true, np.concatenate([-ns_b[idx].reshape(-1), -ms_b[idx].reshape(-1)]))
        diffs[b] = aa - ab
    p_boot = float((np.sum(diffs <= 0.0) + 1.0) / (n_boot + 1.0))
    return {
        "auc_a": round(auc_a, 4),
        "auc_b": round(auc_b, 4),
        "delta_auc": round(diff, 4),
        "ci_low": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_high": round(float(np.percentile(diffs, 97.5)), 4),
        "p_boot_one_sided": p_boot,
    }


# ---------------------------------------------------------------------------
# Cohort Runners
# ---------------------------------------------------------------------------

def run_ixi_validation(
    ixi_root: pathlib.Path,
    shape: Tuple[int, int, int],
    device: torch.device,
    workers: int,
    seed: int,
) -> Dict[str, Any]:
    t0 = time.time()
    complete = parse_ixi_subjects(ixi_root / "raw")
    counts = {h: len(v) for h, v in complete.items()}
    total_n = sum(counts.values())
    print(f"[IXI] Loading {total_n} complete 3-mod subjects {counts} (with physical affine resampling)...", flush=True)

    items = [(h, sid, paths) for h in ("Guys", "HH", "IOP") for sid, paths in complete[h].items()]
    loaded: Dict[str, List[Tuple[str, Dict[str, np.ndarray]]]] = {"Guys": [], "HH": [], "IOP": []}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, (hosp, sid, vols) in enumerate(ex.map(lambda it: load_ixi_subject(it, shape), items), start=1):
            loaded[hosp].append((sid, vols))
            if idx % 100 == 0 or idx == total_n:
                print(f"  [IXI LOAD] {idx}/{total_n} ({time.time() - t0:.1f}s)", flush=True)

    base_grid = make_base_grid(shape, device)
    noise_types = ["gaussian", "rician", "laplace", "speckle", "colored_lf"]
    noise_sigmas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    warp_types = ["rigid_shift", "rigid_rot_trans", "local_elastic", "local_focal"]
    warp_levels = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
    metrics = ["lpf", "raw", "ncc", "nmi"]

    # Collect per-subject scores for exact patient-level AUROC / Bootstrap
    real_clinical: Dict[str, Dict[str, Dict[str, List[float]]]] = {
        h: {reg: {m: [] for m in metrics} for reg in ("t2_pd_native", "t1_t2_phys_aff", "t1_t2_real_unreg")}
        for h in ("Guys", "HH", "IOP")
    }
    noise_curves: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    warp_curves: Dict[str, Dict[str, Dict[str, List[float]]]] = {}

    # Per-subject score tables at clinically relevant stress operating levels for AUROC proof:
    # Noise operating levels: sigma in [1.0, 1.5, 2.0] (and individual sigma=1.5)
    # Misreg operating levels: level in [4.0, 6.0, 8.0] (and real_unreg)
    subj_noise_all: Dict[str, Dict[str, List[List[float]]]] = {
        nt: {m: [] for m in metrics} for nt in noise_types
    }
    subj_warp_all: Dict[str, Dict[str, List[List[float]]]] = {
        wt: {m: [] for m in metrics} for wt in warp_types
    }
    subj_real_unreg: Dict[str, List[float]] = {m: [] for m in metrics}
    subj_real_aff: Dict[str, List[float]] = {m: [] for m in metrics}
    subj_clean_native: Dict[str, List[float]] = {m: [] for m in metrics}
    subj_hosp_labels: List[str] = []

    # 3-class LOHO 2D (gamma_m, A_LPF) features per hospital:
    # class 0 = Clean, class 1 = Multi-dist Noisy (sigma=1.5), class 2 = Multi-regime Misreg (level=4/real)
    loho_2d_features: Dict[str, Dict[str, Any]] = {}

    for held_out in ("Guys", "HH", "IOP"):
        print(f"  [IXI EVAL] Held-out hospital: {held_out} (N={len(loaded[held_out])})...", flush=True)
        train_hosps = [h for h in ("Guys", "HH", "IOP") if h != held_out]
        train_t2 = [v["t2"] for h in train_hosps for _, v in loaded[h][:60]]
        rel_net = train_loho_reliability_head(train_t2, device=device, seed=seed)

        # Accumulators for curves: noise_acc[nt][s_idx][m] -> list over subjects
        n_acc = {nt: [{m: [] for m in metrics + ["rel"]} for _ in noise_sigmas] for nt in noise_types}
        w_acc = {wt: [{m: [] for m in metrics + ["rel"]} for _ in warp_levels] for wt in warp_types}

        X_lpf_h, X_raw_h, y_3cls_h = [], [], []

        for s_i, (sid, vols) in enumerate(loaded[held_out]):
            subj_hosp_labels.append(held_out)
            t2 = torch.from_numpy(vols["t2"][None, None, ...]).to(device)
            t2_mag = torch.from_numpy(vols["t2_mag"][None, None, ...]).to(device)
            pd = torch.from_numpy(vols["pd"][None, None, ...]).to(device)
            t1_aff = torch.from_numpy(vols["t1_aff"][None, None, ...]).to(device)
            t1_unreg = torch.from_numpy(vols["t1_unreg"][None, None, ...]).to(device)

            with torch.no_grad():
                # 1. Real clinical geometry comparisons (ZERO synthetic warping!)
                sc_native = compute_all_metrics(pd, t2)
                sc_aff = compute_all_metrics(t1_aff, t2)
                sc_unreg = compute_all_metrics(t1_unreg, t2)
                for m in metrics:
                    real_clinical[held_out]["t2_pd_native"][m].append(sc_native[m])
                    real_clinical[held_out]["t1_t2_phys_aff"][m].append(sc_aff[m])
                    real_clinical[held_out]["t1_t2_real_unreg"][m].append(sc_unreg[m])
                    subj_clean_native[m].append(sc_native[m])
                    subj_real_aff[m].append(sc_aff[m])
                    subj_real_unreg[m].append(sc_unreg[m])

                st_clean = SourceReliabilityEstimator.compute_signal_stats(t2)
                rel_clean = float(torch.sigmoid(rel_net.net(torch.cat([st_clean, torch.zeros((1, 5), device=device)], dim=-1))).item())
                X_lpf_h.append([rel_clean, sc_native["lpf"]])
                X_raw_h.append([rel_clean, sc_native["raw"]])
                y_3cls_h.append(0)  # Clean

                # Real unreg sample for 3-class LOHO
                st_t1u = SourceReliabilityEstimator.compute_signal_stats(t1_unreg)
                rel_t1u = float(torch.sigmoid(rel_net.net(torch.cat([st_t1u, torch.zeros((1, 5), device=device)], dim=-1))).item())
                X_lpf_h.append([rel_t1u, sc_unreg["lpf"]])
                X_raw_h.append([rel_t1u, sc_unreg["raw"]])
                y_3cls_h.append(2)  # Misregistered (Real Clinical)

                # 2. 5 Noise distributions on T2 (compared against natively co-registered PD)
                for nt_idx, nt in enumerate(noise_types):
                    per_subj_op = {m: [] for m in metrics}
                    for sig_i, sig in enumerate(noise_sigmas):
                        if sig == 0.0:
                            sc = sc_native
                            rel_v = rel_clean
                        else:
                            g = torch.Generator(device=device)
                            g.manual_seed(seed * 10000 + s_i * 100 + nt_idx * 10 + sig_i)
                            t2_n = apply_noise(t2, t2_mag, nt, sig, g)
                            sc = compute_all_metrics(pd, t2_n)
                            st_n = SourceReliabilityEstimator.compute_signal_stats(t2_n)
                            rel_v = float(torch.sigmoid(rel_net.net(torch.cat([st_n, torch.zeros((1, 5), device=device)], dim=-1))).item())
                        for m in metrics:
                            n_acc[nt][sig_i][m].append(sc[m])
                            if sig in (1.0, 1.5, 2.0):
                                per_subj_op[m].append(sc[m])
                        n_acc[nt][sig_i]["rel"].append(rel_v)
                        if nt != "colored_lf" and sig == 1.5:
                            X_lpf_h.append([rel_v, sc["lpf"]])
                            X_raw_h.append([rel_v, sc["raw"]])
                            y_3cls_h.append(1)  # Noisy-Aligned
                    for m in metrics:
                        subj_noise_all[nt][m].append(per_subj_op[m])

                # 3. 4 Geometric misregistration regimes on T2 (compared against PD, zero wrap-around)
                for wt_idx, wt in enumerate(warp_types):
                    per_subj_op = {m: [] for m in metrics}
                    for lv_i, lv in enumerate(warp_levels):
                        if lv == 0.0:
                            sc = sc_native
                            rel_v = rel_clean
                        else:
                            g = torch.Generator(device=device)
                            g.manual_seed(seed * 20000 + s_i * 100 + wt_idx * 10 + lv_i)
                            t2_w = apply_geometric_warp(t2, base_grid, wt, lv, g)
                            sc = compute_all_metrics(pd, t2_w)
                            st_w = SourceReliabilityEstimator.compute_signal_stats(t2_w)
                            rel_v = float(torch.sigmoid(rel_net.net(torch.cat([st_w, torch.zeros((1, 5), device=device)], dim=-1))).item())
                        for m in metrics:
                            w_acc[wt][lv_i][m].append(sc[m])
                            if lv in (4.0, 6.0, 8.0):
                                per_subj_op[m].append(sc[m])
                        w_acc[wt][lv_i]["rel"].append(rel_v)
                        if lv == 4.0:
                            X_lpf_h.append([rel_v, sc["lpf"]])
                            X_raw_h.append([rel_v, sc["raw"]])
                            y_3cls_h.append(2)  # Misregistered
                    for m in metrics:
                        subj_warp_all[wt][m].append(per_subj_op[m])

        # Summarize curves for this hospital
        noise_curves[held_out] = {}
        for nt in noise_types:
            noise_curves[held_out][nt] = {
                f"{m}_mean": [round(float(np.mean(n_acc[nt][i][m])), 4) for i in range(len(noise_sigmas))]
                for m in metrics + ["rel"]
            }
            noise_curves[held_out][nt].update({
                f"{m}_std": [round(float(np.std(n_acc[nt][i][m])), 4) for i in range(len(noise_sigmas))]
                for m in metrics + ["rel"]
            })

        warp_curves[held_out] = {}
        for wt in warp_types:
            warp_curves[held_out][wt] = {
                f"{m}_mean": [round(float(np.mean(w_acc[wt][i][m])), 4) for i in range(len(warp_levels))]
                for m in metrics + ["rel"]
            }
            warp_curves[held_out][wt].update({
                f"{m}_std": [round(float(np.std(w_acc[wt][i][m])), 4) for i in range(len(warp_levels))]
                for m in metrics + ["rel"]
            })

        loho_2d_features[held_out] = {
            "X_lpf": np.asarray(X_lpf_h, dtype=np.float64),
            "X_raw": np.asarray(X_raw_h, dtype=np.float64),
            "y": np.asarray(y_3cls_h, dtype=np.int32),
        }

    # Strict 3-fold LOHO 3-class regime separability (train linear probe on 2 hospitals, test on 3rd!)
    loho_3class_results: Dict[str, Any] = {}
    for held_out in ("Guys", "HH", "IOP"):
        tr_hosps = [h for h in ("Guys", "HH", "IOP") if h != held_out]
        y_tr = np.concatenate([loho_2d_features[h]["y"] for h in tr_hosps])
        y_te = loho_2d_features[held_out]["y"]
        res_h = {}
        for feat_key in ("X_lpf", "X_raw"):
            X_tr = np.concatenate([loho_2d_features[h][feat_key] for h in tr_hosps], axis=0)
            X_te = loho_2d_features[held_out][feat_key]
            clf = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_te)
            preds = clf.predict(X_te)
            macro_auc = float(roc_auc_score(y_te, probs, multi_class="ovr", average="macro"))
            # Specifically Noise (1) vs Misreg (2) accuracy / AUROC
            mask12 = (y_te == 1) | (y_te == 2)
            p_mis = probs[mask12, 2] / np.clip(probs[mask12, 1] + probs[mask12, 2], 1e-8, None)
            auc_1v2 = float(roc_auc_score((y_te[mask12] == 2).astype(int), p_mis))
            acc = float((preds == y_te).mean())
            res_h[feat_key] = {
                "macro_auroc_3cls": round(macro_auc, 4),
                "noise_vs_misreg_auroc_2d": round(auc_1v2, 4),
                "accuracy_3cls": round(acc, 4),
            }
        loho_3class_results[held_out] = res_h

    # Aggregate real clinical stats
    real_clinical_summary: Dict[str, Any] = {}
    for reg in ("t2_pd_native", "t1_t2_phys_aff", "t1_t2_real_unreg"):
        real_clinical_summary[reg] = {}
        for m in metrics:
            vals = np.concatenate([real_clinical[h][reg][m] for h in ("Guys", "HH", "IOP")])
            real_clinical_summary[reg][m] = {
                "mean": round(float(vals.mean()), 4),
                "std": round(float(vals.std()), 4),
                "median": round(float(np.median(vals)), 4),
            }
        real_clinical_summary[reg]["by_hospital"] = {
            h: {m: round(float(np.mean(real_clinical[h][reg][m])), 4) for m in metrics}
            for h in ("Guys", "HH", "IOP")
        }

    # Complete Noise x Misregistration pairwise AUROC matrix (4 sensor noises x 5 misreg regimes)
    # Sensor noises: gaussian, rician, laplace, speckle (plus colored_lf separately as boundary stress)
    # Misreg regimes: real_unreg, rigid_shift, rigid_rot_trans, local_elastic, local_focal
    sensor_noises = ["gaussian", "rician", "laplace", "speckle"]
    misreg_regimes = ["real_unreg", "rigid_shift", "rigid_rot_trans", "local_elastic", "local_focal"]

    pairwise_auroc: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in metrics}
    for m in metrics:
        for nt in sensor_noises + ["colored_lf"]:
            pairwise_auroc[m][nt] = {}
            ns_arr = np.asarray(subj_noise_all[nt][m], dtype=np.float64)  # (N, 3) for sigma in [1.0, 1.5, 2.0]
            for mr in misreg_regimes:
                if mr == "real_unreg":
                    ms_arr = np.asarray(subj_real_unreg[m], dtype=np.float64)[:, None]  # (N, 1)
                else:
                    ms_arr = np.asarray(subj_warp_all[mr][m], dtype=np.float64)  # (N, 3) for level in [4, 6, 8]
                pairwise_auroc[m][nt][mr] = paired_bootstrap_auroc(ns_arr, ms_arr, n_boot=2000, seed=seed)

    # Pooled Overall Noise (all 4 physical sensor noises) vs Pooled All Misregistration (real + 4 warps)
    pooled_overall: Dict[str, Any] = {}
    pooled_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for m in metrics:
        ns_pool = np.concatenate([np.asarray(subj_noise_all[nt][m], dtype=np.float64) for nt in sensor_noises], axis=1)
        ms_pool = np.concatenate(
            [np.asarray(subj_real_unreg[m], dtype=np.float64)[:, None]]
            + [np.asarray(subj_warp_all[wt][m], dtype=np.float64) for wt in warp_types],
            axis=1,
        )
        pooled_arrays[m] = (ns_pool, ms_pool)
        pooled_overall[m] = paired_bootstrap_auroc(ns_pool, ms_pool, n_boot=2000, seed=seed)

    # Paired bootstrap AUROC comparison: LPF vs Raw, NCC, NMI
    pooled_comparisons = {
        f"lpf_vs_{other}": paired_auroc_diff_ci(
            pooled_arrays["lpf"][0], pooled_arrays["lpf"][1],
            pooled_arrays[other][0], pooled_arrays[other][1],
            n_boot=2000, seed=seed,
        )
        for other in ("raw", "ncc", "nmi")
    }

    # Also compute pooled Noise vs Realistic-Only Misreg (Real Clinical + Local Elastic + Local Focal + 3D RotTrans; NO rigid_shift!)
    pooled_realistic: Dict[str, Any] = {}
    for m in metrics:
        ns_pool = np.concatenate([np.asarray(subj_noise_all[nt][m], dtype=np.float64) for nt in sensor_noises], axis=1)
        ms_real = np.concatenate(
            [
                np.asarray(subj_real_unreg[m], dtype=np.float64)[:, None],
                np.asarray(subj_warp_all["rigid_rot_trans"][m], dtype=np.float64),
                np.asarray(subj_warp_all["local_elastic"][m], dtype=np.float64),
                np.asarray(subj_warp_all["local_focal"][m], dtype=np.float64),
            ],
            axis=1,
        )
        pooled_realistic[m] = paired_bootstrap_auroc(ns_pool, ms_real, n_boot=2000, seed=seed)

    print(
        f"[IXI DONE] ({time.time() - t0:.1f}s) | Pooled Overall AUROC: "
        f"LPF={pooled_overall['lpf']['auroc']:.4f} [{pooled_overall['lpf']['auroc_ci_low']:.4f}, {pooled_overall['lpf']['auroc_ci_high']:.4f}] vs "
        f"Raw={pooled_overall['raw']['auroc']:.4f} vs NCC={pooled_overall['ncc']['auroc']:.4f} vs NMI={pooled_overall['nmi']['auroc']:.4f}",
        flush=True,
    )

    return {
        "dataset": "IXI (3 Hospitals: Guys, HH, IOP)",
        "total_subjects": total_n,
        "hospital_counts": counts,
        "noise_sigmas": noise_sigmas,
        "warp_levels": warp_levels,
        "real_clinical_summary": real_clinical_summary,
        "noise_curves": noise_curves,
        "warp_curves": warp_curves,
        "pairwise_auroc": pairwise_auroc,
        "pooled_overall_auroc": pooled_overall,
        "pooled_realistic_only_auroc": pooled_realistic,
        "pooled_comparisons": pooled_comparisons,
        "loho_3class_2d": loho_3class_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def run_isles_validation(
    isles_root: pathlib.Path,
    shape: Tuple[int, int, int],
    device: torch.device,
    workers: int,
    seed: int,
) -> Dict[str, Any]:
    t0 = time.time()
    items = parse_isles_subjects(isles_root / "raw")
    total_n = len(items)
    print(f"[ISLES] Loading {total_n} acute stroke subjects (DWI/ADC/FLAIR raw + affine)...", flush=True)
    loaded: List[Tuple[str, Dict[str, np.ndarray]]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, res in enumerate(ex.map(lambda it: load_isles_subject(it, shape), items), start=1):
            loaded.append(res)
            if idx % 50 == 0 or idx == total_n:
                print(f"  [ISLES LOAD] {idx}/{total_n} ({time.time() - t0:.1f}s)", flush=True)

    base_grid = make_base_grid(shape, device)
    noise_types = ["gaussian", "rician", "laplace", "speckle", "colored_lf"]
    noise_sigmas = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
    warp_types = ["rigid_shift", "rigid_rot_trans", "local_elastic", "local_focal"]
    warp_levels = [0.0, 1.0, 2.0, 4.0, 6.0, 8.0]
    metrics = ["lpf", "raw", "ncc", "nmi"]

    real_clin = {reg: {m: [] for m in metrics} for reg in ("dwi_adc_native", "dwi_flair_phys_aff", "dwi_flair_real_unreg")}
    n_acc = {nt: [{m: [] for m in metrics} for _ in noise_sigmas] for nt in noise_types}
    w_acc = {wt: [{m: [] for m in metrics} for _ in warp_levels] for wt in warp_types}
    subj_noise_all = {nt: {m: [] for m in metrics} for nt in noise_types}
    subj_warp_all = {wt: {m: [] for m in metrics} for wt in warp_types}

    for s_i, (sid, vols) in enumerate(loaded):
        dwi = torch.from_numpy(vols["dwi"][None, None, ...]).to(device)
        dwi_mag = torch.from_numpy(vols["dwi_mag"][None, None, ...]).to(device)
        adc = torch.from_numpy(vols["adc"][None, None, ...]).to(device)
        fl_aff = torch.from_numpy(vols["flair_aff"][None, None, ...]).to(device)
        fl_unreg = torch.from_numpy(vols["flair_unreg"][None, None, ...]).to(device)

        with torch.no_grad():
            sc_nat = compute_all_metrics(adc, dwi)
            sc_aff = compute_all_metrics(dwi, fl_aff)
            sc_unr = compute_all_metrics(dwi, fl_unreg)
            for m in metrics:
                real_clin["dwi_adc_native"][m].append(sc_nat[m])
                real_clin["dwi_flair_phys_aff"][m].append(sc_aff[m])
                real_clin["dwi_flair_real_unreg"][m].append(sc_unr[m])

            for nt_idx, nt in enumerate(noise_types):
                per_op = {m: [] for m in metrics}
                for sig_i, sig in enumerate(noise_sigmas):
                    if sig == 0.0:
                        sc = sc_nat
                    else:
                        g = torch.Generator(device=device)
                        g.manual_seed(seed * 30000 + s_i * 100 + nt_idx * 10 + sig_i)
                        dwi_n = apply_noise(dwi, dwi_mag, nt, sig, g)
                        sc = compute_all_metrics(adc, dwi_n)
                    for m in metrics:
                        n_acc[nt][sig_i][m].append(sc[m])
                        if sig in (1.0, 1.5, 2.0):
                            per_op[m].append(sc[m])
                for m in metrics:
                    subj_noise_all[nt][m].append(per_op[m])

            for wt_idx, wt in enumerate(warp_types):
                per_op = {m: [] for m in metrics}
                for lv_i, lv in enumerate(warp_levels):
                    if lv == 0.0:
                        sc = sc_nat
                    else:
                        g = torch.Generator(device=device)
                        g.manual_seed(seed * 40000 + s_i * 100 + wt_idx * 10 + lv_i)
                        dwi_w = apply_geometric_warp(dwi, base_grid, wt, lv, g)
                        sc = compute_all_metrics(adc, dwi_w)
                    for m in metrics:
                        w_acc[wt][lv_i][m].append(sc[m])
                        if lv in (4.0, 6.0, 8.0):
                            per_op[m].append(sc[m])
                for m in metrics:
                    subj_warp_all[wt][m].append(per_op[m])

    real_summary = {
        reg: {
            m: {
                "mean": round(float(np.mean(real_clin[reg][m])), 4),
                "std": round(float(np.std(real_clin[reg][m])), 4),
                "median": round(float(np.median(real_clin[reg][m])), 4),
            }
            for m in metrics
        }
        for reg in real_clin
    }
    noise_curves = {
        nt: {
            f"{m}_mean": [round(float(np.mean(n_acc[nt][i][m])), 4) for i in range(len(noise_sigmas))]
            for m in metrics
        }
        for nt in noise_types
    }
    warp_curves = {
        wt: {
            f"{m}_mean": [round(float(np.mean(w_acc[wt][i][m])), 4) for i in range(len(warp_levels))]
            for m in metrics
        }
        for wt in warp_types
    }

    sensor_noises = ["gaussian", "rician", "laplace", "speckle"]
    misreg_regimes = ["real_unreg", "rigid_shift", "rigid_rot_trans", "local_elastic", "local_focal"]
    pairwise_auroc: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in metrics}
    for m in metrics:
        for nt in sensor_noises + ["colored_lf"]:
            pairwise_auroc[m][nt] = {}
            ns_arr = np.asarray(subj_noise_all[nt][m], dtype=np.float64)
            for mr in misreg_regimes:
                if mr == "real_unreg":
                    ms_arr = np.asarray(real_clin["dwi_flair_real_unreg"][m], dtype=np.float64)[:, None]
                else:
                    ms_arr = np.asarray(subj_warp_all[mr][m], dtype=np.float64)
                pairwise_auroc[m][nt][mr] = paired_bootstrap_auroc(ns_arr, ms_arr, n_boot=2000, seed=seed)

    pooled_overall: Dict[str, Any] = {}
    pooled_arrays: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for m in metrics:
        ns_pool = np.concatenate([np.asarray(subj_noise_all[nt][m], dtype=np.float64) for nt in sensor_noises], axis=1)
        ms_pool = np.concatenate(
            [np.asarray(real_clin["dwi_flair_real_unreg"][m], dtype=np.float64)[:, None]]
            + [np.asarray(subj_warp_all[wt][m], dtype=np.float64) for wt in warp_types],
            axis=1,
        )
        pooled_arrays[m] = (ns_pool, ms_pool)
        pooled_overall[m] = paired_bootstrap_auroc(ns_pool, ms_pool, n_boot=2000, seed=seed)

    pooled_comparisons = {
        f"lpf_vs_{other}": paired_auroc_diff_ci(
            pooled_arrays["lpf"][0], pooled_arrays["lpf"][1],
            pooled_arrays[other][0], pooled_arrays[other][1],
            n_boot=2000, seed=seed,
        )
        for other in ("raw", "ncc", "nmi")
    }

    print(
        f"[ISLES DONE] ({time.time() - t0:.1f}s) | Pooled Overall AUROC: "
        f"LPF={pooled_overall['lpf']['auroc']:.4f} [{pooled_overall['lpf']['auroc_ci_low']:.4f}, {pooled_overall['lpf']['auroc_ci_high']:.4f}] vs "
        f"Raw={pooled_overall['raw']['auroc']:.4f} vs NCC={pooled_overall['ncc']['auroc']:.4f} vs NMI={pooled_overall['nmi']['auroc']:.4f}",
        flush=True,
    )
    return {
        "dataset": "ISLES 2022 (Multi-center Acute Stroke)",
        "total_subjects": total_n,
        "noise_sigmas": noise_sigmas,
        "warp_levels": warp_levels,
        "real_clinical_summary": real_summary,
        "noise_curves": noise_curves,
        "warp_curves": warp_curves,
        "pairwise_auroc": pairwise_auroc,
        "pooled_overall_auroc": pooled_overall,
        "pooled_comparisons": pooled_comparisons,
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ixi-root", type=str, default="data/ixi")
    parser.add_argument("--isles-root", type=str, default="data/isles2022")
    parser.add_argument("--shape", type=str, default="64,64,64")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=str, default="experiments/runs/lpf_alignment_validation/metrics.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shape = tuple(int(v) for v in args.shape.split(","))
    print(f"[START] Comprehensive A_ij^LPF Validation | device={device} | shape={shape} | workers={args.workers}", flush=True)

    ixi_root = pathlib.Path(args.ixi_root)
    if not ixi_root.is_absolute():
        ixi_root = PROJECT_ROOT / ixi_root
    isles_root = pathlib.Path(args.isles_root)
    if not isles_root.is_absolute():
        isles_root = PROJECT_ROOT / isles_root

    ixi_res = run_ixi_validation(ixi_root, shape, device, args.workers, args.seed)
    isles_res = run_isles_validation(isles_root, shape, device, args.workers, args.seed)

    out_path = pathlib.Path(args.out_json)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": args.seed,
        "shape": list(shape),
        "device": str(device),
        "total_elapsed_sec": round(time.time() - t0, 1),
        "ixi": ixi_res,
        "isles2022": isles_res,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[ALL DONE] Saved -> {out_path} ({payload['total_elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
