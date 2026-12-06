"""Label-free context, source reliability, and spatial alignment profiler."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SourceReliabilityEstimator(nn.Module):
    """Predicts contextual source reliability gamma_m in [0, 1] without test-time labels.

    Combines modality-agnostic image/token quality statistics (mean, std, gradient energy,
    feature L2 norm, and epistemic uncertainty) with optional acquisition metadata embeddings.
    """

    def __init__(self, feature_dim: int, meta_dim: int = 8, hidden_dim: int = 32) -> None:
        super().__init__()
        self.meta_dim = meta_dim
        self.stat_dim = 5
        self.net = nn.Sequential(
            nn.Linear(self.stat_dim + feature_dim + meta_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def compute_signal_stats(raw_tensor: torch.Tensor) -> torch.Tensor:
        """Extract label-free quality proxies: mean, std, dynamic range, gradient energy, sparsity."""
        batch_size = raw_tensor.shape[0]
        flat = raw_tensor.reshape(batch_size, -1)
        mean = flat.mean(dim=-1, keepdim=True)
        std = flat.std(dim=-1, keepdim=True).clamp_min(1e-6)
        snr_proxy = (mean.abs() / std).clamp(0.0, 20.0) / 20.0
        q95 = torch.quantile(flat, 0.95, dim=-1, keepdim=True)
        q05 = torch.quantile(flat, 0.05, dim=-1, keepdim=True)
        dyn_range = (q95 - q05).clamp(0.0, 20.0) / 20.0

        if raw_tensor.ndim >= 4:
            grad_energy = (raw_tensor[..., 1:] - raw_tensor[..., :-1]).abs().mean(
                dim=tuple(range(1, raw_tensor.ndim))
            ).unsqueeze(-1)
        else:
            grad_energy = torch.zeros((batch_size, 1), device=raw_tensor.device, dtype=raw_tensor.dtype)

        nonzero_frac = (flat.abs() > 1e-4).float().mean(dim=-1, keepdim=True)
        return torch.cat([snr_proxy, std.clamp(0.0, 10.0) / 10.0, dyn_range, grad_energy.clamp(0.0, 10.0) / 10.0, nonzero_frac], dim=-1)

    def forward(
        self,
        raw_tensor: torch.Tensor,
        pooled_feat: torch.Tensor,
        meta_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=pooled_feat.device.type, enabled=False):
            stats = self.compute_signal_stats(raw_tensor.float())
            pooled_f32 = pooled_feat.float()
            if meta_vec is None:
                meta_f32 = torch.zeros(
                    (pooled_f32.shape[0], self.meta_dim),
                    device=pooled_f32.device,
                    dtype=torch.float32,
                )
            else:
                meta_f32 = meta_vec.float()
            inp = torch.cat([stats, pooled_f32, meta_f32], dim=-1)
            return torch.sigmoid(self.net(inp))


class LabelFreeAlignmentEstimator(nn.Module):
    """Estimates pairwise spatial alignment quality A_ij in [0, 1] without ground-truth labels.

    For spatial imaging pairs (is_spatial_i and is_spatial_j), computes a differentiable
    structural gradient correspondence + token spatial cosine similarity score.
    For non-spatial pairs (e.g., imaging vs. clinical tabular/text), returns exact 0.0.
    """

    def __init__(self, use_lpf: bool = True) -> None:
        super().__init__()
        self.use_lpf = bool(use_lpf)

    @staticmethod
    def _spatial_gradient_magnitude(tensor: torch.Tensor, use_lpf: bool = True) -> torch.Tensor:
        """Compute spatial gradient magnitude for 2D (B,C,H,W) or 3D (B,C,D,H,W).

        When use_lpf=True (default), two passes of local average smoothing suppress zero-mean
        high-frequency sensor noise while preserving macroscopic anatomical boundaries.
        """
        gray = tensor.mean(dim=1, keepdim=True)
        if gray.ndim == 5:
            if use_lpf and min(gray.shape[2:]) >= 3:
                gray = F.avg_pool3d(gray, kernel_size=3, stride=1, padding=1)
                gray = F.avg_pool3d(gray, kernel_size=3, stride=1, padding=1)
            gx = F.pad(gray[:, :, :, :, 1:] - gray[:, :, :, :, :-1], (0, 1))
            gy = F.pad(gray[:, :, :, 1:, :] - gray[:, :, :, :-1, :], (0, 0, 0, 1))
            gz = F.pad(gray[:, :, 1:, :, :] - gray[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
            mag = torch.sqrt(gx.pow(2) + gy.pow(2) + gz.pow(2) + 1e-6)
        elif gray.ndim == 4:
            if use_lpf and min(gray.shape[2:]) >= 3:
                gray = F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)
                gray = F.avg_pool2d(gray, kernel_size=3, stride=1, padding=1)
            gx = F.pad(gray[:, :, :, 1:] - gray[:, :, :, :-1], (0, 1))
            gy = F.pad(gray[:, :, 1:, :] - gray[:, :, :-1, :], (0, 0, 0, 1))
            mag = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-6)
        else:
            return gray.abs()
        return mag

    def estimate_pair(
        self,
        raw_i: torch.Tensor,
        raw_j: torch.Tensor,
        tokens_i: torch.Tensor,
        tokens_j: torch.Tensor,
        is_spatial_i: bool,
        is_spatial_j: bool,
    ) -> torch.Tensor:
        batch_size = tokens_i.shape[0]
        device = tokens_i.device
        if not (is_spatial_i and is_spatial_j) or raw_i.ndim != raw_j.ndim:
            return torch.zeros((batch_size, 1), device=device, dtype=torch.float32)

        with torch.amp.autocast(device_type=device.type, enabled=False):
            grad_i = self._spatial_gradient_magnitude(raw_i.float(), use_lpf=self.use_lpf)
            grad_j = self._spatial_gradient_magnitude(raw_j.float(), use_lpf=self.use_lpf)
            if grad_i.shape[2:] != grad_j.shape[2:]:
                mode = "trilinear" if grad_i.ndim == 5 else "bilinear"
                grad_j = F.interpolate(grad_j, size=grad_i.shape[2:], mode=mode, align_corners=False)

            flat_i = grad_i.reshape(batch_size, -1)
            flat_j = grad_j.reshape(batch_size, -1)
            flat_i = flat_i - flat_i.mean(dim=-1, keepdim=True)
            flat_j = flat_j - flat_j.mean(dim=-1, keepdim=True)
            grad_corr = F.cosine_similarity(flat_i, flat_j, dim=-1).unsqueeze(-1)
            grad_score = grad_corr.clamp(0.0, 1.0)

            if tokens_i.shape[1] == tokens_j.shape[1] and tokens_i.shape[1] > 1:
                ti_f = tokens_i.float()
                tj_f = tokens_j.float()
                ti_c = ti_f - ti_f.mean(dim=1, keepdim=True)
                tj_c = tj_f - tj_f.mean(dim=1, keepdim=True)
                tok_corr = F.cosine_similarity(
                    ti_c.reshape(batch_size, -1),
                    tj_c.reshape(batch_size, -1),
                    dim=-1,
                ).unsqueeze(-1)
                tok_score = tok_corr.clamp(0.0, 1.0)
                return 0.7 * grad_score + 0.3 * tok_score
            return grad_score
