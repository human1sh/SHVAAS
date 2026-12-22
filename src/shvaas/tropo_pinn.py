"""Tropospheric Residual PINN with m_iwv cloud-dropout & Laplacian smoothness, plus linear elevation-phase baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from shvaas.physics import StratifiedPriorParams, fit_stratified_tropo_prior


@dataclass
class FeatureStats:
    """Normalization statistics for the 8-D PINN input vector."""

    z_mean: float
    z_std: float
    slope_mean: float
    slope_std: float
    iwv_mean: float
    iwv_std: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "z_mean": float(self.z_mean),
            "z_std": float(self.z_std),
            "slope_mean": float(self.slope_mean),
            "slope_std": float(self.slope_std),
            "iwv_mean": float(self.iwv_mean),
            "iwv_std": float(self.iwv_std),
        }


class TropoResidualPINN(nn.Module):
    """MLP predicting smooth tropospheric phase residual f_theta(x, y, z, slope, m*iwv, m, sin_t, cos_t).

    Pure Linear + SiLU architecture for deterministic ONNX FP32/INT8 export and fast CPU inference.
    """

    def __init__(self, in_dim: int = 8, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        layers = []
        dim = in_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(dim, hidden_dim))
            layers.append(nn.SiLU())
            dim = hidden_dim
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

        # Initialize final layer near zero so initial prediction starts at the physics prior
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def compute_feature_stats(
    dem_m: np.ndarray,
    slope: np.ndarray,
    iwv_stack: Optional[np.ndarray] = None,
    m_iwv: Optional[np.ndarray] = None,
) -> FeatureStats:
    """Compute robust feature normalization stats on finite grid values."""
    z_fin = dem_m[np.isfinite(dem_m)]
    s_fin = slope[np.isfinite(slope)]
    z_mean = float(np.mean(z_fin)) if z_fin.size else 0.0
    z_std = float(np.std(z_fin)) if z_fin.size else 1.0
    s_mean = float(np.mean(s_fin)) if s_fin.size else 0.0
    s_std = float(np.std(s_fin)) if s_fin.size else 1.0

    iwv_mean, iwv_std = 0.0, 1.0
    if iwv_stack is not None:
        if m_iwv is not None:
            avail = np.asarray(m_iwv) > 0.5
            sub = iwv_stack[avail] if np.any(avail) else np.array([], dtype=np.float32)
        else:
            sub = iwv_stack
        sub_fin = sub[np.isfinite(sub)]
        if sub_fin.size > 0:
            iwv_mean = float(np.mean(sub_fin))
            iwv_std = float(np.std(sub_fin))

    return FeatureStats(
        z_mean=z_mean,
        z_std=max(z_std, 1e-3),
        slope_mean=s_mean,
        slope_std=max(s_std, 1e-4),
        iwv_mean=iwv_mean,
        iwv_std=max(iwv_std, 1e-3),
    )


def build_epoch_features(
    dem_m: np.ndarray,
    slope: np.ndarray,
    time_years: float,
    stats: FeatureStats,
    iwv_2d: Optional[np.ndarray] = None,
    m_iwv_t: float = 0.0,
) -> np.ndarray:
    """Build dense (H, W, 8) float32 feature tensor for a single epoch."""
    h, w = dem_m.shape
    yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    grid_x, grid_y = np.meshgrid(xx, yy)

    z_clean = np.where(np.isfinite(dem_m), dem_m, stats.z_mean).astype(np.float32)
    s_clean = np.where(np.isfinite(slope), slope, stats.slope_mean).astype(np.float32)
    z_norm = (z_clean - stats.z_mean) / stats.z_std
    s_norm = (s_clean - stats.slope_mean) / stats.slope_std

    m_val = 1.0 if (iwv_2d is not None and m_iwv_t > 0.5) else 0.0
    if m_val > 0.5:
        iwv_clean = np.where(np.isfinite(iwv_2d), iwv_2d, stats.iwv_mean).astype(np.float32)
        iwv_norm = ((iwv_clean - stats.iwv_mean) / stats.iwv_std) * m_val
    else:
        iwv_norm = np.zeros((h, w), dtype=np.float32)

    m_grid = np.full((h, w), m_val, dtype=np.float32)
    sin_t = np.full((h, w), np.sin(2.0 * np.pi * time_years), dtype=np.float32)
    cos_t = np.full((h, w), np.cos(2.0 * np.pi * time_years), dtype=np.float32)

    feats = np.stack([grid_x, grid_y, z_norm, s_norm, iwv_norm, m_grid, sin_t, cos_t], axis=-1)
    return feats.astype(np.float32)


def fit_mintpy_dem_baseline(
    phase_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    dem_m: np.ndarray,
    train_stable_mask: np.ndarray,
) -> Tuple[StratifiedPriorParams, np.ndarray]:
    """Linear elevation-phase baseline: per-epoch DEM-only tropospheric fit on train stable blocks (not MintPy software)."""
    return fit_stratified_tropo_prior(
        phase_stack=phase_stack,
        valid_mask_stack=valid_mask_stack,
        dem_m=dem_m,
        fit_spatial_mask=train_stable_mask,
        iwv_stack=None,
        m_iwv=None,
    )


def train_tropo_pinn(
    phase_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    dem_m: np.ndarray,
    slope: np.ndarray,
    times_years: np.ndarray,
    train_stable_mask: np.ndarray,
    iwv_stack: Optional[np.ndarray] = None,
    m_iwv: Optional[np.ndarray] = None,
    hidden_dim: int = 64,
    num_layers: int = 3,
    epochs: int = 120,
    lr: float = 2e-3,
    weight_decay: float = 1e-3,
    huber_delta: float = 0.5,
    lambda_smooth: float = 0.05,
    iwv_dropout_prob: float = 0.35,
    batch_size: int = 1024,
    seed: int = 42,
) -> Tuple[TropoResidualPINN, StratifiedPriorParams, FeatureStats, np.ndarray, Dict[str, float]]:
    """Train Tropospheric Residual PINN strictly on stable bedrock training macro-blocks.

    Returns:
        model: Trained TropoResidualPINN (CPU eval mode)
        prior_params: Per-epoch stratified physics prior coefficients
        stats: Feature normalization statistics
        tropo_pred_stack: (T, H, W) float32 total predicted tropospheric phase (prior + PINN residual)
        metrics: Training summary dictionary
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    t_len, height, width = phase_stack.shape
    if m_iwv is None:
        m_iwv_arr = np.zeros(t_len, dtype=np.float32) if iwv_stack is None else np.ones(t_len, dtype=np.float32)
    else:
        m_iwv_arr = np.asarray(m_iwv, dtype=np.float32)

    # 1. Fit physics prior strictly on train_stable_mask
    prior_params, prior_pred = fit_stratified_tropo_prior(
        phase_stack=phase_stack,
        valid_mask_stack=valid_mask_stack,
        dem_m=dem_m,
        fit_spatial_mask=train_stable_mask,
        iwv_stack=iwv_stack,
        m_iwv=m_iwv_arr,
    )
    residual_target = phase_stack.astype(np.float32) - prior_pred

    # 2. Build features and collect training samples strictly from train_stable_mask
    stats = compute_feature_stats(dem_m, slope, iwv_stack, m_iwv_arr)
    X_list = []
    y_list = []
    # Also store finite-difference neighbor perturbations for Laplacian smoothness
    dx = 2.0 / max(width - 1, 1)
    dy = 2.0 / max(height - 1, 1)

    for t in range(t_len):
        iwv_t = iwv_stack[t] if iwv_stack is not None else None
        feats_t = build_epoch_features(dem_m, slope, float(times_years[t]), stats, iwv_t, float(m_iwv_arr[t]))
        mask_t = valid_mask_stack[t] & train_stable_mask & np.isfinite(residual_target[t])
        if not np.any(mask_t):
            continue
        X_list.append(feats_t[mask_t])
        y_list.append(residual_target[t][mask_t])

    if not X_list:
        model = TropoResidualPINN(in_dim=8, hidden_dim=hidden_dim, num_layers=num_layers)
        model.eval()
        return model, prior_params, stats, prior_pred, {"train_loss": float("nan"), "n_samples": 0}

    X_all = torch.from_numpy(np.concatenate(X_list, axis=0))
    y_all = torch.from_numpy(np.concatenate(y_list, axis=0))
    n_samples = X_all.shape[0]

    model = TropoResidualPINN(in_dim=8, hidden_dim=hidden_dim, num_layers=num_layers)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    huber = nn.HuberLoss(delta=huber_delta)

    model.train()
    last_loss = 0.0
    last_lap = 0.0
    step_dx = max(dx * 2.0, 0.04)
    step_dy = max(dy * 2.0, 0.04)
    eff_batch = min(batch_size, max(128, n_samples // 8))

    for _ in range(epochs):
        perm = torch.randperm(n_samples)
        epoch_loss = 0.0
        epoch_lap = 0.0
        n_batches = 0

        for start in range(0, n_samples, eff_batch):
            idx = perm[start : start + batch_size]
            xb = X_all[idx].clone()
            yb = y_all[idx]

            # Stochastic m_iwv cloud dropout during training
            if iwv_dropout_prob > 0.0:
                drop_mask = torch.rand(xb.shape[0]) < iwv_dropout_prob
                xb[drop_mask, 4] = 0.0
                xb[drop_mask, 5] = 0.0

            pred = model(xb)
            data_loss = huber(pred, yb)

            # Spatial Laplacian smoothness penalty via finite differences in (x, y)
            if lambda_smooth > 0.0:
                sub_n = min(xb.shape[0], 256)
                xs = xb[:sub_n]
                p0 = pred[:sub_n]

                xp = xs.clone()
                xp[:, 0] = xp[:, 0] + step_dx
                xm = xs.clone()
                xm[:, 0] = xm[:, 0] - step_dx
                yp = xs.clone()
                yp[:, 1] = yp[:, 1] + step_dy
                ym = xs.clone()
                ym[:, 1] = ym[:, 1] - step_dy

                lap_x = (model(xp) - 2.0 * p0 + model(xm)) / (step_dx * step_dx)
                lap_y = (model(yp) - 2.0 * p0 + model(ym)) / (step_dy * step_dy)
                lap_loss = torch.mean((lap_x + lap_y) ** 2)
                loss = data_loss + (lambda_smooth * 1e-2) * lap_loss
                epoch_lap += float(lap_loss.detach().item())
            else:
                loss = data_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            epoch_loss += float(loss.detach().item())
            n_batches += 1

        scheduler.step()
        last_loss = epoch_loss / max(n_batches, 1)
        last_lap = epoch_lap / max(n_batches, 1)

    # 3. Full-grid inference (prior + PINN residual)
    model.eval()
    tropo_pred = predict_tropo_stack(
        model=model,
        prior_pred=prior_pred,
        dem_m=dem_m,
        slope=slope,
        times_years=times_years,
        stats=stats,
        iwv_stack=iwv_stack,
        m_iwv=m_iwv_arr,
    )
    metrics = {
        "train_loss": float(last_loss),
        "laplacian_penalty": float(last_lap),
        "n_samples": int(n_samples),
    }
    return model, prior_params, stats, tropo_pred, metrics


def train_tropo_pinn_2pass(
    phase_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    dem_m: np.ndarray,
    slope: np.ndarray,
    times_years: np.ndarray,
    train_stable_mask: np.ndarray,
    iwv_stack: Optional[np.ndarray] = None,
    m_iwv: Optional[np.ndarray] = None,
    mad_k: float = 2.5,
    **kwargs,
):
    """2-pass anomaly-masked TropoResidualPINN trainer.

    Pass 1 fits on train_stable_mask and flags candidate deformation pixels
    (|residual| > mad_k * 1.4826 * MAD on the final epoch). Pass 2 refits with
    those suspected pixels excluded from train_stable_mask so real subsidence
    is not absorbed by the tropospheric model.
    """
    _, _, _, pred1, _ = train_tropo_pinn(
        phase_stack, valid_mask_stack, dem_m, slope, times_years, train_stable_mask,
        iwv_stack=iwv_stack, m_iwv=m_iwv, **kwargs,
    )
    res_last = phase_stack[-1] - pred1[-1]
    v_last = valid_mask_stack[-1] & np.isfinite(res_last)
    vals = res_last[v_last]
    if vals.size == 0:
        return train_tropo_pinn(
            phase_stack, valid_mask_stack, dem_m, slope, times_years, train_stable_mask,
            iwv_stack=iwv_stack, m_iwv=m_iwv, **kwargs,
        )
    med = float(np.median(vals))
    mad = max(float(np.median(np.abs(vals - med))) * 1.4826, 1e-4)
    anom = (np.abs(res_last - med) > mad_k * mad) & v_last
    masked_train = train_stable_mask & (~anom)
    if np.count_nonzero(masked_train) < 32:
        masked_train = train_stable_mask
    return train_tropo_pinn(
        phase_stack, valid_mask_stack, dem_m, slope, times_years, masked_train,
        iwv_stack=iwv_stack, m_iwv=m_iwv, **kwargs,
    )


@torch.no_grad()
def predict_tropo_stack(
    model: TropoResidualPINN,
    prior_pred: np.ndarray,
    dem_m: np.ndarray,
    slope: np.ndarray,
    times_years: np.ndarray,
    stats: FeatureStats,
    iwv_stack: Optional[np.ndarray] = None,
    m_iwv: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Predict total tropospheric phase (T, H, W) = stratified prior + PINN residual."""
    t_len, height, width = prior_pred.shape
    if m_iwv is None:
        m_iwv_arr = np.zeros(t_len, dtype=np.float32) if iwv_stack is None else np.ones(t_len, dtype=np.float32)
    else:
        m_iwv_arr = np.asarray(m_iwv, dtype=np.float32)

    out = np.empty((t_len, height, width), dtype=np.float32)
    model.eval()
    for t in range(t_len):
        iwv_t = iwv_stack[t] if iwv_stack is not None else None
        feats_t = build_epoch_features(dem_m, slope, float(times_years[t]), stats, iwv_t, float(m_iwv_arr[t]))
        flat = torch.from_numpy(feats_t.reshape(-1, 8))
        res_t = model(flat).cpu().numpy().reshape(height, width)
        out[t] = prior_pred[t] + res_t.astype(np.float32)
    return out
