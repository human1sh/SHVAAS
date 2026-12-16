"""Vectorized O(N) Joseph-form Kalman Filter, RTS Smoother, and BH/FDR Spatial Changepoint Detector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import label as nd_label
from scipy.special import erfc


@dataclass
class KalmanConfig:
    """Hyperparameters for the 4-state InSAR LOS Kalman smoother and FDR detector."""

    sigma_d_init: float = 0.05
    sigma_v_init: float = 0.05
    sigma_seas_init: float = 0.02
    process_noise_d: float = 1e-4
    process_noise_v: float = 3e-3
    process_noise_seas: float = 5e-4
    obs_noise_base_m: float = 0.004
    obs_noise_coh_scale_m: float = 0.015
    fdr_q: float = 0.05
    min_cluster_pixels: int = 5


@dataclass
class KalmanResult:
    """Outputs of the vectorized Joseph-form Kalman smoother + FDR changepoint scan."""

    displacement_m: np.ndarray       # (T, H, W) smoothed LOS displacement (m)
    velocity_m_yr: np.ndarray        # (T, H, W) smoothed LOS velocity (m/yr)
    final_velocity_m_yr: np.ndarray  # (H, W) smoothed velocity at final epoch (m/yr)
    sigma_d_m: np.ndarray            # (T, H, W) posterior std of displacement (m)
    sigma_v_m_yr: np.ndarray         # (H, W) posterior std of final velocity (m/yr)
    innovations_z: np.ndarray        # (T, H, W) standardized Kalman innovations
    max_abs_z: np.ndarray            # (H, W) max |Z| per pixel across valid post-burnin epochs
    p_values: np.ndarray             # (H, W) two-sided p-values (Bonferroni-adjusted across pixel's epochs)
    fdr_raw_mask: np.ndarray         # (H, W) bool mask passing BH/FDR before spatial clustering
    fdr_alert_mask: np.ndarray       # (H, W) bool mask after spatial connected-component filtering
    psd_failures: int                # Count of non-SPD covariance matrices encountered (target: 0)
    diagnostics: Dict[str, float]


def coherence_to_obs_variance(
    coherence: np.ndarray,
    base_m: float = 0.004,
    coh_scale_m: float = 0.015,
) -> np.ndarray:
    """Map InSAR coherence gamma in [0, 1] to LOS observation variance R_k (m^2)."""
    coh = np.clip(np.asarray(coherence, dtype=np.float64), 0.05, 1.0)
    sigma = base_m + coh_scale_m * ((1.0 - coh) / coh)
    return sigma * sigma


def benjamini_hochberg_fdr(
    p_values: np.ndarray,
    valid_mask: np.ndarray,
    q: float = 0.05,
) -> np.ndarray:
    """Apply Benjamini-Hochberg FDR control at level q over valid hypotheses."""
    out = np.zeros_like(valid_mask, dtype=bool)
    idx = np.flatnonzero(valid_mask & np.isfinite(p_values))
    m = idx.size
    if m == 0:
        return out

    p_flat = p_values.ravel()[idx]
    order = np.argsort(p_flat)
    p_sorted = p_flat[order]
    thresholds = (np.arange(1, m + 1, dtype=np.float64) / float(m)) * float(q)

    passed = np.flatnonzero(p_sorted <= thresholds)
    if passed.size > 0:
        k_max = int(passed[-1])
        reject_idx = idx[order[: k_max + 1]]
        out.ravel()[reject_idx] = True
    return out


def spatial_cluster_filter(alert_mask: np.ndarray, min_cluster_pixels: int = 5) -> np.ndarray:
    """Retain only spatially connected alert clusters with at least min_cluster_pixels."""
    if min_cluster_pixels <= 1 or not np.any(alert_mask):
        return alert_mask.copy()
    structure = np.ones((3, 3), dtype=int)  # 8-connectivity
    labeled, n_comp = nd_label(alert_mask, structure=structure)
    if n_comp == 0:
        return np.zeros_like(alert_mask, dtype=bool)
    counts = np.bincount(labeled.ravel())
    keep_labels = np.flatnonzero(counts >= min_cluster_pixels)
    keep_labels = keep_labels[keep_labels != 0]
    return np.isin(labeled, keep_labels)


def _count_psd_failures(P: np.ndarray, tol: float = -1e-10) -> int:
    """Count matrices in (M, 4, 4) that fail symmetry or positive semi-definiteness."""
    asym = np.max(np.abs(P - np.swapaxes(P, -1, -2)), axis=(-1, -2)) > 1e-7
    eigvals = np.linalg.eigvalsh(0.5 * (P + np.swapaxes(P, -1, -2)))
    non_psd = np.min(eigvals, axis=-1) < tol
    return int(np.count_nonzero(asym | non_psd))


def run_joseph_kalman_smoother(
    los_stack_m: np.ndarray,
    coherence_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    times_years: np.ndarray,
    cfg: KalmanConfig = KalmanConfig(),
    check_psd: bool = True,
) -> KalmanResult:
    """Run vectorized O(N) Joseph-form Kalman filter, RTS smoother, and BH/FDR scanner.

    Args:
        los_stack_m: (T, H, W) tropospherically corrected LOS displacement observations (m).
        coherence_stack: (T, H, W) interferometric coherence in [0, 1].
        valid_mask_stack: (T, H, W) boolean mask of valid observations.
        times_years: (T,) monotonically non-decreasing epoch timestamps in years.
        cfg: KalmanConfig hyperparameters.
        check_psd: Whether to verify SPD invariants on filtered & smoothed covariances.
    """
    t_len, height, width = los_stack_m.shape
    n_pix = height * width
    times = np.asarray(times_years, dtype=np.float64)
    if times.shape[0] != t_len:
        raise ValueError(f"times_years length {times.shape[0]} != T ({t_len})")

    y_obs = los_stack_m.reshape(t_len, n_pix).astype(np.float64)
    coh = coherence_stack.reshape(t_len, n_pix).astype(np.float64)
    valid = (valid_mask_stack.reshape(t_len, n_pix) & np.isfinite(y_obs) & np.isfinite(coh))
    R_all = coherence_to_obs_variance(coh, cfg.obs_noise_base_m, cfg.obs_noise_coh_scale_m)

    # State x = [d, v, a_sin, a_cos]
    x_filt = np.zeros((t_len, n_pix, 4), dtype=np.float64)
    P_filt = np.zeros((t_len, n_pix, 4, 4), dtype=np.float64)
    x_pred_store = np.zeros((t_len, n_pix, 4), dtype=np.float64)
    P_pred_store = np.zeros((t_len, n_pix, 4, 4), dtype=np.float64)
    innov_z = np.full((t_len, n_pix), np.nan, dtype=np.float64)

    I4 = np.eye(4, dtype=np.float64)[None, :, :]  # (1, 4, 4)
    x_curr = np.zeros((n_pix, 4), dtype=np.float64)
    P_curr = np.zeros((n_pix, 4, 4), dtype=np.float64)
    P_curr[:, 0, 0] = cfg.sigma_d_init ** 2
    P_curr[:, 1, 1] = cfg.sigma_v_init ** 2
    P_curr[:, 2, 2] = cfg.sigma_seas_init ** 2
    P_curr[:, 3, 3] = cfg.sigma_seas_init ** 2

    psd_failures = 0

    # --- Forward Joseph-form Kalman Filter ---
    for k in range(t_len):
        if k == 0:
            x_pred = x_curr.copy()
            P_pred = P_curr.copy()
        else:
            dt = max(float(times[k] - times[k - 1]), 1e-4)
            F = np.eye(4, dtype=np.float64)
            F[0, 1] = dt
            Q = np.diag([
                (cfg.process_noise_d ** 2) * dt,
                (cfg.process_noise_v ** 2) * dt,
                (cfg.process_noise_seas ** 2) * dt,
                (cfg.process_noise_seas ** 2) * dt,
            ])
            # Vectorized F @ x and F @ P @ F^T + Q
            x_pred = x_curr @ F.T
            P_pred = np.einsum("ij,mjk,lk->mil", F, P_curr, F) + Q[None, :, :]
            P_pred = 0.5 * (P_pred + np.swapaxes(P_pred, -1, -2))

        x_pred_store[k] = x_pred
        P_pred_store[k] = P_pred

        # Observation vector H_k = [1, 0, sin(2*pi*t_k), cos(2*pi*t_k)]
        H = np.array([1.0, 0.0, np.sin(2.0 * np.pi * times[k]), np.cos(2.0 * np.pi * times[k])], dtype=np.float64)

        # Innovation & variance: S = H P_pred H^T + R
        y_hat = x_pred @ H  # (M,)
        PH = np.einsum("mij,j->mi", P_pred, H)  # (M, 4)
        S = np.einsum("i,mi->m", H, PH) + R_all[k]  # (M,)
        S = np.maximum(S, 1e-12)

        vk = valid[k]
        innov = np.where(vk, y_obs[k] - y_hat, 0.0)
        innov_z[k] = np.where(vk, innov / np.sqrt(S), np.nan)

        # Kalman gain K = (P_pred H^T) / S  (zero for missing observations)
        K = np.where(vk[:, None], PH / S[:, None], 0.0)  # (M, 4)

        # State update
        x_upd = x_pred + K * innov[:, None]

        # Joseph-form covariance update: (I - K H) P_pred (I - K H)^T + K R K^T
        I_KH = I4 - K[:, :, None] * H[None, None, :]  # (M, 4, 4)
        P_upd = np.einsum("mij,mjk,mlk->mil", I_KH, P_pred, I_KH) + (
            (K[:, :, None] * K[:, None, :]) * R_all[k, :, None, None]
        )
        # Keep exact P_pred where observation is missing, and enforce symmetry
        P_upd = np.where(vk[:, None, None], P_upd, P_pred)
        P_upd = 0.5 * (P_upd + np.swapaxes(P_upd, -1, -2))

        if check_psd:
            psd_failures += _count_psd_failures(P_upd)

        x_filt[k] = x_upd
        P_filt[k] = P_upd
        x_curr = x_upd
        P_curr = P_upd

    # --- Backward Rauch-Tung-Striebel (RTS) Smoother ---
    x_smooth = np.empty_like(x_filt)
    P_smooth = np.empty_like(P_filt)
    x_smooth[-1] = x_filt[-1]
    P_smooth[-1] = P_filt[-1]

    for k in range(t_len - 2, -1, -1):
        dt = max(float(times[k + 1] - times[k]), 1e-4)
        F = np.eye(4, dtype=np.float64)
        F[0, 1] = dt

        # Solve P_pred[k+1] @ G^T = F @ P_filt[k]  (using small jitter for numerical stability)
        P_next_pred = P_pred_store[k + 1] + 1e-12 * I4
        PF_T = np.einsum("mij,kj->mik", P_filt[k], F)  # P_filt[k] @ F^T, (M, 4, 4)
        # G = PF_T @ inv(P_next_pred) -> solve(P_next_pred, PF_T^T)^T
        G_T = np.linalg.solve(P_next_pred, np.swapaxes(PF_T, -1, -2))
        G = np.swapaxes(G_T, -1, -2)

        x_smooth[k] = x_filt[k] + np.einsum("mij,mj->mi", G, x_smooth[k + 1] - x_pred_store[k + 1])
        dP = P_smooth[k + 1] - P_pred_store[k + 1]
        P_sm = P_filt[k] + np.einsum("mij,mjk,mlk->mil", G, dP, G)
        P_sm = 0.5 * (P_sm + np.swapaxes(P_sm, -1, -2))
        if check_psd:
            psd_failures += _count_psd_failures(P_sm)
        P_smooth[k] = P_sm

    # --- BH/FDR Acceleration / Changepoint Scanner ---
    # Skip initial burn-in epochs (first 2) where prior uncertainty dominates
    burn_in = min(2, max(t_len - 1, 0))
    z_scan = innov_z[burn_in:]  # (T_scan, M)
    valid_counts = np.sum(np.isfinite(z_scan), axis=0)
    with np.errstate(all="ignore"):
        max_abs_z_flat = np.nanmax(np.abs(z_scan), axis=0)
    has_obs = (valid_counts > 0) & np.isfinite(max_abs_z_flat)
    max_abs_z_flat = np.where(has_obs, max_abs_z_flat, np.nan)

    # Per-pixel two-sided p-value with union-bound correction over that pixel's T_i scanned epochs
    p_single = erfc(np.where(has_obs, max_abs_z_flat, 0.0) / np.sqrt(2.0))
    p_pixel = np.where(has_obs, np.minimum(1.0, p_single * np.maximum(valid_counts, 1)), np.nan)

    p_grid = p_pixel.reshape(height, width)
    valid_grid = has_obs.reshape(height, width)
    fdr_raw = benjamini_hochberg_fdr(p_grid, valid_grid, q=cfg.fdr_q)
    fdr_alert = spatial_cluster_filter(fdr_raw, min_cluster_pixels=cfg.min_cluster_pixels)

    disp_m = x_smooth[:, :, 0].reshape(t_len, height, width).astype(np.float32)
    vel_m_yr = x_smooth[:, :, 1].reshape(t_len, height, width).astype(np.float32)
    final_vel = vel_m_yr[-1]
    sigma_d = np.sqrt(np.maximum(P_smooth[:, :, 0, 0], 0.0)).reshape(t_len, height, width).astype(np.float32)
    sigma_v = np.sqrt(np.maximum(P_smooth[-1, :, 1, 1], 0.0)).reshape(height, width).astype(np.float32)

    diagnostics = {
        "n_pixels": int(n_pix),
        "n_valid_pixels": int(np.count_nonzero(valid_grid)),
        "psd_failures": int(psd_failures),
        "fdr_raw_pixels": int(np.count_nonzero(fdr_raw)),
        "fdr_alert_pixels": int(np.count_nonzero(fdr_alert)),
        "mean_sigma_v_mm_yr": float(np.nanmean(sigma_v[valid_grid]) * 1000.0) if np.any(valid_grid) else float("nan"),
    }

    return KalmanResult(
        displacement_m=disp_m,
        velocity_m_yr=vel_m_yr,
        final_velocity_m_yr=final_vel,
        sigma_d_m=sigma_d,
        sigma_v_m_yr=sigma_v,
        innovations_z=innov_z.reshape(t_len, height, width).astype(np.float32),
        max_abs_z=max_abs_z_flat.reshape(height, width).astype(np.float32),
        p_values=p_grid.astype(np.float32),
        fdr_raw_mask=fdr_raw,
        fdr_alert_mask=fdr_alert,
        psd_failures=psd_failures,
        diagnostics=diagnostics,
    )


@dataclass
class CCDResult:
    """Dual-use Coherence Change Detection (CCD) anomaly outputs (ISR surface disturbance + civilian scars)."""

    max_drop_z: np.ndarray        # (H, W) peak one-sided coherence drop z-score per pixel
    peak_epoch_idx: np.ndarray    # (H, W) int16 epoch index of peak coherence loss (-1 if invalid)
    p_values: np.ndarray          # (H, W) one-sided p-values (union-bound across epochs)
    fdr_raw_mask: np.ndarray      # (H, W) BH/FDR mask before spatial clustering
    fdr_alert_mask: np.ndarray    # (H, W) spatially clustered CCD anomaly mask
    diagnostics: Dict[str, float]


def run_coherence_change_detection(
    coherence_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    fdr_q: float = 0.05,
    min_cluster_pixels: int = 5,
    min_baseline_coh: float = 0.35,
    sigma_floor: float = 0.06,
) -> CCDResult:
    """Detect statistically significant temporal coherence drops via BH/FDR + spatial clustering.

    Dual-use SAR analytics:
      - Defense / ISR: all-weather surface disturbance (tracks, trenching, earthworks, infrastructure tampering)
      - Civilian: landslide scars, flood inundation, rapid construction/demolition
    """
    t_len, h, w = coherence_stack.shape
    coh = np.where(np.isfinite(coherence_stack), coherence_stack, np.nan).astype(np.float64)
    n_obs = np.sum(np.isfinite(coh), axis=0)

    with np.errstate(all="ignore"):
        # Robust median & MAD baseline per pixel (resistant to anomaly self-masking)
        base_med = np.nanmedian(coh, axis=0)
        base_mad = 1.4826 * np.nanmedian(np.abs(coh - base_med[None, :, :]), axis=0)

    eff_std = np.maximum(np.where(np.isfinite(base_mad), base_mad, sigma_floor), sigma_floor)
    eligible = (n_obs >= max(3, t_len // 2)) & np.isfinite(base_med) & (base_med >= min_baseline_coh)

    # One-sided drop z-score: positive when epoch t coherence drops sharply below pixel baseline
    z_drop = (base_med[None, :, :] - coh) / eff_std[None, :, :]
    z_drop = np.where(np.isfinite(z_drop) & eligible[None, :, :], z_drop, -np.inf)

    peak_epoch = np.argmax(z_drop, axis=0).astype(np.int16)
    max_drop_z = np.max(z_drop, axis=0)
    has_val = eligible & np.isfinite(max_drop_z) & (max_drop_z > -1e9)
    max_drop_z = np.where(has_val, max_drop_z, np.nan)
    peak_epoch = np.where(has_val, peak_epoch, -1).astype(np.int16)

    # One-sided Gaussian tail probability with union-bound over n_obs epochs
    p_one = 0.5 * erfc(np.where(has_val, np.maximum(max_drop_z, 0.0), 0.0) / np.sqrt(2.0))
    p_vals = np.where(has_val, np.minimum(1.0, p_one * np.maximum(n_obs, 1)), np.nan)

    fdr_raw = benjamini_hochberg_fdr(p_vals, has_val, q=fdr_q)
    fdr_alert = spatial_cluster_filter(fdr_raw, min_cluster_pixels=min_cluster_pixels)

    diagnostics = {
        "n_eligible_pixels": int(np.count_nonzero(has_val)),
        "ccd_fdr_raw_pixels": int(np.count_nonzero(fdr_raw)),
        "ccd_alert_pixels": int(np.count_nonzero(fdr_alert)),
        "ccd_alert_fraction_pct": float(
            100.0 * np.count_nonzero(fdr_alert) / max(np.count_nonzero(has_val), 1)
        ),
    }
    return CCDResult(
        max_drop_z=max_drop_z.astype(np.float32),
        peak_epoch_idx=peak_epoch,
        p_values=p_vals.astype(np.float32),
        fdr_raw_mask=fdr_raw,
        fdr_alert_mask=fdr_alert,
        diagnostics=diagnostics,
    )

