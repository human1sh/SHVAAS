"""Core InSAR physics: LOS conversion, quality gating, stratified tropospheric prior, and spatial splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


LAMBDA_L_M = 0.2384  # NISAR L-band (~1.2575 GHz) wavelength in meters
LAMBDA_S_M = 0.0937  # NISAR S-band (~3.20 GHz) wavelength in meters


@dataclass(frozen=True)
class StratifiedPriorParams:
    """Per-epoch linear stratified tropospheric prior coefficients."""

    alpha_dem: np.ndarray  # (T,) rad per km of elevation (or rad/m)
    beta_iwv: np.ndarray   # (T,) rad per unit IWV (0 when m_iwv == 0)
    offset: np.ndarray     # (T,) constant phase offset per epoch


def phase_to_los_m(
    unwrapped_phase: np.ndarray,
    wavelength_m: float,
    iono_phase: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert unwrapped interferometric phase (radians) to LOS displacement (meters).

    d_LOS = -(lambda / (4 * pi)) * (phi_unw - phi_iono)
    """
    phi = np.asarray(unwrapped_phase, dtype=np.float64)
    if iono_phase is not None:
        iono = np.asarray(iono_phase, dtype=np.float64)
        iono_safe = np.where(np.isfinite(iono), iono, 0.0)
        phi = phi - iono_safe
    return -(float(wavelength_m) / (4.0 * np.pi)) * phi


def los_m_to_phase(los_m: np.ndarray, wavelength_m: float) -> np.ndarray:
    """Inverse of phase_to_los_m: convert LOS displacement (m) to phase (rad)."""
    return -(4.0 * np.pi / float(wavelength_m)) * np.asarray(los_m, dtype=np.float64)


def quality_mask(
    coherence: np.ndarray,
    connected_components: Optional[np.ndarray] = None,
    coherence_min: float = 0.30,
    min_component: int = 1,
    unwrapped_phase: Optional[np.ndarray] = None,
    dominant_component_only: bool = False,
) -> np.ndarray:
    """Return boolean mask of valid InSAR pixels meeting coherence and connected-component gates.

    When dominant_component_only=True on a 3D (T, H, W) stack, retains only the largest
    connected component per epoch to avoid 2*pi*k unwrapping jumps across disconnected regions.
    """
    coh = np.asarray(coherence)
    mask = np.isfinite(coh) & (coh >= coherence_min) & (coh <= 1.0 + 1e-6)
    if connected_components is not None:
        cc = np.asarray(connected_components)
        mask &= np.isfinite(cc) & (cc >= min_component)
        if dominant_component_only and cc.ndim == 3:
            for t in range(cc.shape[0]):
                vals = cc[t][mask[t]].astype(np.int64)
                if vals.size == 0:
                    continue
                uniq, counts = np.unique(vals, return_counts=True)
                dom = uniq[int(np.argmax(counts))]
                mask[t] &= (cc[t] == dom)
    if unwrapped_phase is not None:
        mask &= np.isfinite(unwrapped_phase)
    return mask


def compute_dem_slope_magnitude(
    dem_m: np.ndarray,
    pixel_size_x_m: float = 100.0,
    pixel_size_y_m: float = 100.0,
) -> np.ndarray:
    """Compute terrain slope magnitude ||grad z_DEM|| (dimensionless m/m)."""
    dem = np.asarray(dem_m, dtype=np.float64)
    dem_filled = np.where(np.isfinite(dem), dem, np.nanmedian(dem))
    dz_dy, dz_dx = np.gradient(dem_filled, pixel_size_y_m, pixel_size_x_m)
    return np.hypot(dz_dx, dz_dy).astype(np.float32)


def build_spatial_macro_blocks(
    height: int,
    width: int,
    grid_rows: int = 4,
    grid_cols: int = 4,
    val_fraction: float = 0.25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Partition an (H, W) grid into non-overlapping spatial macro-blocks for leak-free CV.

    Returns:
        block_ids: (H, W) int32 block index in [0, grid_rows * grid_cols - 1]
        train_block_mask: (H, W) bool mask for training macro-blocks
        val_block_mask: (H, W) bool mask for held-out validation macro-blocks
    """
    r_idx = np.minimum((np.arange(height) * grid_rows) // max(height, 1), grid_rows - 1)
    c_idx = np.minimum((np.arange(width) * grid_cols) // max(width, 1), grid_cols - 1)
    block_ids = (r_idx[:, None] * grid_cols + c_idx[None, :]).astype(np.int32)

    n_blocks = grid_rows * grid_cols
    n_val = max(1, int(round(n_blocks * val_fraction)))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_blocks)
    val_ids = set(perm[:n_val].tolist())

    val_block_mask = np.isin(block_ids, list(val_ids))
    train_block_mask = ~val_block_mask
    return block_ids, train_block_mask, val_block_mask


def build_stable_bedrock_mask(
    coherence_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    deforming_core_mask: Optional[np.ndarray] = None,
    min_mean_coherence: float = 0.45,
    min_valid_fraction: float = 0.60,
    max_phase_std_quantile: float = 0.85,
    phase_stack: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Identify high-coherence, temporally persistent stable bedrock pixels.

    Excludes any known deforming core mask so tropospheric models cannot leak
    target deformation signals during training or stratified prior fitting.
    """
    valid_frac = np.mean(valid_mask_stack, axis=0)
    with np.errstate(invalid="ignore"):
        coh_masked = np.where(valid_mask_stack, coherence_stack, np.nan)
        mean_coh = np.nanmean(coh_masked, axis=0)

    stable = (
        np.isfinite(mean_coh)
        & (mean_coh >= min_mean_coherence)
        & (valid_frac >= min_valid_fraction)
    )
    if deforming_core_mask is not None:
        stable &= ~np.asarray(deforming_core_mask, dtype=bool)

    if phase_stack is not None and np.any(stable):
        with np.errstate(invalid="ignore"):
            p_masked = np.where(valid_mask_stack, phase_stack, np.nan)
            p_std = np.nanstd(p_masked, axis=0)
        cand_std = p_std[stable & np.isfinite(p_std)]
        if cand_std.size > 0:
            thresh = float(np.quantile(cand_std, max_phase_std_quantile))
            stable &= np.isfinite(p_std) & (p_std <= thresh)

    return stable


def fit_stratified_tropo_prior(
    phase_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    dem_m: np.ndarray,
    fit_spatial_mask: np.ndarray,
    iwv_stack: Optional[np.ndarray] = None,
    m_iwv: Optional[np.ndarray] = None,
    ridge_alpha: float = 1e-4,
) -> Tuple[StratifiedPriorParams, np.ndarray]:
    """Fit per-epoch stratified tropospheric delay prior on designated stable pixels.

    Model per epoch t:
        phi_hat(x, y, t) = alpha_t * z_km(x, y) + beta_t * m_iwv(t) * IWV(x, y, t) + c_t

    When m_iwv(t) == 0 (e.g., cloudy INSAT-3DR monsoon epoch) or iwv_stack is None,
    beta_t is strictly 0 and the model degrades gracefully to CartoDEM elevation-stratified delay.
    """
    t_len, height, width = phase_stack.shape
    z_km = np.asarray(dem_m, dtype=np.float64) / 1000.0
    z_finite = np.isfinite(z_km)
    z_clean = np.where(z_finite, z_km, np.nanmedian(z_km))

    alpha_dem = np.zeros(t_len, dtype=np.float64)
    beta_iwv = np.zeros(t_len, dtype=np.float64)
    offset = np.zeros(t_len, dtype=np.float64)
    pred_stack = np.zeros((t_len, height, width), dtype=np.float32)

    if m_iwv is None:
        m_iwv_arr = np.zeros(t_len, dtype=np.float64) if iwv_stack is None else np.ones(t_len, dtype=np.float64)
    else:
        m_iwv_arr = np.asarray(m_iwv, dtype=np.float64)

    for t in range(t_len):
        use_iwv = (iwv_stack is not None) and (m_iwv_arr[t] > 0.5)
        mask_t = valid_mask_stack[t] & fit_spatial_mask & z_finite & np.isfinite(phase_stack[t])
        if use_iwv:
            mask_t &= np.isfinite(iwv_stack[t])

        if np.count_nonzero(mask_t) < 10:
            continue

        y = phase_stack[t][mask_t].astype(np.float64)
        z_v = z_clean[mask_t]

        if use_iwv:
            iwv_v = iwv_stack[t][mask_t].astype(np.float64)
            X = np.column_stack([z_v, iwv_v, np.ones_like(z_v)])
            reg = np.diag([ridge_alpha, ridge_alpha, 0.0])
            w = np.linalg.solve(X.T @ X + reg, X.T @ y)
            alpha_dem[t], beta_iwv[t], offset[t] = w[0], w[1], w[2]
            iwv_full = np.where(np.isfinite(iwv_stack[t]), iwv_stack[t], np.nanmedian(iwv_v))
            pred_t = alpha_dem[t] * z_clean + beta_iwv[t] * iwv_full + offset[t]
        else:
            X = np.column_stack([z_v, np.ones_like(z_v)])
            reg = np.diag([ridge_alpha, 0.0])
            w = np.linalg.solve(X.T @ X + reg, X.T @ y)
            alpha_dem[t], offset[t] = w[0], w[1]
            pred_t = alpha_dem[t] * z_clean + offset[t]

        pred_stack[t] = pred_t.astype(np.float32)

    params = StratifiedPriorParams(alpha_dem=alpha_dem, beta_iwv=beta_iwv, offset=offset)
    return params, pred_stack


def reference_phase_to_stable_patch(
    phase_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    ref_mask: np.ndarray,
    remove_planar_ramp: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Reference each interferogram epoch to a stable reference mask (optionally removing planar orbital ramp).

    Fitted strictly on ref_mask (training stable blocks) so raw, MintPy-DEM, and Tropo-PINN
    share the exact same reference datum with zero validation leakage.
    """
    t_len, h, w = phase_stack.shape
    referenced = phase_stack.astype(np.float32, copy=True)
    offsets = np.zeros(t_len, dtype=np.float64)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")

    for t in range(t_len):
        mt = valid_mask_stack[t] & ref_mask & np.isfinite(phase_stack[t])
        if np.count_nonzero(mt) < 10:
            continue
        if remove_planar_ramp:
            X = np.column_stack([xx[mt], yy[mt], np.ones(np.count_nonzero(mt), dtype=np.float64)])
            y = phase_stack[t][mt].astype(np.float64)
            coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            ramp = coef[0] * xx + coef[1] * yy + coef[2]
            offsets[t] = float(coef[2])
            referenced[t] = (phase_stack[t] - ramp).astype(np.float32)
        else:
            off = float(np.median(phase_stack[t][mt]))
            offsets[t] = off
            referenced[t] = (phase_stack[t] - off).astype(np.float32)
    return referenced, offsets


def integrate_pairwise_los(
    los_pairs_m: np.ndarray,
    valid_mask_stack: np.ndarray,
    ref_dates: Optional[np.ndarray] = None,
    sec_dates: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Convert sequential pair-wise GUNW LOS increments into a cumulative LOS displacement series.

    NISAR GUNW products are interferometric pairs (ref_date -> sec_date, typically 12-day).
    When ref_dates vary across epochs (non-single-master stack), we accumulate incremental
    displacements over valid epochs into a consistent cumulative trajectory d(t_k).
    """
    if ref_dates is None or len(set(str(d) for d in ref_dates)) <= 1:
        return los_pairs_m.astype(np.float32, copy=True)

    t_len, h, w = los_pairs_m.shape
    cum = np.full((t_len, h, w), np.nan, dtype=np.float32)
    running = np.zeros((h, w), dtype=np.float64)
    for t in range(t_len):
        vt = valid_mask_stack[t] & np.isfinite(los_pairs_m[t])
        # Clip extreme unwrapping jumps (> 0.15 m per 12-day pair) from corrupting accumulation
        inc = np.where(vt, np.clip(los_pairs_m[t], -0.15, 0.15), 0.0)
        running = running + inc
        cum[t] = np.where(vt, running, np.nan).astype(np.float32)
    return cum

