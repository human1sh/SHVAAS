"""Unit tests for Joseph-form Kalman PSD invariants, velocity calibration, and BH/FDR changepoint detection."""

import numpy as np

from shvaas.audit import run_synthetic_calibration_and_fdr_audit
from shvaas.kalman import (
    KalmanConfig,
    benjamini_hochberg_fdr,
    run_coherence_change_detection,
    run_joseph_kalman_smoother,
    spatial_cluster_filter,
)


def test_joseph_kalman_zero_psd_failures_with_missing_obs():
    rng = np.random.default_rng(123)
    t_len, h, w = 20, 12, 12
    times = np.linspace(2025.8, 2026.9, t_len)
    los = rng.normal(0.0, 0.01, size=(t_len, h, w)).astype(np.float32)
    coh = rng.uniform(0.08, 0.98, size=(t_len, h, w)).astype(np.float32)
    valid = rng.random((t_len, h, w)) > 0.35
    los[~valid] = np.nan

    res = run_joseph_kalman_smoother(los, coh, valid, times, cfg=KalmanConfig(), check_psd=True)
    assert res.psd_failures == 0
    assert np.all(np.isfinite(res.sigma_v_m_yr))
    assert np.all(res.sigma_v_m_yr >= 0.0)


def test_calibration_and_injected_acceleration_fdr():
    audit = run_synthetic_calibration_and_fdr_audit(cfg=KalmanConfig(), seed=42)
    assert audit["psd_failures_null"] == 0
    assert audit["psd_failures_injected"] == 0
    assert 0.85 <= audit["velocity_90pct_coverage"] <= 0.95
    assert audit["null_fdr_alert_rate"] <= 0.02
    assert audit["injected_accel_recall"] >= 0.80
    assert audit["injected_accel_precision"] >= 0.80


def test_bh_fdr_and_spatial_cluster_filter():
    pvals = np.full((10, 10), 0.5, dtype=np.float64)
    # 1 isolated speckle pixel + 1 coherent 3x3 cluster
    pvals[1, 1] = 1e-8
    pvals[5:8, 5:8] = 1e-8
    valid = np.ones((10, 10), dtype=bool)

    raw = benjamini_hochberg_fdr(pvals, valid, q=0.05)
    assert raw[1, 1]
    assert np.all(raw[5:8, 5:8])

    clustered = spatial_cluster_filter(raw, min_cluster_pixels=5)
    assert not clustered[1, 1]  # Isolated speckle suppressed
    assert np.all(clustered[5:8, 5:8])  # Coherent cluster preserved


def test_dual_use_ccd_detects_surface_disturbance_cluster():
    rng = np.random.default_rng(11)
    t_len, h, w = 10, 24, 24
    coh = np.clip(rng.normal(0.78, 0.03, size=(t_len, h, w)), 0.1, 0.99).astype(np.float32)
    # Inject a 4x4 surface-disturbance cluster (e.g., excavation / landslide scar) at epoch 7
    coh[7, 10:14, 10:14] = 0.15
    # Plus 1 isolated speckle pixel
    coh[5, 2, 2] = 0.10
    valid = np.ones((t_len, h, w), dtype=bool)

    ccd = run_coherence_change_detection(coh, valid, fdr_q=0.05, min_cluster_pixels=5)
    assert np.all(ccd.fdr_alert_mask[10:14, 10:14])
    assert not ccd.fdr_alert_mask[2, 2]
    assert np.all(ccd.peak_epoch_idx[10:14, 10:14] == 7)

