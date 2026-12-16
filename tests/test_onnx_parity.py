"""Unit tests for Tropospheric PINN training, OOD RMS reduction, and ONNX FP32/INT8 parity."""

from pathlib import Path

import numpy as np

from shvaas.audit import evaluate_tropo_ood
from shvaas.export_onnx import export_pinn_to_onnx
from shvaas.physics import (
    build_spatial_macro_blocks,
    compute_dem_slope_magnitude,
    reference_phase_to_stable_patch,
)
from shvaas.tropo_pinn import build_epoch_features, fit_mintpy_dem_baseline, train_tropo_pinn


def test_tropo_pinn_beats_mintpy_and_onnx_parity(tmp_path: Path):
    rng = np.random.default_rng(7)
    t_len, h, w = 8, 24, 24
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    dem = 1500.0 + 1200.0 * (0.5 * xx + 0.5 * yy) + 300.0 * np.sin(2.0 * xx)
    slope = compute_dem_slope_magnitude(dem, 100.0, 100.0)
    times = np.linspace(2026.0, 2026.8, t_len)

    # Synthetic nonlinear stratified + turbulent topographic delay
    phase = np.zeros((t_len, h, w), dtype=np.float32)
    for t in range(t_len):
        strat = 1.4 * (dem / 1000.0)
        nonlin = 1.2 * np.sin(1.5 * xx + 0.8 * yy) * (1.0 + 0.4 * np.cos(2.0 * np.pi * times[t]))
        phase[t] = (strat + nonlin + rng.normal(0.0, 0.08, size=(h, w))).astype(np.float32)

    valid = np.ones((t_len, h, w), dtype=bool)
    _, train_b, val_b = build_spatial_macro_blocks(h, w, 4, 4, val_fraction=0.25, seed=42)
    phase, _ = reference_phase_to_stable_patch(phase, valid, train_b)

    _, mintpy_pred = fit_mintpy_dem_baseline(phase, valid, dem, train_b)
    model, _, stats, pinn_pred, _ = train_tropo_pinn(
        phase_stack=phase,
        valid_mask_stack=valid,
        dem_m=dem,
        slope=slope,
        times_years=times,
        train_stable_mask=train_b,
        epochs=60,
        lr=3e-3,
        seed=42,
    )

    ood = evaluate_tropo_ood(phase, valid, mintpy_pred, pinn_pred, val_b)
    assert ood["reduction_vs_raw_pct"] >= 25.0
    assert ood["rms_pinn_rad"] < ood["rms_mintpy_rad"]

    sample_x = build_epoch_features(dem, slope, float(times[-1]), stats).reshape(-1, 8)
    onnx_rep = export_pinn_to_onnx(model, tmp_path / "onnx", sample_x, max_drift_pct=1.0)
    assert onnx_rep["fp32_parity_pass"]
    assert onnx_rep["int8_parity_pass"]
    assert onnx_rep["fp32_drift_pct"] <= 1.0
    assert onnx_rep["int8_drift_pct"] <= 1.0
