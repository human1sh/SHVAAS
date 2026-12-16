"""Unit tests for core InSAR physics, stratified prior, cloud fallback, and leak-free spatial splits."""

import numpy as np

from shvaas.physics import (
    LAMBDA_L_M,
    LAMBDA_S_M,
    build_spatial_macro_blocks,
    build_stable_bedrock_mask,
    compute_dem_slope_magnitude,
    fit_stratified_tropo_prior,
    los_m_to_phase,
    phase_to_los_m,
    quality_mask,
)


def test_phase_los_roundtrip_and_iono_subtraction():
    phi = np.array([[0.0, 4.0 * np.pi], [-2.0 * np.pi, 1.5]])
    iono = np.array([[0.0, 0.5], [np.nan, -0.25]])
    los = phase_to_los_m(phi, LAMBDA_L_M, iono_phase=iono)
    # At (0, 0): 0 -> 0
    assert np.isclose(los[0, 0], 0.0)
    # At (1, 0): iono is NaN -> treated as 0 -> -lambda/(4pi) * (-2pi) = +lambda/2
    assert np.isclose(los[1, 0], 0.5 * LAMBDA_L_M)
    # Roundtrip without iono
    los_no_iono = phase_to_los_m(phi, LAMBDA_S_M)
    phi_back = los_m_to_phase(los_no_iono, LAMBDA_S_M)
    assert np.allclose(phi_back, phi)


def test_quality_mask_gates():
    coh = np.array([[0.1, 0.35], [0.8, np.nan]])
    cc = np.array([[1, 0], [2, 1]])
    unw = np.array([[1.0, 1.0], [1.0, 1.0]])
    m = quality_mask(coh, cc, coherence_min=0.30, min_component=1, unwrapped_phase=unw)
    expected = np.array([[False, False], [True, False]])
    assert np.array_equal(m, expected)


def test_spatial_macro_blocks_disjoint_and_cover():
    _, train_m, val_m = build_spatial_macro_blocks(64, 64, grid_rows=4, grid_cols=4, val_fraction=0.25, seed=7)
    assert not np.any(train_m & val_m)
    assert np.all(train_m | val_m)
    assert np.isclose(np.mean(val_m), 0.25, atol=0.02)


def test_stable_bedrock_excludes_deforming_core():
    coh = np.full((6, 20, 20), 0.8, dtype=np.float32)
    valid = np.ones((6, 20, 20), dtype=bool)
    core = np.zeros((20, 20), dtype=bool)
    core[8:12, 8:12] = True
    stable = build_stable_bedrock_mask(coh, valid, deforming_core_mask=core, min_mean_coherence=0.5)
    assert not np.any(stable & core)
    assert np.any(stable)


def test_stratified_prior_graceful_cloudy_iwv_fallback():
    rng = np.random.default_rng(0)
    h, w = 24, 24
    dem = np.linspace(500.0, 3500.0, h * w).reshape(h, w)
    iwv = rng.uniform(5.0, 35.0, size=(3, h, w))
    m_iwv = np.array([1.0, 0.0, 1.0])  # Epoch 1 is cloudy!

    phase = np.zeros((3, h, w), dtype=np.float64)
    phase[0] = 1.5 * (dem / 1000.0) + 0.08 * iwv[0] - 0.5
    phase[1] = 2.0 * (dem / 1000.0) + 0.3
    phase[2] = -1.2 * (dem / 1000.0) + 0.05 * iwv[2] + 0.1

    valid = np.ones((3, h, w), dtype=bool)
    fit_mask = np.ones((h, w), dtype=bool)
    params, pred = fit_stratified_tropo_prior(phase, valid, dem, fit_mask, iwv_stack=iwv, m_iwv=m_iwv)

    assert np.isclose(params.beta_iwv[1], 0.0)  # Cloudy epoch must zero out IWV term
    assert np.isclose(params.alpha_dem[1], 2.0, atol=1e-2)
    assert np.isclose(params.beta_iwv[0], 0.08, atol=1e-2)
    assert np.sqrt(np.mean((phase - pred) ** 2)) < 1e-2


def test_dem_slope_magnitude():
    y = np.arange(10, dtype=np.float64)[:, None] * 100.0
    dem = 0.3 * y + np.zeros((10, 10))
    slope = compute_dem_slope_magnitude(dem, pixel_size_x_m=100.0, pixel_size_y_m=100.0)
    assert np.allclose(slope, 0.3, atol=1e-4)
