"""Parity and speedup verification between Python and native C++17 shvaas_infer binary."""

from pathlib import Path

import numpy as np
import pytest

from shvaas.benchmark_cpp import benchmark_python_vs_cpp


def test_cpp_kalman_fdr_parity_and_speedup(tmp_path: Path):
    cpp_bin = Path("cpp/build/shvaas_infer")
    if not cpp_bin.exists():
        pytest.skip("C++ binary cpp/build/shvaas_infer not built yet")

    rng = np.random.default_rng(99)
    t_len, h, w = 16, 48, 48
    times = np.linspace(2025.9, 2026.9, t_len)
    los = rng.normal(0.0, 0.006, size=(t_len, h, w)).astype(np.float32)
    coh = rng.uniform(0.35, 0.95, size=(t_len, h, w)).astype(np.float32)
    valid = (rng.random((t_len, h, w)) > 0.1).astype(np.uint8)
    los[11:, 20:24, 20:24] -= 0.04 * np.arange(1, t_len - 11 + 1)[:, None, None]

    rep = benchmark_python_vs_cpp(los, coh, valid, times, cpp_binary=cpp_bin, work_dir=tmp_path)
    assert rep["cpp_psd_failures"] == 0
    assert rep["vel_max_abs_diff_m_yr"] < 1e-5
    assert rep["sigma_v_max_abs_diff_m_yr"] < 1e-5
    assert rep["fdr_alert_exact_match"] is True
    assert rep["speedup_x"] >= 5.0
