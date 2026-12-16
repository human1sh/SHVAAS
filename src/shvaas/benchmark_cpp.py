"""Python vs. C++17 Joseph-Kalman + FDR + ONNX Runtime parity and speedup benchmark."""

from __future__ import annotations

import json
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from shvaas.kalman import KalmanConfig, run_joseph_kalman_smoother


def write_kalman_binary(
    bin_path: Path,
    los_m: np.ndarray,
    coherence: np.ndarray,
    valid_mask: np.ndarray,
    times_years: np.ndarray,
) -> None:
    """Serialize Kalman inputs to compact binary format consumed by shvaas_infer."""
    t_len, h, w = los_m.shape
    bin_path.parent.mkdir(parents=True, exist_ok=True)
    with open(bin_path, "wb") as fh:
        fh.write(struct.pack("<iii", t_len, h, w))
        fh.write(np.ascontiguousarray(times_years, dtype=np.float64).tobytes())
        fh.write(np.ascontiguousarray(los_m, dtype=np.float32).tobytes())
        fh.write(np.ascontiguousarray(coherence, dtype=np.float32).tobytes())
        fh.write(np.ascontiguousarray(valid_mask, dtype=np.uint8).tobytes())


def benchmark_python_vs_cpp(
    los_m: np.ndarray,
    coherence: np.ndarray,
    valid_mask: np.ndarray,
    times_years: np.ndarray,
    cpp_binary: Path = Path("cpp/build/shvaas_infer"),
    onnx_model_path: Optional[Path] = None,
    work_dir: Path = Path("outputs/cpp_bench"),
) -> Dict[str, Any]:
    """Run identical inputs through Python and C++17 engines and verify parity + speedup."""
    work_dir.mkdir(parents=True, exist_ok=True)
    in_bin = work_dir / "kalman_input.bin"
    out_bin = work_dir / "kalman_output_cpp.bin"
    write_kalman_binary(in_bin, los_m, coherence, valid_mask, times_years)

    t0 = time.perf_counter()
    py_res = run_joseph_kalman_smoother(los_m, coherence, valid_mask.astype(bool), times_years, cfg=KalmanConfig())
    py_ms = (time.perf_counter() - t0) * 1000.0

    cmd = [str(cpp_binary), "--bench-input", str(in_bin), "--out", str(out_bin)]
    if onnx_model_path is not None and onnx_model_path.exists():
        cmd += ["--onnx", str(onnx_model_path), "--onnx-n", str(los_m.shape[1] * los_m.shape[2])]

    proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    cpp_json = json.loads(proc.stdout)

    h, w = los_m.shape[1], los_m.shape[2]
    m = h * w
    raw = out_bin.read_bytes()
    cpp_vel = np.frombuffer(raw, dtype=np.float32, count=m, offset=0).reshape(h, w)
    cpp_sig = np.frombuffer(raw, dtype=np.float32, count=m, offset=m * 4).reshape(h, w)
    cpp_alert = np.frombuffer(raw, dtype=np.uint8, count=m, offset=m * 8).reshape(h, w).astype(bool)

    vel_max_diff = float(np.max(np.abs(cpp_vel - py_res.final_velocity_m_yr)))
    sig_max_diff = float(np.max(np.abs(cpp_sig - py_res.sigma_v_m_yr)))
    alert_exact_match = bool(np.array_equal(cpp_alert, py_res.fdr_alert_mask))
    speedup = py_ms / max(float(cpp_json["kalman_elapsed_ms"]), 1e-6)

    report = {
        "shape_THW": list(los_m.shape),
        "python_kalman_ms": float(py_ms),
        "cpp_kalman_ms": float(cpp_json["kalman_elapsed_ms"]),
        "speedup_x": float(speedup),
        "cpp_psd_failures": int(cpp_json["psd_failures"]),
        "vel_max_abs_diff_m_yr": vel_max_diff,
        "sigma_v_max_abs_diff_m_yr": sig_max_diff,
        "fdr_alert_exact_match": alert_exact_match,
        "cpp_onnx_ms": float(cpp_json.get("onnx_elapsed_ms", -1.0)),
    }
    with open(work_dir / "cpp_parity_benchmark.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report
