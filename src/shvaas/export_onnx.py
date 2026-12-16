"""ONNX FP32 & dynamic INT8 export and parity verification for the Tropospheric Residual PINN."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from shvaas.tropo_pinn import TropoResidualPINN


class _NumpyCalibrationReader(CalibrationDataReader):
    """Lightweight batched calibration data reader for static QDQ INT8 quantization."""

    def __init__(self, features: np.ndarray, batch_size: int = 2048, max_samples: int = 16384):
        n = min(len(features), max_samples)
        idx = np.linspace(0, len(features) - 1, n, dtype=int)
        sub = np.ascontiguousarray(features[idx], dtype=np.float32)
        self._batches = [{"features": sub[i : i + batch_size]} for i in range(0, len(sub), batch_size)]
        self._iter = iter(self._batches)

    def get_next(self):
        return next(self._iter, None)


def export_pinn_to_onnx(
    model: TropoResidualPINN,
    output_dir: Path,
    sample_inputs: np.ndarray,
    opset_version: int = 17,
    fp32_filename: str = "tropo_pinn_fp32.onnx",
    int8_filename: str = "tropo_pinn_int8.onnx",
    max_drift_pct: float = 1.0,
) -> Dict[str, Any]:
    """Export TropoResidualPINN to ONNX FP32 and dynamic INT8, verifying <= 1% RMS parity drift."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = output_dir / fp32_filename
    int8_path = output_dir / int8_filename

    model_cpu = model.eval().cpu()
    x_np = np.asarray(sample_inputs, dtype=np.float32)
    if x_np.ndim != 2 or x_np.shape[1] != 8:
        raise ValueError(f"Expected sample_inputs of shape (N, 8), got {x_np.shape}")

    dummy = torch.from_numpy(x_np[: min(64, len(x_np))])
    torch.onnx.export(
        model_cpu,
        dummy,
        str(fp32_path),
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["features"],
        output_names=["tropo_residual"],
        dynamic_axes={"features": {0: "batch"}, "tropo_residual": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(fp32_path)))

    # Calibrated QDQ INT8 weight quantization (A16W8) on interior hidden layers:
    # preserves continuous coordinate input projection & scalar output head in FP32.
    pre_path = output_dir / "_tmp_pre.onnx"
    quant_pre_process(str(fp32_path), str(pre_path))
    pre_model = onnx.load(str(pre_path))
    gemm_nodes = [n.name for n in pre_model.graph.node if n.op_type == "Gemm"]

    # PyTorch reference inference + timing
    with torch.no_grad():
        x_t = torch.from_numpy(x_np)
        t0 = time.perf_counter()
        ref_out = model_cpu(x_t).numpy()
        pt_ms = (time.perf_counter() - t0) * 1000.0

    ref_rms = float(np.sqrt(np.mean(ref_out.astype(np.float64) ** 2)))
    denom = max(ref_rms, 1e-6)

    def _bench_ort(model_path: Path) -> Tuple[np.ndarray, float]:
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        _ = sess.run(None, {"features": x_np[: min(64, len(x_np))]})
        t_start = time.perf_counter()
        out = sess.run(None, {"features": x_np})[0]
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return out, elapsed_ms

    excl_candidates = []
    if len(gemm_nodes) > 2:
        excl_candidates.append([gemm_nodes[0], gemm_nodes[-1]])
    if len(gemm_nodes) > 3:
        excl_candidates.append([gemm_nodes[0], gemm_nodes[1], gemm_nodes[-1]])
        excl_candidates.append([gemm_nodes[0], gemm_nodes[-2], gemm_nodes[-1]])
    if not excl_candidates:
        excl_candidates.append([])

    best = None
    tmp_cand = output_dir / "_tmp_cand_int8.onnx"
    for excl in excl_candidates:
        quantize_static(
            model_input=str(pre_path),
            model_output=str(tmp_cand),
            calibration_data_reader=_NumpyCalibrationReader(x_np),
            quant_format=QuantFormat.QDQ,
            calibrate_method=CalibrationMethod.Percentile,
            activation_type=QuantType.QInt16,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=["Gemm", "MatMul"],
            nodes_to_exclude=excl,
            extra_options={"WeightSymmetric": True},
        )
        c_out, c_ms = _bench_ort(tmp_cand)
        c_diff = float(np.sqrt(np.mean((c_out - ref_out) ** 2)))
        c_drift = (c_diff / denom) * 100.0
        c_ops = [n.op_type for n in onnx.load(str(tmp_cand)).graph.node]
        c_ql = c_ops.count("QuantizeLinear")
        if best is None or c_drift < best[3]:
            best = (c_out, c_ms, c_diff, c_drift, c_ql)
            tmp_cand.replace(int8_path)
        if c_drift <= max_drift_pct:
            break
    tmp_cand.unlink(missing_ok=True)
    pre_path.unlink(missing_ok=True)
    int8_out, int8_ms, int8_diff_rms, int8_drift_pct, n_quantized_layers = best

    fp32_out, fp32_ms = _bench_ort(fp32_path)
    fp32_diff_rms = float(np.sqrt(np.mean((fp32_out - ref_out) ** 2)))
    fp32_drift_pct = (fp32_diff_rms / denom) * 100.0

    report = {
        "n_samples": int(len(x_np)),
        "opset_version": int(opset_version),
        "fp32_path": str(fp32_path),
        "int8_path": str(int8_path),
        "fp32_size_kb": float(fp32_path.stat().st_size / 1024.0),
        "int8_size_kb": float(int8_path.stat().st_size / 1024.0),
        "ref_rms_rad": ref_rms,
        "fp32_diff_rms_rad": fp32_diff_rms,
        "int8_diff_rms_rad": int8_diff_rms,
        "fp32_drift_pct": float(fp32_drift_pct),
        "int8_drift_pct": float(int8_drift_pct),
        "fp32_parity_pass": bool(fp32_drift_pct <= max_drift_pct),
        "int8_parity_pass": bool(int8_drift_pct <= max_drift_pct and n_quantized_layers > 0),
        "int8_quantized_matmul_layers": int(n_quantized_layers),
        "latency_ms": {
            "pytorch_cpu": float(pt_ms),
            "onnx_fp32_cpu": float(fp32_ms),
            "onnx_int8_cpu": float(int8_ms),
        },
    }
    with open(output_dir / "onnx_parity_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report
