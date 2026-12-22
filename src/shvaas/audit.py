"""Leak-free spatial OOD audit, L-vs-S coherence benchmark, calibration checks, and GeoTIFF/GeoJSON export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.crs import CRS

from shvaas.kalman import KalmanConfig, run_joseph_kalman_smoother
from shvaas.physics import LAMBDA_L_M, LAMBDA_S_M, phase_to_los_m, quality_mask


def masked_rms(arr: np.ndarray, mask: np.ndarray) -> float:
    """Compute root-mean-square over masked finite entries."""
    m = mask & np.isfinite(arr)
    if not np.any(m):
        return float("nan")
    vals = arr[m].astype(np.float64)
    return float(np.sqrt(np.mean(vals * vals)))


def evaluate_tropo_ood(
    phase_stack: np.ndarray,
    valid_mask_stack: np.ndarray,
    mintpy_pred: np.ndarray,
    pinn_pred: np.ndarray,
    val_stable_mask: np.ndarray,
    wavelength_m: float = LAMBDA_L_M,
) -> Dict[str, float]:
    """Evaluate tropospheric denoising on held-out stable bedrock macro-blocks (leak-free OOD).

    Assumes phase_stack has already been referenced to a common stable reference patch
    (via reference_phase_to_stable_patch) so raw, linear-DEM, and PINN share the same datum.
    """
    eval_mask = valid_mask_stack & val_stable_mask[None, :, :]
    res_mintpy = phase_stack - mintpy_pred
    res_pinn = phase_stack - pinn_pred

    rms_raw_rad = masked_rms(phase_stack, eval_mask)
    rms_mintpy_rad = masked_rms(res_mintpy, eval_mask)
    rms_pinn_rad = masked_rms(res_pinn, eval_mask)

    rad_to_mm = (wavelength_m / (4.0 * np.pi)) * 1000.0
    red_vs_raw = (1.0 - rms_pinn_rad / max(rms_raw_rad, 1e-12)) * 100.0
    red_vs_mintpy = (1.0 - rms_pinn_rad / max(rms_mintpy_rad, 1e-12)) * 100.0

    return {
        "n_val_samples": int(np.count_nonzero(eval_mask & np.isfinite(phase_stack))),
        "rms_raw_rad": rms_raw_rad,
        "rms_mintpy_rad": rms_mintpy_rad,
        "rms_pinn_rad": rms_pinn_rad,
        "rms_raw_mm": rms_raw_rad * rad_to_mm,
        "rms_mintpy_mm": rms_mintpy_rad * rad_to_mm,
        "rms_pinn_mm": rms_pinn_rad * rad_to_mm,
        "reduction_vs_raw_pct": float(red_vs_raw),
        "reduction_vs_mintpy_pct": float(red_vs_mintpy),
    }


def benchmark_lband_vs_sband(
    l_coherence: np.ndarray,
    l_cc: np.ndarray,
    s_coherence: np.ndarray,
    s_cc: np.ndarray,
    slope: Optional[np.ndarray] = None,
    coh_thresh: float = 0.30,
) -> Dict[str, Any]:
    """Compare L-band (~23.8 cm) vs. S-band (~9.4 cm) coherence retention and valid unwrapped pixel fraction."""
    l_valid = quality_mask(l_coherence, l_cc, coherence_min=coh_thresh, min_component=1)
    s_valid = quality_mask(s_coherence, s_cc, coherence_min=coh_thresh, min_component=1)

    l_fin = l_coherence[np.isfinite(l_coherence)]
    s_fin = s_coherence[np.isfinite(s_coherence)]

    report: Dict[str, Any] = {
        "coherence_threshold": float(coh_thresh),
        "lband": {
            "wavelength_m": LAMBDA_L_M,
            "epochs": int(l_coherence.shape[0]),
            "mean_coherence": float(np.mean(l_fin)) if l_fin.size else float("nan"),
            "median_coherence": float(np.median(l_fin)) if l_fin.size else float("nan"),
            "valid_pixel_fraction": float(np.mean(l_valid)),
        },
        "sband": {
            "wavelength_m": LAMBDA_S_M,
            "epochs": int(s_coherence.shape[0]),
            "mean_coherence": float(np.mean(s_fin)) if s_fin.size else float("nan"),
            "median_coherence": float(np.median(s_fin)) if s_fin.size else float("nan"),
            "valid_pixel_fraction": float(np.mean(s_valid)),
        },
    }
    report["l_minus_s_valid_fraction_pp"] = (
        report["lband"]["valid_pixel_fraction"] - report["sband"]["valid_pixel_fraction"]
    ) * 100.0

    if slope is not None:
        steep = np.isfinite(slope) & (slope >= 0.25)
        gentle = np.isfinite(slope) & (slope < 0.25)
        for label_name, smask in [("steep_slopes", steep), ("gentle_terrain", gentle)]:
            if np.any(smask):
                report[label_name] = {
                    "lband_mean_coh": float(np.nanmean(l_coherence[:, smask])),
                    "sband_mean_coh": float(np.nanmean(s_coherence[:, smask])),
                    "lband_valid_frac": float(np.mean(l_valid[:, smask])),
                    "sband_valid_frac": float(np.mean(s_valid[:, smask])),
                }
    return report


def run_synthetic_calibration_and_fdr_audit(
    cfg: KalmanConfig = KalmanConfig(),
    seed: int = 42,
) -> Dict[str, float]:
    """Verify 90% posterior velocity coverage and BH/FDR acceleration detection on controlled ground truth."""
    rng = np.random.default_rng(seed)
    t_len, h, w = 24, 32, 32
    times = np.linspace(2025.9, 2026.95, t_len)

    # True linear velocity field + annual seasonal cycle
    true_v = rng.normal(0.0, 0.012, size=(h, w))  # m/yr
    true_asin = rng.normal(0.004, 0.002, size=(h, w))
    true_acos = rng.normal(-0.003, 0.002, size=(h, w))

    coh = rng.uniform(0.45, 0.90, size=(t_len, h, w)).astype(np.float32)
    sigma_obs = cfg.obs_noise_base_m + cfg.obs_noise_coh_scale_m * ((1.0 - coh) / coh)

    y = np.zeros((t_len, h, w), dtype=np.float64)
    for k, tk in enumerate(times):
        dt = tk - times[0]
        signal = true_v * dt + true_asin * np.sin(2.0 * np.pi * tk) + true_acos * np.cos(2.0 * np.pi * tk)
        y[k] = signal + rng.normal(0.0, sigma_obs[k])

    valid = np.ones((t_len, h, w), dtype=bool)
    # 1. Null (no acceleration) calibration + false alarm check
    res_null = run_joseph_kalman_smoother(y, coh, valid, times, cfg=cfg, check_psd=True)
    z_vel = np.abs(res_null.final_velocity_m_yr - true_v) / np.maximum(res_null.sigma_v_m_yr, 1e-9)
    cov_90 = float(np.mean(z_vel <= 1.64485))
    null_fp_rate = float(np.mean(res_null.fdr_alert_mask))

    # 2. Inject a spatially coherent 4x4 slope acceleration block (monsoon onset at epoch 16)
    y_inj = y.copy()
    inj_mask = np.zeros((h, w), dtype=bool)
    inj_mask[12:16, 12:16] = True
    for k in range(16, t_len):
        y_inj[k, inj_mask] -= 0.035 * (k - 15)  # sudden 3.5 cm/epoch slump acceleration

    res_inj = run_joseph_kalman_smoother(y_inj, coh, valid, times, cfg=cfg, check_psd=True)
    tp = np.count_nonzero(res_inj.fdr_alert_mask & inj_mask)
    fp = np.count_nonzero(res_inj.fdr_alert_mask & (~inj_mask))
    recall = float(tp / np.count_nonzero(inj_mask))
    precision = float(tp / max(tp + fp, 1))

    return {
        "psd_failures_null": int(res_null.psd_failures),
        "psd_failures_injected": int(res_inj.psd_failures),
        "velocity_90pct_coverage": cov_90,
        "null_fdr_alert_rate": null_fp_rate,
        "injected_accel_recall": recall,
        "injected_accel_precision": precision,
    }


def write_geotiff(
    out_path: Path,
    array_2d: np.ndarray,
    grid: Dict[str, Any],
    nodata: float = np.nan,
) -> None:
    """Write a 2D float32 GeoTIFF aligned to the canonical AOI grid."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    transform = rasterio.Affine(*grid["transform"])
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=grid["height"],
        width=grid["width"],
        count=1,
        dtype="float32",
        crs=CRS.from_epsg(grid["epsg"]),
        transform=transform,
        nodata=nodata,
        compress="deflate",
    ) as dst:
        dst.write(array_2d.astype(np.float32), 1)


def write_alerts_geojson(
    out_path: Path,
    alert_mask: np.ndarray,
    velocity_m_yr: np.ndarray,
    sigma_v_m_yr: np.ndarray,
    max_abs_z: np.ndarray,
    grid: Dict[str, Any],
) -> int:
    """Export FDR-confirmed acceleration alert pixels as WGS84 GeoJSON points for QGIS."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = np.nonzero(alert_mask)
    transform = rasterio.Affine(*grid["transform"])
    tf = Transformer.from_crs(f"EPSG:{grid['epsg']}", "EPSG:4326", always_xy=True)

    features = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        x_utm, y_utm = transform * (c + 0.5, r + 0.5)
        lon, lat = tf.transform(x_utm, y_utm)
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
            "properties": {
                "row": int(r),
                "col": int(c),
                "velocity_mm_yr": float(velocity_m_yr[r, c] * 1000.0),
                "sigma_v_mm_yr": float(sigma_v_m_yr[r, c] * 1000.0),
                "max_abs_z": float(max_abs_z[r, c]),
            },
        })

    fc = {"type": "FeatureCollection", "features": features}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(fc, fh, indent=2)
    return len(features)


def write_ccd_geojson(
    out_path: Path,
    ccd_alert_mask: np.ndarray,
    max_drop_z: np.ndarray,
    peak_epoch_idx: np.ndarray,
    dates: list[str],
    grid: Dict[str, Any],
) -> int:
    """Export BH/FDR Coherence Change Detection (CCD) surface-disturbance anomalies as GeoJSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows, cols = np.nonzero(ccd_alert_mask)
    transform = rasterio.Affine(*grid["transform"])
    tf = Transformer.from_crs(f"EPSG:{grid['epsg']}", "EPSG:4326", always_xy=True)

    features = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        x_utm, y_utm = transform * (c + 0.5, r + 0.5)
        lon, lat = tf.transform(x_utm, y_utm)
        ep = int(peak_epoch_idx[r, c])
        ep_date = dates[ep] if 0 <= ep < len(dates) else "unknown"
        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [float(lon), float(lat)]},
            "properties": {
                "row": int(r),
                "col": int(c),
                "coherence_drop_z": float(max_drop_z[r, c]),
                "peak_epoch_date": ep_date,
                "anomaly_type": "coherence_change_detection",
            },
        })

    fc = {"type": "FeatureCollection", "features": features}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(fc, fh, indent=2)
    return len(features)

