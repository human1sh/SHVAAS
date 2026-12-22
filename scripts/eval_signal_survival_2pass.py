"""SHVAAS 2-Pass Anomaly-Masked Denoising Signal Survival Upgrade.

Compares on real NISAR stacks (Joshimath, Langtang):
  - Before (1-pass): fit tropospheric model directly on train_mask (includes bowl)
  - After  (2-pass): Pass 1 flags high-residual pixels (|r| > 2.5 * MAD) inside
                     train_mask; Pass 2 refits with candidate deformation masked out.

Saves: outputs/signal_survival_2pass.json
"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from shvaas.physics import build_spatial_macro_blocks, los_m_to_phase, phase_to_los_m  # noqa: E402
from shvaas.tropo_pinn import fit_mintpy_dem_baseline, train_tropo_pinn  # noqa: E402

LAMBDA_L_M = 0.2384


def _make_bowl(h: int, w: int, cy: int, cx: int, sigma_px: float = 18.0) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma_px**2)).astype(np.float32)


def _robust_anomaly_mask(residual_last: np.ndarray, valid_last: np.ndarray, k: float = 2.5) -> np.ndarray:
    vals = residual_last[valid_last]
    med = float(np.median(vals))
    mad = max(float(np.median(np.abs(vals - med))) * 1.4826, 1e-4)
    return (np.abs(residual_last - med) > k * mad) & valid_last


def eval_aoi(aoi: str, amp_mm: float = 40.0) -> dict[str, Any]:
    s = np.load(ROOT / "data" / aoi / "stack_lband.npz")
    d = np.load(ROOT / "data" / aoi / "dem.npz")
    phase = (s["unwrapped_phase"] - s["iono_phase"]).astype(np.float32)
    coh = s["coherence"].astype(np.float32)
    dem_m = d["dem_m"].astype(np.float32)
    times = s["times_years"].astype(np.float32)
    iwv = s["iwv_stack"].astype(np.float32) if "iwv_stack" in s else None
    m_iwv = s["m_iwv"].astype(np.float32) if "m_iwv" in s else None
    core = d["core_mask"].astype(bool) if "core_mask" in d else np.ones(dem_m.shape, dtype=bool)
    valid = np.isfinite(phase) & (coh > 0.3) & core[None, :, :]
    t_len, h, w = phase.shape
    t_last = t_len - 1

    gy, gx = np.gradient(np.nan_to_num(dem_m, nan=float(np.nanmedian(dem_m))))
    slope = np.hypot(gx, gy).astype(np.float32)
    _, train_block, _ = build_spatial_macro_blocks(h, w, grid_rows=4, grid_cols=4, seed=42)
    train_mask = train_block & core

    bowl = _make_bowl(h, w, h // 2, w // 2, sigma_px=18.0)
    bowl_mask = bowl > 0.25
    inj_rad = np.zeros_like(phase)
    for k, t_idx in enumerate(range(max(0, t_len - 3), t_len)):
        frac = float(k + 1) / min(3, t_len)
        inj_rad[t_idx] = los_m_to_phase(bowl * (amp_mm * 1e-3 * frac), LAMBDA_L_M).astype(np.float32)
    phase_inj = phase + inj_rad
    true_los_mm = phase_to_los_m(inj_rad[t_last], LAMBDA_L_M) * 1000.0

    def _ret(rec_mm: np.ndarray) -> tuple[float, float]:
        m = bowl_mask & valid[t_last]
        pk = float(np.max(np.abs(rec_mm[m])) / max(np.max(np.abs(true_los_mm[m])), 1e-6)) * 100.0
        l2 = float(np.linalg.norm(rec_mm[m]) / max(np.linalg.norm(true_los_mm[m]), 1e-6)) * 100.0
        return round(pk, 1), round(l2, 1)

    # 1-pass baseline (Linear & PINN)
    _, lin_clean = fit_mintpy_dem_baseline(phase, valid, dem_m, train_mask)
    _, lin_inj_1 = fit_mintpy_dem_baseline(phase_inj, valid, dem_m, train_mask)
    rec_lin_1 = phase_to_los_m((phase_inj[t_last] - lin_inj_1[t_last]) - (phase[t_last] - lin_clean[t_last]), LAMBDA_L_M) * 1000.0
    lin1_pk, lin1_l2 = _ret(rec_lin_1)

    _, _, _, pinn_clean, _ = train_tropo_pinn(phase, valid, dem_m, slope, times, train_mask, iwv_stack=iwv, m_iwv=m_iwv, epochs=60, seed=42)
    _, _, _, pinn_inj_1, _ = train_tropo_pinn(phase_inj, valid, dem_m, slope, times, train_mask, iwv_stack=iwv, m_iwv=m_iwv, epochs=60, seed=42)
    rec_pinn_1 = phase_to_los_m((phase_inj[t_last] - pinn_inj_1[t_last]) - (phase[t_last] - pinn_clean[t_last]), LAMBDA_L_M) * 1000.0
    p1_pk, p1_l2 = _ret(rec_pinn_1)

    # 2-pass anomaly-masked refit (mask |residual| > 2.5*MAD from train_mask)
    anom_lin = _robust_anomaly_mask(phase_inj[t_last] - lin_inj_1[t_last], valid[t_last], k=2.5)
    train_mask_lin2 = train_mask & (~anom_lin)
    _, lin_inj_2 = fit_mintpy_dem_baseline(phase_inj, valid, dem_m, train_mask_lin2)
    rec_lin_2 = phase_to_los_m((phase_inj[t_last] - lin_inj_2[t_last]) - (phase[t_last] - lin_clean[t_last]), LAMBDA_L_M) * 1000.0
    lin2_pk, lin2_l2 = _ret(rec_lin_2)

    anom_pinn = _robust_anomaly_mask(phase_inj[t_last] - pinn_inj_1[t_last], valid[t_last], k=2.5)
    train_mask_pinn2 = train_mask & (~anom_pinn)
    _, _, _, pinn_inj_2, _ = train_tropo_pinn(phase_inj, valid, dem_m, slope, times, train_mask_pinn2, iwv_stack=iwv, m_iwv=m_iwv, epochs=60, seed=42)
    rec_pinn_2 = phase_to_los_m((phase_inj[t_last] - pinn_inj_2[t_last]) - (phase[t_last] - pinn_clean[t_last]), LAMBDA_L_M) * 1000.0
    p2_pk, p2_l2 = _ret(rec_pinn_2)

    return {
        "aoi": aoi,
        "amp_mm": amp_mm,
        "lin_1pass": {"peak_pct": lin1_pk, "l2_pct": lin1_l2},
        "lin_2pass": {"peak_pct": lin2_pk, "l2_pct": lin2_l2},
        "pinn_1pass": {"peak_pct": p1_pk, "l2_pct": p1_l2},
        "pinn_2pass": {"peak_pct": p2_pk, "l2_pct": p2_l2},
        "masked_px_pinn": int(anom_pinn.sum()),
    }


def main() -> None:
    res = [eval_aoi(aoi, 40.0) for aoi in ("joshimath", "langtang")]
    out_path = ROOT / "outputs" / "signal_survival_2pass.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res:
        print(
            f"{r['aoi']:10s} | LIN 1p->2p L2: {r['lin_1pass']['l2_pct']:.1f}% -> {r['lin_2pass']['l2_pct']:.1f}%"
            f" | PINN 1p->2p L2: {r['pinn_1pass']['l2_pct']:.1f}% -> {r['pinn_2pass']['l2_pct']:.1f}%"
            f" | Peak: {r['pinn_1pass']['peak_pct']:.1f}% -> {r['pinn_2pass']['peak_pct']:.1f}%"
        )


if __name__ == "__main__":
    main()
