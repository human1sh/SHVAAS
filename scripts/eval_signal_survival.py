"""SHVAAS Injected-Movement Signal Survival Test.

Injects known localized Gaussian subsidence bowls (10, 20, 40 mm peak LOS)
into real NISAR stacks (Joshimath, Delhi-NCR, Langtang), runs both the linear
elevation-phase baseline and TropoResidualPINN, and measures:
  - OOD tropospheric RMS on untouched held-out stable blocks (noise reduction)
  - Peak & L2 energy retention (%) of the injected deformation signal
    (100% = real movement fully preserved; 0% = denoiser erased it)

Saves: outputs/signal_survival.json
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

LAMBDA_L_M = 0.2384  # NISAR L-band wavelength (m)


def _los_m_to_rad(los_m: np.ndarray) -> np.ndarray:
    return los_m_to_phase(los_m, LAMBDA_L_M).astype(np.float32)


def _make_bowl(h: int, w: int, cy: int, cx: int, sigma_px: float = 18.0) -> np.ndarray:
    yy, xx = np.ogrid[:h, :w]
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * sigma_px**2)).astype(np.float32)


def eval_aoi(aoi: str, amps_mm: tuple[float, ...] = (10.0, 20.0, 40.0)) -> dict[str, Any]:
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

    gy, gx = np.gradient(np.nan_to_num(dem_m, nan=float(np.nanmedian(dem_m))))
    slope = np.hypot(gx, gy).astype(np.float32)

    _, train_block, test_block = build_spatial_macro_blocks(h, w, grid_rows=4, grid_cols=4, seed=42)
    train_mask = train_block & core
    test_mask = test_block & core

    # Inject bowl centered on the valid core_mask centroid (works for all AOIs including Delhi-NCR)
    vr, vc = np.where(valid[t_len - 1])
    if len(vr) == 0:
        cy, cx = h // 2, w // 2
    else:
        cy, cx = int(np.median(vr)), int(np.median(vc))
    bowl = _make_bowl(h, w, cy, cx, sigma_px=18.0)
    bowl_mask = bowl > 0.25
    # Fit baseline on untouched stack for fair reference
    _, lin_clean = fit_mintpy_dem_baseline(phase, valid, dem_m, train_mask)
    _, _, _, pinn_clean, _ = train_tropo_pinn(
        phase, valid, dem_m, slope, times, train_mask, iwv_stack=iwv, m_iwv=m_iwv, epochs=60, seed=42
    )
    res_lin_clean = phase - lin_clean
    res_pinn_clean = phase - pinn_clean

    rows = []
    for amp_mm in amps_mm:
        inj_rad = np.zeros_like(phase)
        # Progressive subsidence across last 3 epochs reaching amp_mm at final epoch
        for k, t_idx in enumerate(range(max(0, t_len - 3), t_len)):
            frac = float(k + 1) / min(3, t_len)
            inj_rad[t_idx] = _los_m_to_rad(bowl * (amp_mm * 1e-3 * frac))
        phase_inj = phase + inj_rad

        _, lin_inj = fit_mintpy_dem_baseline(phase_inj, valid, dem_m, train_mask)
        _, _, _, pinn_inj, _ = train_tropo_pinn(
            phase_inj, valid, dem_m, slope, times, train_mask, iwv_stack=iwv, m_iwv=m_iwv, epochs=60, seed=42
        )

        # Recovered signal = (denoised_inj - denoised_clean) on final epoch
        t_last = t_len - 1
        true_los_mm = phase_to_los_m(inj_rad[t_last], LAMBDA_L_M) * 1000.0
        rec_lin_mm = phase_to_los_m((phase_inj[t_last] - lin_inj[t_last]) - res_lin_clean[t_last], LAMBDA_L_M) * 1000.0
        rec_pinn_mm = phase_to_los_m((phase_inj[t_last] - pinn_inj[t_last]) - res_pinn_clean[t_last], LAMBDA_L_M) * 1000.0

        def _ret(rec: np.ndarray) -> tuple[float, float]:
            m = bowl_mask & valid[t_last]
            if not np.any(m):
                return float("nan"), float("nan")
            peak_ret = float(np.max(np.abs(rec[m])) / max(np.max(np.abs(true_los_mm[m])), 1e-6)) * 100.0
            l2_ret = float(np.linalg.norm(rec[m]) / max(np.linalg.norm(true_los_mm[m]), 1e-6)) * 100.0
            return round(peak_ret, 1), round(l2_ret, 1)

        lin_pk, lin_l2 = _ret(rec_lin_mm)
        pinn_pk, pinn_l2 = _ret(rec_pinn_mm)

        # Noise RMS on untouched held-out blocks
        raw_rms = float(np.sqrt(np.mean((phase_to_los_m(phase[:, test_mask], LAMBDA_L_M) * 1000.0) ** 2)))
        lin_rms = float(np.sqrt(np.mean((phase_to_los_m(res_lin_clean[:, test_mask], LAMBDA_L_M) * 1000.0) ** 2)))
        pinn_rms = float(np.sqrt(np.mean((phase_to_los_m(res_pinn_clean[:, test_mask], LAMBDA_L_M) * 1000.0) ** 2)))

        rows.append(
            {
                "amp_mm": amp_mm,
                "raw_ood_rms_mm": round(raw_rms, 2),
                "lin_ood_rms_mm": round(lin_rms, 2),
                "pinn_ood_rms_mm": round(pinn_rms, 2),
                "lin_peak_retention_pct": lin_pk,
                "lin_l2_retention_pct": lin_l2,
                "pinn_peak_retention_pct": pinn_pk,
                "pinn_l2_retention_pct": pinn_l2,
            }
        )
    return {"aoi": aoi, "results": rows}


def main() -> None:
    out = [eval_aoi(aoi) for aoi in ("joshimath", "delhi_ncr", "langtang")]
    out_path = ROOT / "outputs" / "signal_survival.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    for block in out:
        print(f"=== {block['aoi']} ===")
        for r in block["results"]:
            print(
                f"  {r['amp_mm']:4.0f} mm | OOD RMS raw={r['raw_ood_rms_mm']:.1f} lin={r['lin_ood_rms_mm']:.1f} pinn={r['pinn_ood_rms_mm']:.1f} mm"
                f" | Ret L2: lin={r['lin_l2_retention_pct']:.1f}% pinn={r['pinn_l2_retention_pct']:.1f}%"
                f" | Peak: lin={r['lin_peak_retention_pct']:.1f}% pinn={r['pinn_peak_retention_pct']:.1f}%"
            )


if __name__ == "__main__":
    main()
