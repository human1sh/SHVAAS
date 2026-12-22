"""SHVAAS Real MintPy 1.6.4 Baseline Comparison (Apples-to-Apples).

Runs the real upstream `mintpy.tropo_phase_elevation.estimate_phase_elevation_ratio`
(Doin et al., 2009) across Joshimath, Delhi-NCR, and Langtang using the EXACT same
preprocessing, QA gating, stable-bedrock macro-block split, and planar ramp removal
as `main.py`.

Reports held-out OOD tropospheric RMS (mm LOS) and % change vs Raw for:
  - Raw (iono-corrected, ramp-detrended, QA-gated)
  - Real MintPy `poly_order=1` (`num_multilook=1, threshold=0.0`, fit on `train_stable`)
  - Real MintPy `poly_order=2` (`num_multilook=1, threshold=0.0`, fit on `train_stable`)
  - SHVAAS linear elevation-phase baseline (`fit_mintpy_dem_baseline`)
  - SHVAAS `TropoResidualPINN` (80 epochs, seed=42)

Saves: outputs/real_mintpy_baseline.json
"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import h5py
import mintpy
from mintpy import tropo_phase_elevation as mtpe
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from shvaas.physics import (  # noqa: E402
    LAMBDA_L_M,
    build_spatial_macro_blocks,
    build_stable_bedrock_mask,
    compute_dem_slope_magnitude,
    phase_to_los_m,
    quality_mask,
    reference_phase_to_stable_patch,
)
from shvaas.tropo_pinn import fit_mintpy_dem_baseline, train_tropo_pinn  # noqa: E402


def _rms_mm(rad: np.ndarray, wl_m: float = LAMBDA_L_M) -> float:
    los_mm = phase_to_los_m(rad, wl_m) * 1000.0
    los_mm = los_mm[np.isfinite(los_mm)]
    return float(np.sqrt(np.mean(los_mm**2))) if los_mm.size else float("nan")


def _run_real_mintpy(
    phase: np.ndarray,
    valid_mask: np.ndarray,
    dem_m: np.ndarray,
    fit_mask: np.ndarray,
    poly_order: int = 1,
    num_multilook: int = 1,
    threshold: float = 0.0,
) -> np.ndarray:
    """Call real `mintpy.tropo_phase_elevation.estimate_phase_elevation_ratio`."""
    t_len, h, w = phase.shape
    dem_clean = np.nan_to_num(dem_m, nan=float(np.nanmedian(dem_m))).astype(np.float32)
    ts_clean = np.where(valid_mask & np.isfinite(phase), phase, 0.0).astype(np.float32)
    date_list = [f"202501{i + 1:02d}" for i in range(t_len)]

    with tempfile.NamedTemporaryFile(suffix=".h5") as tmp:
        with h5py.File(tmp.name, "w") as hf:
            hf.create_dataset("mask", data=fit_mask.astype(np.uint8))
            hf.attrs["FILE_TYPE"] = "mask"
            hf.attrs["LENGTH"] = str(h)
            hf.attrs["WIDTH"] = str(w)
        inps = SimpleNamespace(
            mask_file=tmp.name,
            poly_order=poly_order,
            num_multilook=num_multilook,
            threshold=threshold,
            date_list=date_list,
        )
        X = mtpe.estimate_phase_elevation_ratio(dem_clean, ts_clean, inps)

    A_full = mtpe.design_matrix(dem=dem_clean.reshape(-1), poly_order=poly_order)
    return (A_full @ X).T.reshape(t_len, h, w).astype(np.float32)


def eval_aoi(aoi: str, cfg: dict[str, Any]) -> dict[str, Any]:
    s = np.load(ROOT / "data" / aoi / "stack_lband.npz")
    d = np.load(ROOT / "data" / aoi / "dem.npz")
    unw = s["unwrapped_phase"].astype(np.float32)
    iono = s["iono_phase"].astype(np.float32)
    coh = s["coherence"].astype(np.float32)
    cc = s["connected_components"].astype(np.int32)
    times_years = s["times_years"].astype(np.float32)
    iwv = s["iwv_stack"].astype(np.float32) if "iwv_stack" in s else None
    m_iwv = s["m_iwv"].astype(np.float32) if "m_iwv" in s else None
    dem_m = d["dem_m"].astype(np.float32)
    core_mask = d["core_mask"].astype(bool) if "core_mask" in d else np.zeros(dem_m.shape, dtype=bool)
    res_m = float(cfg["aois"][aoi].get("resolution_m", 100.0))

    phys_cfg = cfg["physics"]
    wl_l = float(phys_cfg.get("wavelength_l_m", LAMBDA_L_M))
    coh_min = float(phys_cfg.get("coherence_min_l", 0.30))
    min_cc = int(phys_cfg.get("min_connected_component", 1))
    use_iono = bool(phys_cfg.get("iono_correction", True))
    max_ep_std = float(phys_cfg.get("max_epoch_phase_std_rad", 8.0))

    phase_clean = unw - (np.nan_to_num(iono, nan=0.0) if use_iono else 0.0)
    valid_mask = quality_mask(
        coh,
        cc,
        coherence_min=coh_min,
        min_component=min_cc,
        unwrapped_phase=phase_clean,
        dominant_component_only=True,
    )
    slope = compute_dem_slope_magnitude(dem_m, pixel_size_x_m=res_m, pixel_size_y_m=res_m)

    pinn_cfg = cfg["tropo_pinn"]
    mb_r, mb_c = pinn_cfg.get("macro_block_grid", [4, 4])
    seed = int(cfg["project"].get("seed", 42))
    _, train_blocks, val_blocks = build_spatial_macro_blocks(
        dem_m.shape[0],
        dem_m.shape[1],
        grid_rows=mb_r,
        grid_cols=mb_c,
        val_fraction=float(pinn_cfg.get("val_block_fraction", 0.25)),
        seed=seed,
    )
    stable_mask = build_stable_bedrock_mask(
        coherence_stack=coh,
        valid_mask_stack=valid_mask,
        deforming_core_mask=core_mask,
        min_mean_coherence=max(coh_min + 0.10, 0.40),
        min_valid_fraction=0.50,
        phase_stack=phase_clean,
    )
    train_stable = stable_mask & train_blocks
    val_stable = stable_mask & val_blocks
    if np.count_nonzero(train_stable) < 50 or np.count_nonzero(val_stable) < 50:
        stable_mask = build_stable_bedrock_mask(
            coherence_stack=coh,
            valid_mask_stack=valid_mask,
            deforming_core_mask=core_mask,
            min_mean_coherence=coh_min,
            min_valid_fraction=0.25,
            phase_stack=phase_clean,
        )
        train_stable = stable_mask & train_blocks
        val_stable = stable_mask & val_blocks

    phase_clean, _ = reference_phase_to_stable_patch(
        phase_clean, valid_mask, train_stable, remove_planar_ramp=True
    )

    qa_dropped = 0
    for t in range(phase_clean.shape[0]):
        mt = valid_mask[t] & np.isfinite(phase_clean[t])
        if np.count_nonzero(mt) > 100 and float(np.std(phase_clean[t][mt])) > max_ep_std:
            valid_mask[t] = False
            qa_dropped += 1

    # Fit real MintPy on stable training pixels valid across all kept epochs
    kept_epochs = np.any(valid_mask, axis=(1, 2))
    valid_all_kept = np.all(valid_mask[kept_epochs], axis=0)
    fit_mask = train_stable & valid_all_kept & np.isfinite(dem_m)

    mp1_pred = _run_real_mintpy(phase_clean, valid_mask, dem_m, fit_mask, poly_order=1)
    mp2_pred = _run_real_mintpy(phase_clean, valid_mask, dem_m, fit_mask, poly_order=2)
    _, lin_pred = fit_mintpy_dem_baseline(phase_clean, valid_mask, dem_m, train_stable)
    _, _, _, pinn_pred, _ = train_tropo_pinn(
        phase_stack=phase_clean,
        valid_mask_stack=valid_mask,
        dem_m=dem_m,
        slope=slope,
        times_years=times_years,
        train_stable_mask=train_stable,
        iwv_stack=iwv,
        m_iwv=m_iwv,
        epochs=int(pinn_cfg.get("epochs", 120)),
        seed=seed,
    )

    eval_mask = valid_mask & val_stable[None, :, :] & np.isfinite(phase_clean)
    raw_rms = _rms_mm(phase_clean[eval_mask], wl_l)
    mp1_rms = _rms_mm((phase_clean - mp1_pred)[eval_mask], wl_l)
    mp2_rms = _rms_mm((phase_clean - mp2_pred)[eval_mask], wl_l)
    lin_rms = _rms_mm((phase_clean - lin_pred)[eval_mask], wl_l)
    pinn_rms = _rms_mm((phase_clean - pinn_pred)[eval_mask], wl_l)

    return {
        "aoi": aoi,
        "qa_dropped_epochs": qa_dropped,
        "n_kept_epochs": int(np.sum(kept_epochs)),
        "n_fit_px": int(np.sum(fit_mask)),
        "n_val_obs": int(np.sum(eval_mask)),
        "raw_ood_rms_mm": round(raw_rms, 2),
        "mintpy_poly1_ood_rms_mm": round(mp1_rms, 2),
        "mintpy_poly2_ood_rms_mm": round(mp2_rms, 2),
        "shvaas_lin_ood_rms_mm": round(lin_rms, 2),
        "pinn_ood_rms_mm": round(pinn_rms, 2),
        "pinn_vs_mintpy1_pct": round((pinn_rms / mp1_rms - 1.0) * 100.0, 1),
        "pinn_vs_mintpy2_pct": round((pinn_rms / mp2_rms - 1.0) * 100.0, 1),
        "pinn_vs_shvaas_lin_pct": round((pinn_rms / lin_rms - 1.0) * 100.0, 1),
    }


def main() -> None:
    cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
    results = {}
    for aoi in ("joshimath", "delhi_ncr", "langtang"):
        print(f"=== Running real MintPy {mintpy.__version__} (apples-to-apples) on {aoi} ===")
        r = eval_aoi(aoi, cfg)
        results[aoi] = r
        print(
            f"SUMMARY {aoi} (drop={r['qa_dropped_epochs']}): "
            f"raw={r['raw_ood_rms_mm']:.2f}mm | "
            f"MintPy-p1={r['mintpy_poly1_ood_rms_mm']:.2f}mm | "
            f"MintPy-p2={r['mintpy_poly2_ood_rms_mm']:.2f}mm | "
            f"SHVAAS-lin={r['shvaas_lin_ood_rms_mm']:.2f}mm | "
            f"PINN={r['pinn_ood_rms_mm']:.2f}mm "
            f"(vs MintPy-p1: {r['pinn_vs_mintpy1_pct']:+.1f}%, vs p2: {r['pinn_vs_mintpy2_pct']:+.1f}%)"
        )

    out_path = ROOT / "outputs" / "real_mintpy_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "mintpy_version": mintpy.__version__,
        "method": "mintpy.tropo_phase_elevation.estimate_phase_elevation_ratio (Doin et al., 2009)",
        "preprocessing": "Identical to main.py: dominant CC, planar ramp detrend, QA gate std>8 rad, 4x4 macro-blocks seed=42",
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
