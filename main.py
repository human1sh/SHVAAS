"""SHVAAS end-to-end CLI: ingest, train, smooth, audit, export, all."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml

from shvaas.audit import (
    benchmark_lband_vs_sband,
    evaluate_tropo_ood,
    run_synthetic_calibration_and_fdr_audit,
    write_alerts_geojson,
    write_ccd_geojson,
    write_geotiff,
)
from shvaas.benchmark_cpp import benchmark_python_vs_cpp
from shvaas.export_onnx import export_pinn_to_onnx
from shvaas.ingest import ingest_aoi
from shvaas.kalman import (
    KalmanConfig,
    run_coherence_change_detection,
    run_joseph_kalman_smoother,
)
from shvaas.physics import (
    LAMBDA_L_M,
    build_spatial_macro_blocks,
    build_stable_bedrock_mask,
    compute_dem_slope_magnitude,
    integrate_pairwise_los,
    phase_to_los_m,
    quality_mask,
    reference_phase_to_stable_patch,
)
from shvaas.plots import (
    save_ccd_anomalies_panel,
    save_l_vs_s_coherence_panel,
    save_tropo_diagnostics_panel,
    save_velocity_and_alerts_panel,
)
from shvaas.tip_and_cue import run_tip_and_cue_for_aoi
from shvaas.tropo_pinn import (
    TropoResidualPINN,
    build_epoch_features,
    fit_mintpy_dem_baseline,
    predict_tropo_stack,
    train_tropo_pinn,
)


def load_config(config_path: Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def run_aoi_pipeline(
    aoi_key: str,
    cfg: Dict[str, Any],
    do_ingest: bool = False,
    do_train: bool = True,
    do_smooth: bool = True,
    do_audit: bool = True,
    do_export: bool = True,
    include_sband: bool = True,
) -> Dict[str, Any]:
    """Run selected pipeline stages for a single AOI."""
    data_root = Path(cfg["project"]["data_dir"])
    out_root = Path(cfg["project"]["output_dir"]) / aoi_key
    out_root.mkdir(parents=True, exist_ok=True)
    aoi_cfg = cfg["aois"][aoi_key]
    aoi_dir = data_root / aoi_key

    report: Dict[str, Any] = {"aoi": aoi_key}

    if do_ingest or not (aoi_dir / "stack_lband.npz").exists():
        report["ingest"] = ingest_aoi(aoi_key, aoi_cfg, data_root, include_sband=include_sband)

    meta = json.loads((aoi_dir / "metadata.json").read_text(encoding="utf-8"))
    grid = meta["grid"]
    dem_npz = np.load(aoi_dir / "dem.npz")
    dem_m = dem_npz["dem_m"].astype(np.float32)

    l_npz = np.load(aoi_dir / "stack_lband.npz")
    unw = l_npz["unwrapped_phase"].astype(np.float32)
    coh = l_npz["coherence"].astype(np.float32)
    cc = l_npz["connected_components"]
    iono = l_npz["iono_phase"].astype(np.float32)
    iwv_stack = l_npz["iwv_stack"].astype(np.float32)
    m_iwv = l_npz["m_iwv"].astype(np.float32)
    times_years = l_npz["times_years"].astype(np.float64)
    dates = [str(d) for d in l_npz["dates"].tolist()]
    ref_dates = l_npz["ref_dates"] if "ref_dates" in l_npz else None
    core_mask = l_npz["core_mask"].astype(bool)

    phys_cfg = cfg["physics"]
    wl_l = float(phys_cfg.get("wavelength_l_m", LAMBDA_L_M))
    coh_min = float(phys_cfg.get("coherence_min_l", 0.30))
    min_cc = int(phys_cfg.get("min_connected_component", 1))
    use_iono = bool(phys_cfg.get("iono_correction", True))

    phase_clean = unw - (np.nan_to_num(iono, nan=0.0) if use_iono else 0.0)
    valid_mask = quality_mask(
        coh,
        cc,
        coherence_min=coh_min,
        min_component=min_cc,
        unwrapped_phase=phase_clean,
        dominant_component_only=True,
    )

    res_m = float(grid["resolution_m"])
    slope = compute_dem_slope_magnitude(dem_m, pixel_size_x_m=res_m, pixel_size_y_m=res_m)

    # Leak-free spatial macro-block split on stable bedrock
    pinn_cfg = cfg["tropo_pinn"]
    mb_r, mb_c = pinn_cfg.get("macro_block_grid", [4, 4])
    _, train_blocks, val_blocks = build_spatial_macro_blocks(
        dem_m.shape[0],
        dem_m.shape[1],
        grid_rows=mb_r,
        grid_cols=mb_c,
        val_fraction=float(pinn_cfg.get("val_block_fraction", 0.25)),
        seed=int(cfg["project"].get("seed", 42)),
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

    # Fallback if terrain is heavily decorrelated in some AOI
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

    # Reference all interferograms to the training-stable bedrock datum (removing provisional orbital ramps)
    phase_clean, _ = reference_phase_to_stable_patch(
        phase_clean, valid_mask, train_stable, remove_planar_ramp=True
    )

    # Automatic provisional-epoch QA gate: drop epochs with catastrophic SNAPHU unwrapping tears (std > 8 rad)
    max_ep_std = float(phys_cfg.get("max_epoch_phase_std_rad", 8.0))
    qa_dropped_dates = []
    for t in range(phase_clean.shape[0]):
        mt = valid_mask[t] & np.isfinite(phase_clean[t])
        if np.count_nonzero(mt) > 100 and float(np.std(phase_clean[t][mt])) > max_ep_std:
            valid_mask[t] = False
            qa_dropped_dates.append(dates[t])
    if qa_dropped_dates:
        report["qa_dropped_epochs"] = qa_dropped_dates

    # 1. Linear elevation-phase baseline + SHVAAS Tropospheric Residual PINN
    _, mintpy_pred = fit_mintpy_dem_baseline(phase_clean, valid_mask, dem_m, train_stable)

    model: TropoResidualPINN
    if do_train or not (out_root / "tropo_pinn.pt").exists():
        model, prior_params, stats, pinn_pred, train_metrics = train_tropo_pinn(
            phase_stack=phase_clean,
            valid_mask_stack=valid_mask,
            dem_m=dem_m,
            slope=slope,
            times_years=times_years,
            train_stable_mask=train_stable,
            iwv_stack=iwv_stack if np.any(m_iwv > 0.5) else None,
            m_iwv=m_iwv,
            hidden_dim=int(pinn_cfg.get("hidden_dim", 64)),
            num_layers=int(pinn_cfg.get("num_layers", 3)),
            epochs=int(pinn_cfg.get("epochs", 120)),
            lr=float(pinn_cfg.get("lr", 2e-3)),
            weight_decay=float(pinn_cfg.get("weight_decay", 1e-4)),
            huber_delta=float(pinn_cfg.get("huber_delta", 0.5)),
            lambda_smooth=float(pinn_cfg.get("lambda_smooth", 0.05)),
            iwv_dropout_prob=float(pinn_cfg.get("iwv_dropout_prob", 0.35)),
            batch_size=int(pinn_cfg.get("batch_size", 2048)),
            seed=int(cfg["project"].get("seed", 42)),
        )
        torch.save(
            {
                "state_dict": model.state_dict(),
                "hidden_dim": int(pinn_cfg.get("hidden_dim", 64)),
                "num_layers": int(pinn_cfg.get("num_layers", 3)),
                "stats": stats.to_dict(),
            },
            out_root / "tropo_pinn.pt",
        )
        np.savez_compressed(out_root / "tropo_preds.npz", mintpy_pred=mintpy_pred, pinn_pred=pinn_pred)
        report["train"] = train_metrics
    else:
        ckpt = torch.load(out_root / "tropo_pinn.pt", map_location="cpu", weights_only=False)
        model = TropoResidualPINN(in_dim=8, hidden_dim=ckpt["hidden_dim"], num_layers=ckpt["num_layers"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        preds_npz = np.load(out_root / "tropo_preds.npz")
        mintpy_pred = preds_npz["mintpy_pred"]
        pinn_pred = preds_npz["pinn_pred"]
        from shvaas.tropo_pinn import FeatureStats
        stats = FeatureStats(**ckpt["stats"])

    # 2. Tropospherically corrected LOS displacement + O(N) Joseph-form Kalman Smoother + FDR + Dual-Use CCD
    if do_smooth or do_audit:
        phase_denoised = phase_clean - pinn_pred
        los_pairs_m = phase_to_los_m(phase_denoised, wavelength_m=wl_l, iono_phase=None)
        los_m = integrate_pairwise_los(los_pairs_m, valid_mask, ref_dates=ref_dates)

        k_cfg = KalmanConfig(**{k: v for k, v in cfg["kalman"].items() if hasattr(KalmanConfig, k)})
        k_res = run_joseph_kalman_smoother(
            los_stack_m=los_m,
            coherence_stack=coh,
            valid_mask_stack=valid_mask,
            times_years=times_years,
            cfg=k_cfg,
            check_psd=True,
        )
        report["kalman"] = k_res.diagnostics

        # Save GeoTIFFs (mm/yr), GeoJSON alerts, and chronological diagnostic plots (01 -> 03)
        write_geotiff(out_root / "velocity_mm_yr.tif", k_res.final_velocity_m_yr * 1000.0, grid)
        write_geotiff(out_root / "sigma_v_mm_yr.tif", k_res.sigma_v_m_yr * 1000.0, grid)
        n_alerts = write_alerts_geojson(
            out_root / "fdr_alerts.geojson",
            k_res.fdr_alert_mask,
            k_res.final_velocity_m_yr,
            k_res.sigma_v_m_yr,
            k_res.max_abs_z,
            grid,
        )
        report["kalman"]["geojson_alert_features"] = n_alerts

        # 01. Tropospheric denoising diagnostic panel
        t_mid = phase_clean.shape[0] // 2
        raw_mid = np.where(valid_mask[t_mid], phase_clean[t_mid] - np.nanmedian(phase_clean[t_mid][valid_mask[t_mid]]), np.nan)
        mintpy_mid = np.where(valid_mask[t_mid], phase_clean[t_mid] - mintpy_pred[t_mid], np.nan)
        pinn_mid = np.where(valid_mask[t_mid], phase_clean[t_mid] - pinn_pred[t_mid], np.nan)
        save_tropo_diagnostics_panel(
            out_root / "01_tropo_residual_comparison.png",
            raw_mid,
            mintpy_mid,
            pinn_mid,
            aoi_cfg["name"],
        )

        # 02. LOS velocity, posterior uncertainty, and BH/FDR acceleration alerts panel
        save_velocity_and_alerts_panel(
            out_root / "02_velocity_uncertainty_fdr.png",
            k_res.final_velocity_m_yr,
            k_res.sigma_v_m_yr,
            k_res.fdr_alert_mask,
            aoi_cfg["name"],
        )

        # 03. Dual-use BH/FDR Coherence Change Detection (CCD) for surface disturbance / scars
        ccd_res = run_coherence_change_detection(
            coherence_stack=coh,
            valid_mask_stack=valid_mask,
            fdr_q=k_cfg.fdr_q,
            min_cluster_pixels=k_cfg.min_cluster_pixels,
        )
        report["ccd"] = ccd_res.diagnostics
        write_geotiff(out_root / "ccd_drop_z.tif", ccd_res.max_drop_z, grid)
        n_ccd = write_ccd_geojson(
            out_root / "ccd_anomalies.geojson",
            ccd_res.fdr_alert_mask,
            ccd_res.max_drop_z,
            ccd_res.peak_epoch_idx,
            dates,
            grid,
        )
        report["ccd"]["geojson_ccd_features"] = n_ccd
        with np.errstate(invalid="ignore"):
            mean_coh_2d = np.nanmean(coh, axis=0)
        save_ccd_anomalies_panel(
            out_root / "03_ccd_anomalies.png",
            mean_coh_2d,
            ccd_res.max_drop_z,
            ccd_res.fdr_alert_mask,
            aoi_cfg["name"],
        )

        # Save binary payload for C++17 engine parity / benchmark
        np.savez_compressed(
            out_root / "kalman_io.npz",
            los_m=los_m.astype(np.float32),
            coherence=coh.astype(np.float32),
            valid_mask=valid_mask.astype(np.uint8),
            times_years=times_years.astype(np.float64),
            final_velocity_m_yr=k_res.final_velocity_m_yr.astype(np.float32),
            sigma_v_m_yr=k_res.sigma_v_m_yr.astype(np.float32),
            fdr_alert_mask=k_res.fdr_alert_mask.astype(np.uint8),
        )

    # 3. Leak-free Spatial OOD Audit & Cross-Band Benchmark
    if do_audit:
        ood_metrics = evaluate_tropo_ood(
            phase_stack=phase_clean,
            valid_mask_stack=valid_mask,
            mintpy_pred=mintpy_pred,
            pinn_pred=pinn_pred,
            val_stable_mask=val_stable,
            wavelength_m=wl_l,
        )
        report["tropo_ood"] = ood_metrics

        # Cross-band L vs S coherence benchmark if S-band stack exists
        s_path = aoi_dir / "stack_sband.npz"
        if s_path.exists():
            s_npz = np.load(s_path)
            report["l_vs_s_coherence"] = benchmark_lband_vs_sband(
                l_coherence=coh,
                l_cc=cc,
                s_coherence=s_npz["coherence"],
                s_cc=s_npz["connected_components"],
                slope=slope,
                coh_thresh=coh_min,
            )
            with np.errstate(invalid="ignore"):
                l_mcoh = np.nanmean(coh, axis=0)
                s_mcoh = np.nanmean(s_npz["coherence"], axis=0)
            # 04. Dual-band L- vs. S-band coherence survival panel
            save_l_vs_s_coherence_panel(
                out_root / "04_l_vs_s_coherence.png",
                l_mcoh,
                s_mcoh,
                aoi_cfg["name"],
            )

        k_cfg = KalmanConfig(**{k: v for k, v in cfg["kalman"].items() if hasattr(KalmanConfig, k)})
        report["synthetic_calibration_fdr"] = run_synthetic_calibration_and_fdr_audit(
            cfg=k_cfg,
            seed=int(cfg["project"].get("seed", 42)),
        )

    # 4. ONNX FP32 / INT8 export & parity check
    if do_export:
        feats_sample = build_epoch_features(
            dem_m=dem_m,
            slope=slope,
            time_years=float(times_years[-1]),
            stats=stats,
            iwv_2d=iwv_stack[-1] if np.any(m_iwv > 0.5) else None,
            m_iwv_t=float(m_iwv[-1]),
        ).reshape(-1, 8)
        onnx_cfg = cfg["onnx"]
        report["onnx"] = export_pinn_to_onnx(
            model=model,
            output_dir=out_root / "onnx",
            sample_inputs=feats_sample,
            opset_version=int(onnx_cfg.get("opset_version", 17)),
            fp32_filename=onnx_cfg.get("fp32_filename", "tropo_pinn_fp32.onnx"),
            int8_filename=onnx_cfg.get("int8_filename", "tropo_pinn_int8.onnx"),
            max_drift_pct=float(onnx_cfg.get("max_drift_pct", 1.0)),
        )
        cpp_bin = Path("cpp/build/shvaas_infer")
        if cpp_bin.exists() and (out_root / "kalman_io.npz").exists():
            kio = np.load(out_root / "kalman_io.npz")
            report["cpp_benchmark"] = benchmark_python_vs_cpp(
                los_m=kio["los_m"],
                coherence=kio["coherence"],
                valid_mask=kio["valid_mask"],
                times_years=kio["times_years"],
                cpp_binary=cpp_bin,
                onnx_model_path=Path(report["onnx"]["fp32_path"]),
                work_dir=out_root / "cpp_bench",
            )

    with open(out_root / "pipeline_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="SHVAAS Dual-Band InSAR Pipeline")
    parser.add_argument(
        "stage",
        choices=["ingest", "train", "smooth", "audit", "export", "cue", "all"],
        help="Pipeline stage to execute",
    )
    parser.add_argument("--aoi", default="joshimath", help="AOI key from configs/default.yaml (or 'all')")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML configuration")
    parser.add_argument("--no-sband", action="store_true", help="Skip Bhoonidhi S-band ingest")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    aois = list(cfg["aois"].keys()) if args.aoi == "all" else [args.aoi]

    for aoi in aois:
        if args.stage == "cue":
            rep = run_tip_and_cue_for_aoi(
                aoi_key=aoi,
                aoi_title=cfg["aois"][aoi]["name"],
                data_dir=Path(cfg["project"]["data_dir"]) / aoi,
                out_dir=Path(cfg["project"]["output_dir"]) / aoi,
            )
            print(f"=== SHVAAS [{aoi}] stage=cue ===")
            print(json.dumps(rep, indent=2))
            continue

        rep = run_aoi_pipeline(
            aoi_key=aoi,
            cfg=cfg,
            do_ingest=(args.stage in ("ingest", "all")),
            do_train=(args.stage in ("train", "all")),
            do_smooth=(args.stage in ("smooth", "all")),
            do_audit=(args.stage in ("audit", "all")),
            do_export=(args.stage in ("export", "all")),
            include_sband=not args.no_sband,
        )
        if args.stage == "all":
            rep["tip_and_cue"] = run_tip_and_cue_for_aoi(
                aoi_key=aoi,
                aoi_title=cfg["aois"][aoi]["name"],
                data_dir=Path(cfg["project"]["data_dir"]) / aoi,
                out_dir=Path(cfg["project"]["output_dir"]) / aoi,
            )
        print(f"=== SHVAAS [{aoi}] stage={args.stage} ===")
        print(json.dumps({k: v for k, v in rep.items() if k != "ingest"}, indent=2))


if __name__ == "__main__":
    main()
