#!/usr/bin/env python3
"""Plug-and-play GNSS / published-rate deformation validator for SHVAAS.

Usage (the moment an independent GNSS or published InSAR rate CSV is available):
    python3 scripts/validate_gnss_reference.py \
        --gnss-csv data/external/gnss_rates.csv \
        --vel-tif outputs/joshimath/velocity_mm_yr.tif \
        --sigma-tif outputs/joshimath/sigma_v_mm_yr.tif

Expected CSV columns: station_id, lat, lon, ref_vel_mm_yr, ref_sigma_mm_yr (optional)
Outputs: bias, MAE, RMSE, Pearson/Spearman correlation, and 90%/95% CI coverage.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate SHVAAS LOS velocity GeoTIFF against independent GNSS rates.")
    ap.add_argument("--gnss-csv", type=Path, required=False)
    ap.add_argument("--vel-tif", type=Path, required=False)
    ap.add_argument("--sigma-tif", type=Path, default=None)
    ap.add_argument("--synthetic-demo", action="store_true", help="Run a randomized synthetic smoke test (NOT real validation).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--inspect", action="store_true", help="Print sample per-station rows.")
    ap.add_argument("--out-json", type=Path, default=Path("outputs/gnss_validation.json"))
    args = ap.parse_args()

    from scipy.stats import pearsonr, spearmanr

    if args.synthetic_demo:
        rng = np.random.default_rng(args.seed)
        n = 12
        refs = rng.normal(-8.0, 12.0, n)
        ref_sig = rng.uniform(1.0, 3.0, n)
        sigmas = rng.uniform(2.0, 5.0, n)
        preds = refs + rng.normal(0.5, 4.0, n)
        valid = np.ones(n, dtype=bool)
        data_mode = "SYNTHETIC_SMOKE_TEST_NOT_REAL_VALIDATION"
        src_label = f"synthetic_seed_{args.seed}"
        tif_label = "synthetic_velocity_field"
    else:
        if args.gnss_csv is None or args.vel_tif is None:
            ap.error("--gnss-csv and --vel-tif are required unless --synthetic-demo is set.")
        import rasterio
        from rasterio.warp import transform

        rows = []
        with args.gnss_csv.open("r", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                rows.append(
                    {
                        "station_id": str(r.get("station_id", "")),
                        "lat": float(r["lat"]),
                        "lon": float(r["lon"]),
                        "ref_vel": float(r["ref_vel_mm_yr"]),
                        "ref_sigma": float(r["ref_sigma_mm_yr"]) if r.get("ref_sigma_mm_yr") not in (None, "") else 0.0,
                    }
                )
        if len(rows) < 3:
            raise ValueError(f"Need at least 3 GNSS/reference points, got {len(rows)}.")

        lats = [r["lat"] for r in rows]
        lons = [r["lon"] for r in rows]
        with rasterio.open(args.vel_tif) as ds:
            xs, ys = transform("EPSG:4326", ds.crs, lons, lats)
            preds = np.array([float(v[0]) for v in ds.sample(zip(xs, ys))], dtype=np.float64)

        sigmas = np.full(len(rows), np.nan, dtype=np.float64)
        if args.sigma_tif is not None and args.sigma_tif.exists():
            with rasterio.open(args.sigma_tif) as ds_s:
                xs_s, ys_s = transform("EPSG:4326", ds_s.crs, lons, lats)
                sigmas = np.array([float(v[0]) for v in ds_s.sample(zip(xs_s, ys_s))], dtype=np.float64)

        refs = np.array([r["ref_vel"] for r in rows], dtype=np.float64)
        ref_sig = np.array([r["ref_sigma"] for r in rows], dtype=np.float64)
        valid = np.isfinite(preds) & np.isfinite(refs)
        if valid.sum() < 3:
            raise ValueError(f"Fewer than 3 valid overlapping points ({int(valid.sum())}).")
        data_mode = "REAL_EXTERNAL_REFERENCE"
        src_label = str(args.gnss_csv)
        tif_label = str(args.vel_tif)

    err = preds[valid] - refs[valid]
    bias = float(np.mean(err))
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    pr = float(pearsonr(preds[valid], refs[valid]).statistic)
    sr = float(spearmanr(preds[valid], refs[valid]).statistic)

    cov90 = cov95 = None
    if np.isfinite(sigmas[valid]).all():
        comb = np.sqrt(sigmas[valid] ** 2 + ref_sig[valid] ** 2)
        cov90 = round(float(np.mean(np.abs(err) <= 1.6449 * comb)), 4)
        cov95 = round(float(np.mean(np.abs(err) <= 1.96 * comb)), 4)

    payload = {
        "data_mode": data_mode,
        "gnss_csv": src_label,
        "vel_tif": tif_label,
        "n_stations_valid": int(valid.sum()),
        "bias_mm_yr": round(bias, 3),
        "mae_mm_yr": round(mae, 3),
        "rmse_mm_yr": round(rmse, 3),
        "pearson_r": round(pr, 4),
        "spearman_rho": round(sr, 4),
        "coverage_90": cov90,
        "coverage_95": cov95,
        "note": "Evaluates final LOS displacement velocity (not intermediate tropospheric RMS).",
    }
    if args.inspect:
        payload["sample_rows"] = [
            {"idx": int(i), "ref_mm_yr": round(float(refs[i]), 2), "pred_mm_yr": round(float(preds[i]), 2), "err_mm_yr": round(float(preds[i] - refs[i]), 2)}
            for i in range(min(5, len(refs)))
        ]
    if not args.synthetic_demo:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
