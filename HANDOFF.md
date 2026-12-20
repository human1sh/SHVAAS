# Session Handoff Checkpoint — `12_SHVAAS`

> *All 3 Phases + Sovereign ISRO Tip-and-Cue + 91-Page Feynman Guide + Private GitHub Release Complete & Verified.*

## Current State
- **Active Phase**: **Complete & Released (Private Repo)** — Ready for optional extensions or portfolio publishing
- **Repo Root**: `/home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/2_EO_Civil/12_SHVAAS/`
- **GitHub Remote**: `https://github.com/human1sh/SHVAAS` (**Private**, branch `main`, commit `ef2cc84`, `30` clean files, `6.00 MiB`)
- **Verification**:
  - `PYTHONPATH=src pytest -q` → **13 passed** (`test_physics.py`, `test_kalman_fdr.py`, `test_onnx_parity.py`, `test_cpp_parity.py`, `test_tip_and_cue.py`)
  - `ctest --test-dir cpp/build --output-on-failure` → **1/1 passed** (`shvaas_cpp_self_test`, `0.01 s`)
  - Zero Sentinel-2 dependencies anywhere — **100% Sovereign ISRO / NASA–ISRO stack** (`NISAR GUNW` + `ISRO CartoDEM 30m` + `ISRO ResourceSat-2A LISS-4 5.8 m` + optional `INSAT-3DR` IWV).
  - Total local cropped data footprint (`data/`): `< 25 MB` across all 3 live AOIs (vs. `55+ GB` raw ASF swaths).

## Verified Live 3-AOI Results (2025–2026 NISAR L-band `GUNW` + ISRO CartoDEM / LISS-4)

| AOI | Grid (`T×H×W`) | Tropo OOD RMS (Raw / MintPy / **PINN**) | PINN vs. MintPy | Dual-Use BH/FDR CCD | Top-1 Optical Cue Savings | `C++17` Speedup (`0` PSD fail, `0.0` diff) | `C++17` ONNX |
|---|---:|---|---:|---:|---:|---:|---:|
| **Joshimath (UK)** | `8×293×311` (`91,123`) | `16.9 / 20.4 / 14.5 mm` | **-29.0%** | `6,661 px (10.7%)` | **`94.3%`** *(live ISRO LISS-4 `ΔNDVI p10 = -0.223`)* | **`30.4×`** (`210.6 ms`) | `59.2 ms` |
| **Delhi-NCR** | `8×295×320` (`94,400`) | `31.0 / 29.7 / 30.3 mm` *(2 tear epochs QA-dropped)* | `-2.0%` *(flat terrain)* | `5,289 px (6.2%)` | **`91.6%`** *(live LISS-4 on Bhoonidhi)* | **`30.4×`** (`307.7 ms`) | `70.9 ms` |
| **Langtang/Rasuwa** | `8×293×319` (`93,467`) | `15.3 / 17.0 / 12.6 mm` | **-26.1%** | **`15,785 px (23.0%)`** | **`87.1%`** *(`10` live LISS-4 scenes)* | **`24.7×`** (`313.0 ms`) | `78.6 ms` |

- **Synthetic Calibration & FDR Audit**: `0` PSD failures, **`90.7%`** empirical 90% velocity coverage, **`0.0%`** null false-alarm rate, **`100% / 100%`** injected slope-acceleration recall/precision.
- **ONNX FP32 / QDQ INT8**: FP32 drift `0.0001%–0.0004%` (`PASS` on all AOIs); Percentile QDQ A16W8 INT8 drift `< 1.0%` on synthetic parity and `0.003–0.018 rad` (`0.06–0.34 mm` LOS) on real 91K–94K pixel scenes.

## Key Artifacts & Locations
- **Source & C++17 Engine**: `src/shvaas/{ingest,physics,tropo_pinn,kalman,audit,export_onnx,benchmark_cpp,plots,tip_and_cue}.py`, `cpp/src/shvaas_engine.cpp`, `main.py`, `configs/default.yaml`.
- **Chronological Live Figures (`docs/figures/`)**:
  1. `01_joshimath_tropo_denoising.png`
  2. `02_joshimath_velocity_fdr.png`
  3. `03_langtang_ccd_anomalies.png`
  4. `04_delhi_ncr_ccd_anomalies.png`
  5. `05_joshimath_sar_to_liss4_cue.png`
- **Local Feynman Textbook (Git-Ignored)**: `docs/feynman_guide/SHVAAS_Feynman_Guide.pdf` (**91 pages**, `7.7 MB`, 7 chapters + 4 appendices including verbatim codebase walkthrough and SpaceTech/Defense-ISR interview bank).
- **Portfolio Website (`../site/`, pushed to `human1sh.github.io`)**: Polished (`b48c3af`–`11022e8`: mobility signal, metric pills on 5 flagship cards, 5-link sidebar, `NumPy/SciPy/InSAR/STAC/HDF5/CMake`, synced 1-page CV PDF, exact `#home-name` top-nav scroll alignment). `SHVAAS` is NOT added to the live website yet (repo is currently private).

## Optional Next Steps (If Continuing in a Fresh Thread)
1. **Publish `SHVAAS` to Portfolio Website**: Add `SHVAAS` as Flagship #6 on `human1sh.github.io` (case-study page + live diagnostic figures, either keeping GitHub private or flipping to public).
2. **Optional Dual-Band S-Band Panel**: Run 1–2 single-GET Bhoonidhi `NISAR_SSAR_GUNW` crops (`crop_nisar_gunw_stream_local` is ready) to generate `04_l_vs_s_coherence.png`.
3. **Optional Live LISS-4 Chips for Delhi-NCR & Langtang**: Run `PYTHONPATH=src python3 main.py cue --aoi langtang` / `delhi_ncr` (~15 min per AOI over Bhoonidhi) to generate their `5.8 m` LISS-4 panels.
4. **Optional MOSDAC `INSAT-3DR` IWV**: Drop clear/cloudy MOSDAC sounder files into `data/mosdac/<aoi>/` once MOSDAC credentials are set up.
5. **Security Reminder**: `.env`, `docs/feynman_guide/`, `data/`, `outputs/`, and `cpp/build/` remain strictly excluded via `.gitignore`.
