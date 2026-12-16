# Session Handoff Checkpoint — `12_SHVAAS`

> *All 3 Phases Complete & Verified (`SPEC.md`, full Python + `C++17 / ONNX` implementation, live 3-AOI runs, `README.md`, and curated diagnostic visuals in `docs/figures/`).*

## Current State
- **Active Phase**: **Phase 3 Complete — Ready for Portfolio / GitHub Release**
- **Repo Root**: `/home/maverick/Research/8.AI+ML+DS+DL+NN/2_Projects/12_SHVAAS/`
- **Verification**:
  - `PYTHONPATH=src pytest -q` → **12 passed** (`test_physics.py`, `test_kalman_fdr.py`, `test_onnx_parity.py`, `test_cpp_parity.py`)
  - `ctest --test-dir cpp/build --output-on-failure` → **1/1 passed** (`shvaas_cpp_self_test`, `0.02s`)
  - Total cropped data footprint (`data/`): `< 25 MB` across all 3 live AOIs (streamed remotely from `~55+ GB` of raw ASF NISAR swaths).

## Verified Live 3-AOI Results (2025–2026 NISAR L-band `GUNW` + ISRO CartoDEM / Copernicus GLO-30)

| AOI | Pixels (`T×H×W`) | Tropo OOD RMS (Raw / MintPy / **PINN**) | PINN vs. MintPy | Dual-Use CCD Anomalies | C++17 Kalman Speedup (`0` PSD fail, `0.0` diff) | C++ ONNX Time |
|---|---:|---|---:|---:|---:|---:|
| **Joshimath (UK)** | `8×293×311` (`91,123`) | `16.9 / 20.4 / 14.5 mm` | **-29.0%** | `6,661 px (10.7%)` | **`30.4×`** (`210.6 ms` vs `6,401 ms`) | `59.2 ms` |
| **Delhi-NCR** | `8×295×320` (`94,400`) | `31.0 / 29.7 / 30.3 mm` *(2 tear epochs QA-dropped)* | `-2.0%` *(flat terrain)* | `5,289 px (6.2%)` | **`30.4×`** (`307.7 ms` vs `9,359 ms`) | `70.9 ms` |
| **Langtang/Rasuwa** | `8×293×319` (`93,467`) | `15.3 / 17.0 / 12.6 mm` | **-26.1%** | **`15,785 px (23.0%)`** | **`24.7×`** (`313.0 ms` vs `7,727 ms`) | `78.6 ms` |

- **Synthetic Calibration & FDR Audit**: `0` PSD failures, **`90.7%`** empirical velocity coverage (target `85–95%`), **`0.0%`** null false-alarm rate, **`100% / 100%`** injected slope-acceleration recall/precision.
- **ONNX Export**: FP32 drift `0.0001% – 0.0004%` (`PASS` on all AOIs); QDQ A16W8 INT8 drift `< 1%` on synthetic parity test and `0.003 – 0.018 rad` (`0.06 – 0.34 mm` LOS) on real 91K–94K pixel scenes.

## Implemented Files
- `configs/default.yaml`, `pyproject.toml`, `requirements.txt`, `.gitignore`
- `src/shvaas/ingest.py`: Remote HTTP-range HDF5 AOI cropping (`CachedHTTPRangeFile`), ISRO Bhoonidhi `CartoDEM 30m` + Copernicus GLO-30 COG fallback, single-GET Bhoonidhi S-band stream-crop-delete, optional MOSDAC `INSAT-3DR` IWV loader (`m_iwv` mask).
- `src/shvaas/physics.py`: Phase-to-LOS conversion, dominant connected-component gating, stable-bedrock masking, leak-free `4×4` spatial macro-blocks, planar orbital-ramp detrending, pair-to-cumulative LOS integration, stratified tropospheric prior.
- `src/shvaas/tropo_pinn.py`: PyTorch Tropospheric Residual PINN (`m_iwv` cloud dropout + Laplacian smoothness) & MintPy linear DEM baseline.
- `src/shvaas/kalman.py`: Vectorized `O(N)` Joseph-form Kalman filter + backward RTS smoother + BH/FDR (`q <= 0.05`) acceleration scanner + Dual-Use Median/MAD BH/FDR Coherence Change Detection (CCD).
- `src/shvaas/audit.py`, `src/shvaas/plots.py`: Spatial OOD evaluator, L-vs-S coherence benchmark, calibration/FDR audit, QGIS GeoTIFF/GeoJSON exporters, and diagnostic figures.
- `src/shvaas/export_onnx.py`, `src/shvaas/benchmark_cpp.py`: ONNX FP32 + Percentile QDQ A16W8 INT8 exporter & Python-vs-C++ parity benchmark.
- `cpp/CMakeLists.txt`, `cpp/src/shvaas_engine.cpp`: Native `C++17 / ONNX Runtime` CLI binary (`cpp/build/shvaas_infer`).
- `main.py` & `tests/` (`test_physics.py`, `test_kalman_fdr.py`, `test_onnx_parity.py`, `test_cpp_parity.py`).

## Optional Follow-Ups (Post-Phase 2)
- Run 1–2 live Bhoonidhi `NISAR_SSAR_GUNW` single-GET crops over Joshimath/Delhi-NCR (`crop_nisar_gunw_stream_local` is ready) to populate `04_l_vs_s_coherence.png`.
- Drop MOSDAC `INSAT-3DR` IWV files into `data/mosdac/<aoi>/` whenever MOSDAC credentials are configured to activate `m_iwv = 1` clear-sky epochs.
- Rotate Bhoonidhi password if not already rotated, and keep `.env` untracked (`.gitignore` already excludes `.env`).
