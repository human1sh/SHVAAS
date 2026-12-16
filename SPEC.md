# Project Specification: SHVAAS

> *SHVAAS (श्वास — "Earth's breath"): Physics-Informed Dual-Band InSAR Deformation, Tropospheric Denoising & State-Space Early Warning over India using Sovereign ISRO / NASA–ISRO Data.*

## 1. Objective & Scope
- **Goal**: Build a physics-constrained InSAR time-series monitoring and acceleration-alerting system over high-risk Indian terrain (**Joshimath**, Uttarakhand and **Delhi-NCR**; plus retrospective validation on **Langtang/Rasuwa**, Nepal `Aug 26, 2026`) by fusing **NISAR L-band** (`GUNW`, ASF), **NISAR S-band** (`NISAR_SSAR_GUNW`, ISRO Bhoonidhi), **ISRO CartoDEM 30m** (Bhoonidhi), and **ISRO INSAT-3DR Water Vapor / IWV** (MOSDAC)—without raw SLC focusing.
- **Success Criteria**:
  1. **Tropospheric RMS Reduction (Leak-Free Spatial OOD)**: Reduce residual phase RMS on held-out stable bedrock macro-blocks by `>= 25%` vs. uncorrected `GUNW` and beat a `MintPy`-style linear DEM-only tropospheric correction across both clear and cloudy monsoon epochs.
  2. **Cross-Band Physics Benchmark**: Quantify L-band (`~23.8 cm`) vs. S-band (`~9.4 cm`) coherence retention and valid unwrapped pixel fraction across vegetated Himalayan slopes vs. urban Delhi-NCR (`Jul–Dec 2026` overlap).
  3. **Calibrated State-Space Uncertainty & FDR Changepoints**: Achieve symmetric positive-definite `O(N)` Joseph-form Kalman covariance (`0` PSD failures across all pixels), calibrated velocity uncertainty (`90%` empirical coverage `85–95%` on synthetic/stable holdouts), and BH/FDR-controlled (`q <= 0.05`) acceleration alerts that suppress spurious monsoon alarms while catching injected/monsoon-onset slope accelerations.
  4. **Deterministic `C++17 / ONNX` Runtime**: Export the tropospheric residual PINN to `ONNX FP32/INT8` (`<= 1%` phase-RMS drift) and execute the full per-pixel `O(N)` Joseph-form Kalman smoother + FDR scanner in native `C++17` at `>= 5x` speedup over pure Python on CPU (`6.9 GiB` RAM safe).
- **Non-Goals**:
  - Raw Level-0/Level-1 SLC focusing, burst stitching, or manual phase unwrapping from scratch (`EOS-04` has no public `SLC`/`GUNW` interferograms on Bhoonidhi; `GUNW` Level-2 unwrapped HDF5s are the entry point).
  - Real-time short-term weather/black-ice road forecasting (e.g., hourly snow/icing on Ladakh passes).
  - Modifying or duplicating `9_PRAVAAH` (point air-quality PINN).

## 2. Architecture & Data Flow
- **Inputs / Data (AOI-cropped on ingest to `~30 x 30 km` boxes; `< 2 GB` total disk footprint)**:
  - **NISAR L-band `GUNW` (HDF5 via ASF / Earthdata)**: Unwrapped phase (`unwrappedPhase`), coherence (`coherenceMagnitude`), connected components (`connectedComponents`), and ionospheric phase screen (`ionosphericPhaseScreen`). Verified live availability: **104** granules over Joshimath (`2025-11-17 -> 2026-12-07`), **71** over Delhi-NCR (`2025-11-17 -> 2026-12-10`), **62** over Langtang/Rasuwa (`2025-11-25 -> 2026-12-05`).
  - **NISAR S-band `NISAR_SSAR_GUNW` (HDF5 via ISRO Bhoonidhi STAC)**: Verified **22** granules over Joshimath (`2026-07-08 -> 2026-12-11`), **9** over Delhi-NCR (`2026-09-13 -> 2026-11-16`).
  - **ISRO `CartoSat-1_PAN_CartoDEM_30m` (GeoTIFF via Bhoonidhi)**: Elevation $z_{\text{DEM}}$ and derived slope/aspect gradients $\nabla z$.
  - **ISRO `INSAT-3DR` Water Vapor / IWV (HDF5/NetCDF via MOSDAC)**: Co-located column moisture prior (with explicit availability mask `m_iwv in {0, 1}` for cloudy monsoon passes).
  - **External Sanity Checks**: CGWB Delhi-NCR groundwater-level trends and published Joshimath / Aug-26 Langtang hazard records.
- **Core Logic / Equations**:
  1. **Phase-to-LOS & Quality Gating**:
     $$d_{\text{LOS}}(x,y,t) = -\frac{\lambda}{4\pi}\left(\Delta\phi_{\text{unw}}(x,y,t) - \Delta\phi_{\text{iono}}(x,y,t)\right)$$
     masked to pixels with $\gamma \ge \gamma_{\min}$ and `connectedComponents > 0`, with $\lambda_L \approx 0.238\text{ m}$ and $\lambda_S \approx 0.094\text{ m}$.
  2. **Tropospheric Delay Physics Prior + Residual PINN**:
     $$\hat{\phi}_{\text{tropo}}(x,y,t) = \alpha_t z_{\text{DEM}}(x,y) + \beta_t\, m_{\text{iwv}}\,\text{IWV}(x,y,t) + f_\theta\!\left(x, y, z_{\text{DEM}}, \|\nabla z\|, m_{\text{iwv}}\text{IWV}, t\right)$$
     Trained exclusively on **high-coherence stable bedrock macro-blocks** (no deforming target leakage) with Huber loss, spatial Laplacian smoothness penalty $\lambda_{\text{smooth}} \|\nabla^2 \hat{\phi}_{\text{tropo}}\|_2^2$, and stochastic `m_iwv` dropout so cloudy epochs degrade gracefully to `CartoDEM` elevation-stratified delay alone.
  3. **Per-Pixel `$O(N)$` Joseph-Form Kalman Smoother**:
     Epoch-wise displacement state $\mathbf{x}_k = [d_k, v_k, a_{\sin,k}, a_{\cos,k}]^\top$ with coherence-weighted observation noise $R_k(\gamma_k)$ and Joseph-form covariance update:
     $$P_{k|k} = (I - K_k H_k) P_{k|k-1} (I - K_k H_k)^\top + K_k R_k K_k^\top$$
     followed by backward RTS smoothing to produce per-pixel velocity $v(x,y)$, displacement trajectory $d(x,y,t)$, and calibrated posterior standard deviations $(\sigma_d, \sigma_v)$.
  4. **BH/FDR Acceleration Changepoint Detection**:
     Compute standardized innovation / slope-change statistics $Z_i(t)$ across valid pixels, control False Discovery Rate at $q \le 0.05$ via Benjamini–Hochberg, and apply spatial connected-component filtering to suppress single-pixel speckle/unwrapping outliers.
- **Outputs**:
  - AOI-aligned **LOS Velocity & Calibrated Uncertainty GeoTIFFs** (`mm/yr` + `± σ_v`), **Tropospheric Correction Residual Diagnostics**, **L- vs. S-band Coherence Comparison Panels**, and **FDR Changepoint Alert GeoJSON/QGIS Layers**.
  - Compiled **`C++17 / ONNX Runtime`** CLI engine (`shvaas_infer`) + parity & benchmark JSON reports.

## 3. File Map & Verification
- `configs/default.yaml`: AOI bounding boxes (Joshimath, Delhi-NCR, Langtang/Rasuwa), quality thresholds, spatial macro-block split geometry, model/Kalman hyperparameters, and ONNX settings.
- `src/shvaas/ingest.py`: ASF (`earthaccess`/`asf_search`), Bhoonidhi STAC (`NISAR_SSAR_GUNW`, `CartoDEM`), and MOSDAC (`INSAT-3DR`) AOI-cropped streaming ingest + coherence/component masking.
- `src/shvaas/physics.py`: Wavelength conversion, ionospheric screening, `CartoDEM` + `INSAT-3DR` stratified tropospheric delay prior, and stability-mask heuristics.
- `src/shvaas/tropo_pinn.py`: PyTorch Tropospheric Residual PINN (`m_iwv` dropout + Laplacian smoothness) and `MintPy`-style linear DEM baseline.
- `src/shvaas/kalman.py`: Vectorized `$O(N)$` Joseph-form Kalman filter + RTS smoother + BH/FDR changepoint detector.
- `src/shvaas/audit.py`: Leak-free spatial macro-block cross-validation on stable terrain, C/S-vs-L-band coherence evaluation, calibration/CRPS/coverage checks, and Langtang/CGWB sanity audits.
- `src/shvaas/export_onnx.py`: `ONNX FP32` & dynamic `INT8` export + parity verifier (`<= 1%` drift).
- `cpp/CMakeLists.txt`, `cpp/src/shvaas_engine.cpp`: Native `C++17` ONNX Runtime + Joseph-form Kalman + BH/FDR changepoint scanner + latency benchmark.
- `main.py`: Reproducible end-to-end CLI (`ingest`, `train`, `smooth`, `audit`, `export`, `all`).
- `tests/test_physics.py`, `tests/test_kalman_fdr.py`, `tests/test_onnx_parity.py`: Unit, PSD-invariant, leakage, and ONNX parity suite — verified with `pytest -q` and `ctest --output-on-failure`.
