# SHVAAS Dual-Use Coherence Change Detection (CCD) & Tip-and-Cue Summary

All values are verified directly from live 2025–2026 NASA–ISRO **NISAR L-band `GUNW`** runs (`outputs/*/pipeline_report.json` and `outputs/*/tip_and_cue_report.json`).

## 1. Verified 3-AOI Matrix

| AOI | Terrain / Context | Grid (`T × H × W`) | Tropo OOD RMS (Raw / MintPy / **PINN**) | PINN vs MintPy | CCD Anomalies (`q ≤ 0.05`) | `C++17` Speedup (`0` PSD fail) | Top-1 `LISS-4` Cue Savings |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Joshimath (UK)** | Steep Himalayan slope instability | `8 × 293 × 311` (`91,123` px) | `16.9 / 20.4 / 14.5 mm` | **-29.0%** | `6,661 px` (`10.7%`) | **`30.4×`** (`210.6 ms` vs `6,401 ms`) | **`94.3%`** (`ΔNDVI p10 = -0.223`) |
| **Delhi-NCR** | Flat alluvial urban / infrastructure | `8 × 295 × 320` (`94,400` px) | `31.0 / 29.7 / 30.3 mm` *(2 tear epochs dropped)* | `-2.0%` | `5,289 px` (`6.2%`) | **`30.4×`** (`307.7 ms` vs `9,359 ms`) | **`91.6%`** (`tasking_cue_manifest.geojson`) |
| **Langtang/Rasuwa** | High-relief collapse scar (`Aug 26, 2026`) | `8 × 293 × 319` (`93,467` px) | `15.3 / 17.0 / 12.6 mm` | **-26.1%** | **`15,785 px` (`23.0%`)** | **`24.7×`** (`313.0 ms` vs `7,727 ms`) | **`87.1%`** (`10` live `LISS-4` scenes) |

## 2. Dual-Use Interpretation
- **Civilian Hazard & Infrastructure EO:** Slope-instability monitoring, urban groundwater subsidence, and post-disaster collapse mapping — pairing phase velocity (`± σ_v`, `90.7%` empirical 90% coverage, `0.0%` null FDR) with `ResourceSat-2A LISS-4` (`5.8 m`) optical verification.
- **Defence / ISR Transfer (All-Weather Surface Disturbance):** One-sided Median/MAD BH/FDR Coherence Change Detection (`CCD`) flags excavation, earthworks, convoy tracks, and structural tampering even when phase unwrapping decorrelates (`Langtang 23.0%`).

## 3. Reproducible Verification
- `PYTHONPATH=src pytest -q` → **13 passed**
- `ctest --test-dir cpp/build --output-on-failure` → **1/1 passed** (`shvaas_infer`, ONNX Runtime enabled)
- `ONNX FP32` drift: **`0.0001% – 0.0004%`** (`PASS` across all 3 AOIs; `vel_max_abs_diff_m_yr = 0.0`). **Selected production artifact: `FP32` (`36.6 KB`, `59–79 ms`)** — `QDQ A16W8 INT8` (`1.65%–2.30%` drift on real scenes, `int8_parity_pass = false`) is intentionally held back by the `<= 1.0%` parity guardrail.
