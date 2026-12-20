# SHVAAS Dual-Use CCD, Live `INSAT-3DR` IWV Ablation & Tip-and-Cue Summary

All values are verified directly from live 2025–2026 NASA–ISRO **NISAR L-band `GUNW`** + **ISRO MOSDAC `INSAT-3DR` Sounder L2B (`3RSND_L2B_SA1` `totH2O`)** runs.

## 1. Live `INSAT-3DR` IWV Ablation (Before vs. After)

| AOI | Live `INSAT-3DR` Epochs | PINN OOD RMS (No IWV) | **PINN OOD RMS (With `INSAT-3DR`)** | vs. Raw | **vs. MintPy** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Joshimath (UK)** | `3 / 8` | `14.5 mm` | **`12.61 mm`** (`-1.89 mm`) | **`-30.3%`** | **`-15.7%`** (`14.96 mm` MintPy) |
| **Delhi-NCR** | `1 / 8` | `30.3 mm` | **`26.38 mm`** (`-3.92 mm`) | **`-15.0%`** | **`-11.2%`** (`29.73 mm` MintPy) |
| **Langtang/Rasuwa** | `2 / 8` | `12.6 mm` | **`11.96 mm`** (`-0.64 mm`) | **`-21.7%`** | **`-29.7%`** (`17.01 mm` MintPy) |

*Key physics finding:* Adding live geostationary **`INSAT-3DR` `totH2O` IWV** improved **every single AOI**, cutting **Delhi-NCR** (flat alluvial terrain where elevation-only priors stall) by **`3.92 mm`** (`30.3 → 26.38 mm`, flipping from `+2.0%` worse than MintPy to **`-11.2%` better**).

## 2. Compiled `C++17`, ONNX Guardrail & Tip-and-Cue Matrix

| AOI | `C++17` Speedup (`0` PSD fail, `0.0` diff) | `C++17` ONNX | FP32 Drift (`PASS`) | INT8 Drift (Rejected `>1.0%`) | Top-1 Cue Savings |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Joshimath (UK)** | **`36.9×`** (`194.7 ms` vs `7,179 ms`) | `60.5 ms` | **`0.00007%`** | `1.52%` | **`94.3%`** (`ISRO LISS-4`, `ΔNDVI p10 = -0.223`) |
| **Delhi-NCR** | **`34.2×`** (`222.2 ms` vs `7,603 ms`) | `59.4 ms` | **`0.00038%`** | `4.61%` | **`91.6%`** (`ISRO LISS-4`, `ΔNDVI p10 = -0.016`) |
| **Langtang/Rasuwa** | **`149.3×`** (`195.0 ms` vs `29,117 ms`) | `54.1 ms` | **`0.00009%`** | `1.82%` | **`87.1%`** (`ISRO LISS-4` `pre=2026-09-28 → post=2026-10-22`, `ΔNDVI NaN` cloud/nodata) |

- **Selected edge artifact:** `ONNX FP32` (`36.6 KB`, `54–61 ms`, `<= 0.00038%` drift). `QDQ A16W8 INT8` is intentionally held back by the `<= 1.0%` parity guardrail.
- **Verification:** `PYTHONPATH=src pytest -q` → **13 passed** · `ctest --test-dir cpp/build` → **1/1 passed** (`shvaas_infer`, ONNX Runtime enabled).
