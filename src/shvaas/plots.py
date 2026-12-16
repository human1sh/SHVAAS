"""Diagnostic plots for SHVAAS: LOS velocity/uncertainty, tropospheric residuals, and L-vs-S coherence."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_velocity_and_alerts_panel(
    out_path: Path,
    velocity_m_yr: np.ndarray,
    sigma_v_m_yr: np.ndarray,
    alert_mask: np.ndarray,
    aoi_title: str,
) -> None:
    """Save 3-panel figure: LOS velocity (mm/yr), posterior uncertainty sigma_v (mm/yr), and FDR alerts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vel_mm = velocity_m_yr * 1000.0
    sig_mm = sigma_v_m_yr * 1000.0

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=140)
    vmax = float(np.nanpercentile(np.abs(vel_mm), 98)) if np.any(np.isfinite(vel_mm)) else 30.0
    vmax = max(vmax, 10.0)

    im0 = axes[0].imshow(vel_mm, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0].set_title(f"{aoi_title}: LOS Velocity (mm/yr)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(sig_mm, cmap="viridis")
    axes[1].set_title("Posterior Uncertainty σ_v (mm/yr)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(vel_mm, cmap="gray", vmin=-vmax, vmax=vmax, alpha=0.6)
    ys, xs = np.nonzero(alert_mask)
    if xs.size > 0:
        axes[2].scatter(xs, ys, s=4, c="red", label=f"FDR alerts ({xs.size} px)")
        axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set_title("BH/FDR (q ≤ 0.05) Acceleration Alerts")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def save_tropo_diagnostics_panel(
    out_path: Path,
    raw_phase_2d: np.ndarray,
    mintpy_res_2d: np.ndarray,
    pinn_res_2d: np.ndarray,
    aoi_title: str,
) -> None:
    """Save 3-panel tropospheric residual comparison (Raw vs MintPy DEM vs SHVAAS PINN)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=140)
    vlim = float(np.nanpercentile(np.abs(raw_phase_2d), 98)) if np.any(np.isfinite(raw_phase_2d)) else 3.0
    vlim = max(vlim, 1.0)

    panels = [
        (raw_phase_2d, "Uncorrected GUNW Phase (rad)"),
        (mintpy_res_2d, "MintPy Linear DEM Residual (rad)"),
        (pinn_res_2d, "SHVAAS Tropo-PINN Residual (rad)"),
    ]
    for ax, (arr, title) in zip(axes, panels):
        im = ax.imshow(arr, cmap="RdBu_r", vmin=-vlim, vmax=vlim)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"{aoi_title}: Tropospheric Denoising Comparison", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_l_vs_s_coherence_panel(
    out_path: Path,
    l_mean_coh: np.ndarray,
    s_mean_coh: np.ndarray,
    aoi_title: str,
) -> None:
    """Save L-band (~23.8 cm) vs S-band (~9.4 cm) temporal mean coherence comparison panel."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=140)

    im0 = axes[0].imshow(l_mean_coh, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[0].set_title("NISAR L-band (~23.8 cm) Mean γ")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(s_mean_coh, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[1].set_title("NISAR S-band (~9.4 cm) Mean γ")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    diff = l_mean_coh - s_mean_coh
    im2 = axes[2].imshow(diff, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    axes[2].set_title("L-band minus S-band Δγ")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"{aoi_title}: Dual-Band Coherence Survival", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_ccd_anomalies_panel(
    out_path: Path,
    mean_coh: np.ndarray,
    max_drop_z: np.ndarray,
    ccd_alert_mask: np.ndarray,
    aoi_title: str,
) -> None:
    """Save Dual-Use Coherence Change Detection (CCD) panel: baseline coherence, drop z-score, FDR clusters."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=140)

    im0 = axes[0].imshow(mean_coh, cmap="inferno", vmin=0.0, vmax=1.0)
    axes[0].set_title("Baseline Temporal Mean γ")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(max_drop_z, cmap="magma", vmin=0.0, vmax=5.0)
    axes[1].set_title("Peak Coherence Drop Z-Score")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(mean_coh, cmap="gray", vmin=0.0, vmax=1.0, alpha=0.75)
    ys, xs = np.nonzero(ccd_alert_mask)
    if xs.size > 0:
        axes[2].scatter(xs, ys, s=4, c="cyan", label=f"CCD clusters ({xs.size} px)")
        axes[2].legend(loc="upper right", fontsize=8)
    axes[2].set_title("Dual-Use BH/FDR CCD Anomalies")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(f"{aoi_title}: All-Weather SAR Coherence Change Detection (CCD)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

