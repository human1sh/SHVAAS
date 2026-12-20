"""All-Weather SAR -> Sovereign ISRO ResourceSat-2A LISS-4 (5.8 m) Tip-and-Cue Tasking & Verification."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from scipy.ndimage import label as nd_label

from shvaas.ingest import BHOONIDHI_BASE, get_bhoonidhi_token


LISS4_COLLECTION = "ResourceSat-2A_LISS4-MX70_L2"


def extract_tasking_cues(
    alert_mask: np.ndarray,
    score_map: np.ndarray,
    peak_epoch_idx: np.ndarray,
    dates: List[str],
    grid: Dict[str, Any],
    top_k: int = 5,
    pad_m: float = 600.0,
) -> Dict[str, Any]:
    """Cluster BH/FDR SAR anomalies into prioritized WGS84 tasking polygons for ISRO LISS-4 cueing."""
    h, w = alert_mask.shape
    structure = np.ones((3, 3), dtype=int)
    labeled, n_comp = nd_label(alert_mask, structure=structure)

    transform = rasterio.Affine(*grid["transform"])
    tf_to_wgs = Transformer.from_crs(f"EPSG:{grid['epsg']}", "EPSG:4326", always_xy=True)
    res_m = float(grid["resolution_m"])
    aoi_area_km2 = (h * w * res_m * res_m) / 1e6

    raw_clusters: List[Dict[str, Any]] = []
    for cid in range(1, n_comp + 1):
        ys, xs = np.nonzero(labeled == cid)
        if ys.size == 0:
            continue
        scores = score_map[ys, xs]
        finite_scores = scores[np.isfinite(scores)]
        mean_z = float(np.mean(finite_scores)) if finite_scores.size else 0.0
        max_z = float(np.max(finite_scores)) if finite_scores.size else 0.0

        eps = peak_epoch_idx[ys, xs]
        eps = eps[eps >= 0]
        peak_ep = int(np.bincount(eps).argmax()) if eps.size else -1
        trigger_date = dates[peak_ep] if 0 <= peak_ep < len(dates) else (dates[-1] if dates else "2026-08-26")

        r0, r1 = int(ys.min()), int(ys.max())
        c0, c1 = int(xs.min()), int(xs.max())
        x_ul, y_ul = transform @ (c0, r0)
        x_lr, y_lr = transform @ (c1 + 1, r1 + 1)
        ux_min, ux_max = min(x_ul, x_lr) - pad_m, max(x_ul, x_lr) + pad_m
        uy_min, uy_max = min(y_ul, y_lr) - pad_m, max(y_ul, y_lr) + pad_m

        lons, lats = tf_to_wgs.transform(
            [ux_min, ux_max, ux_max, ux_min, ux_min],
            [uy_min, uy_min, uy_max, uy_max, uy_min],
        )
        bbox_lonlat = [float(min(lons)), float(min(lats)), float(max(lons)), float(max(lats))]
        cx, cy = 0.5 * (ux_min + ux_max), 0.5 * (uy_min + uy_max)
        clon, clat = tf_to_wgs.transform(cx, cy)

        area_km2 = float(ys.size * res_m * res_m / 1e6)
        cue_box_area_km2 = float(((ux_max - ux_min) * (uy_max - uy_min)) / 1e6)
        priority_score = float(ys.size * mean_z)

        raw_clusters.append({
            "cluster_pixels": int(ys.size),
            "area_km2": area_km2,
            "cue_box_area_km2": cue_box_area_km2,
            "mean_drop_z": mean_z,
            "max_drop_z": max_z,
            "priority_score": priority_score,
            "trigger_date": trigger_date,
            "pixel_bbox": [r0, c0, r1, c1],
            "utm_bbox": [float(ux_min), float(uy_min), float(ux_max), float(uy_max)],
            "bbox_lonlat": bbox_lonlat,
            "centroid_lonlat": [float(clon), float(clat)],
            "polygon_coords": [[[float(lo), float(la)] for lo, la in zip(lons, lats)]],
        })

    compact = [c for c in raw_clusters if c["cue_box_area_km2"] <= 0.25 * aoi_area_km2]
    ranked = sorted(compact if compact else raw_clusters, key=lambda d: d["priority_score"], reverse=True)[:top_k]

    features = []
    total_cued_km2 = 0.0
    for rank_idx, c in enumerate(ranked, start=1):
        c["priority_rank"] = rank_idx
        total_cued_km2 += c["cue_box_area_km2"]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": c["polygon_coords"]},
            "properties": {
                "priority_rank": rank_idx,
                "trigger_date": c["trigger_date"],
                "cluster_pixels": c["cluster_pixels"],
                "area_km2": round(c["area_km2"], 4),
                "cue_box_area_km2": round(c["cue_box_area_km2"], 4),
                "mean_drop_z": round(c["mean_drop_z"], 3),
                "max_drop_z": round(c["max_drop_z"], 3),
                "priority_score": round(c["priority_score"], 2),
                "centroid_lonlat": c["centroid_lonlat"],
                "recommended_sensors": [
                    "ISRO ResourceSat-2A LISS-4 (5.8m NIR/R/G)",
                    "ISRO ResourceSat-2A LISS-3 (23.5m SWIR)",
                    "Hyperspectral/MWIR",
                ],
            },
        })

    top1_savings_pct = (
        100.0 * (1.0 - min(ranked[0]["cue_box_area_km2"], aoi_area_km2) / max(aoi_area_km2, 1e-6))
        if ranked
        else 100.0
    )
    all_cues_savings_pct = 100.0 * (1.0 - min(total_cued_km2, aoi_area_km2) / max(aoi_area_km2, 1e-6))

    return {
        "aoi_area_km2": float(aoi_area_km2),
        "n_total_clusters": int(len(raw_clusters)),
        "n_cued_clusters": int(len(ranked)),
        "top1_tasking_bandwidth_savings_pct": float(top1_savings_pct),
        "topk_tasking_bandwidth_savings_pct": float(all_cues_savings_pct),
        "cues": ranked,
        "geojson": {"type": "FeatureCollection", "features": features},
    }


def _search_bhoonidhi_liss4(
    token: str,
    centroid_lonlat: List[float],
    limit: int = 30,
) -> List[Dict[str, Any]]:
    """Query ISRO Bhoonidhi STAC for ResourceSat-2A LISS-4 (5.8 m) scenes covering centroid_lonlat."""
    r = requests.post(
        f"{BHOONIDHI_BASE}/data/search",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "collections": [LISS4_COLLECTION],
            "intersects": {"type": "Point", "coordinates": centroid_lonlat},
            "limit": limit,
        },
        timeout=45,
    )
    r.raise_for_status()
    feats = r.json().get("features", [])
    items = []
    for f in feats:
        props = f.get("properties", {})
        dt_str = str(props.get("datetime", ""))[:10]
        if len(dt_str) != 10:
            continue
        if str(props.get("Online", "Y")).upper() != "Y":
            continue
        items.append({"id": f["id"], "date": dt_str})
    # Deduplicate by date and sort chronologically
    by_date = {it["date"]: it for it in items}
    return [by_date[d] for d in sorted(by_date.keys())]


def _download_and_crop_liss4_chip(
    token: str,
    scene_id: str,
    scene_date: str,
    utm_bbox: List[float],
    dst_epsg: int,
    work_dir: Path,
    chip_size: int = 256,
) -> Dict[str, Any]:
    """Download ISRO LISS-4 zip from Bhoonidhi, crop Green/Red/NIR to cue box at 5.8m, delete zip."""
    work_dir.mkdir(parents=True, exist_ok=True)
    zip_path = work_dir / f"{scene_id}.zip"
    url = f"{BHOONIDHI_BASE}/download?id={scene_id}&collection={LISS4_COLLECTION}"

    xmin, ymin, xmax, ymax = utm_bbox
    dst_transform = from_bounds(xmin, ymin, xmax, ymax, chip_size, chip_size)
    bands: Dict[str, np.ndarray] = {}

    try:
        with requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=600) as r:
            r.raise_for_status()
            with open(zip_path, "wb") as fh:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        fh.write(chunk)

        band_map = {"green": "BAND2.tif", "red": "BAND3.tif", "nir": "BAND4.tif"}
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            for bkey, suffix in band_map.items():
                match = next((n for n in names if n.upper().endswith(suffix.upper())), None)
                if match is None:
                    raise KeyError(f"Missing {suffix} in LISS-4 bundle {scene_id}")
                tif_path = work_dir / f"{scene_id}_{suffix}"
                with zf.open(match) as src_f, open(tif_path, "wb") as out_f:
                    out_f.write(src_f.read())
                try:
                    dst = np.full((chip_size, chip_size), np.nan, dtype=np.float32)
                    with rasterio.open(tif_path) as src:
                        reproject(
                            source=rasterio.band(src, 1),
                            destination=dst,
                            src_transform=src.transform,
                            src_crs=src.crs,
                            dst_transform=dst_transform,
                            dst_crs=CRS.from_epsg(dst_epsg),
                            resampling=Resampling.bilinear,
                            src_nodata=0,
                            dst_nodata=np.nan,
                        )
                    dst = np.where(dst <= 0.0, np.nan, dst).astype(np.float32)
                    bands[bkey] = dst
                finally:
                    tif_path.unlink(missing_ok=True)
    finally:
        zip_path.unlink(missing_ok=True)

    denom = bands["nir"] + bands["red"]
    ndvi = np.where(np.abs(denom) > 1e-5, (bands["nir"] - bands["red"]) / denom, np.nan)
    return {
        "id": scene_id,
        "date": scene_date,
        "bands": bands,
        "ndvi": ndvi.astype(np.float32),
    }


def fetch_isro_liss4_verification_pair(
    cue: Dict[str, Any],
    dst_epsg: int,
    work_dir: Path,
    chip_size: int = 256,
) -> Optional[Dict[str, Any]]:
    """Fetch pre- and post-trigger ISRO ResourceSat-2A LISS-4 (5.8 m) chips for a cued SAR cluster."""
    token = get_bhoonidhi_token()
    scenes = _search_bhoonidhi_liss4(token, cue["centroid_lonlat"], limit=30)
    if len(scenes) < 2:
        return None

    trig_dt = datetime.strptime(cue["trigger_date"], "%Y-%m-%d")
    pre_cands = [s for s in scenes if datetime.strptime(s["date"], "%Y-%m-%d") < trig_dt]
    post_cands = [s for s in scenes if datetime.strptime(s["date"], "%Y-%m-%d") >= trig_dt]

    if pre_cands and post_cands:
        pre_s = pre_cands[-1]   # Closest scene before SAR trigger
        post_s = post_cands[0]  # Closest scene on/after SAR trigger
    else:
        # Earliest vs. latest available 2026 ISRO LISS-4 pair if trigger is outside archive edge
        pre_s = scenes[0]
        post_s = scenes[-1]

    print(f"  [LISS-4 5.8m] Downloading pre={pre_s['date']} ({pre_s['id']}) ...", flush=True)
    pre = _download_and_crop_liss4_chip(token, pre_s["id"], pre_s["date"], cue["utm_bbox"], dst_epsg, work_dir, chip_size)
    print(f"  [LISS-4 5.8m] Downloading post={post_s['date']} ({post_s['id']}) ...", flush=True)
    token = get_bhoonidhi_token()
    post = _download_and_crop_liss4_chip(token, post_s["id"], post_s["date"], cue["utm_bbox"], dst_epsg, work_dir, chip_size)

    delta_ndvi = post["ndvi"] - pre["ndvi"]
    mean_delta_ndvi = float(np.nanmean(delta_ndvi)) if np.any(np.isfinite(delta_ndvi)) else float("nan")
    p10_delta_ndvi = float(np.nanpercentile(delta_ndvi, 10)) if np.any(np.isfinite(delta_ndvi)) else float("nan")
    return {
        "sensor": "ISRO ResourceSat-2A LISS-4 (5.8 m)",
        "pre": pre,
        "post": post,
        "delta_ndvi": delta_ndvi.astype(np.float32),
        "mean_delta_ndvi": mean_delta_ndvi,
        "p10_delta_ndvi": p10_delta_ndvi,
    }


def _stretch_fcc(nir: np.ndarray, red: np.ndarray, green: np.ndarray) -> np.ndarray:
    """Percentile-stretch ISRO LISS-4 Standard False-Color Composite (NIR, Red, Green) to [0, 1]."""
    fcc = np.stack([nir, red, green], axis=-1).astype(np.float32)
    fin = fcc[np.isfinite(fcc)]
    if fin.size == 0:
        return np.zeros_like(fcc)
    lo, hi = np.percentile(fin, [2, 98])
    return np.clip((np.nan_to_num(fcc, nan=lo) - lo) / max(hi - lo, 1e-5), 0.0, 1.0)


def save_tip_and_cue_panel(
    out_path: Path,
    mean_coh: np.ndarray,
    ccd_alert_mask: np.ndarray,
    cue: Dict[str, Any],
    liss4_pair: Dict[str, Any],
    aoi_title: str,
) -> None:
    """Save 4-panel All-Weather NISAR SAR -> Sovereign ISRO LISS-4 (5.8 m) Tip-and-Cue verification figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2), dpi=140)

    # Panel 1: All-Weather NISAR SAR CCD + Cued Target Box
    axes[0].imshow(mean_coh, cmap="gray", vmin=0.0, vmax=1.0, alpha=0.8)
    ys, xs = np.nonzero(ccd_alert_mask)
    if xs.size > 0:
        axes[0].scatter(xs, ys, s=2, c="cyan", alpha=0.7)
    r0, c0, r1, c1 = cue["pixel_bbox"]
    rect = patches.Rectangle(
        (c0 - 6, r0 - 6),
        (c1 - c0) + 12,
        (r1 - r0) + 12,
        linewidth=2.0,
        edgecolor="yellow",
        facecolor="none",
        label=f"Cue #1 (Z={cue['max_drop_z']:.1f})",
    )
    axes[0].add_patch(rect)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[0].set_title(f"1. All-Weather NISAR SAR CCD\nTrigger: {cue['trigger_date']}")

    # Panel 2: Pre-Cue ISRO LISS-4 (5.8 m) Standard FCC (NIR/Red/Green)
    pre_b = liss4_pair["pre"]["bands"]
    axes[1].imshow(_stretch_fcc(pre_b["nir"], pre_b["red"], pre_b["green"]))
    axes[1].set_title(f"2. Pre-Cue ISRO LISS-4 (5.8m)\nFCC (NIR/R/G) {liss4_pair['pre']['date']}")

    # Panel 3: Post-Cue ISRO LISS-4 (5.8 m) Standard FCC (NIR/Red/Green)
    post_b = liss4_pair["post"]["bands"]
    axes[2].imshow(_stretch_fcc(post_b["nir"], post_b["red"], post_b["green"]))
    axes[2].set_title(f"3. Post-Cue ISRO LISS-4 (5.8m)\nFCC (NIR/R/G) {liss4_pair['post']['date']}")

    # Panel 4: ISRO LISS-4 ΔNDVI Surface-Change Confirmation Map
    im3 = axes[3].imshow(liss4_pair["delta_ndvi"], cmap="RdYlGn", vmin=-0.5, vmax=0.5)
    axes[3].set_title(
        f"4. ISRO LISS-4 ΔNDVI Change\nΔNDVI(p10) = {liss4_pair['p10_delta_ndvi']:+.2f}"
    )
    plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    clon, clat = cue["centroid_lonlat"]
    fig.suptitle(
        f"{aoi_title}: Sovereign NISAR SAR → ISRO ResourceSat-2A LISS-4 (5.8 m) Tip-and-Cue "
        f"({clat:.4f}°N, {clon:.4f}°E | {cue['cue_box_area_km2']:.2f} km² chip)",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_tip_and_cue_for_aoi(
    aoi_key: str,
    aoi_title: str,
    data_dir: Path,
    out_dir: Path,
    top_k: int = 5,
    fetch_optical: bool = True,
) -> Dict[str, Any]:
    """Run All-Weather NISAR SAR -> Sovereign ISRO LISS-4 (5.8 m) tip-and-cue workflow for an AOI."""
    meta = json.loads((data_dir / "metadata.json").read_text(encoding="utf-8"))
    grid = meta["grid"]
    l_npz = np.load(data_dir / "stack_lband.npz")
    coh = l_npz["coherence"].astype(np.float32)
    dates = [str(d) for d in l_npz["dates"].tolist()]

    from shvaas.kalman import run_coherence_change_detection
    valid = np.isfinite(coh)
    ccd = run_coherence_change_detection(coh, valid, fdr_q=0.05, min_cluster_pixels=5)

    manifest = extract_tasking_cues(
        alert_mask=ccd.fdr_alert_mask,
        score_map=ccd.max_drop_z,
        peak_epoch_idx=ccd.peak_epoch_idx,
        dates=dates,
        grid=grid,
        top_k=top_k,
    )
    manifest_path = out_dir / "tasking_cue_manifest.geojson"
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest["geojson"], fh, indent=2)

    report: Dict[str, Any] = {
        "aoi": aoi_key,
        "optical_sensor": "ISRO ResourceSat-2A LISS-4 (5.8 m)",
        "aoi_area_km2": manifest["aoi_area_km2"],
        "n_total_clusters": manifest["n_total_clusters"],
        "n_cued_clusters": manifest["n_cued_clusters"],
        "top1_tasking_bandwidth_savings_pct": manifest["top1_tasking_bandwidth_savings_pct"],
        "topk_tasking_bandwidth_savings_pct": manifest["topk_tasking_bandwidth_savings_pct"],
        "manifest_path": str(manifest_path),
    }

    if fetch_optical and manifest["cues"]:
        top_cue = manifest["cues"][0]
        liss4_pair = fetch_isro_liss4_verification_pair(
            top_cue,
            dst_epsg=int(grid["epsg"]),
            work_dir=data_dir / "_tmp_liss4",
        )
        if liss4_pair is not None:
            with np.errstate(invalid="ignore"):
                mean_coh = np.nanmean(coh, axis=0)
            fig_path = out_dir / "05_sar_to_liss4_tip_and_cue.png"
            save_tip_and_cue_panel(fig_path, mean_coh, ccd.fdr_alert_mask, top_cue, liss4_pair, aoi_title)
            report["optical_verification"] = {
                "sensor": liss4_pair["sensor"],
                "cue_rank": 1,
                "centroid_lonlat": top_cue["centroid_lonlat"],
                "trigger_date": top_cue["trigger_date"],
                "pre_liss4_id": liss4_pair["pre"]["id"],
                "pre_liss4_date": liss4_pair["pre"]["date"],
                "post_liss4_id": liss4_pair["post"]["id"],
                "post_liss4_date": liss4_pair["post"]["date"],
                "mean_delta_ndvi": liss4_pair["mean_delta_ndvi"],
                "p10_delta_ndvi": liss4_pair["p10_delta_ndvi"],
                "figure_path": str(fig_path),
            }

    with open(out_dir / "tip_and_cue_report.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    return report
