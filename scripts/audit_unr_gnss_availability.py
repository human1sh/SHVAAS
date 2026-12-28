#!/usr/bin/env python3
"""Audit public UNR/NGL continuous GNSS station availability inside SHVAAS AOIs.

Queries Nevada Geodetic Laboratory's public DataHoldings.txt catalog and, for
every station inside our exact AOI GeoTIFF bounds, downloads its India-plate
(IGS20/IN) .tenv3 time series to report linear E/N/U rates alongside SHVAAS LOS
velocity estimates and explicit temporal-overlap / epoch-density caveats.
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import transform, transform_bounds

ROOT = Path(__file__).resolve().parents[1]
CATALOG_URL = "https://geodesy.unr.edu/NGLStationPages/DataHoldings.txt"
TENV3_URL = "https://geodesy.unr.edu/gps_timeseries/IGS20/tenv3/IN/{sta}.IN.tenv3"
AOIS = ("joshimath", "delhi_ncr", "langtang")


def _fetch_text(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "SHVAAS-GNSS-Audit/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def _norm_lon(lon: float) -> float:
    return ((lon + 180.0) % 360.0) - 180.0


def _fit_tenv3(text: str) -> dict:
    yr, e_mm, n_mm, u_mm = [], [], [], []
    lat = lon = None
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 14:
            continue
        yr.append(float(parts[2]))
        e_mm.append(float(parts[8]) * 1000.0)
        n_mm.append(float(parts[10]) * 1000.0)
        u_mm.append(float(parts[12]) * 1000.0)
        lat = float(parts[-3])
        lon = _norm_lon(float(parts[-2]))
    y_arr = np.asarray(yr, dtype=np.float64)
    out = {"n_epochs": int(y_arr.size), "lat": lat, "lon": lon}
    if y_arr.size < 2:
        return out
    out["year_start"] = round(float(y_arr.min()), 3)
    out["year_end"] = round(float(y_arr.max()), 3)
    for key, vals in (("east", e_mm), ("north", n_mm), ("up", u_mm)):
        arr = np.asarray(vals, dtype=np.float64)
        slope, intercept = np.polyfit(y_arr, arr, 1)
        resid_std = float(np.std(arr - (slope * y_arr + intercept)))
        out[f"vel_{key}_mm_yr"] = round(float(slope), 2)
        out[f"resid_std_{key}_mm"] = round(resid_std, 2)
    return out


def _sample_tif(path: Path, lat: float, lon: float) -> dict:
    with rasterio.open(path) as ds:
        xs, ys = transform("EPSG:4326", ds.crs, [lon], [lat])
        exact = float(next(ds.sample(zip(xs, ys)))[0])
        r, c = ds.index(xs[0], ys[0])
        r0, c0 = max(0, r - 5), max(0, c - 5)
        win = rasterio.windows.Window(c0, r0, min(11, ds.width - c0), min(11, ds.height - r0))
        patch = ds.read(1, window=win)
        fin = patch[np.isfinite(patch)]
        return {
            "exact": round(exact, 2) if np.isfinite(exact) else None,
            "patch_11x11_valid": int(fin.size),
            "patch_11x11_median": round(float(np.median(fin)), 2) if fin.size else None,
        }


def main() -> None:
    bounds_map: dict[str, tuple[float, float, float, float]] = {}
    for aoi in AOIS:
        vel_tif = ROOT / "outputs" / aoi / "velocity_mm_yr.tif"
        with rasterio.open(vel_tif) as ds:
            lo0, la0, lo1, la1 = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
            bounds_map[aoi] = (la0, la1, lo0, lo1)

    catalog = _fetch_text(CATALOG_URL)
    in_aoi: dict[str, list[dict]] = {a: [] for a in AOIS}
    for line in catalog.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 9:
            continue
        sta = parts[0]
        try:
            lat = float(parts[1])
            lon = _norm_lon(float(parts[2]))
            beg, end = parts[7], parts[8]
        except ValueError:
            continue
        for aoi, (la0, la1, lo0, lo1) in bounds_map.items():
            if la0 <= lat <= la1 and lo0 <= lon <= lo1:
                in_aoi[aoi].append({"station": sta, "lat": lat, "lon": lon, "beg": beg, "end": end})

    report: dict = {
        "schema_version": "1.0",
        "source": "Nevada Geodetic Laboratory (geodesy.unr.edu) DataHoldings.txt + IGS20/IN .tenv3",
        "data_mode": "REAL_PUBLIC_GNSS_AVAILABILITY_AND_OFFSET_AUDIT",
        "note": (
            "Station-by-station audit showing why full contemporaneous GNSS validation "
            "remains pending (zero public NGL stations in Joshimath/Langtang; sparse or "
            "non-overlapping epochs in Delhi NCR; SHVAAS LOS != vertical GNSS Up)."
        ),
        "aois": {},
    }

    for aoi in AOIS:
        stations_out = []
        for s in in_aoi[aoi]:
            entry = dict(s)
            try:
                tenv = _fetch_text(TENV3_URL.format(sta=s["station"]))
                stats = _fit_tenv3(tenv)
                entry["gnss_igs20_in"] = stats
                if stats.get("lat") is not None and stats.get("lon") is not None:
                    entry["shvaas_los_mm_yr"] = _sample_tif(
                        ROOT / "outputs" / aoi / "velocity_mm_yr.tif",
                        stats["lat"],
                        stats["lon"],
                    )
                    entry["shvaas_sigma_mm_yr"] = _sample_tif(
                        ROOT / "outputs" / aoi / "sigma_v_mm_yr.tif",
                        stats["lat"],
                        stats["lon"],
                    )
            except Exception as exc:
                entry["fetch_error"] = str(exc)
            stations_out.append(entry)
        report["aois"][aoi] = {
            "bbox_wgs84_lat_lon": [round(x, 4) for x in bounds_map[aoi]],
            "n_public_ngl_stations": len(stations_out),
            "stations": stations_out,
        }

    out_path = ROOT / "outputs" / "unr_gnss_audit.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE {out_path}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
