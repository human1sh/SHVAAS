"""Live ISRO MOSDAC INSAT-3DR Sounder L2B (3RSND_L2B_SA1) IWV downloader & AOI cropper."""

from __future__ import annotations

import json
import pathlib
import tempfile
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import h5py
import numpy as np
import requests
from pyproj import Transformer
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator


MOSDAC_TOKEN_URL = "https://mosdac.gov.in/download_api/gettoken"
MOSDAC_SEARCH_URL = "https://mosdac.gov.in/apios/datasets.json"
MOSDAC_DL_URL = "https://mosdac.gov.in/download_api/download"
DATASET_ID = "3RSND_L2B_SA1"


def _load_env(paths: List[pathlib.Path]) -> Dict[str, str]:
    env: Dict[str, str] = {}
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    return env


def get_mosdac_token(env: Dict[str, str]) -> str:
    user = env.get("MOSDAC_USER") or env.get("MOSDAC_USER_ID")
    pwd = env.get("MOSDAC_PASS") or env.get("MOSDAC_PASSWORD")
    if not user or not pwd:
        raise RuntimeError("Missing MOSDAC_USER / MOSDAC_PASS in .env")
    r = requests.post(MOSDAC_TOKEN_URL, json={"username": user, "password": pwd}, timeout=30)
    r.raise_for_status()
    return r.json()["access_token"]


def find_granule_for_date(date_str: str) -> Tuple[str, str] | None:
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    start = (dt - timedelta(days=1)).strftime("%Y-%m-%d")
    end = (dt + timedelta(days=1)).strftime("%Y-%m-%d")
    r = requests.get(
        MOSDAC_SEARCH_URL,
        params={"datasetId": DATASET_ID, "startTime": start, "endTime": end, "count": 4},
        timeout=30,
    )
    if r.status_code != 200:
        return None
    entries = r.json().get("entries", [])
    if not entries:
        return None
    # Prefer exact date match in identifier (e.g. 23APR2026)
    mon_tag = dt.strftime("%d%b%Y").upper()
    for e in entries:
        if mon_tag in str(e.get("identifier", "")).upper():
            return str(e["id"]), str(e["identifier"])
    e = entries[0]
    return str(e["id"]), str(e["identifier"])


def crop_tot_h2o_to_grid(h5_path: pathlib.Path, grid: Dict) -> Tuple[np.ndarray | None, float]:
    """Extract INSAT-3DR totH2O onto an AOI UTM grid; return (iwv_grid, clear_fraction)."""
    with h5py.File(h5_path, "r") as f:
        lat_raw = f["Latitude"][:]
        lon_raw = f["Longitude"][:]
        lat_scale = float(f["Latitude"].attrs.get("scale_factor", [0.01])[0])
        lon_scale = float(f["Longitude"].attrs.get("scale_factor", [0.01])[0])
        lat = lat_raw.astype(np.float64) * lat_scale
        lon = lon_raw.astype(np.float64) * lon_scale

        ds_h2o = f["totH2O"]
        h2o = ds_h2o[0].astype(np.float64)
        fill = float(ds_h2o.attrs.get("_FillValue", [-999.0])[0])
        scale = float(ds_h2o.attrs.get("scale_factor", [1.0])[0])
        offset = float(ds_h2o.attrs.get("add_offset", [0.0])[0])
        bad = (h2o == fill) | (h2o < -100) | ~np.isfinite(h2o)
        h2o = h2o * scale + offset
        h2o[bad] = np.nan

        cld = f["CLD_FLG"][0] if "CLD_FLG" in f else np.zeros_like(h2o, dtype=np.uint8)

    h, w = int(grid["height"]), int(grid["width"])
    tr = grid["transform"]  # [a, b, c, d, e, f]
    xs = tr[2] + (np.arange(w) + 0.5) * tr[0]
    ys = tr[5] + (np.arange(h) + 0.5) * tr[4]
    xx, yy = np.meshgrid(xs, ys)
    tf = Transformer.from_crs(f"EPSG:{grid['epsg']}", "EPSG:4326", always_xy=True)
    tlon, tlat = tf.transform(xx, yy)

    pad = 1.2
    lon_min, lon_max = float(tlon.min() - pad), float(tlon.max() + pad)
    lat_min, lat_max = float(tlat.min() - pad), float(tlat.max() + pad)
    box = (lon >= lon_min) & (lon <= lon_max) & (lat >= lat_min) & (lat <= lat_max)
    valid = box & np.isfinite(h2o) & (h2o > 0.0) & (h2o < 120.0)
    clear_frac = float(np.sum(box & (cld == 0)) / max(1, np.sum(box)))

    if np.sum(valid) < 4:
        # Relax to nearest valid pixels within wider 2.5 deg regional window
        pad2 = 2.5
        box2 = (lon >= tlon.min() - pad2) & (lon <= tlon.max() + pad2) & (lat >= tlat.min() - pad2) & (lat <= tlat.max() + pad2)
        valid = box2 & np.isfinite(h2o) & (h2o > 0.0) & (h2o < 120.0)
        if np.sum(valid) < 4:
            return None, clear_frac

    pts = np.column_stack([lon[valid], lat[valid]])
    vals = h2o[valid]
    interp = LinearNDInterpolator(pts, vals)
    out = interp(tlon, tlat)
    if np.any(~np.isfinite(out)):
        nn = NearestNDInterpolator(pts, vals)
        miss = ~np.isfinite(out)
        out[miss] = nn(tlon[miss], tlat[miss])
    return out.astype(np.float32), clear_frac


def sync_mosdac_iwv_for_aois(root: pathlib.Path, aois: List[str], env_paths: List[pathlib.Path]) -> Dict[str, int]:
    env = _load_env(env_paths)
    token = get_mosdac_token(env)
    metas = {a: json.loads((root / "data" / a / "metadata.json").read_text()) for a in aois}

    # Map unique dates -> list of AOIs needing that date
    date_to_aois: Dict[str, List[str]] = {}
    for a, m in metas.items():
        dates = m.get("lband_dates") or [g.get("sec_date") for g in m.get("lband_granules", [])]
        for d in dates:
            if not d:
                continue
            out_f = root / "data" / "mosdac" / a / f"{d}_insat3dr_iwv.npz"
            if out_f.exists():
                continue
            date_to_aois.setdefault(d, []).append(a)

    saved: Dict[str, int] = {a: 0 for a in aois}
    for d, need_aois in sorted(date_to_aois.items()):
        hit = find_granule_for_date(d)
        if hit is None:
            print(f"[mosdac] No {DATASET_ID} found for {d}")
            continue
        gid, ident = hit
        print(f"[mosdac] Fetching {d} -> {ident} (id={gid}) for {need_aois} ...", flush=True)
        tmp_p = None
        for attempt in range(1, 4):
            try:
                dl = requests.get(f"{MOSDAC_DL_URL}?id={gid}", headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=120)
                if dl.status_code != 200:
                    print(f"[mosdac] HTTP {dl.status_code} for {ident} (attempt {attempt})", flush=True)
                    if dl.status_code == 401:
                        token = get_mosdac_token(env)
                    continue
                with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tf:
                    for chunk in dl.iter_content(256 * 1024):
                        if chunk:
                            tf.write(chunk)
                    tmp_p = pathlib.Path(tf.name)
                break
            except Exception as exc:
                print(f"[mosdac] Retry {attempt}/3 for {ident}: {type(exc).__name__}", flush=True)
                if tmp_p is not None:
                    tmp_p.unlink(missing_ok=True)
                    tmp_p = None
        if tmp_p is None:
            print(f"[mosdac] Skipping {d} ({ident}) after 3 failed attempts", flush=True)
            continue
        try:
            for a in need_aois:
                grid = metas[a]["grid"]
                arr, clr = crop_tot_h2o_to_grid(tmp_p, grid)
                if arr is None:
                    print(f"[mosdac]   {a} {d}: insufficient valid totH2O pixels (clear={clr:.2f})")
                    continue
                out_dir = root / "data" / "mosdac" / a
                out_dir.mkdir(parents=True, exist_ok=True)
                out_f = out_dir / f"{d}_insat3dr_iwv.npz"
                np.savez_compressed(out_f, iwv=arr, clear_frac=np.float32(clr), granule=ident)
                saved[a] += 1
                print(f"[mosdac]   {a} {d}: saved IWV mean={float(np.mean(arr)):.2f} clear={clr:.2f}", flush=True)
        finally:
            tmp_p.unlink(missing_ok=True)
    return saved


if __name__ == "__main__":
    repo = pathlib.Path(__file__).resolve().parents[2]
    res = sync_mosdac_iwv_for_aois(
        repo,
        ["joshimath", "delhi_ncr", "langtang"],
        [repo / ".env", repo.parent / "13_TRINETRA" / ".env"],
    )
    print("[mosdac] DONE:", res)
