"""AOI-cropped streaming ingest for ASF NISAR L-band GUNW, ISRO Bhoonidhi S-band GUNW & CartoDEM, and MOSDAC INSAT-3DR."""

from __future__ import annotations

import io
import json
import os
import re
import time
import zipfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import rasterio
from dotenv import load_dotenv
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
import requests


BHOONIDHI_BASE = "https://bhoonidhi-api.nrsc.gov.in"
ASF_SEARCH_URL = "https://api.daac.asf.alaska.edu/services/search/param"


class CachedHTTPRangeFile(io.RawIOBase):
    """Seekable HTTP range-request file with LRU block cache and 429 backoff.

    Enables slicing ~30x30 km AOI windows directly out of multi-GB remote HDF5
    files (ASF NISAR L-band & Bhoonidhi NISAR S-band) without downloading full swaths.
    """

    def __init__(
        self,
        url: str,
        auth_headers: Optional[Dict[str, str]] = None,
        block_size: int = 1024 * 1024,
        max_cached_blocks: int = 48,
        min_request_interval_s: float = 0.0,
    ):
        self.sess = requests.Session()
        self.auth_headers = dict(auth_headers or {})
        self.block_size = int(block_size)
        self.max_cached_blocks = int(max_cached_blocks)
        self.min_request_interval_s = float(min_request_interval_s)
        self._last_req_ts = 0.0

        r = self._request_with_retry(url, {**self.auth_headers, "Range": "bytes=0-0"}, allow_redirects=True)
        self.final_url = r.url
        # Strip Bearer token if redirected to a signed S3/CloudFront URL
        self.keep_auth = (r.url.split("?")[0] == url.split("?")[0])
        content_range = r.headers.get("Content-Range", "")
        if "/" in content_range:
            self.size = int(content_range.split("/")[-1])
        else:
            self.size = int(r.headers.get("Content-Length", 0))
        self.pos = 0
        self.bytes_fetched = 0
        self.http_requests = 1
        self._cache: OrderedDict[int, bytes] = OrderedDict()

    def _request_with_retry(
        self,
        url: str,
        headers: Dict[str, str],
        allow_redirects: bool = True,
        max_retries: int = 6,
    ) -> requests.Response:
        for attempt in range(max_retries):
            if self.min_request_interval_s > 0.0:
                elapsed = time.monotonic() - self._last_req_ts
                if elapsed < self.min_request_interval_s:
                    time.sleep(self.min_request_interval_s - elapsed)
            self._last_req_ts = time.monotonic()
            r = self.sess.get(url, headers=headers, allow_redirects=allow_redirects, timeout=90)
            if r.status_code in (429, 500, 502, 503, 504):
                retry_after = r.headers.get("Retry-After")
                wait_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(2.0 ** attempt, 20.0)
                time.sleep(wait_s)
                continue
            r.raise_for_status()
            return r
        r.raise_for_status()
        return r

    def _get_block(self, block_idx: int) -> bytes:
        if block_idx in self._cache:
            self._cache.move_to_end(block_idx)
            return self._cache[block_idx]

        start = block_idx * self.block_size
        end = min(start + self.block_size - 1, self.size - 1)
        hdrs = {"Range": f"bytes={start}-{end}"}
        if self.keep_auth:
            hdrs.update(self.auth_headers)
        r = self._request_with_retry(self.final_url, hdrs, allow_redirects=True)
        data = r.content
        self.bytes_fetched += len(data)
        self.http_requests += 1

        self._cache[block_idx] = data
        if len(self._cache) > self.max_cached_blocks:
            self._cache.popitem(last=False)
        return data

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def readinto(self, b: bytearray) -> int:
        n = len(b)
        if self.pos >= self.size or n == 0:
            return 0
        to_read = min(n, self.size - self.pos)
        written = 0
        while written < to_read:
            cur = self.pos + written
            blk_idx = cur // self.block_size
            blk_off = cur % self.block_size
            blk = self._get_block(blk_idx)
            take = min(to_read - written, len(blk) - blk_off)
            if take <= 0:
                break
            b[written : written + take] = blk[blk_off : blk_off + take]
            written += take
        self.pos += written
        return written


def build_aoi_grid(
    bbox_lonlat: List[float],
    epsg: int,
    resolution_m: float = 100.0,
) -> Dict[str, Any]:
    """Create canonical UTM grid specification for an AOI bounding box [min_lon, min_lat, max_lon, max_lat]."""
    min_lon, min_lat, max_lon, max_lat = bbox_lonlat
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    xs, ys = tf.transform(
        [min_lon, max_lon, min_lon, max_lon],
        [min_lat, min_lat, max_lat, max_lat],
    )
    xmin = float(np.floor(min(xs) / resolution_m) * resolution_m)
    xmax = float(np.ceil(max(xs) / resolution_m) * resolution_m)
    ymin = float(np.floor(min(ys) / resolution_m) * resolution_m)
    ymax = float(np.ceil(max(ys) / resolution_m) * resolution_m)

    width = int(round((xmax - xmin) / resolution_m))
    height = int(round((ymax - ymin) / resolution_m))
    transform = from_bounds(xmin, ymin, xmax, ymax, width, height)
    return {
        "epsg": int(epsg),
        "bounds": [xmin, ymin, xmax, ymax],
        "width": width,
        "height": height,
        "resolution_m": float(resolution_m),
        "transform": list(transform)[:6],
    }


def make_core_mask(grid: Dict[str, Any], core_bbox_lonlat: List[float]) -> np.ndarray:
    """Create a boolean (H, W) mask for a lon/lat bounding box on the canonical AOI grid."""
    min_lon, min_lat, max_lon, max_lat = core_bbox_lonlat
    tf = Transformer.from_crs("EPSG:4326", f"EPSG:{grid['epsg']}", always_xy=True)
    xs, ys = tf.transform([min_lon, max_lon], [min_lat, max_lat])
    cx_min, cx_max = min(xs), max(xs)
    cy_min, cy_max = min(ys), max(ys)

    xmin, ymin, xmax, ymax = grid["bounds"]
    w, h = grid["width"], grid["height"]
    x_centers = np.linspace(xmin + 0.5 * grid["resolution_m"], xmax - 0.5 * grid["resolution_m"], w)
    y_centers = np.linspace(ymax - 0.5 * grid["resolution_m"], ymin + 0.5 * grid["resolution_m"], h)
    gx, gy = np.meshgrid(x_centers, y_centers)
    return (gx >= cx_min) & (gx <= cx_max) & (gy >= cy_min) & (gy <= cy_max)


def parse_nisar_dates(granule_id: str) -> Tuple[str, str]:
    """Extract (reference_date, secondary_date) ISO strings from a NISAR GUNW granule ID."""
    matches = re.findall(r"(20\d{6})T\d{6}", granule_id)
    if len(matches) >= 3:
        # Format: ref_start, ref_end, sec_start, sec_end
        ref_d = datetime.strptime(matches[0], "%Y%m%d").strftime("%Y-%m-%d")
        sec_d = datetime.strptime(matches[2], "%Y%m%d").strftime("%Y-%m-%d")
        return ref_d, sec_d
    if len(matches) == 2:
        ref_d = datetime.strptime(matches[0], "%Y%m%d").strftime("%Y-%m-%d")
        sec_d = datetime.strptime(matches[1], "%Y%m%d").strftime("%Y-%m-%d")
        return ref_d, sec_d
    return "2026-01-01", "2026-01-13"


def date_to_decimal_year(date_str: str) -> float:
    """Convert YYYY-MM-DD to decimal year."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    start = datetime(dt.year, 1, 1)
    end = datetime(dt.year + 1, 1, 1)
    return dt.year + (dt - start).total_seconds() / (end - start).total_seconds()


def get_bhoonidhi_token() -> str:
    """Authenticate against ISRO Bhoonidhi using credentials from .env / environment."""
    load_dotenv(".env")
    uid = os.getenv("BHOONIDHI_USER_ID", "")
    pwd = os.getenv("BHOONIDHI_PASSWORD", "")
    if not uid or not pwd:
        raise RuntimeError("Missing BHOONIDHI_USER_ID or BHOONIDHI_PASSWORD in environment/.env")
    r = requests.post(
        f"{BHOONIDHI_BASE}/auth/token",
        json={"grant_type": "password", "userId": uid, "password": pwd},
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["access_token"]


def search_asf_nisar_gunw(
    center_lonlat: List[float],
    date_start: str,
    date_end: str,
    max_granules: int = 20,
) -> List[Dict[str, Any]]:
    """Search ASF for NISAR L-band PR_GUNW granules on the dominant track/frame covering the AOI."""
    lon, lat = center_lonlat
    params = {
        "dataset": "NISAR",
        "processingLevel": "GUNW",
        "intersectsWith": f"POINT({lon} {lat})",
        "start": f"{date_start}T00:00:00Z",
        "end": f"{date_end}T23:59:59Z",
        "output": "geojson",
        "maxResults": 150,
    }
    r = requests.get(ASF_SEARCH_URL, params=params, timeout=45)
    r.raise_for_status()
    feats = r.json().get("features", [])

    # Prefer PR_GUNW (provisional/nominal) over UR_GUNW; group by track+frame to keep consistent LOS geometry
    by_tf: Dict[Tuple[Any, Any], List[Dict[str, Any]]] = {}
    for f in feats:
        props = f.get("properties", {})
        fid = props.get("fileID", "")
        url = props.get("url", "")
        if "PR_GUNW" not in fid or not str(url).endswith(".h5"):
            continue
        track = props.get("pathNumber")
        frame = props.get("frameNumber")
        ref_d, sec_d = parse_nisar_dates(fid)
        by_tf.setdefault((track, frame), []).append({
            "id": fid,
            "url": url,
            "track": track,
            "frame": frame,
            "ref_date": ref_d,
            "sec_date": sec_d,
            "flight_direction": props.get("flightDirection", ""),
        })

    if not by_tf:
        return []

    # Pick the (track, frame) with the most unique interferometric pairs
    best_tf = max(by_tf.keys(), key=lambda k: len({(g["ref_date"], g["sec_date"]) for g in by_tf[k]}))
    items = by_tf[best_tf]

    # Deduplicate by (ref_date, sec_date), keeping newest product version, sorted chronologically
    dedup: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for it in sorted(items, key=lambda x: (x["sec_date"], x["ref_date"], x["id"])):
        dedup[(it["ref_date"], it["sec_date"])] = it
    ordered = sorted(dedup.values(), key=lambda x: (x["sec_date"], x["ref_date"]))

    # Subsample evenly across the full date span if more than max_granules
    if len(ordered) > max_granules:
        idx = np.linspace(0, len(ordered) - 1, max_granules, dtype=int)
        ordered = [ordered[i] for i in idx]
    return ordered


def search_bhoonidhi_collection(
    token: str,
    collection: str,
    center_lonlat: List[float],
    limit: int = 30,
) -> List[Dict[str, Any]]:
    """Search ISRO Bhoonidhi STAC catalog for a collection intersecting center_lonlat."""
    r = requests.post(
        f"{BHOONIDHI_BASE}/data/search",
        headers={"Authorization": f"Bearer {token}"},
        json={
            "collections": [collection],
            "intersects": {"type": "Point", "coordinates": center_lonlat},
            "limit": limit,
        },
        timeout=45,
    )
    r.raise_for_status()
    return r.json().get("features", [])


def _reproject_crop_to_grid(
    src_arr: np.ndarray,
    src_x: np.ndarray,
    src_y: np.ndarray,
    src_epsg: int,
    dst_grid: Dict[str, Any],
    resampling: Resampling = Resampling.bilinear,
    nodata_val: float = np.nan,
) -> np.ndarray:
    """Reproject a cropped 2D array with 1D coordinate vectors onto the canonical AOI grid."""
    if src_y[0] < src_y[-1]:
        src_y = src_y[::-1]
        src_arr = src_arr[::-1, :]
    if src_x[0] > src_x[-1]:
        src_x = src_x[::-1]
        src_arr = src_arr[:, ::-1]

    dx = float(abs(src_x[1] - src_x[0])) if len(src_x) > 1 else 80.0
    dy = float(abs(src_y[1] - src_y[0])) if len(src_y) > 1 else 80.0
    src_transform = from_bounds(
        float(src_x[0] - 0.5 * dx),
        float(src_y[-1] - 0.5 * dy),
        float(src_x[-1] + 0.5 * dx),
        float(src_y[0] + 0.5 * dy),
        src_arr.shape[1],
        src_arr.shape[0],
    )
    dst_transform = rasterio.Affine(*dst_grid["transform"])
    dst = np.full((dst_grid["height"], dst_grid["width"]), nodata_val, dtype=np.float32)

    reproject(
        source=src_arr.astype(np.float32),
        destination=dst,
        src_transform=src_transform,
        src_crs=CRS.from_epsg(src_epsg),
        dst_transform=dst_transform,
        dst_crs=CRS.from_epsg(dst_grid["epsg"]),
        resampling=resampling,
        src_nodata=np.nan if np.isnan(nodata_val) else nodata_val,
        dst_nodata=nodata_val,
    )
    return dst


def _extract_gunw_from_h5(
    f: h5py.File,
    dst_grid: Dict[str, Any],
    band_group: str = "LSAR",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Slice and reproject AOI window from an open NISAR L-band or S-band GUNW HDF5 file."""
    if "/science" not in f:
        raise KeyError("Missing /science group in NISAR GUNW HDF5")
    sci = f["/science"]
    band = band_group if band_group in sci else list(sci.keys())[0]
    g_unw = f[f"/science/{band}/GUNW/grids/frequencyA/unwrappedInterferogram"]

    pols = [k for k in g_unw.keys() if len(k) == 2 and k.isupper()]
    if not pols:
        raise KeyError(f"No polarization group found in {g_unw.name}")
    pol = "HH" if "HH" in pols else ("VV" if "VV" in pols else pols[0])
    gp = g_unw[pol]

    x_coords = np.asarray(g_unw["xCoordinates"][:], dtype=np.float64)
    y_coords = np.asarray(g_unw["yCoordinates"][:], dtype=np.float64)
    src_epsg = int(g_unw["projection"][()])

    xmin, ymin, xmax, ymax = dst_grid["bounds"]
    if src_epsg != dst_grid["epsg"]:
        tf = Transformer.from_crs(f"EPSG:{dst_grid['epsg']}", f"EPSG:{src_epsg}", always_xy=True)
        tx, ty = tf.transform([xmin, xmax, xmin, xmax], [ymin, ymin, ymax, ymax])
        qxmin, qxmax = min(tx), max(tx)
        qymin, qymax = min(ty), max(ty)
    else:
        qxmin, qymin, qxmax, qymax = xmin, ymin, xmax, ymax

    pad = 500.0
    x_idx = np.flatnonzero((x_coords >= qxmin - pad) & (x_coords <= qxmax + pad))
    y_idx = np.flatnonzero((y_coords >= qymin - pad) & (y_coords <= qymax + pad))
    if x_idx.size < 2 or y_idx.size < 2:
        raise ValueError("AOI does not overlap granule coordinates")

    r0, r1 = int(y_idx.min()), int(y_idx.max()) + 1
    c0, c1 = int(x_idx.min()), int(x_idx.max()) + 1

    unw_crop = gp["unwrappedPhase"][r0:r1, c0:c1].astype(np.float32)
    coh_crop = gp["coherenceMagnitude"][r0:r1, c0:c1].astype(np.float32)
    cc_crop = gp["connectedComponents"][r0:r1, c0:c1].astype(np.float32)
    if "ionospherePhaseScreen" in gp:
        iono_crop = gp["ionospherePhaseScreen"][r0:r1, c0:c1].astype(np.float32)
    else:
        iono_crop = np.zeros_like(unw_crop, dtype=np.float32)

    sub_x = x_coords[c0:c1]
    sub_y = y_coords[r0:r1]

    meta: Dict[str, Any] = {
        "band": band,
        "polarization": pol,
        "src_epsg": src_epsg,
        "crop_shape": [int(r1 - r0), int(c1 - c0)],
    }
    ident_path = f"/science/{band}/identification"
    if ident_path in f:
        ident = f[ident_path]
        for k in ["productVersion", "productType", "orbitPassDirection", "trackNumber", "frameNumber"]:
            if k in ident:
                v = ident[k][()]
                meta[k] = v.decode("utf-8", errors="ignore") if isinstance(v, (bytes, np.bytes_)) else (
                    int(v) if isinstance(v, (np.integer, int)) else str(v)
                )

    unw_grid = _reproject_crop_to_grid(unw_crop, sub_x, sub_y, src_epsg, dst_grid, Resampling.bilinear, np.nan)
    coh_grid = _reproject_crop_to_grid(coh_crop, sub_x, sub_y, src_epsg, dst_grid, Resampling.bilinear, np.nan)
    cc_grid = _reproject_crop_to_grid(cc_crop, sub_x, sub_y, src_epsg, dst_grid, Resampling.nearest, 0.0)
    iono_grid = _reproject_crop_to_grid(iono_crop, sub_x, sub_y, src_epsg, dst_grid, Resampling.bilinear, 0.0)

    arrays = {
        "unwrapped_phase": unw_grid,
        "coherence": coh_grid,
        "connected_components": np.rint(np.nan_to_num(cc_grid, nan=0.0)).astype(np.uint16),
        "iono_phase": np.nan_to_num(iono_grid, nan=0.0).astype(np.float32),
    }
    return arrays, meta


def crop_nisar_gunw_remote(
    url: str,
    auth_headers: Dict[str, str],
    dst_grid: Dict[str, Any],
    band_group: str = "LSAR",
    min_request_interval_s: float = 0.0,
    block_size: int = 256 * 1024,
) -> Dict[str, Any]:
    """Remotely slice and reproject only the AOI window from a NISAR L-band or S-band GUNW HDF5."""
    raw = CachedHTTPRangeFile(
        url=url,
        auth_headers=auth_headers,
        block_size=block_size,
        max_cached_blocks=96 if block_size <= 512 * 1024 else 32,
        min_request_interval_s=min_request_interval_s,
    )
    buf = io.BufferedReader(raw, buffer_size=min(block_size, 256 * 1024))
    with h5py.File(buf, "r") as f:
        arrays, meta = _extract_gunw_from_h5(f, dst_grid, band_group=band_group)
    meta["bytes_fetched"] = int(raw.bytes_fetched)
    meta["http_requests"] = int(raw.http_requests)
    return {**arrays, "meta": meta}


def crop_nisar_gunw_stream_local(
    url: str,
    auth_headers: Dict[str, str],
    dst_grid: Dict[str, Any],
    work_dir: Path,
    band_group: str = "SSAR",
) -> Dict[str, Any]:
    """Single-GET stream download -> local AOI crop -> immediate temp delete (avoids Bhoonidhi 429 range limits)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    tmp_h5 = work_dir / f"_tmp_{band_group.lower()}.h5"
    bytes_fetched = 0
    try:
        with requests.get(url, headers=auth_headers, stream=True, timeout=300) as r:
            r.raise_for_status()
            with open(tmp_h5, "wb") as fh:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    if chunk:
                        fh.write(chunk)
                        bytes_fetched += len(chunk)
        with h5py.File(tmp_h5, "r") as f:
            arrays, meta = _extract_gunw_from_h5(f, dst_grid, band_group=band_group)
        meta["bytes_fetched"] = int(bytes_fetched)
        meta["http_requests"] = 1
        return {**arrays, "meta": meta}
    finally:
        tmp_h5.unlink(missing_ok=True)


def _download_copernicus_dem_fallback(
    center_lonlat: List[float],
    dst_grid: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fallback to public Copernicus GLO-30 DEM COG on AWS S3 for non-Indian AOIs (e.g., Nepal/Langtang)."""
    lon, lat = center_lonlat
    lat_i = int(np.floor(lat))
    lon_i = int(np.floor(lon))
    ns = f"N{abs(lat_i):02d}" if lat_i >= 0 else f"S{abs(lat_i):02d}"
    ew = f"E{abs(lon_i):03d}" if lon_i >= 0 else f"W{abs(lon_i):03d}"
    tile = f"Copernicus_DSM_COG_10_{ns}_00_{ew}_00_DEM"
    url = f"/vsicurl/https://copernicus-dem-30m.s3.eu-central-1.amazonaws.com/{tile}/{tile}.tif"

    dst = np.full((dst_grid["height"], dst_grid["width"]), np.nan, dtype=np.float32)
    dst_transform = rasterio.Affine(*dst_grid["transform"])
    with rasterio.open(url) as src:
        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=CRS.from_epsg(dst_grid["epsg"]),
            resampling=Resampling.bilinear,
            dst_nodata=np.nan,
        )
    dst = np.where((dst < -500.0) | (dst > 9000.0), np.nan, dst).astype(np.float32)
    return dst, {"tile_id": tile, "source": "Copernicus GLO-30 DEM COG (non-India fallback)"}


def download_and_crop_cartodem(
    token: str,
    center_lonlat: List[float],
    dst_grid: Dict[str, Any],
    work_dir: Path,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Download ISRO CartoDEM 30m tile from Bhoonidhi (or Copernicus GLO-30 outside India), crop to AOI."""
    try:
        feats = search_bhoonidhi_collection(token, "CartoSat-1_PAN_CartoDEM_30m", center_lonlat, limit=4)
    except requests.HTTPError:
        feats = []
    if not feats:
        return _download_copernicus_dem_fallback(center_lonlat, dst_grid)

    tile_id = feats[0]["id"]
    url = f"{BHOONIDHI_BASE}/download?id={tile_id}&collection=CartoSat-1_PAN_CartoDEM_30m"
    work_dir.mkdir(parents=True, exist_ok=True)
    zip_path = work_dir / f"{tile_id}.zip"

    r = requests.get(url, headers={"Authorization": f"Bearer {token}"}, stream=True, timeout=180)
    r.raise_for_status()
    with open(zip_path, "wb") as fh:
        for chunk in r.iter_content(chunk_size=1024 * 1024):
            if chunk:
                fh.write(chunk)

    dst = np.full((dst_grid["height"], dst_grid["width"]), np.nan, dtype=np.float32)
    dst_transform = rasterio.Affine(*dst_grid["transform"])
    tif_name = None
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            tifs = [n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff")) and "dem" in n.lower()]
            if not tifs:
                tifs = [n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff"))]
            if not tifs:
                raise RuntimeError(f"No GeoTIFF found inside {zip_path.name}")
            tif_name = tifs[0]
            extracted = work_dir / Path(tif_name).name
            with zf.open(tif_name) as src_f, open(extracted, "wb") as out_f:
                out_f.write(src_f.read())

        with rasterio.open(extracted) as src:
            src_crs = src.crs if src.crs is not None else CRS.from_epsg(4326)
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src_crs,
                dst_transform=dst_transform,
                dst_crs=CRS.from_epsg(dst_grid["epsg"]),
                resampling=Resampling.bilinear,
                dst_nodata=np.nan,
            )
        extracted.unlink(missing_ok=True)
    finally:
        zip_path.unlink(missing_ok=True)

    # Replace CartoDEM ocean/nodata sentinels (<= -500 m) with NaN
    dst = np.where((dst < -500.0) | (dst > 9000.0), np.nan, dst).astype(np.float32)
    return dst, {"tile_id": tile_id, "tif_name": tif_name, "source": "ISRO Bhoonidhi CartoDEM 30m"}


def load_mosdac_iwv_stack(
    mosdac_dir: Path,
    epoch_dates: List[str],
    dst_grid: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load co-located INSAT-3DR IWV grids if available; otherwise return m_iwv=0 for graceful fallback.

    Any epoch without a matching clear-sky INSAT-3DR file receives m_iwv[t] = 0.0.
    """
    t_len = len(epoch_dates)
    h, w = dst_grid["height"], dst_grid["width"]
    iwv_stack = np.zeros((t_len, h, w), dtype=np.float32)
    m_iwv = np.zeros(t_len, dtype=np.float32)

    if not mosdac_dir.exists():
        return iwv_stack, m_iwv

    files = list(mosdac_dir.glob("*.h5")) + list(mosdac_dir.glob("*.nc")) + list(mosdac_dir.glob("*.npz"))
    if not files:
        return iwv_stack, m_iwv

    for t, d_str in enumerate(epoch_dates):
        compact = d_str.replace("-", "")
        matches = [p for p in files if compact in p.name or d_str in p.name]
        if not matches:
            continue
        p = matches[0]
        try:
            if p.suffix == ".npz":
                arr = np.load(p)["iwv"].astype(np.float32)
            else:
                with h5py.File(p, "r") as f:
                    key = next((k for k in f.keys() if "iwv" in k.lower() or "tpw" in k.lower() or "wv" in k.lower()), None)
                    if key is None:
                        continue
                    arr = np.asarray(f[key][:], dtype=np.float32)
                    if arr.ndim == 3:
                        arr = arr[0]
            if arr.shape == (h, w) and np.isfinite(arr).mean() > 0.25:
                iwv_stack[t] = arr
                m_iwv[t] = 1.0
        except Exception:
            continue

    return iwv_stack, m_iwv


def ingest_aoi(
    aoi_key: str,
    aoi_cfg: Dict[str, Any],
    data_root: Path,
    include_sband: bool = True,
) -> Dict[str, Any]:
    """Run full AOI-cropped ingest (CartoDEM + ASF NISAR L-band + Bhoonidhi NISAR S-band + optional MOSDAC IWV)."""
    load_dotenv(".env")
    earthdata_token = os.getenv("NASA_EARTHDATA_TOKEN", "")
    if not earthdata_token:
        raise RuntimeError("Missing NASA_EARTHDATA_TOKEN in environment/.env")

    aoi_dir = data_root / aoi_key
    aoi_dir.mkdir(parents=True, exist_ok=True)

    grid = build_aoi_grid(
        bbox_lonlat=aoi_cfg["bbox"],
        epsg=aoi_cfg["epsg"],
        resolution_m=aoi_cfg.get("target_resolution_m", 100.0),
    )
    core_mask = make_core_mask(grid, aoi_cfg["deforming_core_bbox"])

    bhoonidhi_token = get_bhoonidhi_token()

    # 1. CartoDEM 30m
    dem_path = aoi_dir / "dem.npz"
    if dem_path.exists():
        dem_npz = np.load(dem_path)
        dem_m = dem_npz["dem_m"]
        dem_meta = {"cached": True}
    else:
        dem_m, dem_meta = download_and_crop_cartodem(
            token=bhoonidhi_token,
            center_lonlat=aoi_cfg["center"],
            dst_grid=grid,
            work_dir=aoi_dir / "_tmp_dem",
        )
        np.savez_compressed(dem_path, dem_m=dem_m, core_mask=core_mask)

    # 2. ASF NISAR L-band GUNW (parallelized remote AOI slicing; reuse cache if present)
    lband_path = aoi_dir / "stack_lband.npz"
    l_dates, l_metas = [], []
    if lband_path.exists():
        l_npz = np.load(lband_path)
        l_dates = [str(d) for d in l_npz["dates"].tolist()]
        m_iwv = l_npz["m_iwv"]
        l_metas = [{"cached": True, "sec_date": d} for d in l_dates]
        print(f"[{aoi_key}] Reusing cached stack_lband.npz ({len(l_dates)} epochs)", flush=True)
    else:
        l_granules = search_asf_nisar_gunw(
            center_lonlat=aoi_cfg["center"],
            date_start=aoi_cfg.get("date_start", "2025-11-01"),
            date_end=aoi_cfg.get("date_end", "2026-12-15"),
            max_granules=int(aoi_cfg.get("max_granules_l", 16)),
        )
        print(f"[{aoi_key}] Fetching {len(l_granules)} ASF L-band GUNW AOI crops...", flush=True)

        def _fetch_l(g: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
            try:
                crop = crop_nisar_gunw_remote(
                    url=g["url"],
                    auth_headers={"Authorization": f"Bearer {earthdata_token}"},
                    dst_grid=grid,
                    band_group="LSAR",
                )
                kb = crop["meta"]["bytes_fetched"] // 1024
                print(f"  [L] {g['ref_date']}->{g['sec_date']} ({kb} KB, pol={crop['meta']['polarization']})", flush=True)
                return g, crop
            except Exception as exc:
                print(f"  [warn] L-band skip {g['id']}: {exc}", flush=True)
                return None

        l_unw, l_coh, l_cc, l_iono, l_ref_dates = [], [], [], [], []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for res in pool.map(_fetch_l, l_granules):
                if res is None:
                    continue
                g, crop = res
                l_unw.append(crop["unwrapped_phase"])
                l_coh.append(crop["coherence"])
                l_cc.append(crop["connected_components"])
                l_iono.append(crop["iono_phase"])
                l_dates.append(g["sec_date"])
                l_ref_dates.append(g["ref_date"])
                l_metas.append({**g, **crop["meta"]})

        if not l_unw:
            raise RuntimeError(f"No L-band NISAR GUNW granules ingested for {aoi_key}")

        iwv_stack, m_iwv = load_mosdac_iwv_stack(data_root / "mosdac" / aoi_key, l_dates, grid)
        times_years = np.array([date_to_decimal_year(d) for d in l_dates], dtype=np.float64)

        np.savez_compressed(
            lband_path,
            unwrapped_phase=np.stack(l_unw, axis=0),
            coherence=np.stack(l_coh, axis=0),
            connected_components=np.stack(l_cc, axis=0),
            iono_phase=np.stack(l_iono, axis=0),
            iwv_stack=iwv_stack,
            m_iwv=m_iwv,
            times_years=times_years,
            dates=np.array(l_dates),
            ref_dates=np.array(l_ref_dates),
            core_mask=core_mask,
        )

    # 3. ISRO Bhoonidhi NISAR S-band GUNW (optional, polite pacing for 429)
    s_metas: List[Dict[str, Any]] = []
    max_s = int(aoi_cfg.get("max_granules_s", 0)) if include_sband else 0
    if max_s > 0:
        s_feats = search_bhoonidhi_collection(bhoonidhi_token, "NISAR_SSAR_GUNW", aoi_cfg["center"], limit=30)
        # Sort chronologically and subsample up to max_s
        s_items = []
        for f in s_feats:
            pid = f["id"]
            ref_d, sec_d = parse_nisar_dates(pid)
            s_items.append({"id": pid, "ref_date": ref_d, "sec_date": sec_d})
        s_items = sorted(s_items, key=lambda x: (x["sec_date"], x["ref_date"]))
        if len(s_items) > max_s:
            idx = np.linspace(0, len(s_items) - 1, max_s, dtype=int)
            s_items = [s_items[i] for i in idx]

        s_unw, s_coh, s_cc, s_iono, s_dates, s_ref_dates = [], [], [], [], [], []
        print(f"[{aoi_key}] Fetching {len(s_items)} Bhoonidhi S-band GUNW AOI crops...", flush=True)
        for it in s_items:
            url = f"{BHOONIDHI_BASE}/download?id={it['id']}&collection=NISAR_SSAR_GUNW"
            try:
                crop = crop_nisar_gunw_stream_local(
                    url=url,
                    auth_headers={"Authorization": f"Bearer {bhoonidhi_token}"},
                    dst_grid=grid,
                    work_dir=aoi_dir / "_tmp_sband",
                    band_group="SSAR",
                )
                kb = crop["meta"]["bytes_fetched"] // 1024
                print(f"  [S] {it['ref_date']}->{it['sec_date']} ({kb} KB, pol={crop['meta']['polarization']})", flush=True)
                s_unw.append(crop["unwrapped_phase"])
                s_coh.append(crop["coherence"])
                s_cc.append(crop["connected_components"])
                s_iono.append(crop["iono_phase"])
                s_dates.append(it["sec_date"])
                s_ref_dates.append(it["ref_date"])
                s_metas.append({**it, **crop["meta"]})
            except Exception as exc:
                print(f"  [warn] S-band skip {it['id']}: {exc}", flush=True)

        if s_unw:
            np.savez_compressed(
                aoi_dir / "stack_sband.npz",
                unwrapped_phase=np.stack(s_unw, axis=0),
                coherence=np.stack(s_coh, axis=0),
                connected_components=np.stack(s_cc, axis=0),
                iono_phase=np.stack(s_iono, axis=0),
                times_years=np.array([date_to_decimal_year(d) for d in s_dates], dtype=np.float64),
                dates=np.array(s_dates),
                ref_dates=np.array(s_ref_dates),
            )

    summary = {
        "aoi": aoi_key,
        "grid": grid,
        "dem_meta": dem_meta,
        "lband_count": len(l_metas),
        "lband_dates": l_dates,
        "lband_granules": l_metas,
        "sband_count": len(s_metas),
        "sband_granules": s_metas,
        "mosdac_iwv_epochs": int(np.sum(m_iwv > 0.5)),
    }
    with open(aoi_dir / "metadata.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
