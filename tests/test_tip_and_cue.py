"""Unit tests for All-Weather SAR -> Multi-Wavelength Tip-and-Cue clustering and tasking manifest."""

import numpy as np

from shvaas.ingest import build_aoi_grid
from shvaas.tip_and_cue import extract_tasking_cues


def test_extract_tasking_cues_ranking_and_bandwidth_savings():
    grid = build_aoi_grid([79.40, 30.42, 79.72, 30.68], epsg=32644, resolution_m=100.0)
    h, w = grid["height"], grid["width"]

    alert = np.zeros((h, w), dtype=bool)
    score = np.full((h, w), np.nan, dtype=np.float32)
    peak_ep = np.full((h, w), -1, dtype=np.int16)

    # Strong compact hotspot #1 (6x6, Z=6.5)
    alert[50:56, 60:66] = True
    score[50:56, 60:66] = 6.5
    peak_ep[50:56, 60:66] = 3

    # Secondary smaller hotspot #2 (4x4, Z=4.2)
    alert[150:154, 180:184] = True
    score[150:154, 180:184] = 4.2
    peak_ep[150:154, 180:184] = 1

    dates = ["2026-01-10", "2026-04-15", "2026-07-20", "2026-08-26"]
    res = extract_tasking_cues(alert, score, peak_ep, dates, grid, top_k=5, pad_m=500.0)

    assert res["n_cued_clusters"] == 2
    assert res["cues"][0]["priority_rank"] == 1
    assert res["cues"][0]["cluster_pixels"] == 36
    assert res["cues"][0]["trigger_date"] == "2026-08-26"
    assert res["top1_tasking_bandwidth_savings_pct"] >= 95.0
    assert len(res["geojson"]["features"]) == 2
    assert any("LISS-4" in s for s in res["geojson"]["features"][0]["properties"]["recommended_sensors"])
