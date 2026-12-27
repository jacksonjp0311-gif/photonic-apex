"""Pure-CPU verification suite for Photonic Apex 4K math (Sparse Salience, Bandpass Fusion, SPA-v3)."""

from __future__ import annotations

import numpy as np

from photonic_apex.canvasdrift import (
    blend_tiles_hann,
    blend_tiles_laplacian_bandpass,
    compute_tile_salience_scores,
    make_hann_feather_mask,
    make_tile_grid,
)
from photonic_apex.optics import anisotropic_structure_tensor_spa_v3, apply_optics_rgb


def test_sparse_4k_salience_skips_smooth_bokeh_and_selects_focal_tiles() -> None:
    h, w = 1024, 1024
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([
        0.18 + 0.12 * (xx / w),
        0.22 + 0.10 * (yy / h),
        0.30 + 0.08 * (1.0 - xx / w),
    ], axis=2).astype(np.float32)

    subj_mask = (xx >= 540) & (xx <= 920) & (yy >= 300) & (yy <= 740)
    tex = 0.25 * np.sin(xx * 0.45) * np.cos(yy * 0.37) + 0.18 * np.sin((xx + yy) * 0.85)
    for c in range(3):
        img[:, :, c] = np.where(subj_mask, np.clip(0.50 + tex, 0.0, 1.0), img[:, :, c])

    tiles = make_tile_grid(w, h, tile_size=384, overlap=64)
    assert len(tiles) >= 9

    res = compute_tile_salience_scores(img, tiles, max_focal_tiles=3, min_salience_ratio=0.35)
    assert res["tiles_total"] == len(tiles)
    assert 1 <= res["tiles_refined"] <= 3
    assert res["tiles_skipped_bokeh"] >= len(tiles) - 3
    assert res["compute_saved_pct"] >= 60.0

    for idx in res["selected_indices"]:
        x0, y0, x1, y1 = tiles[idx]
        inter_x = max(0, min(x1, 920) - max(x0, 540))
        inter_y = max(0, min(y1, 740) - max(y0, 300))
        assert inter_x > 0 and inter_y > 0


def test_laplacian_bandpass_fusion_eliminates_exposure_drift_vs_raw_hann() -> None:
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([
        0.40 + 0.12 * np.sin(xx * 0.02),
        0.42 + 0.10 * np.cos(yy * 0.02),
        0.45 + 0.08 * np.sin((xx + yy) * 0.015),
    ], axis=2).astype(np.float32)

    box = (128, 128, 384, 384)
    x0, y0, x1, y1 = box
    tx, ty = np.meshgrid(np.arange(x1 - x0, dtype=np.float32), np.arange(y1 - y0, dtype=np.float32))
    micro_tex = (0.06 * np.sin(tx * 1.1) * np.cos(ty * 0.9))[:, :, None]
    drifted_tile = np.clip(base[y0:y1, x0:x1, :] + 0.18 + micro_tex, 0.0, 1.0)

    fused_bp, audit_bp = blend_tiles_laplacian_bandpass(base, [(box, drifted_tile)], feather=48, lowpass_radius=12)
    fused_hann, _ = blend_tiles_hann(base, [(box, drifted_tile)], feather=48)

    assert audit_bp["fusion_mode"] == "laplacian_bandpass_v77"
    assert audit_bp["low_freq_drift"] < 0.015
    assert audit_bp["seamless_verified"] is True

    mean_shift_bp = abs(float(np.mean(fused_bp[176:336, 176:336])) - float(np.mean(base[176:336, 176:336])))
    mean_shift_hann = abs(float(np.mean(fused_hann[176:336, 176:336])) - float(np.mean(base[176:336, 176:336])))
    assert mean_shift_bp < 0.02
    assert mean_shift_hann > 0.14  # Raw RGB blending leaks the +0.18 shift directly

    base_hf = float(np.std(np.diff(base[192:320, 192:320, 0], axis=1)))
    fused_hf = float(np.std(np.diff(fused_bp[192:320, 192:320, 0], axis=1)))
    assert fused_hf > base_hf * 2.5


def test_anisotropic_structure_tensor_spa_v3_protects_bokeh_and_sharpens_edges() -> None:
    h, w = 256, 256
    img = np.full((h, w, 3), 0.35, dtype=np.float32)
    rng = np.random.default_rng(7701)
    img[:, :120, :] += rng.normal(0.0, 0.002, size=(h, 120, 3)).astype(np.float32)
    img[:, 160:, :] = 0.72
    img[:, 159, :] = 0.48
    img[:, 160, :] = 0.60
    img = np.clip(img, 0.0, 1.0)

    out = anisotropic_structure_tensor_spa_v3(img, strength=0.28, edge_tau=0.025)
    flat_diff = float(np.mean(np.abs(out[16:-16, 16:104, :] - img[16:-16, 16:104, :])))
    assert flat_diff < 0.001

    edge_before = float(np.mean(np.abs(img[16:-16, 161, 0] - img[16:-16, 158, 0])))
    edge_after = float(np.mean(np.abs(out[16:-16, 161, 0] - out[16:-16, 158, 0])))
    assert edge_after > edge_before

    graded = apply_optics_rgb(img, preset="cinema_35mm", seed=42, spa_override=0.14)
    assert graded.shape == img.shape
    assert float(np.min(graded)) >= 0.0 and float(np.max(graded)) <= 1.0


def test_hann_mask_zero_edge_c1_vanishing() -> None:
    m = make_hann_feather_mask(256, 256, feather=48, zero_edge=True)
    assert m.shape == (256, 256, 1)
    assert float(m[0, 128, 0]) == 0.0
    assert float(m[255, 128, 0]) == 0.0
    assert float(m[128, 0, 0]) == 0.0
    assert float(m[128, 128, 0]) == 1.0
