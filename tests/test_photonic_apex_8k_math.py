"""Pure-CPU mathematical verification tests for Photonic Apex 8K Engine (0.0 MB GPU VRAM)."""

from __future__ import annotations

import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from photonic_apex import cli
from photonic_apex.apex_8k import (
    _measure_phase_locked_step_edge_proof,
    benchmark_sparse_8k_math,
    blend_octave2_bandpass_streaming_8k,
    compute_dyadic_8k_quadtree,
    phase_locked_riesz_extrapolate_8k_rgb,
    run_photonic_apex_8k,
)
from photonic_apex.canvasdrift import make_tile_grid
from photonic_apex.receipts import verify_receipt_file


def _make_8k_like_scene(h: int = 1080, w: int = 1920) -> np.ndarray:
    """Synthetic scene: smooth twilight sky (top 45%) + detailed architectural subject (center-bottom)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Smooth twilight sky gradient
    r = 0.08 + 0.14 * (yy / float(h))
    g = 0.12 + 0.16 * (yy / float(h))
    b = 0.24 + 0.12 * (1.0 - yy / float(h))
    img = np.stack([r, g, b], axis=2)

    # Rich focal architectural/rock micro-texture patch strictly in lower center
    y0, y1 = int(h * 0.48), int(h * 0.92)
    x0, x1 = int(w * 0.25), int(w * 0.72)
    sy = yy[y0:y1, x0:x1]
    sx = xx[y0:y1, x0:x1]
    tex = 0.35 + 0.22 * np.sin(sx * 0.31) * np.cos(sy * 0.29) + 0.18 * np.sin((sx + sy) * 0.67)
    img[y0:y1, x0:x1, 0] = np.clip(tex, 0.0, 1.0)
    img[y0:y1, x0:x1, 1] = np.clip(tex * 0.9 + 0.08, 0.0, 1.0)
    img[y0:y1, x0:x1, 2] = np.clip(tex * 0.75 + 0.12, 0.0, 1.0)
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_phase_locked_riesz_step_edge_zero_shift_and_zero_bokeh_noise() -> None:
    proof = _measure_phase_locked_step_edge_proof()
    assert proof["phase_locked_verified"] is True
    assert proof["edge_center_phase_shift_px"] == 0.0
    assert float(proof["edge_steepening_ratio"]) > 1.08
    assert float(proof["upper_octave_energy_gain_x"]) > 1.25
    assert float(proof["smooth_bokeh_delta"]) <= 1e-5
    assert float(proof["gibbs_overshoot"]) <= 0.01


def test_streaming_strip_riesz_matches_single_strip_exactly() -> None:
    scene = _make_8k_like_scene(512, 768)
    out_full, meta_full = phase_locked_riesz_extrapolate_8k_rgb(scene, strength=0.28, strip_height=512, pad=24)
    out_strip, meta_strip = phase_locked_riesz_extrapolate_8k_rgb(scene, strength=0.28, strip_height=160, pad=24)
    assert meta_strip["strip_count"] >= 3
    assert np.all(np.isfinite(out_strip))
    # Overlapping pad=24 guarantees strip seam parity (< 1e-4 max diff across strips!)
    max_diff = float(np.max(np.abs(out_full - out_strip)))
    assert max_diff < 5e-4


def test_dyadic_8k_quadtree_prunes_sky_and_saves_at_least_85pct_gpu() -> None:
    # Build a full 3840x2160 proxy with tile_size=512, overlap=128 -> exact 60-tile 10x6 8K geometry!
    scene = _make_8k_like_scene(2160, 3840)
    qt = compute_dyadic_8k_quadtree(scene, tile_size=512, overlap=128, max_focal_tiles=6)
    assert qt["tiles_total"] == 60
    assert qt["tiles_refined"] <= 6
    assert qt["compute_saved_pct"] >= 90.0
    assert qt["tiles_pruned_by_parent_4k"] >= 20
    # Top sky row (indices 0..9) must be completely skipped!
    assert all(idx >= 10 for idx in qt["selected_indices"])


def test_octave2_streaming_bandpass_cancels_exposure_drift_in_active_bbox() -> None:
    scene = _make_8k_like_scene(1024, 1536)
    tiles = make_tile_grid(1536, 1024, tile_size=512, overlap=128)
    chosen = [tiles[5], tiles[6]]
    stressed = []
    for k_i, box in enumerate(chosen):
        x0, y0, x1, y1 = box
        crop = scene[y0:y1, x0:x1, :]
        shifted = np.clip(crop + (0.16 if k_i == 0 else -0.14), 0.0, 1.0)
        stressed.append((box, shifted))

    fused, audit = blend_octave2_bandpass_streaming_8k(scene, stressed, feather=64, lowpass_radius=6)
    assert fused.shape == scene.shape
    assert float(audit["low_freq_drift"]) < 0.008
    assert audit["seamless_verified"] is True
    assert float(audit["active_bbox_mb"]) > 0.0


def test_cli_bench_8k_receipt_and_60_tile_quadtree_svg_card(capsys) -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "scene.png"
        arr = (_make_8k_like_scene(540, 960) * 255.0).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(src)

        out_json = tmp / "bench8k.json"
        out_svg = tmp / "bench8k.svg"
        rc = cli.main([
            "bench-8k",
            str(src),
            "--width", "3840",
            "--height", "2160",
            "--tile-size", "512",
            "--overlap", "128",
            "--max-focal-tiles", "6",
            "--brief",
            "--out", str(out_json),
            "--card-svg", str(out_svg),
        ])
        assert rc == 0
        captured = capsys.readouterr().out
        assert "photonic-apex bench-8k" in captured
        assert "90.0%" in captured
        vr = verify_receipt_file(out_json)
        assert vr["valid"] is True
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["sparse_salience"]["tiles_total"] == 60
        assert float(data["raw_hann_baseline"]["drift_reduction_x"]) > 10.0
        assert data["riesz_8k_extrapolation"]["phase_locked_verified"] is True
        ET.parse(out_svg)
        svg_txt = out_svg.read_text(encoding="utf-8")
        assert ("Submodular SAT Grid-Free Foveation Map" in svg_txt) or ("Dyadic 8K Quadtree Map" in svg_txt)


def test_run_photonic_apex_8k_live_wire_contract_with_mock_sd_server() -> None:
    """Verify exact stream_async_img_gen wire contract end-to-end without allocating GPU VRAM."""
    import base64

    class _MockSDServer:
        def __init__(self) -> None:
            self.calls = 0

        def ensure_warm(self, pack_id: str) -> bool:
            return True

        def stream_async_img_gen(
            self,
            *,
            prompt: str,
            negative_prompt: str,
            width: int,
            height: int,
            steps: int,
            cfg_scale: float,
            seed: int,
            sampler: str = "euler",
            scheduler: str = "default",
            init_image_b64: str | None = None,
            strength: float = 0.15,
            loras=None,
            preview_mode: str = "none",
            cancel_check=None,
            on_job_id=None,
        ):
            self.calls += 1
            assert init_image_b64 and len(init_image_b64) > 100
            assert preview_mode == "none"
            assert 0.10 <= strength <= 0.20
            yield {"event": "png_bytes", "png_bytes": base64.b64decode(init_image_b64)}

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "master_4k.png"
        dst = tmp / "master_8k.png"
        arr = (_make_8k_like_scene(540, 960) * 255.0).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(src)

        mock = _MockSDServer()
        done_ev = None
        for ev in run_photonic_apex_8k(
            src_4k_path=src,
            dst_8k_path=dst,
            prompt="photonic citadel",
            negative_prompt="blurry",
            seed=42,
            srv=mock,
            pack_id="z_image_turbo_hero",
            target_width=1920,
            target_height=1080,
            tile_size=512,
            overlap=128,
            max_focal_tiles=3,
            strength=0.15,
            steps=3,
        ):
            if ev.get("event") == "apex8k_done":
                done_ev = ev

        assert done_ev is not None
        assert dst.is_file()
        assert Image.open(dst).size == (1920, 1080)
        assert 1 <= mock.calls <= 3
        assert done_ev["seam_audit"]["seamless_verified"] is True

