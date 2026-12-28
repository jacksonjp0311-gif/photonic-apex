"""Pure-CPU mathematical verification tests for Photonic Apex v3.0 Variational Visual Energy Control (0.0 MB VRAM)."""

from __future__ import annotations

import base64
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from photonic_apex.apex_8k import run_photonic_apex_8k
from photonic_apex.canvasdrift import _box_blur_sep_cd
from photonic_apex.energy_control import (
    _dst1_2d_ortho,
    _dst1_axis0_rfft,
    _measure_monogenic_step_edge_proof,
    benchmark_energy_control_8k,
    blend_hodge_helmholtz_streaming_8k,
    compute_submodular_sat_foveation,
    measure_spectral_energy_law,
    monogenic_sparse_y_lift_8k,
    pack_foveal_quad_atlas,
    solve_hodge_helmholtz_tile,
    unpack_foveal_quad_atlas,
)


def _make_offgrid_focal_scene(h: int = 1080, w: int = 1920) -> np.ndarray:
    """Smooth twilight sky + off-grid circular high-detail clusters that sit across rigid grid seams."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 0.08 + 0.10 * (yy / float(h))
    g = 0.11 + 0.12 * (yy / float(h))
    b = 0.22 + 0.10 * (1.0 - yy / float(h))
    img = np.stack([r, g, b], axis=2)

    # Three crisp off-grid focal islands positioned intentionally across rigid lattice seams
    centers = [(int(w * 0.34), int(h * 0.62)), (int(w * 0.57), int(h * 0.56)), (int(w * 0.72), int(h * 0.72))]
    for cx, cy in centers:
        dist = np.hypot(xx - cx, yy - cy)
        m = dist < 135.0
        tex = 0.45 + 0.25 * np.sin((xx - cx) * 0.42) * np.cos((yy - cy) * 0.39) + 0.16 * np.sin((xx + yy) * 0.75)
        img[:, :, 0] = np.where(m, np.clip(tex, 0.0, 1.0), img[:, :, 0])
        img[:, :, 1] = np.where(m, np.clip(tex * 0.92 + 0.05, 0.0, 1.0), img[:, :, 1])
        img[:, :, 2] = np.where(m, np.clip(tex * 0.80 + 0.10, 0.0, 1.0), img[:, :, 2])
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_submodular_sat_foveation_beats_rigid_grid_and_skips_sky() -> None:
    scene = _make_offgrid_focal_scene(1080, 1920)
    res = compute_submodular_sat_foveation(scene, max_focal_windows=3, window_size=256, compare_grid_overlap=64)
    assert res["mode"] == "submodular_sat_gridfree_v3"
    assert res["tiles_refined"] == 3
    assert float(res["info_mass_captured_pct"]) >= float(res["grid_baseline_mass_pct"])
    assert float(res["mass_gain_vs_grid_x"]) >= 1.0
    # Every selected floating window must avoid the empty top-sky band (y0 >= 250)
    for box in res["boxes"]:
        assert box[1] >= 250


def test_hodge_helmholtz_annihilates_2form_curl_and_adaptive_pcg_beats_constant_bokeh_drift() -> None:
    scene = _make_offgrid_focal_scene(384, 384)
    gt_blur = _box_blur_sep_cd(scene, radius=8, passes=2)
    detail = (scene - gt_blur) * 0.28
    xx = np.linspace(-0.5, 0.5, 384, dtype=np.float32)[None, :, None]
    bad_tile = np.clip(scene + detail + 0.16 * xx + 0.10, 0.0, 1.0)

    out_const, info_const = solve_hodge_helmholtz_tile(scene, bad_tile, lam=0.015, adaptive=False, feather=48)
    out_adapt, info_adapt = solve_hodge_helmholtz_tile(scene, bad_tile, lam=0.015, adaptive=True, pcg_iters=2, feather=48)

    assert np.all(np.isfinite(out_const))
    assert np.all(np.isfinite(out_adapt))
    assert float(info_const["curl_dissipated_pct"]) >= 99.9
    assert float(info_adapt["curl_dissipated_pct"]) >= 99.9
    assert float(info_adapt["curl_2form_after"]) < 1e-5
    # Verify exact zero Dirichlet perimeter lock
    assert float(np.max(np.abs(out_adapt[0, :, :] - scene[0, :, :]))) < 1e-6
    assert float(np.max(np.abs(out_adapt[:, 0, :] - scene[:, 0, :]))) < 1e-6
    # Verify adaptive screening keeps smooth top sky strictly quieter than constant lambda
    drift_const_sky = float(np.mean(np.abs(out_const[20:110, 40:340, :] - scene[20:110, 40:340, :])))
    drift_adapt_sky = float(np.mean(np.abs(out_adapt[20:110, 40:340, :] - scene[20:110, 40:340, :])))
    assert drift_adapt_sky <= drift_const_sky + 1e-4


def test_numpy_rfft_dst1_matches_orthonormal_dst1_backend() -> None:
    rng = np.random.default_rng(7)
    arr = rng.normal(size=(64, 64, 3)).astype(np.float32)
    ortho_out, _ = _dst1_2d_ortho(arr)
    t1 = _dst1_axis0_rfft(arr)
    np_out = np.transpose(_dst1_axis0_rfft(np.transpose(t1, (1, 0, 2))), (1, 0, 2))
    assert float(np.max(np.abs(ortho_out - np_out))) < 1e-4


def test_monogenic_sparse_y_lift_zero_phase_shift_zero_gibbs_and_skips_bokeh() -> None:
    proof = _measure_monogenic_step_edge_proof()
    assert proof["phase_locked_verified"] is True
    assert proof["edge_center_phase_shift_px"] == 0.0
    assert float(proof["smooth_bokeh_delta"]) <= 1e-5
    assert float(proof["gibbs_overshoot"]) <= 1e-4
    assert float(proof["edge_steepening_ratio"]) > 1.05

    scene_u8 = np.clip(_make_offgrid_focal_scene(512, 768) * 255.0, 0, 255).astype(np.uint8)
    out_u8, meta = monogenic_sparse_y_lift_8k(scene_u8, strength=0.34, wavelet_texture_strength=0.18, block_px=64, energy_thr=0.012)
    assert out_u8.shape == scene_u8.shape
    assert out_u8.dtype == np.uint8
    assert float(meta["blocks_skipped_pct"]) >= 30.0
    # Smooth sky top rows must be bit-identical (zero noise amplification!)
    assert int(np.max(np.abs(out_u8[:80, :, :].astype(np.int16) - scene_u8[:80, :, :].astype(np.int16)))) == 0


def test_optical_light_wrap_and_grain_robust_block_sparsity() -> None:
    """Harsh-critique regression tests: grain must not break block sparsity, and razor seams must not halo."""
    rng = np.random.default_rng(42)
    h, w = 512, 512
    # Left 60% smooth bokeh + realistic subtle film grain (sigma=0.008); Right 40% crisp texture
    base = np.full((h, w, 3), 0.35, dtype=np.float32)
    grain = rng.normal(0.0, 0.008, size=(h, w, 3)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    tex = 0.45 + 0.25 * np.sin(xx * 0.28) * np.cos(yy * 0.28)
    for c in range(3):
        base[:, :, c] = np.where(xx >= 320, tex, base[:, :, c] + grain[:, :, c])
    u8 = np.clip(base * 255.0 + 0.5, 0, 255).astype(np.uint8)
    _, meta = monogenic_sparse_y_lift_8k(u8, strength=0.24, wavelet_texture_strength=0.10, block_px=64, energy_thr=0.012)
    assert float(meta["blocks_skipped_pct"]) >= 40.0

    # Razor 1-px chrome-to-skin step (0.10 -> 0.92) must stay strictly monotonic with zero cutout overshoot!
    step_img = np.full((128, 256, 3), 0.10, dtype=np.float32)
    step_img[:, 128:, :] = 0.92
    step_u8 = np.clip(step_img * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_step, _ = monogenic_sparse_y_lift_8k(step_u8, strength=0.30, wavelet_texture_strength=0.0, block_px=64, energy_thr=0.01)
    assert int(np.max(out_step)) <= int(np.max(step_u8))
    assert int(np.min(out_step)) >= int(np.min(step_u8))


def test_spectral_energy_law_detects_upscale_cliff() -> None:
    sharp = _make_offgrid_focal_scene(512, 512)
    im = Image.fromarray(np.clip(sharp * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    soft = np.asarray(im.resize((128, 128), Image.Resampling.LANCZOS).resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    m_sharp = measure_spectral_energy_law(sharp)
    m_soft = measure_spectral_energy_law(soft)
    assert float(m_soft["high_log_energy"]) < float(m_sharp["high_log_energy"])


def test_foveal_quad_atlas_single_gpu_pass_wire_contract() -> None:
    class _MockAtlasServer:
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
            assert width == 1024 and height == 1024
            assert init_image_b64 is not None
            yield {"event": "png_bytes", "png_bytes": base64.b64decode(init_image_b64)}

    # Also test direct pack/unpack geometry
    scene = _make_offgrid_focal_scene(1080, 1920)
    sat = compute_submodular_sat_foveation(scene, max_focal_windows=4, window_size=256)
    atlas, slots = pack_foveal_quad_atlas(scene, sat["boxes"], quad_side=512, gutter=16)
    assert atlas.shape == (1024, 1024, 3)
    assert len(slots) == 4
    unpacked = unpack_foveal_quad_atlas(atlas, slots)
    assert len(unpacked) == 4
    for box, patch in unpacked:
        assert patch.shape == (box[3] - box[1], box[2] - box[0], 3)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "master.png"
        dst = tmp / "atlas_8k.png"
        Image.fromarray(np.clip(scene * 255.0, 0, 255).astype(np.uint8), mode="RGB").save(src)
        mock = _MockAtlasServer()
        done_ev = None
        for ev in run_photonic_apex_8k(
            src_4k_path=src,
            dst_8k_path=dst,
            prompt="cybernetic portrait",
            negative_prompt="blurry",
            seed=7,
            srv=mock,
            pack_id="z_image_turbo_hero",
            target_width=1920,
            target_height=1080,
            tile_size=256,
            overlap=64,
            max_focal_tiles=4,
            quad_atlas=True,
        ):
            if ev.get("event") == "apex8k_done":
                done_ev = ev
        assert done_ev is not None
        assert mock.calls == 1
        assert done_ev["quad_atlas_mode"] is True
        assert done_ev["gpu_refinement_passes"] == 1
        assert done_ev["seam_audit"]["seamless_verified"] is True
        assert dst.is_file()
        assert len(done_ev["in_memory_sha256"]) == 64


def test_benchmark_energy_control_8k_full_contract() -> None:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "scene.png"
        arr = np.clip(_make_offgrid_focal_scene(540, 960) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(arr, mode="RGB").save(src)
        res = benchmark_energy_control_8k(src, target_width=1920, target_height=1080, tile_size=256, overlap=64, max_focal_tiles=4)
        assert res["schema_version"] == "photonic_apex.bench_8k.v3"
        assert res["python_gpu_vram_mb"] == 0.0
        assert res["hodge_helmholtz_fusion"]["curl_dissipated_pct"] >= 99.9
        assert float(res["raw_hann_baseline"]["drift_reduction_x"]) > 5.0
        assert res["riesz_8k_extrapolation"]["phase_locked_verified"] is True
