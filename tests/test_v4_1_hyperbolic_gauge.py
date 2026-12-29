"""Pure-CPU mathematical verification tests for Photonic Apex v4.1 Dual-Pythagorean Hyperbolic Gauge-Field (0.0 MB VRAM)."""

from __future__ import annotations

import base64
import io
import math
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from photonic_apex.apex_8k import run_photonic_apex_8k
from photonic_apex.canvasdrift import _box_blur_sep_cd
from photonic_apex.gauge_field import (
    apply_bowtie_monge_w2_scattering_8k,
    apply_h3_coherence_interferometer_8k,
    estimate_h3_focal_sharpness_map,
    solve_log_radiance_riemannian_hodge_tile,
)


def _make_dof_mixed_scene(h: int = 512, w: int = 768) -> np.ndarray:
    """
    Synthetic controlled optical test scene with 3 distinct physical regions:
      - Top [0..140]: smooth twilight sky gradient (must stay 0.0000 untouched)
      - Middle-right [150..270, 440..680]: high-contrast blurred f/1.4 bokeh lights (must stay soft!)
      - Bottom [280..512]: crisp multi-scale stone/foliage foreground across left & right halves
    """
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 0.08 + 0.07 * (yy / float(h))
    g = 0.12 + 0.09 * (yy / float(h))
    b = 0.22 + 0.08 * (1.0 - yy / float(h))
    img = np.stack([r, g, b], axis=2)

    # High-contrast blurred f/1.4 bokeh discs in background band [150..270, 440..680]
    bokeh = np.zeros((h, w, 3), dtype=np.float32)
    for cy, cx, rad, col in [
        (210.0, 500.0, 26.0, (0.95, 0.55, 0.18)),
        (215.0, 585.0, 30.0, (0.20, 0.72, 0.98)),
        (205.0, 645.0, 22.0, (0.92, 0.35, 0.62)),
    ]:
        dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
        disc = np.exp(-dist2 / (2.0 * (rad * 0.65) ** 2)).astype(np.float32)
        for ch in range(3):
            bokeh[:, :, ch] += disc * np.float32(col[ch] * 0.72)
    bokeh = _box_blur_sep_cd(bokeh, radius=10, passes=2)
    img = np.clip(img + bokeh, 0.0, 1.0)

    # Crisp in-focus textured terrain across entire bottom [280..512]
    fg_mask = yy >= 280.0
    ridge = (
        0.16 * np.sin(xx * 0.34 + yy * 0.22)
        + 0.12 * np.cos(xx * 0.67 - yy * 0.41)
        + 0.09 * np.sin(xx * 1.05 + yy * 0.88)
    )
    fg = 0.44 + ridge
    img[:, :, 0] = np.where(fg_mask, np.clip(fg * 0.95, 0.06, 0.92), img[:, :, 0])
    img[:, :, 1] = np.where(fg_mask, np.clip(fg * 0.88 + 0.03, 0.06, 0.92), img[:, :, 1])
    img[:, :, 2] = np.where(fg_mask, np.clip(fg * 0.76 + 0.06, 0.06, 0.92), img[:, :, 2])
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_helmert_chromatic_fiber_cuts_mixed_lighting_chroma_error_with_zero_curl() -> None:
    scene = _make_dof_mixed_scene(512, 512)[128:512, 64:448]
    gt_blur = _box_blur_sep_cd(scene, radius=8, passes=2)
    td = (scene - gt_blur) * np.float32(0.24)
    base_s = np.float32(0.06) + np.float32(0.64) * scene
    gt_s = np.float32(0.06) + np.float32(0.64) * np.clip(scene + td, 0.0, 1.0)

    lum = (0.2126 * gt_s[:, :, 0] + 0.7152 * gt_s[:, :, 1] + 0.0722 * gt_s[:, :, 2])[:, :, None]
    mixed_gain = (
        np.array([0.85, 1.02, 1.25], dtype=np.float32)[None, None, :] * (np.float32(1.0) - lum)
        + np.array([1.24, 1.07, 0.82], dtype=np.float32)[None, None, :] * lum
    )
    bad_mixed = np.clip(gt_s * mixed_gain, 0.0, 1.0)

    out_v4, _ = solve_log_radiance_riemannian_hodge_tile(
        base_s, bad_mixed, lam=0.015, adaptive=True, helmert_chromatic_fiber=False, tau_edge=0.06, pcg_iters=3, feather=64
    )
    out_v41, info = solve_log_radiance_riemannian_hodge_tile(
        base_s, bad_mixed, lam=0.015, adaptive=True, helmert_chromatic_fiber=True, tau_edge=0.06, pcg_iters=3, feather=64
    )
    sl = (slice(72, -72), slice(72, -72), slice(None))
    ce_v4 = float(np.sqrt(np.mean(((out_v4[sl][:, :, 0] - out_v4[sl][:, :, 2]) - (gt_s[sl][:, :, 0] - gt_s[sl][:, :, 2])) ** 2)))
    ce_v41 = float(np.sqrt(np.mean(((out_v41[sl][:, :, 0] - out_v41[sl][:, :, 2]) - (gt_s[sl][:, :, 0] - gt_s[sl][:, :, 2])) ** 2)))
    assert ce_v4 / max(1e-9, ce_v41) >= 1.5
    assert info["helmert_chromatic_fiber"] is True
    assert float(info["curl_dissipated_pct"]) >= 99.9
    assert float(info["curl_2form_after"]) < 1e-5
    assert float(np.max(np.abs(out_v41[0, :, :] - base_s[0, :, :]))) < 1e-5


def test_h3_focal_sharpness_map_separates_in_focus_edges_from_high_contrast_bokeh() -> None:
    h, w = 256, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    field = np.full((h, w), 0.15, dtype=np.float32)
    # Left half: high-contrast blurred f/1.4 bokeh bar (contrast 0.80, blur sigma ~ 12px)
    bokeh_bar = np.where((xx >= 64) & (xx <= 192), 0.80, 0.0).astype(np.float32)
    bokeh_bar = _box_blur_sep_cd(bokeh_bar[:, :, None], radius=14, passes=3)[:, :, 0]
    field += bokeh_bar
    # Right half: subtle crisp in-focus step edge (contrast only 0.28, sharp!)
    field[:, 384:] += 0.28

    l_field = np.log(field + np.float32(0.045))
    s_map = estimate_h3_focal_sharpness_map(l_field)

    s_bokeh_peak = float(np.percentile(s_map[48:208, 32:224], 95))
    s_focus_peak = float(np.percentile(s_map[48:208, 360:408], 95))
    assert s_focus_peak > s_bokeh_peak * 2.0


def test_h3_coherence_interferometer_gains_heldout_psnr_protects_f14_bokeh_and_zero_gibbs() -> None:
    gt = _make_dof_mixed_scene(512, 768)
    im_gt = Image.fromarray(np.clip(gt * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    soft = np.asarray(
        im_gt.resize((384, 256), Image.Resampling.LANCZOS).resize((768, 512), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0

    # Provide ONLY left-half in-focus foreground exemplar box; evaluate strictly on HELD-OUT right half!
    ex_box = (32, 300, 320, 496)
    exemplars = [(ex_box, gt[ex_box[1] : ex_box[3], ex_box[0] : ex_box[2], :].copy())]

    out, meta = apply_h3_coherence_interferometer_8k(
        soft,
        exemplars,
        exemplar_base_rgb=soft,
        strength=0.92,
        block_px=128,
        energy_thr=0.010,
        exclude_exemplar_boxes=True,
        gibbs_guard=True,
    )
    assert meta["applied"] is True
    assert float(meta["mean_msc_hi"]) > 0.15
    assert float(meta["s_focus"]) > 0.20

    # 1. Held-out crisp right foreground [300:496, 400:736] gains real PSNR!
    sl_fg = (slice(300, 496), slice(400, 736), slice(None))
    rmse_b = float(np.sqrt(np.mean((soft[sl_fg] - gt[sl_fg]) ** 2)))
    rmse_a = float(np.sqrt(np.mean((out[sl_fg] - gt[sl_fg]) ** 2)))
    psnr_gain = 20.0 * math.log10(rmse_b / max(1e-9, rmse_a))
    assert psnr_gain > 0.15

    # 2. High-contrast blurred f/1.4 bokeh band [160:260, 440:680] stays protected!
    sl_bokeh = (slice(160, 260), slice(440, 680), slice(None))
    bokeh_shift = float(np.mean(np.abs(out[sl_bokeh] - soft[sl_bokeh])))
    assert bokeh_shift < 0.002

    # 3. Smooth sky top [0:110] stays exact 0.0000!
    assert float(np.max(np.abs(out[:110, :, :] - soft[:110, :, :]))) == 0.0

    # 4. Global 5-neighbor Gibbs guard: never exceeds soft canvas [min, max] bounds!
    assert float(np.max(out)) <= float(np.max(soft)) + 1e-5
    assert float(np.min(out)) >= float(np.min(soft)) - 1e-5


def test_bowtie_monge_w2_scattering_preserves_parent_child_coupling_and_zero_bokeh_delta() -> None:
    gt = _make_dof_mixed_scene(512, 768)
    im_gt = Image.fromarray(np.clip(gt * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    soft = np.asarray(
        im_gt.resize((384, 256), Image.Resampling.LANCZOS).resize((768, 512), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0

    ref_patches = [gt[300:496, 40:340, :]]
    out, meta = apply_bowtie_monge_w2_scattering_8k(
        soft,
        reference_patches=ref_patches,
        blend=0.65,
        n_strata=4,
        block_px=128,
        energy_thr=0.010,
    )
    assert meta["mode"] == "bowtie_conditional_monge_w2_v4_1"
    assert int(meta["strata"]) == 4
    assert meta["reference_mode"] == "scene_6b_hotspots"
    assert float(meta["w1_reduction_x"]) >= 3.0
    assert float(np.max(np.abs(out[:110, :, :] - soft[:110, :, :]))) == 0.0

    # Prior mode (used by zero-tile flash-8k): zero overshoot on sharp step edge
    step = np.full((256, 256, 3), 0.14, dtype=np.float32)
    step[:, 128:, :] = 0.86
    out_p, meta_p = apply_bowtie_monge_w2_scattering_8k(step, reference_patches=None, blend=0.40, n_strata=4, block_px=64)
    assert meta_p["reference_mode"] == "optical_leptokurtic_prior"
    assert float(np.max(out_p)) <= float(np.max(step)) + 1e-5
    assert float(np.min(out_p)) >= float(np.min(step)) - 1e-5


def test_v4_1_default_pipeline_contract_uses_helmert_h3_and_bowtie_w2() -> None:
    class _MockQuadServer:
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
            raw = base64.b64decode(init_image_b64 or "")
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
            lp = _box_blur_sep_cd(arr, radius=3, passes=1)
            sharp = np.clip(arr + (arr - lp) * 0.26, 0.0, 1.0)
            buf = io.BytesIO()
            Image.fromarray(np.clip(sharp * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
            yield {"event": "png_bytes", "png_bytes": buf.getvalue()}

    scene = _make_dof_mixed_scene(540, 960)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "master.png"
        dst = tmp / "v41_8k.png"
        Image.fromarray(np.clip(scene * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(src)
        mock = _MockQuadServer()
        done_ev = None
        for ev in run_photonic_apex_8k(
            src_4k_path=src,
            dst_8k_path=dst,
            prompt="twilight portrait with crisp foreground and soft bokeh",
            negative_prompt="blurry",
            seed=41,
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
        assert done_ev["engine_paradigm"] == "dual_pythagorean_hyperbolic_gauge_v4_1"
        assert done_ev["seam_audit"]["fusion_mode"] == "helmert_fiber_log_riemannian_hodge_v4_1"
        assert done_ev["seam_audit"]["helmert_chromatic_fiber"] is True
        assert done_ev["h3_coherence_interferometer"]["applied"] is True
        assert done_ev["monge_w2_scattering"]["mode"] == "bowtie_conditional_monge_w2_v4_1"
        assert dst.is_file()
