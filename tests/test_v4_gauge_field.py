"""Pure-CPU mathematical verification tests for Photonic Apex v4.0 Self-Transporting Gauge-Field 8K Engine (0.0 MB VRAM)."""

from __future__ import annotations

import base64
import math
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

from photonic_apex.apex_8k import run_photonic_apex_8k
from photonic_apex.canvasdrift import _box_blur_sep_cd
from photonic_apex.energy_control import solve_hodge_helmholtz_tile
from photonic_apex.gauge_field import (
    apply_monge_w2_wavelet_scattering_8k,
    benchmark_gauge_field_8k,
    blend_log_riemannian_hodge_streaming_8k,
    solve_log_radiance_riemannian_hodge_tile,
    transport_so2_neural_residuals_8k,
)
from photonic_apex.receipts import format_brief, generate_photonic_card_svg, seal_receipt, verify_receipt_dict


def _make_textured_landscape(h: int = 512, w: int = 768) -> np.ndarray:
    """Smooth sky top + repeating multi-oriented rock/foliage texture bottom across left and right halves."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 0.10 + 0.08 * (yy / float(h))
    g = 0.14 + 0.10 * (yy / float(h))
    b = 0.24 + 0.10 * (1.0 - yy / float(h))
    img = np.stack([r, g, b], axis=2)

    mask = yy >= (h * 0.36)
    # Multi-scale self-similar rock ridges repeated across left and right sides at rotated angles
    ridge_a = 0.18 * np.sin(xx * 0.24 + yy * 0.18) + 0.12 * np.cos(xx * 0.51 - yy * 0.37)
    ridge_b = 0.14 * np.sin((xx * 0.19 - yy * 0.23) * 1.4) * np.cos((xx + yy) * 0.29)
    base_tex = 0.42 + ridge_a + ridge_b
    img[:, :, 0] = np.where(mask, np.clip(base_tex * 0.96, 0.05, 0.92), img[:, :, 0])
    img[:, :, 1] = np.where(mask, np.clip(base_tex * 0.88 + 0.04, 0.05, 0.92), img[:, :, 1])
    img[:, :, 2] = np.where(mask, np.clip(base_tex * 0.78 + 0.07, 0.05, 0.92), img[:, :, 2])
    return np.clip(img, 0.0, 1.0).astype(np.float32)


def test_log_radiance_riemannian_hodge_beats_linear_hodge_under_multiplicative_wb_gain() -> None:
    scene = _make_textured_landscape(384, 384)
    gt_blur = _box_blur_sep_cd(scene, radius=8, passes=2)
    true_detail = (scene - gt_blur) * np.float32(0.24)
    base_s = np.float32(0.06) + np.float32(0.62) * scene
    gt_s = np.float32(0.06) + np.float32(0.62) * np.clip(scene + true_detail, 0.0, 1.0)
    # Realistic multiplicative Kelvin white-balance & exposure mismatch
    mult_gain = np.array([1.28, 1.15, 0.90], dtype=np.float32)[None, None, :]
    bad_tile = np.clip(gt_s * mult_gain, 0.0, 1.0)

    lin_out, _ = solve_hodge_helmholtz_tile(base_s, bad_tile, lam=0.015, adaptive=True, pcg_iters=2, feather=56)
    log_out, log_info = solve_log_radiance_riemannian_hodge_tile(
        base_s, bad_tile, lam=0.015, adaptive=True, tau_edge=0.06, pcg_iters=3, feather=56
    )

    sl = (slice(72, -72), slice(72, -72), slice(None))
    rmse_lin = float(np.sqrt(np.mean((lin_out[sl] - gt_s[sl]) ** 2)))
    rmse_log = float(np.sqrt(np.mean((log_out[sl] - gt_s[sl]) ** 2)))
    assert rmse_lin / max(1e-9, rmse_log) >= 2.0
    assert float(log_info["curl_dissipated_pct"]) >= 99.9
    assert float(log_info["curl_2form_after"]) < 1e-5
    # Exact zero Dirichlet perimeter lock
    assert float(np.max(np.abs(log_out[0, :, :] - base_s[0, :, :]))) < 1e-5
    assert float(np.max(np.abs(log_out[:, 0, :] - base_s[:, 0, :]))) < 1e-5


def test_riemannian_edge_stopping_insulates_razor_silhouette_by_over_10x() -> None:
    sil_base = np.full((256, 256, 3), 0.08, dtype=np.float32)
    sil_base[48:208, 128:224, :] = 0.72
    sil_tile = sil_base.copy()
    sil_tile[48:208, 128:224, :] = np.clip(sil_base[48:208, 128:224, :] + 0.24, 0.0, 1.0)

    iso_out, _ = solve_hodge_helmholtz_tile(sil_base, sil_tile, lam=0.015, adaptive=False, feather=32)
    rie_out, info = solve_log_radiance_riemannian_hodge_tile(
        sil_base, sil_tile, lam=0.015, adaptive=False, tau_edge=0.05, pcg_iters=6, feather=32
    )
    bleed_iso = float(np.mean(np.abs(iso_out[64:192, 92:126, :] - sil_base[64:192, 92:126, :])))
    bleed_rie = float(np.mean(np.abs(rie_out[64:192, 92:126, :] - sil_base[64:192, 92:126, :])))
    assert bleed_iso / max(1e-9, bleed_rie) >= 10.0
    assert info["riemannian_edge_stopping"] is True


def test_so2_sheaf_transport_improves_heldout_psnr_and_keeps_smooth_sky_quiet() -> None:
    gt = _make_textured_landscape(512, 768)
    im_gt = Image.fromarray(np.clip(gt * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    soft = np.asarray(
        im_gt.resize((384, 256), Image.Resampling.LANCZOS).resize((768, 512), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0

    # Provide ONLY left-half exemplar box; evaluate strictly on HELD-OUT unseen right half!
    ex_box = (40, 220, 320, 480)
    exemplars = [(ex_box, gt[ex_box[1] : ex_box[3], ex_box[0] : ex_box[2], :].copy())]

    trans, meta = transport_so2_neural_residuals_8k(
        soft,
        exemplars,
        strength=0.90,
        patch_size=7,
        stride=3,
        sim_threshold=0.72,
        min_patch_energy=0.04,
        block_px=128,
        energy_thr=0.010,
        exclude_exemplar_boxes=True,
    )
    assert meta["applied"] is True
    assert int(meta["atom_count"]) >= 64
    assert float(meta["matched_patch_pct"]) > 15.0

    # Held-out right region [240:480, 400:720] must gain real PSNR!
    sl = (slice(240, 480), slice(400, 720), slice(None))
    rmse_b = float(np.sqrt(np.mean((soft[sl] - gt[sl]) ** 2)))
    rmse_a = float(np.sqrt(np.mean((trans[sl] - gt[sl]) ** 2)))
    psnr_gain = 20.0 * math.log10(rmse_b / max(1e-9, rmse_a))
    assert psnr_gain > 0.05
    # Smooth sky top [0:120] must remain untouched
    assert float(np.mean(np.abs(trans[:120, :, :] - soft[:120, :, :]))) < 1e-5


def test_monge_w2_wavelet_scattering_reduces_w1_distance_with_zero_bokeh_noise_and_zero_gibbs() -> None:
    gt = _make_textured_landscape(512, 768)
    im_gt = Image.fromarray(np.clip(gt * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB")
    soft = np.asarray(
        im_gt.resize((384, 256), Image.Resampling.LANCZOS).resize((768, 512), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0

    # Scene-locked mode against ground-truth reference patch
    ref_patches = [gt[220:480, 80:360, :]]
    out, meta = apply_monge_w2_wavelet_scattering_8k(
        soft,
        reference_patches=ref_patches,
        blend=0.65,
        block_px=128,
        energy_thr=0.010,
    )
    assert meta["reference_mode"] == "scene_6b_hotspots"
    assert float(meta["w1_reduction_x"]) >= 3.0
    # Smooth top sky must stay strictly bit-identical (0.0000 bokeh delta!)
    assert float(np.max(np.abs(out[:120, :, :] - soft[:120, :, :]))) == 0.0

    # Prior mode (used by zero-tile flash-8k) on sharp step edge: 0.0 overshoot & 0.0 bokeh delta
    step = np.full((256, 256, 3), 0.12, dtype=np.float32)
    step[:, 128:, :] = 0.88
    out_prior, meta_p = apply_monge_w2_wavelet_scattering_8k(step, reference_patches=None, blend=0.40, block_px=64)
    assert meta_p["reference_mode"] == "optical_leptokurtic_prior"
    assert float(np.max(out_prior)) <= float(np.max(step)) + 1e-5
    assert float(np.min(out_prior)) >= float(np.min(step)) - 1e-5


def test_run_photonic_apex_8k_v4_gauge_field_quad_atlas_wire_contract() -> None:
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
            assert width == 1024 and height == 1024
            raw = base64.b64decode(init_image_b64 or "")
            # Inject subtle authentic micro-sharpening to simulate real 6B residual!
            import io

            im = Image.open(io.BytesIO(raw)).convert("RGB")
            arr = np.asarray(im, dtype=np.float32) / 255.0
            lp = _box_blur_sep_cd(arr, radius=3, passes=1)
            sharp = np.clip(arr + (arr - lp) * 0.25, 0.0, 1.0)
            buf = io.BytesIO()
            Image.fromarray(np.clip(sharp * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(buf, format="PNG")
            yield {"event": "png_bytes", "png_bytes": buf.getvalue()}

    scene = _make_textured_landscape(540, 960)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        src = tmp / "master.png"
        dst = tmp / "gauge_8k.png"
        Image.fromarray(np.clip(scene * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(src)
        mock = _MockQuadServer()
        done_ev = None
        for ev in run_photonic_apex_8k(
            src_4k_path=src,
            dst_8k_path=dst,
            prompt="patagonia mountain sunrise",
            negative_prompt="blurry",
            seed=19,
            srv=mock,
            pack_id="z_image_turbo_hero",
            target_width=1920,
            target_height=1080,
            tile_size=256,
            overlap=64,
            max_focal_tiles=4,
            fusion_mode="log_riemannian_hodge",
            quad_atlas=True,
            so2_transport=True,
            monge_w2_scattering=True,
        ):
            if ev.get("event") == "apex8k_done":
                done_ev = ev
        assert done_ev is not None
        assert mock.calls == 1
        assert done_ev["engine_paradigm"] == "dual_pythagorean_hyperbolic_gauge_v4_1"
        assert done_ev["seam_audit"]["fusion_mode"] == "helmert_fiber_log_riemannian_hodge_v4_1"
        assert done_ev["seam_audit"]["seamless_verified"] is True
        assert done_ev["h3_coherence_interferometer"]["applied"] is True
        assert done_ev["so2_sheaf_transport"]["applied"] is True
        assert done_ev["monge_w2_scattering"]["applied"] is True
        assert dst.is_file()


def test_benchmark_gauge_field_8k_receipt_and_v4_svg_card() -> None:
    scene = _make_textured_landscape(540, 960)
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "scene.png"
        Image.fromarray(np.clip(scene * 255.0 + 0.5, 0, 255).astype(np.uint8), mode="RGB").save(src)
        res = benchmark_gauge_field_8k(
            src,
            target_width=1920,
            target_height=1080,
            tile_size=256,
            overlap=64,
            max_focal_tiles=4,
        )
        sealed = seal_receipt(res)
        assert verify_receipt_dict(sealed)["valid"] is True
        assert sealed["schema_version"] == "photonic_apex.bench_8k.v4_1"
        assert sealed["python_gpu_vram_mb"] == 0.0
        assert float(sealed["log_riemannian_proof"]["wb_rmse_reduction_x"]) >= 2.0
        assert float(sealed["log_riemannian_proof"]["silhouette_bleed_reduction_x"]) >= 10.0
        assert float(sealed["log_riemannian_proof"]["helmert_chroma_reduction_x"]) >= 1.3
        assert sealed["h3_coherence_interferometer"]["applied"] is True
        assert sealed["so2_sheaf_transport"]["applied"] is True
        assert float(sealed["monge_w2_scattering"]["w1_reduction_x"]) >= 2.0

        brief = format_brief(sealed)
        assert "bench-8k v4.1" in brief
        assert "helmert_log_riemannian_hodge:" in brief
        assert "h3_coherence_interferometer:" in brief

        svg = generate_photonic_card_svg(sealed)
        ET.fromstring(svg)
        assert "Hyperbolic Gauge 8K v4.1" in svg
        assert "Helmert Log-Hodge" in svg


def test_comfyui_dropin_nodes_zero_pytorch_contract() -> None:
    """Verify all 3 standalone ComfyUI drop-in nodes execute cleanly on duck-typed BHWC tensors without PyTorch."""
    import importlib.util

    nodes_path = Path(__file__).resolve().parent.parent / "integrations" / "comfyui" / "photonic_apex_nodes.py"
    spec = importlib.util.spec_from_file_location("photonic_apex_comfy_nodes", str(nodes_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert len(mod.NODE_CLASS_MAPPINGS) == 3

    class _FakeComfyTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def detach(self) -> "_FakeComfyTensor":
            return self

        def cpu(self) -> "_FakeComfyTensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def new_tensor(self, arr: np.ndarray) -> "_FakeComfyTensor":
            return _FakeComfyTensor(arr)

    scene = _make_textured_landscape(256, 384)
    ten = _FakeComfyTensor(scene[None, ...])

    fov = mod.PhotonicApexSubmodularFoveator()
    boxes_json, prev_t, brief_f = fov.compute_hotspots(ten, max_focal_windows=2, window_size=128)
    assert isinstance(prev_t, _FakeComfyTensor)
    assert prev_t.numpy().shape == (1, 256, 384, 3)
    assert "Submodular SAT" in brief_f

    patch_t = _FakeComfyTensor(np.clip(scene[96:224, 96:224, :] * 1.22, 0.0, 1.0)[None, ...])
    weld = mod.PhotonicApexLogRiemannianWelder()
    welded_t, brief_w = weld.weld_patch(ten, patch_t, box_x0=96, box_y0=96, box_x1=224, box_y1=224)
    assert isinstance(welded_t, _FakeComfyTensor)
    assert "Helmert Log-Riemannian Hodge v4.1" in brief_w

    refiner = mod.PhotonicApexGaugeTransportRefiner()
    ref_t, brief_r = refiner.refine_gauge_field(
        welded_t,
        monogenic_strength=0.20,
        monge_w2_blend=0.35,
        exemplar_patch=patch_t,
        exemplar_box_json="[96, 96, 224, 224]",
        so2_strength=0.50,
    )
    assert isinstance(ref_t, _FakeComfyTensor)
    assert ref_t.numpy().shape == (1, 256, 384, 3)
    assert "Gauge-Field Refiner v4.1" in brief_r

