"""Pure-CPU tests for optics presets, SPA-v2, detail transfer, visual critic, router, and Feynman-Kac."""

from __future__ import annotations

import numpy as np

from photonic_apex.feynman_kac import (
    boltzmann_resample_particles,
    compute_trajectory_curvature,
    evaluate_gibbs_potential,
    generate_particle_seeds,
)
from photonic_apex.optics import (
    OPTICS_PRESETS,
    apply_optics_rgb,
    phase_locked_detail_transfer_rgb,
    spectral_prior_align_rgb,
)
from photonic_apex.router import analyze_and_route
from photonic_apex.visual_critic import analyze_visual_rgb, detect_periodic_grid_aliasing_rgb


def _make_scene(h: int = 256, w: int = 256) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = 0.35 + 0.25 * np.sin(xx * 0.09) * np.cos(yy * 0.07)
    g = 0.40 + 0.20 * np.cos(xx * 0.05 + yy * 0.08)
    b = 0.45 + 0.15 * np.sin((xx - yy) * 0.06)
    return np.clip(np.stack([r, g, b], axis=2), 0.0, 1.0).astype(np.float32)


def test_all_optics_presets_and_spa_v2_bounded() -> None:
    img = _make_scene()
    spa = spectral_prior_align_rgb(img, strength=0.25)
    assert spa.shape == img.shape
    assert np.all(np.isfinite(spa))
    assert float(np.min(spa)) >= 0.0 and float(np.max(spa)) <= 1.0

    dt = phase_locked_detail_transfer_rgb(img, spa, radius=3, gain=0.6)
    assert dt.shape == img.shape and np.all(np.isfinite(dt))

    for pname in OPTICS_PRESETS:
        out = apply_optics_rgb(img, preset=pname, seed=101)
        assert out.shape == img.shape
        assert np.all(np.isfinite(out))
        assert float(np.min(out)) >= 0.0 and float(np.max(out)) <= 1.0


def test_visual_critic_and_aliasing_detector() -> None:
    clean = _make_scene(256, 256)
    rep = analyze_visual_rgb(clean)
    rep_u8 = analyze_visual_rgb(np.clip(clean * 255.0, 0, 255).astype(np.uint8))
    assert rep.get("ok") is True
    assert float(rep["quality_score"]) > 0.20
    assert abs(float(rep["quality_score"]) - float(rep_u8["quality_score"])) < 0.02

    # Crisp multi-scale geometric edges should score noticeably higher than smooth sine waves
    crisp = clean.copy()
    crisp[40:216:12, 40:216, :] = 0.92
    crisp[40:216, 40:216:14, 0] = 0.08
    rep_crisp = analyze_visual_rgb(crisp)
    assert float(rep_crisp["quality_score"]) > float(rep["quality_score"]) + 0.25

    # Inject strong synthetic checkerboard aliasing
    yy, xx = np.mgrid[0:256, 0:256]
    checker = (((xx % 2) ^ (yy % 2)).astype(np.float32) * 0.45)[:, :, None]
    aliased = np.clip(clean * 0.5 + checker, 0.0, 1.0)
    al_clean = detect_periodic_grid_aliasing_rgb(clean)
    al_bad = detect_periodic_grid_aliasing_rgb(aliased)
    assert float(al_bad["grid_spike"]) > float(al_clean["grid_spike"])
    assert float(al_bad["nyquist_parity_ratio"]) > float(al_clean["nyquist_parity_ratio"])


def test_feynman_kac_particles_and_router() -> None:
    seeds = generate_particle_seeds(42, k=4)
    assert len(seeds) == 4 and len(set(seeds)) == 4

    f1 = _make_scene(64, 64)[:, :, 0]
    f2 = np.clip(f1 + 0.08, 0.0, 1.0)
    curv = compute_trajectory_curvature(f1, f2)
    assert curv > 0.0

    pot = evaluate_gibbs_potential(
        visual_critic={"quality_score": 0.88, "sharpness": 0.90, "sheaf_h1_vis": 0.22},
        curvature_kappa=curv,
    )
    assert 0.0 <= pot["gibbs_reward"] <= 1.0

    particles = [
        {"seed": seeds[0], "gibbs_reward": 0.92, "curvature_kappa": 0.25},
        {"seed": seeds[1], "gibbs_reward": 0.41, "curvature_kappa": 0.80},
        {"seed": seeds[2], "gibbs_reward": 0.85, "curvature_kappa": 0.28},
    ]
    res = boltzmann_resample_particles(particles, beta=8.0)
    assert res["ok"] is True
    assert res["winner"]["seed"] == seeds[0]
    assert res["ess"] >= 1.0

    decision = analyze_and_route(
        prompt="Ultra detailed 4K architectural portrait of a futuristic photonics observatory",
        mode="image",
        installed_packs={"z_image_turbo_hero", "flux2_klein_turbo", "neural_upscalers_vulkan"},
        has_neural_upscaler=True,
        has_realism_lora=True,
    )
    assert decision.pack_id in ("z_image_turbo_hero", "flux2_klein_turbo")
