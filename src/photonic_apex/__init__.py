"""photonic-apex: Zero-PyTorch, zero-pickle Dual-Pythagorean Hyperbolic Gauge-Field 8K/4K/2K/1K engine."""

from __future__ import annotations

__version__ = "4.1.0"

from photonic_apex.apex_8k import (
    benchmark_sparse_8k_math,
    blend_octave2_bandpass_streaming_8k,
    compute_dyadic_8k_quadtree,
    phase_locked_riesz_extrapolate_8k_rgb,
    run_photonic_apex_8k,
)
from photonic_apex.energy_control import (
    benchmark_energy_control_8k,
    blend_hodge_helmholtz_streaming_8k,
    compute_info_energy_density,
    compute_submodular_sat_foveation,
    measure_spectral_energy_law,
    monogenic_sparse_y_lift_8k,
    pack_foveal_quad_atlas,
    solve_hodge_helmholtz_tile,
    unpack_foveal_quad_atlas,
)
from photonic_apex.gauge_field import (
    apply_bowtie_monge_w2_scattering_8k,
    apply_h3_coherence_interferometer_8k,
    apply_monge_w2_wavelet_scattering_8k,
    benchmark_gauge_field_8k,
    blend_log_riemannian_hodge_streaming_8k,
    build_so2_exemplar_dictionary,
    estimate_h3_focal_sharpness_map,
    solve_log_radiance_riemannian_hodge_tile,
    transport_so2_neural_residuals_8k,
)
from photonic_apex.canvasdrift import (
    benchmark_sparse_4k_math,
    blend_tiles_hann,
    blend_tiles_laplacian_bandpass,
    compute_tile_salience_scores,
    make_hann_feather_mask,
    make_tile_grid,
    run_canvasdrift_tiling,
)
from photonic_apex.feynman_kac import (
    boltzmann_resample_particles,
    compute_trajectory_curvature,
    evaluate_gibbs_potential,
    generate_particle_seeds,
)
from photonic_apex.models import MODEL_PACKS, ModelRegistry, default_data_root
from photonic_apex.optics import (
    OPTICS_PRESETS,
    anisotropic_structure_tensor_spa_v3,
    apply_optics_image,
    apply_optics_rgb,
    load_rgb_f32,
    phase_locked_detail_transfer_rgb,
    save_rgb_f32,
    spectral_prior_align_rgb,
)
from photonic_apex.pipeline import ImagineEngine as PhotonicEngine
from photonic_apex.receipts import (
    canonical_sha256,
    format_brief,
    generate_photonic_card_svg,
    seal_receipt,
    verify_receipt_dict,
    verify_receipt_file,
)
from photonic_apex.router import analyze_and_route
from photonic_apex.security import (
    ALLOWED_WEIGHT_EXTS,
    FORBIDDEN_PICKLE_EXTS,
    safe_resolve_under,
    sha256_file,
    validate_safe_weight_path,
)
from photonic_apex.visual_critic import (
    analyze_visual_rgb,
    detect_periodic_grid_aliasing_rgb,
)

__all__ = [
    "__version__",
    "ALLOWED_WEIGHT_EXTS",
    "FORBIDDEN_PICKLE_EXTS",
    "MODEL_PACKS",
    "OPTICS_PRESETS",
    "ModelRegistry",
    "PhotonicEngine",
    "analyze_and_route",
    "analyze_visual_rgb",
    "anisotropic_structure_tensor_spa_v3",
    "apply_bowtie_monge_w2_scattering_8k",
    "apply_h3_coherence_interferometer_8k",
    "apply_monge_w2_wavelet_scattering_8k",
    "apply_optics_image",
    "apply_optics_rgb",
    "benchmark_energy_control_8k",
    "benchmark_gauge_field_8k",
    "benchmark_sparse_4k_math",
    "benchmark_sparse_8k_math",
    "blend_hodge_helmholtz_streaming_8k",
    "blend_log_riemannian_hodge_streaming_8k",
    "blend_octave2_bandpass_streaming_8k",
    "blend_tiles_hann",
    "blend_tiles_laplacian_bandpass",
    "boltzmann_resample_particles",
    "build_so2_exemplar_dictionary",
    "canonical_sha256",
    "compute_dyadic_8k_quadtree",
    "compute_info_energy_density",
    "compute_submodular_sat_foveation",
    "compute_tile_salience_scores",
    "compute_trajectory_curvature",
    "default_data_root",
    "detect_periodic_grid_aliasing_rgb",
    "estimate_h3_focal_sharpness_map",
    "evaluate_gibbs_potential",
    "format_brief",
    "generate_particle_seeds",
    "generate_photonic_card_svg",
    "load_rgb_f32",
    "make_hann_feather_mask",
    "make_tile_grid",
    "measure_spectral_energy_law",
    "monogenic_sparse_y_lift_8k",
    "pack_foveal_quad_atlas",
    "phase_locked_detail_transfer_rgb",
    "phase_locked_riesz_extrapolate_8k_rgb",
    "run_canvasdrift_tiling",
    "run_photonic_apex_8k",
    "safe_resolve_under",
    "save_rgb_f32",
    "seal_receipt",
    "sha256_file",
    "solve_hodge_helmholtz_tile",
    "solve_log_radiance_riemannian_hodge_tile",
    "spectral_prior_align_rgb",
    "transport_so2_neural_residuals_8k",
    "unpack_foveal_quad_atlas",
    "validate_safe_weight_path",
    "verify_receipt_dict",
    "verify_receipt_file",
]
