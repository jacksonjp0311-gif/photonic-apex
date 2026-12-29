"""
Photonic Apex v4.1 ComfyUI Custom Node Pack (Zero-PyTorch Core, 0.0 MB Python VRAM)
===================================================================================
Drop-in 3-node pack bringing Photonic Apex v4.1 Dual-Pythagorean Hyperbolic
Gauge-Field 8K mathematics directly into any ComfyUI workflow:

  1. PhotonicApexSubmodularFoveator   - Grid-free O(1) Submodular SAT hotspot finder
  2. PhotonicApexLogRiemannianWelder  - Helmert Chromatic-Fiber Log-Riemannian Hodge welder
  3. PhotonicApexGaugeTransportRefiner - Sparse-Y Monogenic + H^3 Coherence Wiener + Bow-Tie W2

Uses duck-typed tensor conversion so ComfyUI [B, H, W, C] tensors convert cleanly
to NumPy float32 CPU arrays and back without importing PyTorch inside photonic-apex.
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np

from photonic_apex.energy_control import (
    compute_submodular_sat_foveation,
    measure_spectral_energy_law,
    monogenic_sparse_y_lift_8k,
)
from photonic_apex.gauge_field import (
    apply_bowtie_monge_w2_scattering_8k,
    apply_h3_coherence_interferometer_8k,
    blend_log_riemannian_hodge_streaming_8k,
)


def _to_numpy_bhwc(image: Any) -> tuple[np.ndarray, Any]:
    """Convert a ComfyUI [B, H, W, C] tensor or NumPy array into float32 [B, H, W, C] on CPU."""
    if hasattr(image, "detach") and hasattr(image, "cpu"):
        arr = np.asarray(image.detach().cpu().numpy(), dtype=np.float32)
        return (arr[None, ...] if arr.ndim == 3 else arr), image
    arr = np.asarray(image, dtype=np.float32)
    return (arr[None, ...] if arr.ndim == 3 else arr), None


def _from_numpy_bhwc(arr: np.ndarray, like_tensor: Any) -> Any:
    """Wrap float32 [B, H, W, C] back into the caller's tensor type (zero torch import)."""
    out = np.clip(arr, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    if like_tensor is not None and hasattr(like_tensor, "new_tensor"):
        return like_tensor.new_tensor(out)
    return out


class PhotonicApexSubmodularFoveator:
    """Grid-free Submodular O(1) Integral-Image (SAT) Hotspot Foveator."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "max_focal_windows": ("INT", {"default": 4, "min": 1, "max": 12, "step": 1}),
                "window_size": ("INT", {"default": 1024, "min": 256, "max": 1536, "step": 64}),
            }
        }

    RETURN_TYPES = ("STRING", "IMAGE", "STRING")
    RETURN_NAMES = ("boxes_json", "preview_image", "telemetry_brief")
    FUNCTION = "compute_hotspots"
    CATEGORY = "PhotonicApex/v4_GaugeField"

    def compute_hotspots(
        self,
        image: Any,
        max_focal_windows: int = 4,
        window_size: int = 1024,
    ) -> tuple[str, Any, str]:
        bhwc, like = _to_numpy_bhwc(image)
        rgb = bhwc[0]
        sat = compute_submodular_sat_foveation(
            rgb,
            max_focal_windows=int(max_focal_windows),
            window_size=int(window_size),
        )
        # Render crisp cyan hotspot rectangles onto preview copy
        prev = rgb.copy()
        h, w, _ = prev.shape
        border = max(3, min(h, w) // 240)
        cyan = np.array([0.0, 0.96, 0.77], dtype=np.float32)
        boxes_out = []
        for x0, y0, x1, y1 in sat["boxes"]:
            boxes_out.append([int(x0), int(y0), int(x1), int(y1)])
            prev[y0 : min(h, y0 + border), x0:x1, :] = cyan
            prev[max(0, y1 - border) : y1, x0:x1, :] = cyan
            prev[y0:y1, x0 : min(w, x0 + border), :] = cyan
            prev[y0:y1, max(0, x1 - border) : x1, :] = cyan

        brief = (
            f"Submodular SAT: {sat['tiles_refined']}/{sat['tiles_total']} hotspots | "
            f"mass={sat['info_mass_captured_pct']}% ({sat['mass_gain_vs_grid_x']}x vs grid) | "
            f"GPU saved={sat['compute_saved_pct']}% | {sat['elapsed_ms']} ms"
        )
        return (json.dumps({"boxes": boxes_out}), _from_numpy_bhwc(prev[None, ...], like), brief)


class PhotonicApexLogRiemannianWelder:
    """Log-Radiance Anisotropic Riemannian Hodge-Helmholtz Zero-Seam Tile Welder."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "base_image": ("IMAGE",),
                "refined_patch": ("IMAGE",),
                "box_x0": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "box_y0": ("INT", {"default": 0, "min": 0, "max": 16384}),
                "box_x1": ("INT", {"default": 512, "min": 16, "max": 16384}),
                "box_y1": ("INT", {"default": 512, "min": 16, "max": 16384}),
                "tau_edge": ("FLOAT", {"default": 0.06, "min": 0.01, "max": 0.30, "step": 0.01}),
                "pcg_iters": ("INT", {"default": 3, "min": 1, "max": 8, "step": 1}),
                "helmert_chromatic_fiber": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("welded_image", "telemetry_brief")
    FUNCTION = "weld_patch"
    CATEGORY = "PhotonicApex/v4_GaugeField"

    def weld_patch(
        self,
        base_image: Any,
        refined_patch: Any,
        box_x0: int = 0,
        box_y0: int = 0,
        box_x1: int = 512,
        box_y1: int = 512,
        tau_edge: float = 0.06,
        pcg_iters: int = 3,
        helmert_chromatic_fiber: bool = True,
    ) -> tuple[Any, str]:
        base_b, like = _to_numpy_bhwc(base_image)
        patch_b, _ = _to_numpy_bhwc(refined_patch)
        base = base_b[0]
        patch = patch_b[0]
        h, w, _ = base.shape
        x0 = max(0, min(w - 8, int(box_x0)))
        y0 = max(0, min(h - 8, int(box_y0)))
        x1 = max(x0 + 8, min(w, int(box_x1)))
        y1 = max(y0 + 8, min(h, int(box_y1)))

        fused, audit = blend_log_riemannian_hodge_streaming_8k(
            base,
            [((x0, y0, x1, y1), patch)],
            helmert_chromatic_fiber=bool(helmert_chromatic_fiber),
            tau_edge=float(tau_edge),
            pcg_iters=int(pcg_iters),
        )
        brief = (
            f"Helmert Log-Riemannian Hodge v4.1: curl_gone={audit['curl_dissipated_pct']}% "
            f"(after={audit['curl_2form_after']}) | drift={audit['low_freq_drift']} | "
            f"H1_seam={audit['seam_h1_energy']} | {audit['elapsed_ms']} ms"
        )
        return (_from_numpy_bhwc(fused[None, ...], like), brief)


class PhotonicApexGaugeTransportRefiner:
    """Sparse-Y Monogenic Lift + H^3 Defocus-Gated Coherence Interferometer + Conditional Bow-Tie Monge W2."""

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "image": ("IMAGE",),
                "monogenic_strength": ("FLOAT", {"default": 0.22, "min": 0.0, "max": 0.45, "step": 0.02}),
                "monge_w2_blend": ("FLOAT", {"default": 0.40, "min": 0.0, "max": 0.85, "step": 0.04}),
            },
            "optional": {
                "exemplar_patch": ("IMAGE",),
                "exemplar_box_json": ("STRING", {"default": ""}),
                "so2_strength": ("FLOAT", {"default": 0.85, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("refined_image", "telemetry_brief")
    FUNCTION = "refine_gauge_field"
    CATEGORY = "PhotonicApex/v4_GaugeField"

    def refine_gauge_field(
        self,
        image: Any,
        monogenic_strength: float = 0.22,
        monge_w2_blend: float = 0.40,
        exemplar_patch: Any = None,
        exemplar_box_json: str = "",
        so2_strength: float = 0.85,
    ) -> tuple[Any, str]:
        bhwc, like = _to_numpy_bhwc(image)
        rgb = bhwc[0]
        spec = measure_spectral_energy_law(rgb)

        if float(monogenic_strength) > 1e-4:
            u8 = np.clip(rgb * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
            out_u8, mono = monogenic_sparse_y_lift_8k(u8, strength=float(monogenic_strength), wavelet_texture_strength=0.08)
            work = out_u8.astype(np.float32) * np.float32(1.0 / 255.0)
        else:
            work = rgb.copy()
            mono = {"blocks_skipped_pct": 100.0, "elapsed_ms": 0.0}

        ref_patches: list[np.ndarray] | None = None
        h3_summary = "skipped"
        if exemplar_patch is not None and float(so2_strength) > 1e-4:
            ex_b, _ = _to_numpy_bhwc(exemplar_patch)
            ex_rgb = ex_b[0]
            ref_patches = [ex_rgb]
            h, w, _ = work.shape
            box = (0, 0, min(w, ex_rgb.shape[1]), min(h, ex_rgb.shape[0]))
            if exemplar_box_json.strip():
                try:
                    parsed = json.loads(exemplar_box_json)
                    if isinstance(parsed, dict) and parsed.get("boxes"):
                        b0 = parsed["boxes"][0]
                        box = (int(b0[0]), int(b0[1]), int(b0[2]), int(b0[3]))
                    elif isinstance(parsed, list) and len(parsed) == 4:
                        box = (int(parsed[0]), int(parsed[1]), int(parsed[2]), int(parsed[3]))
                except Exception:
                    pass
            work, h3 = apply_h3_coherence_interferometer_8k(
                work,
                [(box, ex_rgb)],
                strength=float(so2_strength),
                gibbs_guard=True,
            )
            h3_summary = f"MSC={h3['mean_msc_hi']} DoF={h3['dof_active_pct']}%"

        if float(monge_w2_blend) > 1e-4:
            work, mw2 = apply_bowtie_monge_w2_scattering_8k(
                work,
                reference_patches=ref_patches,
                blend=float(monge_w2_blend),
                n_strata=4,
            )
        else:
            mw2 = {"w1_reduction_x": 1.0, "elapsed_ms": 0.0}

        brief = (
            f"Gauge-Field Refiner v4.1 | beta={spec['beta_slope']} | "
            f"Sparse-Y skip={mono['blocks_skipped_pct']}% | H^3={h3_summary} | "
            f"Bow-Tie W2={mw2['w1_reduction_x']}x"
        )
        return (_from_numpy_bhwc(work[None, ...], like), brief)


NODE_CLASS_MAPPINGS = {
    "PhotonicApexSubmodularFoveator": PhotonicApexSubmodularFoveator,
    "PhotonicApexLogRiemannianWelder": PhotonicApexLogRiemannianWelder,
    "PhotonicApexGaugeTransportRefiner": PhotonicApexGaugeTransportRefiner,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PhotonicApexSubmodularFoveator": "Photonic Apex: Submodular SAT Foveator",
    "PhotonicApexLogRiemannianWelder": "Photonic Apex: Helmert Log-Riemannian Seam Welder",
    "PhotonicApexGaugeTransportRefiner": "Photonic Apex: H^3 Interferometer + Bow-Tie W2 Refiner",
}
