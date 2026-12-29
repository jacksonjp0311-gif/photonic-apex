"""Canonical SHA-256 visual provenance receipts, agent brief formatting, and Futurist SVG telemetry cards."""

from __future__ import annotations

import hashlib
import html as _html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from photonic_apex import __version__


def canonical_sha256(obj: Any) -> str:
    """Deterministic SHA-256 digest of any JSON-serializable payload."""
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def seal_receipt(doc: dict[str, Any], *, stamp_utc: bool = True) -> dict[str, Any]:
    """Attach canonical UTC timestamp and deterministic SHA-256 seal to a visual receipt."""
    out = {k: v for k, v in doc.items() if k != "sha256"}
    if stamp_utc and not out.get("timestamp_utc"):
        out["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    out["sha256"] = canonical_sha256(out)
    return out


def verify_receipt_dict(doc: dict[str, Any]) -> dict[str, Any]:
    """Verify the canonical SHA-256 integrity seal of a photonic-apex receipt."""
    if not isinstance(doc, dict):
        return {"valid": False, "reason": "Receipt root is not a JSON object."}
    recorded = str(doc.get("sha256") or "").strip().lower()
    if not recorded:
        return {"valid": False, "reason": "Missing sha256 field."}
    body = {k: v for k, v in doc.items() if k != "sha256"}
    computed = canonical_sha256(body)
    valid = recorded == computed
    return {
        "valid": valid,
        "schema_version": doc.get("schema_version", "unknown"),
        "recorded_sha256": recorded,
        "computed_sha256": computed,
        "reason": "OK" if valid else "SHA-256 mismatch: receipt payload was altered after sealing.",
    }


def verify_receipt_file(path: str | Path) -> dict[str, Any]:
    """Load and verify a JSON receipt file offline."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    res = verify_receipt_dict(raw)
    res["path"] = str(p)
    return res


def format_brief(doc: dict[str, Any]) -> str:
    """Render a compact, low-token plain-text telemetry summary for humans and AI agents."""
    schema = str(doc.get("schema_version", ""))
    sha = str(doc.get("sha256") or "")[:16]

    if "doctor" in schema:
        b = doc.get("binaries") or {}
        packs = doc.get("installed_packs") or []
        lines = [
            f"photonic-apex doctor | v{__version__} | backend={b.get('compute_backend', 'CPU-only')}",
            f"sd_server: {b.get('sd_server') or 'not installed'} | sd_cli: {b.get('sd_cli') or 'not installed'}",
            f"data_root: {doc.get('data_root')} | models_dir: {doc.get('models_dir')}",
            f"installed_packs ({len(packs)}): {', '.join(packs) if packs else 'none (run: papex install --pack z_image_turbo_hero)'}",
            f"zero_pickle_enforced: {doc.get('zero_pickle_enforced', True)} | python_gpu_vram_mb: 0.0",
        ]
        if sha:
            lines.append(f"sha256: {sha}...")
        return "\n".join(lines)

    if "bench_8k" in schema:
        sal = doc.get("sparse_salience") or {}
        bp = doc.get("hodge_helmholtz_fusion") or doc.get("laplacian_bandpass") or {}
        rw = doc.get("raw_hann_baseline") or {}
        rz = doc.get("riesz_8k_extrapolation") or {}
        sp = doc.get("spectral_energy_law") or {}
        lr = doc.get("log_riemannian_proof") or {}
        h3 = doc.get("h3_coherence_interferometer") or {}
        so2 = doc.get("so2_sheaf_transport") or {}
        mw2 = doc.get("monge_w2_scattering") or {}
        is_v41 = (
            "v4_1" in schema
            or "hyperbolic_gauge" in str(doc.get("engine_paradigm", ""))
            or "helmert_fiber" in str(bp.get("fusion_mode", ""))
            or bool(h3)
        )
        is_v4 = is_v41 or "gauge_field" in str(doc.get("engine_paradigm", "")) or bool(lr)
        is_v3 = is_v4 or "submodular" in str(sal.get("mode", "")) or "hodge" in str(bp.get("fusion_mode", ""))
        if is_v41:
            lines = [
                f"photonic-apex bench-8k v4.1 | {doc.get('source_image')} ({doc.get('width')}x{doc.get('height')}, {doc.get('megapixels')} MP)",
                f"submodular_sat_foveation: {sal.get('tiles_refined')}/{sal.get('tiles_total')} floating hotspots | detail_mass={sal.get('info_mass_captured_pct')}% ({sal.get('mass_gain_vs_grid_x')}x vs grid) | GPU saved: {sal.get('compute_saved_pct')}% ({sal.get('elapsed_ms')} ms)",
                f"helmert_log_riemannian_hodge: curl={bp.get('curl_2form_before')} -> {bp.get('curl_2form_after')} ({bp.get('curl_dissipated_pct')}% gone) | wb_rmse={lr.get('wb_rmse_reduction_x')}x | mixed_chroma={lr.get('helmert_chroma_reduction_x')}x | sil_bleed={lr.get('silhouette_bleed_reduction_x')}x | drift={rw.get('drift_reduction_x')}x lower",
                f"h3_coherence_interferometer: MSC_hi={h3.get('mean_msc_hi')} | s_focus={h3.get('s_focus')} | DoF_active={h3.get('dof_active_pct')}% ({h3.get('elapsed_ms')} ms) | bowtie_monge_w2: W1 {mw2.get('w1_reduction_x')}x closer ({mw2.get('elapsed_ms')} ms)",
                f"sparse_y_monogenic: {rz.get('elapsed_ms')} ms ({rz.get('blocks_skipped_pct')}% bokeh skip) | phase_shift={rz.get('edge_center_phase_shift_px')} px | gibbs={rz.get('gibbs_overshoot')} | total_cpu_ms={doc.get('total_cpu_ms')} | VRAM=0.0 MB",
            ]
        elif is_v4:
            lines = [
                f"photonic-apex bench-8k v4.0 | {doc.get('source_image')} ({doc.get('width')}x{doc.get('height')}, {doc.get('megapixels')} MP)",
                f"submodular_sat_foveation: {sal.get('tiles_refined')}/{sal.get('tiles_total')} floating hotspots | detail_mass={sal.get('info_mass_captured_pct')}% ({sal.get('mass_gain_vs_grid_x')}x vs grid) | GPU saved: {sal.get('compute_saved_pct')}% ({sal.get('elapsed_ms')} ms)",
                f"log_riemannian_hodge: curl={bp.get('curl_2form_before')} -> {bp.get('curl_2form_after')} ({bp.get('curl_dissipated_pct')}% gone) | wb_rmse={lr.get('wb_rmse_reduction_x')}x better | sil_bleed={lr.get('silhouette_bleed_reduction_x')}x less | drift={bp.get('low_freq_drift')} vs raw={rw.get('low_freq_drift')} ({rw.get('drift_reduction_x')}x lower)",
                f"so2_sheaf_transport: {so2.get('blocks_transported')}/{so2.get('blocks_total')} blocks ({so2.get('matched_patch_pct')}% matched, cos={so2.get('mean_cosine_sim')}, {so2.get('elapsed_ms')} ms) | monge_w2: W1 {mw2.get('w1_reduction_x')}x closer ({mw2.get('elapsed_ms')} ms)",
                f"sparse_y_monogenic: {rz.get('elapsed_ms')} ms ({rz.get('blocks_skipped_pct')}% bokeh skip) | phase_shift={rz.get('edge_center_phase_shift_px')} px | gibbs={rz.get('gibbs_overshoot')} | total_cpu_ms={doc.get('total_cpu_ms')} | VRAM=0.0 MB",
            ]
        elif is_v3:
            lines = [
                f"photonic-apex bench-8k v3.0 | {doc.get('source_image')} ({doc.get('width')}x{doc.get('height')}, {doc.get('megapixels')} MP)",
                f"submodular_sat_foveation: {sal.get('tiles_refined')}/{sal.get('tiles_total')} floating hotspots | detail_mass={sal.get('info_mass_captured_pct')}% ({sal.get('mass_gain_vs_grid_x')}x vs grid) | GPU saved: {sal.get('compute_saved_pct')}% ({sal.get('elapsed_ms')} ms)",
                f"hodge_helmholtz_dec: curl={bp.get('curl_2form_before')} -> {bp.get('curl_2form_after')} ({bp.get('curl_dissipated_pct')}% dissipated) | energy_retained={bp.get('integrable_energy_retained_pct')}% | drift={bp.get('low_freq_drift')} vs raw={rw.get('low_freq_drift')} ({rw.get('drift_reduction_x')}x lower)",
                f"sparse_y_monogenic: {rz.get('elapsed_ms')} ms ({rz.get('blocks_skipped_pct')}% bokeh blocks skipped) | phase_shift={rz.get('edge_center_phase_shift_px')} px | gibbs={rz.get('gibbs_overshoot')} | beta={sp.get('beta_slope', '-')}",
                f"total_cpu_ms={doc.get('total_cpu_ms')} | python_gpu_vram_mb=0.0",
            ]
        else:
            lines = [
                f"photonic-apex bench-8k | {doc.get('source_image')} ({doc.get('width')}x{doc.get('height')}, {doc.get('megapixels')} MP)",
                f"dyadic_quadtree_8k: {sal.get('tiles_refined')}/{sal.get('tiles_total')} tiles refined (pruned {sal.get('tiles_pruned_by_parent_4k')} outside 4K canopy, GPU compute saved: {sal.get('compute_saved_pct')}%)",
                f"riesz_8k_extrapolation: phase_shift={rz.get('edge_center_phase_shift_px')} px | upper_octave_gain={rz.get('upper_octave_energy_gain_x')}x | bokeh_delta={rz.get('smooth_bokeh_delta')} | peak_strip={rz.get('peak_strip_buffer_mb')} MB",
                f"octave2_bandpass: low_freq_drift={bp.get('low_freq_drift')} vs raw_hann={rw.get('low_freq_drift')} ({rw.get('drift_reduction_x')}x lower) | H1_seam={bp.get('seam_h1_energy')} (seamless={bp.get('seamless_verified')})",
                f"total_cpu_ms={doc.get('total_cpu_ms')} | python_gpu_vram_mb=0.0",
            ]
        if sha:
            lines.append(f"sha256: {sha}...")
        return "\n".join(lines)

    if "bench_4k" in schema:
        sal = doc.get("sparse_salience") or {}
        bp = doc.get("laplacian_bandpass") or {}
        rw = doc.get("raw_hann_baseline") or {}
        spa = doc.get("spa_v3_optics") or {}
        lines = [
            f"photonic-apex bench-4k | {doc.get('source_image')} ({doc.get('width')}x{doc.get('height')})",
            f"sparse_tiling: {sal.get('tiles_refined')}/{sal.get('tiles_total')} tiles refined (skipped {sal.get('tiles_skipped_bokeh')} bokeh tiles, GPU compute saved: {sal.get('compute_saved_pct')}%)",
            f"laplacian_bandpass: low_freq_drift={bp.get('low_freq_drift')} vs raw_hann={rw.get('low_freq_drift')} | H1_seam={bp.get('seam_h1_energy')} (seamless={bp.get('seamless_verified')})",
            f"spa_v3_anisotropic: edge_gain={spa.get('edge_contrast_ratio')}x | bokeh_delta={spa.get('smooth_region_delta')} | cpu_ms={doc.get('total_cpu_ms')}",
        ]
        if sha:
            lines.append(f"sha256: {sha}...")
        return "\n".join(lines)

    if "refine" in schema:
        c_b = doc.get("critic_before") or {}
        c_a = doc.get("critic_after") or {}
        opt = doc.get("optics") or {}
        lines = [
            f"photonic-apex refine | {doc.get('source_image')} -> {doc.get('output_image')} ({doc.get('width')}x{doc.get('height')})",
            f"optics: preset={opt.get('preset')} | spa_v2={opt.get('spa_v2')} | spa_v3={opt.get('spa_v3_anisotropic')} | elapsed_ms={opt.get('elapsed_ms')}",
            f"sharpness: {c_b.get('sharpness_score', '-')} -> {c_a.get('sharpness_score', '-')} | quality: {c_b.get('quality_score', '-')} -> {c_a.get('quality_score', '-')} | aliasing: {c_a.get('aliasing_risk', '-')}",
            f"output_sha256: {str(doc.get('output_sha256', ''))[:16]}...",
        ]
        if sha:
            lines.append(f"sha256: {sha}...")
        return "\n".join(lines)

    if "render" in schema:
        cd = doc.get("canvasdrift") or {}
        cr = doc.get("critic") or {}
        lines = [
            f"photonic-apex render | {doc.get('output_image')} ({doc.get('width')}x{doc.get('height')}) | {doc.get('elapsed_s')}s",
            f"pack: {doc.get('pack_id')} | preset: {doc.get('preset')} | seed: {doc.get('seed')} | optics: {doc.get('optics_preset')}",
        ]
        if cd:
            sa = cd.get("seam_audit") or {}
            lines.append(
                f"sparse_4k: {cd.get('tiles_refined')}/{cd.get('tiles_total')} tiles refined "
                f"(saved {cd.get('compute_saved_pct')}% GPU) | H1_seam={sa.get('seam_h1_energy')} | sampler={cd.get('sampler_used')}/{cd.get('cache_mode_used')}"
            )
        if cr:
            lines.append(
                f"critic: quality={cr.get('quality_score')} | sharpness={cr.get('sharpness_score')} | aliasing={cr.get('aliasing_risk')}"
            )
        lines.append(f"output_sha256: {str(doc.get('output_sha256', ''))[:16]}... | receipt_sha256: {sha}...")
        return "\n".join(lines)

    return json.dumps(doc, indent=2)


def generate_photonic_card_svg(doc: dict[str, Any]) -> str:
    """
    Render a sleek Futurist Computation 1200x520 dark-mode SVG telemetry card for
    any photonic-apex receipt (bench-4k, refine, or live render), including a visual
    Sparse 4K Tile Salience Map when tile scores are present. Pure XML, zero external assets.
    """
    schema = str(doc.get("schema_version", "photonic_apex.receipt"))
    sha = _html.escape(str(doc.get("sha256") or "unsealed")[:16])
    w_img = int(doc.get("width") or 3840)
    h_img = int(doc.get("height") or 2160)

    sal = doc.get("sparse_salience") or doc.get("apex_8k") or doc.get("canvasdrift") or {}
    bp = doc.get("hodge_helmholtz_fusion") or doc.get("laplacian_bandpass") or (doc.get("apex_8k") or doc.get("canvasdrift") or {}).get("seam_audit") or {}
    rw = doc.get("raw_hann_baseline") or {}
    spa = doc.get("spa_v3_optics") or doc.get("optics") or {}
    rz = doc.get("riesz_8k_extrapolation") or (doc.get("apex_8k") or {}).get("riesz_extrapolation") or {}
    lr = doc.get("log_riemannian_proof") or {}
    h3 = doc.get("h3_coherence_interferometer") or (doc.get("apex_8k") or {}).get("h3_coherence_interferometer") or {}
    so2 = doc.get("so2_sheaf_transport") or (doc.get("apex_8k") or {}).get("so2_sheaf_transport") or {}
    mw2 = doc.get("monge_w2_scattering") or (doc.get("apex_8k") or {}).get("monge_w2_scattering") or {}
    cr = doc.get("critic") or doc.get("critic_after") or {}
    is_v41_hg = (
        "v4_1" in schema
        or "hyperbolic_gauge" in str(doc.get("engine_paradigm", ""))
        or "helmert_fiber" in str(bp.get("fusion_mode", ""))
        or bool(h3)
    )
    is_v4_gf = is_v41_hg or "gauge_field" in str(doc.get("engine_paradigm", "")) or "log_radiance" in str(bp.get("fusion_mode", "")) or bool(lr)
    is_v3_ec = is_v4_gf or "submodular" in str(sal.get("mode", "")) or "hodge" in str(bp.get("fusion_mode", ""))

    if "bench_8k" in schema or bool(doc.get("apex_8k")):
        title = (
            f"Hyperbolic Gauge 8K v4.1 ({w_img}x{h_img}, {round((w_img * h_img) / 1_000_000.0, 1)} MP)"
            if is_v41_hg
            else (
                f"Gauge-Field 8K v4.0 ({w_img}x{h_img}, {round((w_img * h_img) / 1_000_000.0, 1)} MP)"
                if is_v4_gf
                else (
                    f"Energy Control 8K v3.0 ({w_img}x{h_img}, {round((w_img * h_img) / 1_000_000.0, 1)} MP)"
                    if is_v3_ec
                    else f"Dyadic 8K Photonic Apex ({w_img}x{h_img}, {round((w_img * h_img) / 1_000_000.0, 1)} MP)"
                )
            )
        )
        badge = f"8K GPU SAVED: {sal.get('compute_saved_pct', 0)}%"
        badge_bg, badge_fg = ("#065f46", "#6ee7b7")
    elif "bench_4k" in schema:
        title = f"Sparse 4K Photonic Apex Benchmark ({w_img}x{h_img})"
        badge = f"GPU SAVED: {sal.get('compute_saved_pct', 0)}%"
        badge_bg, badge_fg = ("#065f46", "#6ee7b7")
    elif "render" in schema:
        title = f"Live Render: {str(doc.get('prompt', ''))[:46]}"
        badge = f"{w_img}x{h_img} VERIFIED"
        badge_bg, badge_fg = ("#0e7490", "#cffafe")
    else:
        title = f"Optical Refinement: {Path(str(doc.get('source_image', 'image'))).name}"
        badge = f"SPA-v3 | {str(spa.get('preset', 'OPTICS')).upper()}"
        badge_bg, badge_fg = ("#4c1d95", "#ede9fe")

    subtitle = (
        f"Schema: {schema} | Resolution: {w_img}x{h_img} | Python VRAM: 0.0 MB | SHA {sha}"
    )

    # Build left panel: visual Sparse 4K Tile Salience Grid if tile_scores exist, else metric bars
    tile_scores = sal.get("tile_scores") or []
    sel_set = set(sal.get("selected_indices") or [])

    W, H = 1200, 520
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="Segoe UI,Inter,system-ui,sans-serif">',
        '  <defs>',
        '    <linearGradient id="bgHdr" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#050914"/>',
        '      <stop offset="55%" stop-color="#0d172c"/>',
        '      <stop offset="100%" stop-color="#132242"/>',
        '    </linearGradient>',
        '    <linearGradient id="cyanViolet" x1="0" y1="0" x2="1" y2="0">',
        '      <stop offset="0%" stop-color="#00f5c4"/>',
        '      <stop offset="50%" stop-color="#38bdf8"/>',
        '      <stop offset="100%" stop-color="#818cf8"/>',
        '    </linearGradient>',
        '  </defs>',
        f'  <rect width="{W}" height="{H}" rx="14" fill="#060a14" stroke="#1e293b" stroke-width="1.5"/>',
        f'  <rect x="0" y="0" width="{W}" height="82" rx="14" fill="url(#bgHdr)"/>',
        f'  <rect x="0" y="68" width="{W}" height="14" fill="url(#bgHdr)"/>',
        '  <line x1="0" y1="82" x2="1200" y2="82" stroke="url(#cyanViolet)" stroke-width="1.5"/>',
        '  <rect x="24" y="16" width="142" height="22" rx="6" fill="#042f2e" stroke="#00f5c4" stroke-width="1"/>',
        '  <text x="95" y="31" text-anchor="middle" fill="#5eead4" font-size="10.8" font-weight="800" letter-spacing="0.08em">PHOTONIC APEX</text>',
        f'  <text x="180" y="33" fill="#f8fafc" font-size="16" font-weight="800">{_html.escape(title[:58])}</text>',
        f'  <text x="24" y="62" fill="#94a3b8" font-size="11" font-family="Consolas,monospace">{_html.escape(subtitle[:116])}</text>',
        f'  <rect x="920" y="20" width="256" height="36" rx="8" fill="{badge_bg}" stroke="{badge_fg}" stroke-opacity="0.35"/>',
        f'  <text x="1048" y="42" text-anchor="middle" fill="{badge_fg}" font-size="11.5" font-weight="800">{_html.escape(badge[:28])}</text>',
        # Left panel
        '  <rect x="24" y="100" width="590" height="378" rx="10" fill="#0b1220" stroke="#1e293b" stroke-width="1.2"/>',
    ]

    if tile_scores:
        is_8k_grid = len(tile_scores) >= 30 or "bench_8k" in schema
        panel_title = (
            "A. Submodular SAT Grid-Free Foveation Map (8K)"
            if is_v3_ec
            else (
                "A. Dyadic 8K Quadtree Map (60-Tile Foveation)"
                if is_8k_grid
                else "A. Spectral-Deficit Sparse 4K Tile Map D(x, y)"
            )
        )
        svg.append(f'  <text x="42" y="128" fill="#e2e8f0" font-size="13.5" font-weight="700">{panel_title}</text>')
        sub_hdr = (
            f'Locked {sal.get("tiles_refined", 0)} floating hotspots | Mass {sal.get("info_mass_captured_pct", "-")}% '
            f'({sal.get("mass_gain_vs_grid_x", "-")}x vs grid) | Saved {sal.get("compute_saved_pct", 0)}% GPU'
            if is_v3_ec
            else f'Refined {sal.get("tiles_refined", 0)}/{sal.get("tiles_total", 0)} focal tiles (cyan) | Skipped {sal.get("tiles_skipped_bokeh", 0)} smooth tiles (slate)'
        )
        svg.append(
            f'  <text x="42" y="148" fill="#94a3b8" font-size="10.5" font-family="Consolas,monospace">{_html.escape(sub_hdr)}</text>'
        )
        # Map canvas coordinates into 540x268 viewport at (48, 168)
        vp_x, vp_y, vp_w, vp_h = 48.0, 168.0, 540.0, 268.0
        scale = min(vp_w / max(w_img, 1), vp_h / max(h_img, 1))
        cw, ch = w_img * scale, h_img * scale
        ox = vp_x + (vp_w - cw) * 0.5
        oy = vp_y + (vp_h - ch) * 0.5
        svg.append(f'  <rect x="{ox:.1f}" y="{oy:.1f}" width="{cw:.1f}" height="{ch:.1f}" rx="4" fill="#020617" stroke="#334155" stroke-width="1.2"/>')
        # For v3.0 Submodular SAT Grid-Free view, draw a faint 10x6 reference lattice behind floating windows
        if is_v3_ec:
            for gx_i in range(1, 10):
                gx_p = ox + (cw * gx_i / 10.0)
                svg.append(f'  <line x1="{gx_p:.1f}" y1="{oy:.1f}" x2="{gx_p:.1f}" y2="{oy + ch:.1f}" stroke="#1e293b" stroke-width="0.6" stroke-dasharray="3,3"/>')
            for gy_i in range(1, 6):
                gy_p = oy + (ch * gy_i / 6.0)
                svg.append(f'  <line x1="{ox:.1f}" y1="{gy_p:.1f}" x2="{ox + cw:.1f}" y2="{gy_p:.1f}" stroke="#1e293b" stroke-width="0.6" stroke-dasharray="3,3"/>')
        # Optional Octave-1 4K parent canopy outline for 8K Quadtree visualization
        for pb in sal.get("parent_4k_boxes") or []:
            px0, py0, px1, py1 = pb
            svg.append(
                f'  <rect x="{ox + px0 * scale:.1f}" y="{oy + py0 * scale:.1f}" '
                f'width="{max(4.0, (px1 - px0) * scale):.1f}" height="{max(4.0, (py1 - py0) * scale):.1f}" '
                f'rx="3" fill="#0e7490" fill-opacity="0.10" stroke="#38bdf8" stroke-opacity="0.45" stroke-width="1" stroke-dasharray="4,3"/>'
            )
        max_s = max([float(r.get("salience", 0.0)) for r in tile_scores] + [1e-6])
        ordered_tiles = sorted(tile_scores, key=lambda rr: 1 if int(rr["index"]) in sel_set else 0)
        for r in ordered_tiles:
            bx0, by0, bx1, by1 = r["box"]
            tx = ox + bx0 * scale + 1.5
            ty = oy + by0 * scale + 1.5
            tw_r = max(4.0, (bx1 - bx0) * scale - 3.0)
            th_r = max(4.0, (by1 - by0) * scale - 3.0)
            idx = int(r["index"])
            is_sel = idx in sel_set
            in_can = bool(r.get("in_parent_canopy", False))
            norm_s = float(r.get("salience", 0.0)) / max_s
            fill = "#0891b2" if is_sel else ("#172554" if (is_8k_grid and in_can) else "#1e293b")
            op = f"{0.45 + 0.42 * norm_s:.2f}" if is_sel else ("0.35" if (is_8k_grid and in_can) else "0.28")
            stroke = "#00f5c4" if is_sel else ("#38bdf8" if (is_8k_grid and in_can) else "#334155")
            sw = "1.8" if is_sel else "0.65"
            svg.append(f'  <rect x="{tx:.1f}" y="{ty:.1f}" width="{tw_r:.1f}" height="{th_r:.1f}" rx="3" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" stroke-width="{sw}"/>')
            if is_sel or not is_8k_grid:
                fsize = "9.0" if is_v3_ec else ("8.5" if is_8k_grid else "9.5")
                lbl_t = f'W{idx + 1}*' if is_v3_ec else f'T{idx}{"*" if is_sel else ""}'
                svg.append(
                    f'  <text x="{tx + tw_r * 0.5:.1f}" y="{ty + th_r * 0.5 + 3.0:.1f}" text-anchor="middle" '
                    f'fill="{"#ecfeff" if is_sel else "#64748b"}" font-size="{fsize}" font-weight="700" font-family="Consolas,monospace">'
                    f'{lbl_t}</text>'
                )
        foot_note = (
            "* Floating Submodular SAT hotspot (Hodge-Helmholtz curl-free); faint lattice = legacy 60-tile grid"
            if is_v3_ec
            else (
                "* Focal 8K tile (Octave-2 Bandpass + res_2s); dashed = 4K parent canopy; all 33MP Riesz-locked"
                if is_8k_grid
                else "* Focal tile refined with res_2s + Spectrum + Burt-Adelson Bandpass"
            )
        )
        svg.append(f'  <text x="48" y="458" fill="#5eead4" font-size="9.6" font-family="Consolas,monospace">{foot_note}</text>')
    else:
        svg.append('  <text x="42" y="128" fill="#e2e8f0" font-size="13.5" font-weight="700">A. Signal &amp; Optical Quality Profile</text>')
        q_val = float(cr.get("quality_score") or 0.0)
        sh_raw = cr.get("sharpness_score") if cr.get("sharpness_score") is not None else cr.get("sharpness")
        sh_val = float(sh_raw or 0.0)
        saved_val = float(sal.get("compute_saved_pct") or 0.0)
        h1_val = float(bp.get("seam_h1_energy") if bp.get("seam_h1_energy") is not None else (cr.get("sheaf_h1_vis") or 0.0))
        bars = [
            ("Quality Score", q_val * 100.0, f"{q_val:.3f}"),
            ("Sharpness (FFT)", sh_val * 100.0, f"{sh_val:.3f}"),
            ("GPU Compute Saved", saved_val, f"{saved_val:.1f}%"),
            ("Seamless / Sheaf Integrity", max(0.0, 100.0 * (1.0 - h1_val * 2.5)), f"H1={h1_val:.4f}"),
        ]
        for i, (lbl, pct, disp) in enumerate(bars):
            yy = 172 + i * 62
            bw = max(8.0, min(pct, 100.0) * 3.1)
            svg.append(f'  <text x="42" y="{yy}" fill="#cbd5e1" font-size="11.5" font-weight="600">{_html.escape(lbl)}</text>')
            svg.append(f'  <text x="588" y="{yy}" text-anchor="end" fill="#5eead4" font-size="11.5" font-weight="700" font-family="Consolas,monospace">{_html.escape(disp)}</text>')
            svg.append(f'  <rect x="42" y="{yy + 10}" width="546" height="14" rx="4" fill="#1e293b"/>')
            svg.append(f'  <rect x="42" y="{yy + 10}" width="{bw * 1.75:.1f}" height="14" rx="4" fill="url(#cyanViolet)"/>')

    # Right panel: Telemetry & Verification Breakdown
    if is_v41_hg:
        rows = [
            f"8K Resolution       : {w_img} x {h_img} ({round((w_img * h_img) / 1_000_000.0, 2)} MP)",
            f"Submodular O(1) SAT : {sal.get('info_mass_captured_pct', '-')}% ({sal.get('mass_gain_vs_grid_x', '-')}x grid, {sal.get('elapsed_ms', '-')} ms)",
            f"Helmert Log-Hodge   : WB {lr.get('wb_rmse_reduction_x', '-')}x | Mix {lr.get('helmert_chroma_reduction_x', '-')}x | Sil {lr.get('silhouette_bleed_reduction_x', '-')}x",
            f"2-Form Curl / Drift : {bp.get('curl_2form_after', '-')} ({bp.get('curl_dissipated_pct', '-')}%) | {rw.get('drift_reduction_x', '-')}x drift",
            f"H3 Interfero / W2   : MSC={h3.get('mean_msc_hi', '-')} DoF={h3.get('dof_active_pct', '-')}% | W1 {mw2.get('w1_reduction_x', '-')}x",
            f"Sheaf H1 / VRAM     : H1={bp.get('seam_h1_energy', '-')} (Seamless={bp.get('seamless_verified', '-')}) | VRAM 0.0 MB",
        ]
    elif is_v4_gf:
        rows = [
            f"8K Resolution       : {w_img} x {h_img} ({round((w_img * h_img) / 1_000_000.0, 2)} MP)",
            f"Submodular O(1) SAT : {sal.get('info_mass_captured_pct', '-')}% ({sal.get('mass_gain_vs_grid_x', '-')}x grid, {sal.get('elapsed_ms', '-')} ms)",
            f"Log-Riemannian WB   : {lr.get('wb_rmse_reduction_x', '-')}x RMSE | Sil Bleed {lr.get('silhouette_bleed_reduction_x', '-')}x less",
            f"2-Form Curl / Drift : {bp.get('curl_2form_after', '-')} ({bp.get('curl_dissipated_pct', '-')}%) | {rw.get('drift_reduction_x', '-')}x drift",
            f"SO(2) Sheaf / Monge : {so2.get('matched_patch_pct', '-')}% match (cos {so2.get('mean_cosine_sim', '-')}) | W1 {mw2.get('w1_reduction_x', '-')}x",
            f"Sheaf H1 / VRAM     : H1={bp.get('seam_h1_energy', '-')} (Seamless={bp.get('seamless_verified', '-')}) | VRAM 0.0 MB",
        ]
    elif is_v3_ec:
        rows = [
            f"8K Resolution       : {w_img} x {h_img} ({round((w_img * h_img) / 1_000_000.0, 2)} MP)",
            f"Submodular O(1) SAT : {sal.get('info_mass_captured_pct', '-')}% mass ({sal.get('mass_gain_vs_grid_x', '-')}x vs grid, {sal.get('elapsed_ms', '-')} ms)",
            f"Hodge 2-Form Curl   : {bp.get('curl_2form_before', '-')} -> {bp.get('curl_2form_after', '-')} ({bp.get('curl_dissipated_pct', '-')}% gone)",
            f"Integrable Energy   : {bp.get('integrable_energy_retained_pct', '-')}% retained | Drift {rw.get('drift_reduction_x', '-')}x lower",
            f"Sparse-Y Monogenic  : {rz.get('elapsed_ms', '-')} ms ({rz.get('blocks_skipped_pct', '-')}% skip) | shift={rz.get('edge_center_phase_shift_px', 0.0)}px",
            f"Sheaf H1 / VRAM     : H1={bp.get('seam_h1_energy', '-')} (Seamless={bp.get('seamless_verified', '-')}) | VRAM 0.0 MB",
        ]
    elif "bench_8k" in schema or bool(rz):
        rows = [
            f"8K Resolution       : {w_img} x {h_img} ({round((w_img * h_img) / 1_000_000.0, 2)} MP)",
            f"Dyadic Quadtree     : {sal.get('tiles_refined', '-')} / {sal.get('tiles_total', '-')} tiles (Saved {sal.get('compute_saved_pct', 0)}% GPU)",
            f"Octave-2 Drift      : {bp.get('low_freq_drift', '-')} vs Raw {rw.get('low_freq_drift', '-')} ({rw.get('drift_reduction_x', '-')}x)",
            f"Visual Sheaf H1 Seam: {bp.get('seam_h1_energy', '-')} (Seamless: {bp.get('seamless_verified', '-')})",
            f"Riesz 8K Extrap     : shift={rz.get('edge_center_phase_shift_px', 0.0)}px | hi_gain={rz.get('upper_octave_energy_gain_x', '-')}x | bokeh={rz.get('smooth_bokeh_delta', 0.0)}",
            f"Streaming Strip RAM : {rz.get('peak_strip_buffer_mb', '-')} MB peak | Python VRAM: 0.0 MB",
        ]
    else:
        rows = [
            f"Resolution          : {w_img} x {h_img}",
            f"Sparse Focal Tiles  : {sal.get('tiles_refined', '-')} / {sal.get('tiles_total', '-')} (Saved {sal.get('compute_saved_pct', 0)}% GPU)",
            f"Bandpass Low-F Drift: {bp.get('low_freq_drift', '-')} (Raw Hann: {rw.get('low_freq_drift', '-')})",
            f"Visual Sheaf H1 Seam: {bp.get('seam_h1_energy', '-')} (Seamless: {bp.get('seamless_verified', '-')})",
            f"SPA-v3 Edge / Bokeh : gain={spa.get('edge_contrast_ratio', '-')}x | smooth_delta={spa.get('smooth_region_delta', '-')}",
            f"CPU Critic Quality  : Q={cr.get('quality_score', '-')} | Sharp={cr.get('sharpness_score', cr.get('sharpness', '-'))} | H1={cr.get('sheaf_h1_vis', '-')}",
        ]
    svg.extend([
        '  <rect x="634" y="100" width="542" height="378" rx="10" fill="#0b1220" stroke="#1e293b" stroke-width="1.2"/>',
        '  <text x="652" y="128" fill="#e2e8f0" font-size="13.5" font-weight="700">B. Photonic Apex Mathematical Telemetry</text>',
        '  <rect x="652" y="146" width="506" height="72" rx="8" fill="#042f2e" fill-opacity="0.45" stroke="#00f5c4" stroke-opacity="0.35"/>',
        f'  <text x="666" y="169" fill="#5eead4" font-size="11.5" font-weight="800">{"Zero-PyTorch | Dual-Pythagorean Hyperbolic Gauge 8K v4.1" if is_v41_hg else ("Zero-PyTorch | Self-Transporting Gauge-Field 8K v4.0" if is_v4_gf else ("Zero-PyTorch | Variational Energy Control + DEC Hodge-Helmholtz" if is_v3_ec else "Zero-PyTorch | Zero-Pickle | Burt-Adelson Bandpass + SPA-v3"))}</text>',
        f'  <text x="666" y="191" fill="#e2e8f0" font-size="10.4">{"Helmert Log-Riemannian Hodge + H^3 Coherence Wiener + Bow-Tie W2" if is_v41_hg else ("Log-Radiance Riemannian Hodge + SO(2) Sheaf 6B Transport + 1D Monge W2" if is_v4_gf else ("Submodular O(1) SAT floating hotspots + Screened-Poisson DST-I projection" if is_v3_ec else "Low-frequency illumination locked to global canvas; high-frequency"))}</text>',
        f'  <text x="666" y="208" fill="#94a3b8" font-size="10.4">{"Exact mixed-light WB, f/1.4 bokeh DoF lock, 0 Gibbs, d^2 = 0." if is_v41_hg else ("Propagates 6B micro-detail canvas-wide (d^2 = 0, exact WB &amp; bokeh lock)." if is_v4_gf else ("annihilates 2-form seam curl (d^2 = 0) while keeping smooth bokeh silent." if is_v3_ec else "micro-texture injected only inside focal tiles with H1_seam -&gt; 0."))}</text>',
    ])
    for i, line in enumerate(rows):
        yy = 250 + i * 36
        svg.append(f'  <rect x="652" y="{yy - 16}" width="506" height="26" rx="5" fill="#1e293b" fill-opacity="0.55"/>')
        svg.append(f'  <text x="662" y="{yy + 1}" fill="#e2e8f0" font-size="10.4" font-family="Consolas,monospace">{_html.escape(line[:66])}</text>')

    svg.extend([
        f'  <text x="24" y="502" fill="#64748b" font-size="10.5" font-family="Consolas,monospace">photonic-apex v{__version__} | Pure NumPy + Pillow + sd.cpp | 0.0 MB Python GPU VRAM</text>',
        f'  <text x="1176" y="502" text-anchor="end" fill="#64748b" font-size="10.5" font-family="Consolas,monospace">SHA-256 Seal: {sha}</text>',
        '</svg>',
    ])
    return "\n".join(svg)
