"""Unified human- and agent-friendly CLI for photonic-apex (`papex`)."""

from __future__ import annotations

import argparse
import http.server
import json
import secrets
import socketserver
import sys
import time
from pathlib import Path
from typing import Any

from photonic_apex import __version__
from photonic_apex.apex_8k import benchmark_sparse_8k_math
from photonic_apex.canvasdrift import benchmark_sparse_4k_math
from photonic_apex.models import MODEL_PACKS, ModelRegistry, default_data_root
from photonic_apex.optics import OPTICS_PRESETS, apply_optics_image, load_rgb_f32
from photonic_apex.pipeline import ASPECT_PRESETS, STYLE_PRESETS, ImagineEngine
from photonic_apex.receipts import (
    format_brief,
    generate_photonic_card_svg,
    seal_receipt,
    verify_receipt_file,
)
from photonic_apex.security import ALLOWED_WEIGHT_EXTS, FORBIDDEN_PICKLE_EXTS, sha256_file
from photonic_apex.visual_critic import analyze_visual_rgb


def _add_output_flags(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--brief", action="store_true", help="Print compact low-token summary (recommended for AI agents)")
    sp.add_argument("--json", dest="force_json", action="store_true", help="Print full JSON receipt to stdout")
    sp.add_argument("--out", default="", help="Write SHA-256-sealed JSON receipt to path")
    sp.add_argument("--card-svg", default="", help="Write Futurist Computation dark-mode SVG telemetry card to path")


def _emit_outputs(doc: dict[str, Any], args: argparse.Namespace, *, seal: bool = True) -> dict[str, Any]:
    payload = seal_receipt(doc) if seal else doc
    if getattr(args, "out", ""):
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if getattr(args, "card_svg", ""):
        cp = Path(args.card_svg)
        cp.parent.mkdir(parents=True, exist_ok=True)
        cp.write_text(generate_photonic_card_svg(payload), encoding="utf-8")

    if getattr(args, "brief", False):
        print(format_brief(payload))
        if getattr(args, "out", ""):
            print(f"receipt_saved: {args.out}")
        if getattr(args, "card_svg", ""):
            print(f"card_svg_saved: {args.card_svg}")
    elif getattr(args, "force_json", False) or not getattr(args, "out", ""):
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(format_brief(payload))
        print(f"receipt_saved: {args.out}")
    return payload


def cmd_doctor(args: argparse.Namespace) -> int:
    reg = ModelRegistry()
    bstat = reg.binaries_status()
    packs = reg.list_packs()
    installed = [p["pack_id"] for p in packs if p.get("installed")]
    doc: dict[str, Any] = {
        "schema_version": "photonic_apex.doctor.v1",
        "version": __version__,
        "data_root": str(default_data_root()),
        "models_dir": str(reg.models_dir),
        "bin_dir": str(reg.bin_dir),
        "binaries": bstat,
        "installed_packs": installed,
        "total_packs_available": len(packs),
        "upscaler_installed": str(reg.find_upscaler_model() or ""),
        "realism_lora_installed": str(reg.find_realism_lora() or ""),
        "zero_pickle_enforced": True,
        "allowed_weight_exts": sorted(ALLOWED_WEIGHT_EXTS),
        "forbidden_pickle_exts": sorted(FORBIDDEN_PICKLE_EXTS),
        "python_gpu_vram_mb": 0.0,
    }
    _emit_outputs(doc, args, seal=True)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    reg = ModelRegistry()
    packs = reg.list_packs()
    if args.brief:
        print(f"photonic-apex models | {reg.models_dir}")
        for p in packs:
            st = "INSTALLED" if p.get("installed") else "available"
            print(f"  {p['pack_id']:26s} | {st:9s} | {p.get('title', '')}")
        return 0
    print(json.dumps({"models_dir": str(reg.models_dir), "packs": packs}, indent=2))
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    reg = ModelRegistry()
    if args.runtime:
        print("Installing verified native stable-diffusion.cpp runtime bundle...", flush=True)
        for ev in reg.install_binary_bundle():
            if ev.get("event") in ("done", "error", "phase"):
                print(json.dumps(ev), flush=True)
        return 0
    if args.pack:
        if args.pack not in MODEL_PACKS:
            print(f"Error: unknown pack '{args.pack}'. Run `papex models` to list valid pack IDs.", file=sys.stderr)
            return 2
        print(f"Installing zero-pickle pack '{args.pack}'...", flush=True)
        for ev in reg.install_pack(args.pack):
            if ev.get("event") in ("done", "error", "phase"):
                print(json.dumps(ev), flush=True)
        return 0
    print("Specify --runtime or --pack <pack_id>. Run `papex models` to list packs.", file=sys.stderr)
    return 2


def cmd_refine(args: argparse.Namespace) -> int:
    src = Path(args.image)
    if not src.is_file():
        print(f"Error: image file not found: {src}", file=sys.stderr)
        return 2
    out_img = Path(args.out_img) if args.out_img else src.with_name(f"{src.stem}_apex{src.suffix or '.png'}")

    before_rgb = load_rgb_f32(src)
    critic_before = analyze_visual_rgb(before_rgb)
    opt_res = apply_optics_image(
        src,
        out_img,
        preset=args.optics,
        seed=int(args.seed),
        spa_override=args.spa if args.spa is not None else None,
        detail_gain=float(args.detail_gain),
        upscale=int(args.upscale),
    )
    after_rgb = load_rgb_f32(out_img)
    critic_after = analyze_visual_rgb(after_rgb)

    doc: dict[str, Any] = {
        "schema_version": "photonic_apex.refine.v1",
        "source_image": str(src),
        "output_image": str(out_img),
        "width": int(after_rgb.shape[1]),
        "height": int(after_rgb.shape[0]),
        "optics": opt_res,
        "critic_before": {
            "quality_score": critic_before.get("quality_score"),
            "sharpness_score": critic_before.get("sharpness", critic_before.get("sharpness_score")),
            "sheaf_h1_vis": critic_before.get("sheaf_h1_vis"),
            "smell_verdict": critic_before.get("smell_verdict"),
        },
        "critic_after": {
            "quality_score": critic_after.get("quality_score"),
            "sharpness_score": critic_after.get("sharpness", critic_after.get("sharpness_score")),
            "sheaf_h1_vis": critic_after.get("sheaf_h1_vis"),
            "smell_verdict": critic_after.get("smell_verdict"),
        },
        "output_sha256": sha256_file(out_img),
    }
    _emit_outputs(doc, args, seal=True)
    return 0


def cmd_bench_4k(args: argparse.Namespace) -> int:
    src = Path(args.image)
    if not src.is_file():
        print(f"Error: image file not found: {src}", file=sys.stderr)
        return 2
    doc = benchmark_sparse_4k_math(
        src,
        target_width=int(args.width),
        target_height=int(args.height),
        tile_size=int(args.tile_size),
        overlap=int(args.overlap),
        max_focal_tiles=int(args.max_focal_tiles),
        exposure_stress_offset=float(args.exposure_offset),
    )
    _emit_outputs(doc, args, seal=True)
    return 0


def cmd_bench_8k(args: argparse.Namespace) -> int:
    src = Path(args.image)
    if not src.is_file():
        print(f"Error: image file not found: {src}", file=sys.stderr)
        return 2
    doc = benchmark_sparse_8k_math(
        src,
        target_width=int(args.width),
        target_height=int(args.height),
        tile_size=int(args.tile_size),
        overlap=int(args.overlap),
        max_focal_tiles=int(args.max_focal_tiles),
        exposure_stress_offset=float(args.exposure_offset),
    )
    _emit_outputs(doc, args, seal=True)
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    eng = ImagineEngine()
    preset = str(args.preset or "1k").strip().lower()
    if preset in ("flash-8k", "flash_8k"):
        route_profile = "flash_8k"
    elif preset in ("atlas-8k", "atlas_8k"):
        route_profile = "atlas_8k"
    elif preset in ("turbo-8k", "turbo_8k", "fast8k"):
        route_profile = "turbo_8k"
    elif preset in ("8k", "apex8k", "ultra8k"):
        route_profile = "apex_8k"
    elif preset in ("4k", "apex4k", "ultra4k"):
        route_profile = "apex_4k"
    elif preset in ("2k", "hd2k"):
        route_profile = "apex_2k"
    else:
        route_profile = "turbo"

    req: dict[str, Any] = {
        "mode": "image",
        "prompt": args.prompt,
        "negative_prompt": args.negative,
        "aspect": args.aspect,
        "style": args.style,
        "route_profile": route_profile,
        "apex_4k": route_profile in ("apex_4k", "apex_8k", "turbo_8k", "flash_8k", "atlas_8k"),
        "apex_8k": route_profile in ("apex_8k", "turbo_8k", "flash_8k", "atlas_8k"),
        "turbo_8k": route_profile == "turbo_8k",
        "flash_8k": route_profile == "flash_8k",
        "atlas_8k": route_profile == "atlas_8k",
        "optics_preset": args.optics,
        "live_preview": False,
        "use_director": False,
    }
    if args.pack and args.pack != "auto":
        req["pack_id"] = args.pack
    if int(args.seed) >= 0:
        req["seed"] = int(args.seed)
    if int(args.steps) > 0:
        req["steps"] = int(args.steps)

    asset: dict[str, Any] | None = None
    cd_ev: dict[str, Any] = {}
    try:
        for ev in eng.generate_stream(req):
            et = ev.get("event")
            if et == "canvasdrift_done":
                cd_ev = ev
            elif et == "complete":
                asset = ev.get("asset") or {}
            elif et == "error":
                print(f"Render error: {ev.get('error') or ev.get('message') or ev}", file=sys.stderr)
                return 1
    finally:
        if not getattr(args, "keep_warm", False):
            eng.arbiter.stop_all_residents()

    if not asset:
        print("Error: render stream ended without a completed asset.", file=sys.stderr)
        return 1

    fname = str(asset.get("filename") or "")
    media_path = (eng.media_dir / fname) if fname else Path(str(asset.get("path") or ""))
    out_img = Path(args.out_img) if args.out_img else media_path
    if args.out_img and media_path.is_file() and media_path.resolve() != out_img.resolve():
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_img.write_bytes(media_path.read_bytes())

    # Zero-redecode reuse: if pipeline already computed critic & SHA in RAM, avoid re-decoding 58 MB 8K PNG!
    existing_critic = asset.get("visual_critic") if isinstance(asset.get("visual_critic"), dict) else None
    if existing_critic and int(asset.get("width") or 0) > 0 and str(asset.get("sha256") or ""):
        critic = existing_critic
        out_w = int(asset["width"])
        out_h = int(asset["height"])
        out_sha = str(asset["sha256"])
    else:
        rgb = load_rgb_f32(out_img) if out_img.is_file() else None
        critic = analyze_visual_rgb(rgb) if rgb is not None else (existing_critic or {})
        out_w = int(rgb.shape[1]) if rgb is not None else int(asset.get("width") or 0)
        out_h = int(rgb.shape[0]) if rgb is not None else int(asset.get("height") or 0)
        out_sha = sha256_file(out_img) if out_img.is_file() else str(asset.get("sha256") or "")
    doc: dict[str, Any] = {
        "schema_version": "photonic_apex.render.v4_1",
        "prompt": args.prompt,
        "preset": preset,
        "route_profile": route_profile,
        "pack_id": asset.get("pack_id", args.pack or "auto"),
        "seed": asset.get("seed", args.seed),
        "optics_preset": args.optics,
        "output_image": str(out_img),
        "width": out_w,
        "height": out_h,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "canvasdrift": cd_ev or asset.get("canvasdrift") or {},
        "apex_8k": asset.get("apex_8k") or {},
        "critic": {
            "quality_score": critic.get("quality_score"),
            "sharpness_score": critic.get("sharpness", critic.get("sharpness_score")),
            "focal_sharpness": critic.get("focal_sharpness"),
            "sheaf_h1_vis": critic.get("sheaf_h1_vis"),
            "smell_verdict": critic.get("smell_verdict"),
        },
        "output_sha256": out_sha,
    }
    _emit_outputs(doc, args, seal=True)
    return 0


def _standalone_html(web_dir: Path, session_token: str) -> bytes:
    css = (web_dir / "studio.css").read_text(encoding="utf-8") if (web_dir / "studio.css").is_file() else ""
    js = (web_dir / "studio.js").read_text(encoding="utf-8") if (web_dir / "studio.js").is_file() else ""
    tok = json.dumps(session_token)
    doc = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        "<title>Photonic Apex | Futurist Local 4K Neural Image Studio</title>"
        "<style>"
        ":root{--bg:#040711;--panel:#0a1020;--border:rgba(56,189,248,0.18);--text:#e2e8f0;--muted:#94a3b8;--accent:#00f5c4;--mono:ui-monospace,Consolas,monospace;}"
        "*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,Segoe UI,sans-serif;}"
        f"{css}</style>"
        f"<script>(function(){{const _t={tok};const _f=window.fetch.bind(window);window.fetch=function(u,o){{"
        "const m=((o&&o.method)||'GET').toUpperCase();if(m!=='GET'&&m!=='HEAD'){const n=Object.assign({},o||{});"
        "const h=new Headers(n.headers);h.set('X-Symbiote-Token',_t);h.set('X-Photonic-Token',_t);n.headers=h;return _f(u,n);}return _f(u,o);};})();</script>"
        "</head><body><section id='view-imagine' class='view active' style='display:block;min-height:100vh'></section>"
        f"<script>{js}</script>"
        "<script>if(window.SymbioteImagine)window.SymbioteImagine.mount('view-imagine',{standalone:true});</script>"
        "</body></html>"
    )
    return doc.encode("utf-8")


def cmd_serve(args: argparse.Namespace) -> int:
    from photonic_apex.http_api import handle_imagine_get, handle_imagine_post

    engine = ImagineEngine()
    token = secrets.token_urlsafe(32)
    web_dir = Path(__file__).resolve().parent / "web"

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args_log: Any) -> None:
            print(f"[PhotonicApex] {self.address_string()} - {fmt % args_log}", flush=True)

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = _standalone_html(web_dir, token)
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if handle_imagine_get(self, engine, self.path):
                return
            self.send_error(404)

        def do_POST(self) -> None:
            hdr_tok = self.headers.get("X-Photonic-Token") or self.headers.get("X-Symbiote-Token")
            if hdr_tok != token:
                self.send_error(403, "Invalid CSRF token")
                return
            ln = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(min(ln, 32 * 1024 * 1024)) if ln > 0 else b"{}"
            body = json.loads(raw.decode("utf-8", errors="replace") or "{}")
            if handle_imagine_post(self, engine, self.path, body):
                return
            self.send_error(404)

    class _Threaded(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    srv = _Threaded((args.host, int(args.port)), _Handler)
    print(f"[PhotonicApex] Studio running at http://{args.host}:{args.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.arbiter.stop_all_residents()
        srv.server_close()
    return 0


def cmd_verify_receipt(args: argparse.Namespace) -> int:
    res = verify_receipt_file(args.receipt)
    if args.brief:
        status = "VALID" if res["valid"] else "INVALID"
        print(f"photonic-apex verify-receipt | {status} | {res.get('schema_version')} | {res.get('recorded_sha256', '')[:16]}...")
        if not res["valid"]:
            print(f"reason: {res['reason']}")
    else:
        print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="photonic-apex",
        description="Zero-PyTorch, zero-pickle local 1K/2K/4K neural image studio, sparse 4K engine, and structure-tensor optics.",
    )
    ap.add_argument("--version", action="version", version=f"photonic-apex {__version__}")
    sub = ap.add_subparsers(dest="command", required=True)

    sp_doc = sub.add_parser("doctor", help="Audit native binaries, GPU backend, installed packs, and zero-pickle security")
    _add_output_flags(sp_doc)
    sp_doc.set_defaults(func=cmd_doctor)

    sp_mod = sub.add_parser("models", help="List available zero-pickle model packs and installation status")
    sp_mod.add_argument("--brief", action="store_true", help="Compact table output")
    sp_mod.set_defaults(func=cmd_models)

    sp_ins = sub.add_parser("install", help="Install native sd.cpp runtime bundle or a verified zero-pickle model pack")
    sp_ins.add_argument("--runtime", action="store_true", help="Download and install native Vulkan/CUDA/Metal sd.cpp bundle")
    sp_ins.add_argument("--pack", default="", help="Pack ID to download (see `papex models`)")
    sp_ins.set_defaults(func=cmd_install)

    sp_ref = sub.add_parser("refine", help="Offline 0-MB-VRAM SPA-v2 + Anisotropic Structure-Tensor SPA-v3 + Film Optics")
    sp_ref.add_argument("image", help="Input PNG/JPG/WebP image path")
    sp_ref.add_argument("--out-img", default="", help="Output image path (default: <stem>_apex.png)")
    sp_ref.add_argument("--optics", default="cinema_35mm", choices=sorted(OPTICS_PRESETS.keys()), help="Optical preset")
    sp_ref.add_argument("--spa", type=float, default=None, help="Optional SPA-v2/v3 strength override (0.0..0.40)")
    sp_ref.add_argument("--detail-gain", type=float, default=0.0, help="Optional phase-locked micro-detail gain")
    sp_ref.add_argument("--upscale", type=int, default=1, choices=[1, 2, 4], help="CPU Lanczos upscale factor before optics")
    sp_ref.add_argument("--seed", type=int, default=42, help="Deterministic grain PRNG seed")
    _add_output_flags(sp_ref)
    sp_ref.set_defaults(func=cmd_refine)

    sp_b4k = sub.add_parser("bench-4k", help="Run 0-MB-VRAM Sparse 4K Salience + Burt-Adelson Bandpass vs Raw Hann + SPA-v3 benchmark")
    sp_b4k.add_argument("image", help="Input image path to benchmark at 4K")
    sp_b4k.add_argument("--width", type=int, default=3840, help="Target 4K canvas width (default 3840)")
    sp_b4k.add_argument("--height", type=int, default=2160, help="Target 4K canvas height (default 2160)")
    sp_b4k.add_argument("--tile-size", type=int, default=1024, help="Refinement tile size (default 1024)")
    sp_b4k.add_argument("--overlap", type=int, default=256, help="Tile overlap pixels (default 256)")
    sp_b4k.add_argument("--max-focal-tiles", type=int, default=5, help="Max top-salience focal tiles to refine (default 5)")
    sp_b4k.add_argument("--exposure-offset", type=float, default=0.14, help="Synthetic tile exposure drift stress offset")
    _add_output_flags(sp_b4k)
    sp_b4k.set_defaults(func=cmd_bench_4k)

    sp_b8k = sub.add_parser("bench-8k", help="Run 0-MB-VRAM v4.1 Dual-Pythagorean Hyperbolic Gauge-Field 8K benchmark (Helmert Log-Hodge + H^3 Interferometer + Bow-Tie Monge W2)")
    sp_b8k.add_argument("image", help="Input image path to benchmark at 8K (33.2 MP)")
    sp_b8k.add_argument("--width", type=int, default=7680, help="Target 8K canvas width (default 7680)")
    sp_b8k.add_argument("--height", type=int, default=4320, help="Target 8K canvas height (default 4320)")
    sp_b8k.add_argument("--tile-size", type=int, default=1024, help="Refinement tile size (default 1024)")
    sp_b8k.add_argument("--overlap", type=int, default=256, help="Tile overlap pixels (default 256)")
    sp_b8k.add_argument("--max-focal-tiles", type=int, default=6, help="Max top micro-foveal tiles to refine out of 60 (default 6)")
    sp_b8k.add_argument("--exposure-offset", type=float, default=0.14, help="Synthetic tile exposure drift stress offset")
    _add_output_flags(sp_b8k)
    sp_b8k.set_defaults(func=cmd_bench_8k)

    sp_ren = sub.add_parser("render", help="Render a 1K, 2K, Sparse 4K, or Dual-Pythagorean Hyperbolic Gauge-Field 8K image via native sd-server")
    sp_ren.add_argument("prompt", help="Text prompt to render")
    sp_ren.add_argument("--negative", default="", help="Optional negative prompt")
    sp_ren.add_argument("--preset", default="1k", choices=["1k", "2k", "4k", "8k", "atlas-8k", "turbo-8k", "flash-8k"], help="Resolution / refinement tier")
    sp_ren.add_argument("--aspect", default="16:9", choices=sorted(ASPECT_PRESETS.keys()), help="Aspect ratio preset")
    sp_ren.add_argument("--style", default="auto", choices=sorted(STYLE_PRESETS.keys()), help="Optional cinematography style")
    sp_ren.add_argument("--optics", default="cinema_35mm", choices=sorted(OPTICS_PRESETS.keys()), help="Optical lens preset")
    sp_ren.add_argument("--pack", default="auto", help="Model pack ID or 'auto'")
    sp_ren.add_argument("--seed", type=int, default=-1, help="Deterministic seed (-1 for random)")
    sp_ren.add_argument("--steps", type=int, default=0, help="Sampling steps override (0 for pack default)")
    sp_ren.add_argument("--keep-warm", action="store_true", help="Keep sd-server daemon resident in VRAM after render")
    sp_ren.add_argument("--out-img", default="", help="Copy final rendered image to this path")
    _add_output_flags(sp_ren)
    sp_ren.set_defaults(func=cmd_render)

    sp_srv = sub.add_parser("serve", help="Launch standalone Futurist Computation Studio Web UI")
    sp_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    sp_srv.add_argument("--port", type=int, default=8799, help="Bind port (default 8799)")
    sp_srv.set_defaults(func=cmd_serve)

    sp_ver = sub.add_parser("verify-receipt", help="Verify canonical SHA-256 integrity of a saved JSON receipt offline")
    sp_ver.add_argument("receipt", help="Path to saved receipt JSON")
    sp_ver.add_argument("--brief", action="store_true", help="Compact one-line status output")
    sp_ver.set_defaults(func=cmd_verify_receipt)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
