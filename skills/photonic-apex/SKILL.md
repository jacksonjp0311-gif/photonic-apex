---
name: photonic-apex
description: Zero-PyTorch, zero-pickle local 1K/2K/4K neural image generation, sparse spectral-deficit 4K refinement, Burt-Adelson zero-seam bandpass fusion, anisotropic structure-tensor optics (SPA-v3), and CPU quality verification. Use whenever generating, refining, upscaling, or auditing local images on Vulkan/CUDA/Metal without PyTorch bloat.
---

# photonic-apex Agent Skill

Use `photonic-apex` (short CLI alias `papex`) to generate, refine, benchmark, and verify local 1K/2K/4K images from any coding agent without loading PyTorch or allocating Python GPU VRAM.

## Golden Rules for Agents

1. **Always pass `--brief --out <receipt.json>`** so stdout stays under 15 lines while full telemetry, tile salience maps, seam scores, and SHA-256 seals are written cleanly to disk.
2. **Keep Python strictly at `0.0 MB` GPU VRAM:** All CPU optics, salience scoring, seam auditing, and receipt verification run in pure NumPy/Pillow. Native Vulkan/CUDA/Metal `sd-server` handles GPU diffusion cleanly in an isolated child process (or attach to an already-warm `sd-server` with `--sd-url`).
3. **Zero-Pickle Weight Law:** Never bypass `security.py` weight validation. Only `.gguf`, `.safetensors`, and `.onnx` files are permitted.
4. **Report exact verified numbers:** Quote the exact resolution, wall seconds, tiles refined vs. skipped, `seam_h1_energy`, sharpness score, and SHA-256 receipt prefix.

## Command Quick Reference

| Agent / User Goal | Command |
| :--- | :--- |
| Check binaries, GPU backend, installed packs, and security posture | `papex doctor --brief` |
| List available zero-pickle model packs & install status | `papex models --brief` |
| Install native `sd.cpp` runtime or a verified model pack | `papex install --runtime` or `papex install --pack z_image_turbo_hero` |
| Render a 1K / 2K / Sparse 4K image with SHA-256 receipt & card | `papex render "<prompt>" --preset 4k --optics cinema_35mm --brief --out receipt.json --card-svg card.svg` |
| Attach to an already-warm local `sd-server` (zero extra VRAM) | `papex render "<prompt>" --sd-url http://127.0.0.1:18793 --preset 2k --brief --out receipt.json` |
| Refine / optically grade any existing PNG/JPG offline (0 MB GPU) | `papex refine input.png --out-img refined.png --optics cinema_35mm --brief --out receipt.json` |
| Run deterministic 4K Sparse vs. Full Tiling & Optics benchmark | `papex bench-4k input.png --brief --out bench.json --card-svg bench.svg` |
| Launch the local Futurist Computation Studio Web UI | `papex serve --port 8799` |
| Verify any sealed visual receipt offline | `papex verify-receipt receipt.json --brief` |
