---
name: photonic-apex
description: Zero-PyTorch, zero-pickle local 1K/2K/4K/8K neural image generation, dyadic quadtree 8K foveation, phase-locked Riesz extrapolation, Burt-Adelson zero-seam bandpass fusion, anisotropic structure-tensor optics (SPA-v3), and CPU quality verification. Use whenever generating, refining, upscaling, or auditing local images on Vulkan/CUDA/Metal without PyTorch bloat.
---

# photonic-apex Agent Skill

Use `photonic-apex` (short CLI alias `papex`) to generate, refine, benchmark, and verify local 1K/2K/4K/8K images from any coding agent without loading PyTorch or allocating Python GPU VRAM.

## Golden Rules for Agents

1. **Always pass `--brief --out <receipt.json>`** so stdout stays under 15 lines while full telemetry, tile salience maps, seam scores, and SHA-256 seals are written cleanly to disk.
2. **Keep Python strictly at `0.0 MB` GPU VRAM:** All CPU optics, Riesz 8K edge extrapolation, dyadic quadtree pruning, seam auditing, and receipt verification run in pure NumPy/Pillow. Native Vulkan/CUDA/Metal `sd-server` handles GPU diffusion cleanly in an isolated child process and shuts down automatically on exit.
3. **Zero-Pickle Weight Law:** Never bypass `security.py` weight validation. Only `.gguf`, `.safetensors`, and `.onnx` files are permitted.
4. **Report exact verified numbers:** Quote the exact resolution, wall seconds, tiles refined vs. skipped, `seam_h1_energy`, sharpness score, and SHA-256 receipt prefix.

## Command Quick Reference

| Agent / User Goal | Command |
| :--- | :--- |
| Check binaries, GPU backend, installed packs, and security posture | `papex doctor --brief` |
| List available zero-pickle model packs & install status | `papex models --brief` |
| Install native `sd.cpp` runtime or a verified model pack | `papex install --runtime` or `papex install --pack z_image_turbo_hero` |
| Render a 1K / 2K / Sparse 4K / Dyadic 8K image with receipt & card | `papex render "<prompt>" --preset 8k --optics anamorphic --brief --out receipt.json --card-svg card.svg` |
| Refine / optically grade any existing PNG/JPG offline (0 MB GPU) | `papex refine input.png --out-img refined.png --optics cinema_35mm --brief --out receipt.json` |
| Run offline 4K Sparse vs. Raw Hann & SPA-v3 benchmark (0 MB GPU) | `papex bench-4k input.png --brief --out bench4k.json --card-svg bench4k.svg` |
| Run offline 8K Dyadic Quadtree + Phase-Locked Riesz benchmark (0 MB GPU) | `papex bench-8k input.png --brief --out bench8k.json --card-svg bench8k.svg` |
| Launch the local Futurist Computation Studio Web UI | `papex serve --port 8799` |
| Verify any sealed visual receipt offline | `papex verify-receipt receipt.json --brief` |
