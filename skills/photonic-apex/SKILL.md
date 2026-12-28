---
name: photonic-apex
description: Zero-PyTorch, zero-pickle Variational Visual Energy Control 1K/2K/4K/8K engine with Submodular SAT grid-free foveation, exact DEC Hodge-Helmholtz curl-free projection, Luminance-Only Sparse-Y Monogenic 8K lift, Foveal Quad-Atlas single-pass refinement, and SHA-256 receipts. Use whenever generating, refining, upscaling, or auditing local images on Vulkan/CUDA/Metal without PyTorch bloat.
---

# photonic-apex v3.0 Agent Skill

Use `photonic-apex` (short CLI alias `papex`) to generate, refine, benchmark, and verify local 1K/2K/4K/8K images from any coding agent without loading PyTorch or allocating Python GPU VRAM.

## Golden Rules for Agents

1. **Always pass `--brief --out <receipt.json>`** so stdout stays under 15 lines while full telemetry, Submodular SAT floating hotspot coordinates, Hodge-Helmholtz 2-form curl dissipation, $1/f^\beta$ spectral slope, and SHA-256 seals are written cleanly to disk.
2. **Keep Python strictly at `0.0 MB` GPU VRAM:** All CPU optics, Luminance-Only Sparse-Y Monogenic 8K lift, Submodular SAT grid-free foveation, exact DEC Hodge-Helmholtz Screened-Poisson DST-I fusion, seam auditing, and receipt verification run in pure NumPy/Pillow (with automatic SciPy PocketFFT acceleration when installed). Native Vulkan/CUDA/Metal `sd-server` handles GPU diffusion cleanly in an isolated child process and shuts down automatically on exit.
3. **Zero-Pickle Weight Law:** Never bypass `security.py` weight validation. Only `.gguf`, `.safetensors`, and `.onnx` files are permitted.
4. **Report exact verified numbers:** Quote the exact resolution, wall seconds, floating hotspots refined vs. skipped, Submodular mass gain vs. grid, Hodge 2-form curl dissipation, `seam_h1_energy`, sharpness score, and SHA-256 receipt prefix.

## Command Quick Reference

| Agent / User Goal | Command |
| :--- | :--- |
| Check binaries, GPU backend, installed packs, and security posture | `papex doctor --brief` |
| List available zero-pickle model packs & install status | `papex models --brief` |
| Install native `sd.cpp` runtime or a verified model pack | `papex install --runtime` or `papex install --pack z_image_turbo_hero` |
| Render a sub-16s `flash-8k` (33.4 MP) image with receipt | `papex render "<prompt>" --preset flash-8k --optics cinema_35mm --brief --out receipt.json` |
| Render a single-pass 4-hotspot `atlas-8k` or full studio `8k` image | `papex render "<prompt>" --preset atlas-8k --optics anamorphic --brief --out receipt.json --card-svg card.svg` |
| Refine / optically grade any existing PNG/JPG offline (0 MB GPU) | `papex refine input.png --out-img refined.png --optics cinema_35mm --brief --out receipt.json` |
| Run offline v3.0 8K Energy Control benchmark (0 MB GPU) | `papex bench-8k input.png --brief --out bench8k.json --card-svg bench8k.svg` |
| Run offline 4K Sparse vs. Raw Hann & SPA-v3 benchmark (0 MB GPU) | `papex bench-4k input.png --brief --out bench4k.json --card-svg bench4k.svg` |
| Launch the local Futurist Computation Studio Web UI | `papex serve --port 8799` |
| Verify any sealed visual receipt offline | `papex verify-receipt receipt.json --brief` |
