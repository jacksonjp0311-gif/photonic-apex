---
name: photonic-apex
description: Zero-PyTorch, zero-pickle Dual-Pythagorean Hyperbolic Gauge-Field 1K/2K/4K/8K engine with Single-Pass Helmert Log-Riemannian Hodge fusion, H^3 Defocus-Gated Coherence-Split 6B Wiener Interferometry, Conditional Bow-Tie Monge W2 wavelet scattering, Submodular SAT foveation, ComfyUI 3-node pack, and SHA-256 receipts.
---

# photonic-apex v4.1 Agent Skill

Use `photonic-apex` (short CLI alias `papex`) to generate, refine, benchmark, and verify local 1K/2K/4K/8K images from any coding agent without loading PyTorch or allocating Python GPU VRAM.

## Golden Rules for Agents

1. **Always pass `--brief --out <receipt.json>`** so stdout stays compact while full telemetry (Submodular SAT floating hotspots, Single-Pass Helmert Log-Riemannian Hodge mixed-light/WB/curl/silhouette metrics, `H^3` Coherence Interferometer `MSC_hi` / `DoF_active`, Conditional Bow-Tie Monge `W_2` reduction, and SHA-256 seals) is written cleanly to disk.
2. **Keep Python strictly at `0.0 MB` GPU VRAM:** All CPU optics, Sparse-Y Monogenic 8K lifting, Submodular SAT grid-free foveation, Helmert Log-Riemannian Hodge PCG, `H^3` Coherence-Split Wiener Interferometry, Conditional Bow-Tie Monge `W_2` scattering, and receipt verification run in pure `NumPy`/`Pillow` (optional `SciPy` PocketFFT). Native Vulkan/CUDA/Metal `sd-server` runs isolated and shuts down automatically on exit.
3. **Zero-Pickle Weight Law:** Never bypass `security.py` weight validation. Only `.gguf`, `.safetensors`, and `.onnx` files are permitted.
4. **Report exact verified numbers:** Quote the exact resolution, wall seconds, GPU passes saved, Helmert Log-Riemannian curl/WB/mixed-chroma/bleed metrics, `H^3` `MSC_hi` / `DoF_active`, Bow-Tie `W_2` reduction, `seam_h1_energy`, sharpness score, and SHA-256 receipt prefix.

## Command Quick Reference

| Agent / User Goal | Command |
| :--- | :--- |
| Check binaries, GPU backend, installed packs, and security posture | `papex doctor --brief` |
| List available zero-pickle model packs & install status | `papex models --brief` |
| Install native `sd.cpp` runtime or a verified model pack | `papex install --runtime` or `papex install --pack z_image_turbo_hero` |
| Render a ~13.6s `flash-8k` (33.4 MP) image with Bow-Tie Monge `W_2` optics | `papex render "<prompt>" --preset flash-8k --optics leica_clean --brief --out receipt.json` |
| Render a sub-minute 1-pass 6B `atlas-8k` or Studio `8k` master | `papex render "<prompt>" --preset atlas-8k --optics leica_clean --brief --out receipt.json --card-svg card.svg` |
| Refine / optically grade any existing PNG/JPG offline (0 MB GPU) | `papex refine input.png --out-img refined.png --optics cinema_35mm --brief --out receipt.json` |
| Run offline v4.1 Hyperbolic Gauge-Field 8K benchmark (0 MB GPU) | `papex bench-8k input.png --brief --out bench8k.json --card-svg bench8k.svg` |
| Run offline 4K Sparse vs. Raw Hann & SPA-v3 benchmark (0 MB GPU) | `papex bench-4k input.png --brief --out bench4k.json --card-svg bench4k.svg` |
| Launch the local Futurist Computation Studio Web UI | `papex serve --port 8799` |
| Verify any sealed visual receipt offline | `papex verify-receipt receipt.json --brief` |
