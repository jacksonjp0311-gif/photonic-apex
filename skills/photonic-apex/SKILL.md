---
name: photonic-apex
description: Zero-PyTorch, zero-pickle Self-Transporting Gauge-Field 1K/2K/4K/8K engine with Log-Radiance Riemannian Hodge-Helmholtz fusion, SO(2) Cellular-Sheaf 6B residual transport, O(N) 1D Monge W2 wavelet scattering, Submodular SAT grid-free foveation, ComfyUI 3-node pack, and SHA-256 receipts.
---

# photonic-apex v4.0 Agent Skill

Use `photonic-apex` (short CLI alias `papex`) to generate, refine, benchmark, and verify local 1K/2K/4K/8K images from any coding agent without loading PyTorch or allocating Python GPU VRAM.

## Golden Rules for Agents

1. **Always pass `--brief --out <receipt.json>`** so stdout stays compact while full telemetry (Submodular SAT floating hotspots, Log-Radiance Riemannian Hodge white-balance/curl/silhouette metrics, `SO(2)` Sheaf transport coverage, `1D Monge W_2` Wasserstein reduction, and SHA-256 seals) is written cleanly to disk.
2. **Keep Python strictly at `0.0 MB` GPU VRAM:** All CPU optics, Sparse-Y Monogenic 8K lifting, Submodular SAT grid-free foveation, Log-Radiance Riemannian Hodge PCG, SVD-10 `SO(2)` Sheaf transport, `O(N)` 1D Monge `W_2` scattering, and receipt verification run in pure `NumPy`/`Pillow` (optional `SciPy` PocketFFT). Native Vulkan/CUDA/Metal `sd-server` runs isolated and shuts down automatically on exit.
3. **Zero-Pickle Weight Law:** Never bypass `security.py` weight validation. Only `.gguf`, `.safetensors`, and `.onnx` files are permitted.
4. **Report exact verified numbers:** Quote the exact resolution, wall seconds, GPU passes saved, Log-Radiance Hodge curl/WB/bleed metrics, `SO(2)` matched patch percentage, `1D Monge W_2` distance reduction, `seam_h1_energy`, sharpness score, and SHA-256 receipt prefix.

## Command Quick Reference

| Agent / User Goal | Command |
| :--- | :--- |
| Check binaries, GPU backend, installed packs, and security posture | `papex doctor --brief` |
| List available zero-pickle model packs & install status | `papex models --brief` |
| Install native `sd.cpp` runtime or a verified model pack | `papex install --runtime` or `papex install --pack z_image_turbo_hero` |
| Render a ~12s `flash-8k` (33.4 MP) image with 1D Monge `W_2` optics | `papex render "<prompt>" --preset flash-8k --optics cinema_35mm --brief --out receipt.json` |
| Render a 1-pass 6B self-transporting `atlas-8k` or studio `8k` master | `papex render "<prompt>" --preset atlas-8k --optics cinema_35mm --brief --out receipt.json --card-svg card.svg` |
| Refine / optically grade any existing PNG/JPG offline (0 MB GPU) | `papex refine input.png --out-img refined.png --optics cinema_35mm --brief --out receipt.json` |
| Run offline v4.0 Gauge-Field 8K benchmark (0 MB GPU) | `papex bench-8k input.png --brief --out bench8k.json --card-svg bench8k.svg` |
| Run offline 4K Sparse vs. Raw Hann & SPA-v3 benchmark (0 MB GPU) | `papex bench-4k input.png --brief --out bench4k.json --card-svg bench4k.svg` |
| Launch the local Futurist Computation Studio Web UI | `papex serve --port 8799` |
| Verify any sealed visual receipt offline | `papex verify-receipt receipt.json --brief` |
