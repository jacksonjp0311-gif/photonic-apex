# Claims, Attribution & Epistemic Scope

`photonic-apex` is a zero-PyTorch, zero-pickle local image orchestration, sparse 4K refinement, and CPU optical post-processing engine. This document defines exact mathematical attribution and the boundary between verified measurements and upstream dependencies.

## Mathematical Ancestry & Honest Attribution

`photonic-apex` combines established signal-processing methods and modern upstream diffusion runtimes into a clean, zero-PyTorch pipeline:

1. **Burt-Adelson Laplacian-Pyramid Bandpass Fusion (1983):** Low-frequency luminance/color locking (`L_base = G_sigma * I_base`) with feathered high-frequency residual injection (`H_tile = I_tile - G_sigma * I_tile`) derives from Burt & Adelson's multiresolution spline framework.
2. **Anisotropic 2D Structure-Tensor Coherence Sharpening (SPA-v3):** Uses the classical smoothed gradient outer-product tensor (`J = G_sigma * (grad I grad I^T)`) and eigenvalue coherence measure (`Weickert, 1998`) to gate sharpening strictly onto real physical edges while keeping smooth bokeh noise-free.
3. **Natural 1/f^beta Spectral Prior Alignment (SPA-v2) & Sparse Tile Salience:** Uses 2D radial FFT power-law slope comparison (`Field, 1987`) paired with Sobel edge entropy to skip flat bokeh/sky/shadow tiles during 4K refinement.
4. **Native C++ Diffusion Backends (`stable-diffusion.cpp`):** GPU DiT synthesis, `--cache-mode spectrum` (Chebyshev-Taylor feature forecasting), `res_2s` 2nd-order exponential integrator, `bong_tangent` schedule, and Vulkan/CUDA/Metal neural super-resolution (`4x-UltraSharp`, `RealESRGAN_x4plus`) are executed via upstream `stable-diffusion.cpp` binaries (`sd-server` / `sd-cli`).

## What `photonic-apex` Proves Mathematically & Empirically

1. **Zero-PyTorch, Zero-Pickle Execution:** Python orchestrates strictly on CPU (`0.0 MB` Python GPU VRAM) using `numpy` and `Pillow` only; `security.py` hard-rejects `.ckpt`, `.pkl`, `.pt`, `.pth`, and `.bin` pickle weight formats.
2. **Low-Frequency Invariance & Zero-Seam Continuity:** Laplacian bandpass fusion bounds low-frequency exposure drift (`low_freq_drift < 0.015` even under synthetic `+0.18` tile exposure offset) and measures boundary gradient continuity (`H^1_seam`).
3. **Compute Reduction via Sparse Focal Tiling:** Skipping low-salience bokeh/sky tiles measurably reduces diffusion tile passes (`50%-70%+` fewer tiles depending on scene sparsity), recorded verbatim in every sealed JSON receipt.
4. **Anisotropic Bokeh Protection:** SPA-v3 demonstrates `< 0.001` mean absolute change on flat noisy gradients while increasing crispness along true edges.
5. **Cryptographic Provenance Seals:** Every render and refinement receipt is sealed with canonical SHA-256 (`verify-receipt` detects any tampering offline).

## What `photonic-apex` Does NOT Claim

1. **Model Weights:** `photonic-apex` is an inference, tiling, optics, and verification engine, not a newly trained foundation diffusion model. Aesthetic ceiling and prompt adherence depend on the open weights you install (e.g., `Z-Image-Turbo 6B`, `FLUX.2-klein-4B`, `4x-UltraSharp`).
2. **Perceptual Scores vs. Human Judgment:** CPU 2D FFT sharpness, aliasing scores, and Visual Sheaf `H^1_seam` are deterministic objective signal diagnostics, not a substitute for human aesthetic taste.
3. **Content Moderation / Watermark Guarantees:** Receipts prove pipeline integrity and parameters, not copyright clearance or cryptographic C2PA provenance.
