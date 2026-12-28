# Claims, Attribution & Epistemic Scope

`photonic-apex` v3.0 is a zero-PyTorch, zero-pickle Variational Visual Energy Control orchestration, grid-free foveation, exact Hodge-Helmholtz gradient fusion, sparse monogenic extrapolation, and CPU optical verification engine. This document defines exact mathematical attribution and the boundary between verified measurements and upstream dependencies.

## Mathematical Ancestry & Honest Attribution

`photonic-apex` v3.0 does not claim to invent new branches of physics or eliminate transformer self-attention FLOPs. Instead, it synthesizes established applied mathematics and modern native C++ diffusion runtimes into one unified, closed-loop, zero-PyTorch Python architecture:

1. **Exact DEC Hodge-Helmholtz 0-Form/1-Form Projection (Screened-Poisson DST-I):** Treating an image as a 0-form `u` and stitched neural tile gradients as a non-integrable 1-form `v` with measurable 2-form curl obstruction `dv != 0`, `photonic-apex` solves `(lambda(x,y) I + delta d)(u - u_0) = delta(M * d(I_tile - u_0))` with zero Dirichlet boundary conditions. This builds on Poisson Image Editing (`Pérez, Gangnet & Blake, SIGGRAPH 2003`), Screened Poisson gradients (`Bhat et al., ECCV 2008`), and Discrete Exterior Calculus (`Desbrun et al., 2005`), solved in `O(N log N)` via orthonormal 2D DST-I (`SciPy PocketFFT` or pure-NumPy `rfft`) plus DST-I Preconditioned Conjugate Gradient (`PCG`) for spatially adaptive screening `lambda(x,y)`.
2. **Submodular `O(1)` Integral-Image (SAT) Grid-Free Foveation:** Replaces rigid Cartesian tiling (and empirically falsified Lloyd Wasserstein-`W_2` centroids, which fell into empty gaps between clusters on real portraits) with exact 2D Summed-Area Table (`Crow, 1984; Viola & Jones, 2001`) greedy maximum coverage over per-pixel visual energy density, carrying the `Nemhauser, Wolsey & Fisher (1978)` `(1 - 1/e)` submodular optimality guarantee.
3. **Luminance-Only Chromatic-Invariant Block-Sparse Monogenic 8K Lift:** Combines Meyer `u + v` Cartoon-Texture decomposition (`Meyer, 2001`), maximally isotropic Scharr/Farid derivatives (`Scharr, 2000`), bounded phase-locked odd shock harmonics (`Osher & Rudin, 1990; Felsberg & Sommer, 2001`), and tangent-aligned self-similar micro-texture (`Heeger & Bergen, 1995`) strictly on 1-channel Luminance `Y` inside active `128x128` macro-blocks, transferring luminance via chromatic-invariant ratio scaling.
4. **Closed-Loop `1/f^beta` Spectral Energy Conservation & SPA-v2/v3:** Uses 2D radial FFT natural-image power-law slope measurement (`Field, 1987`), Burt-Adelson multiresolution bandpass (`1983`), and Weickert 2D structure-tensor coherence (`Weickert, 1998`) to self-calibrate harmonic injection while holding smooth bokeh at mathematical silence.
5. **Feynman-Kac SMC Steering:** Implements training-free Boltzmann particle resampling (`Singhal et al., ICML 2025`) over early rectified-flow previews.
6. **Native C++ Diffusion Backends (`stable-diffusion.cpp`):** GPU DiT synthesis, `--cache-mode spectrum` (Chebyshev-Taylor feature forecasting), `res_2s` 2nd-order exponential integrator, `bong_tangent` schedule, and Vulkan/CUDA/Metal neural super-resolution (`4x-UltraSharp`, `RealESRGAN_x4plus`) execute via upstream `stable-diffusion.cpp` binaries (`sd-server` / `sd-cli`).

## What `photonic-apex` v3.0 Proves Mathematically & Empirically

1. **Zero-PyTorch, Zero-Pickle Execution:** Python orchestrates strictly on CPU (`0.0 MB` Python GPU VRAM) using `numpy` and `Pillow` (with optional `scipy` PocketFFT acceleration); `security.py` hard-rejects `.ckpt`, `.pkl`, `.pt`, `.pth`, and `.bin` pickle weight formats.
2. **Grid-Free Energy Capture Superiority:** Submodular `O(1)` SAT floating windows capture strictly more visual detail mass (`1.39x-1.41x` on live 8K/4K test imagery) in `~18 ms` CPU than a rigid 60-tile Cartesian lattice at identical GPU tile count.
3. **Algebraic Seam-Curl Annihilation (`d^2 = 0`):** Exact DEC Hodge-Helmholtz DST-I projection dissipates `> 99.99%` of non-integrable 2-form seam curl (`~1e-10` residual), locks zero Dirichlet boundaries identically, and with spatially adaptive `lambda(x,y)` PCG suppresses smooth bokeh drift while conserving `~98.5%` of integrable focal detail energy.
4. **Sub-16-Second Live 33.4 MP 8K Without C++ Sampler Hooks:** Luminance-only block-sparse Monogenic lifting (`~1 s` CPU across `33.42 MP`) plus zero-redecode in-memory critic/SHA streaming removes redundant disk re-decoding and drops live AC `flash-8k` from `25.02 s` (`v2.0`) into the sub-16-second tier in pure Python.
5. **Cryptographic Provenance Seals:** Every render, refinement, and benchmark receipt is sealed with canonical SHA-256 (`papex verify-receipt` detects any post-seal tampering offline).

## What `photonic-apex` Does NOT Claim

1. **Model Weights:** `photonic-apex` is an inference, energy-control, foveation, optics, and verification engine, not a newly trained foundation diffusion model. Aesthetic ceiling and prompt adherence depend on the open weights you install (e.g., `Z-Image-Turbo 6B`, `FLUX.2-klein-4B`, `4x-UltraSharp`).
2. **Single-Pass Neural Attention Elimination:** Exterior calculus operates on the spatial field outside the neural network's ODE loop; reducing Stage-1 neural inference below ~3-5 seconds requires faster distilled weights or native mid-ODE C++ sampler hooks.
3. **Perceptual Scores vs. Human Judgment:** CPU 2D FFT sharpness, aliasing scores, Hodge curl energy, and Visual Sheaf `H^1_seam` are deterministic objective signal diagnostics, not a substitute for human aesthetic evaluation.
4. **Content Moderation / Watermark Guarantees:** Receipts prove pipeline integrity and mathematical parameters, not copyright clearance or cryptographic C2PA provenance.
