# Photonic Apex: Information-Theoretic Sparse 4K Diffusion, Bandpass Zero-Seam Fusion, and Anisotropic Structure-Tensor Optics

**Author:** James Jackson (`photonic-apex` v1.0.0)  
**Repository:** `photonic-apex` (MIT License)  
**Verification Hardware:** ASUS ROG Flow Z13 (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat`, 0.0 MB Python GPU VRAM)  
**Companion Typeset PDF:** [photonic_apex_paper.pdf](photonic_apex_paper.pdf)

---

## Abstract

Native 4K ($3840 \times 2160$) image synthesis with Diffusion Transformers (DiTs) faces two structural obstacles: quadratic self-attention scaling ($16\times$ pixel density relative to 1024px implies $256\times$ naive attention FLOPs) and cross-tile photometric drift when tiled refinement is blended directly in RGB space. **Photonic Apex** solves both problems inside a standalone, zero-PyTorch, zero-pickle Python orchestration layer (`NumPy` + `Pillow` + native C++ `stable-diffusion.cpp`) that keeps Python itself at **0.0 MB GPU VRAM**.

We present four deterministic, CPU-executable mathematical primitives that wrap any native diffusion runtime:
1. **Spectral-Deficit Sparse 4K Tiling ($D(x,y)$):** Evaluates per-tile Sobel edge entropy and 2D Fourier high-to-mid frequency deficit relative to natural $1/f^\beta$ image statistics in pure NumPy (~80 ms CPU), skipping smooth sky, shadow, and bokeh tiles completely and concentrating 4K latent diffusion exclusively on the top-$K$ focal tiles (**66.7% GPU compute saved** on live 15-tile UHD 4K synthesis).
2. **Burt-Adelson Laplacian-Pyramid Bandpass Fusion:** Locks low-frequency illumination and color 100% to the globally consistent Stage 1+2 4K canvas ($L_{\text{base}} = G_\sigma * I_{\text{4K}}$) while injecting only $C^1$ Hann-feathered high-frequency residuals ($H_{\text{tile}} = I_{\text{tile}} - G_\sigma * I_{\text{tile}}$). Under a $+0.14$ synthetic exposure-shift stress test, low-frequency drift drops by **39.0x** (`0.00079` vs `0.03084` for raw RGB Hann blending) with Visual Sheaf seam energy $H^1_{\text{seam}} = 0.0351$.
3. **Anisotropic Structure-Tensor Optics (SPA-v3):** Uses the closed-form $2\times 2$ eigenvalues $(\lambda_1, \lambda_2)$ of the local structure tensor $J_\sigma = G_\sigma * (\nabla I \nabla I^\top)$ and coherence $C = ((\lambda_1 - \lambda_2)/(\lambda_1 + \lambda_2 + \epsilon))^2$ to sharpen real physical edges while enforcing exact **0.0000** noise amplification across smooth bokeh and skin gradients.
4. **Zero-VRAM Visual Sheaf $H^1$, Nyquist Aliasing Isolation, and Feynman-Kac SMC Steering:** Scores every render deterministically on CPU in under 15 ms and seals canonical SHA-256 JSON receipts verifiable offline.

---

## 1. Plain-English Overview: Why Naive 4K Breaks

> **Intuition Box (Read First):** Imagine repainting a 4K photograph by cutting it into 15 overlapping squares and asking an artist to re-detail each square one at a time. Two predictable things go wrong:
> 1. **Wasted effort:** Ten of those 15 squares are empty twilight sky, mist, or blurry background bokeh. Running a 6-billion-parameter diffusion model on blurry sky wastes two-thirds of your GPU time and often injects hallucinated texture into smooth bokeh.
> 2. **Visible patchwork seams:** Because each square is denoised separately, Square 6 comes out slightly warmer or brighter than Square 7. Even a smooth alpha feather in RGB space leaves a noticeable brightness step across the canvas.
>
> **Photonic Apex fixes both in two lines of classical signal processing:** first, score each square on CPU and only refine the 5 squares that actually contain missing high-frequency detail; second, throw away the low-frequency brightness/color of each refined square and keep only its fine micro-texture, adding it back onto the globally consistent 4K base canvas.

---

## 2. System Architecture & Zero-Pickle Security Boundary

Photonic Apex decouples neural execution from mathematical control across two clean memory domains:

- **Control & Signal Domain (Python, 0.0 MB GPU VRAM):** Pure `NumPy` + `Pillow` handles adaptive routing, Spectral-Deficit tile scoring, Burt-Adelson bandpass compositing, Structure-Tensor SPA-v3 optics, 2D FFT / Visual Sheaf $H^1$ auditing, Feynman-Kac particle selection, and canonical SHA-256 receipt sealing.
- **Native Compute Domain (`sd-server` / `sd-cli` C++ worker):** Runs isolated Vulkan (`KHR_coopmat`), CUDA, Metal, or CPU diffusion via upstream `stable-diffusion.cpp` under a mutex-guarded GPU arbiter (`arbiter.py`) and kill-on-close process isolation (`security.py`).
- **Zero-Pickle Weight Law:** Only safe tensor formats (`.safetensors`, `.gguf`, `.onnx`) are permitted. Pickle-serialized checkpoints (`.ckpt`, `.pt`, `.pth`, `.pkl`, `.bin`) are rejected unconditionally before any file load, eliminating arbitrary code execution on weight deserialization.

---

## 3. Mathematical Primitives

### 3.1 Proposition 1: Spectral-Deficit Sparse 4K Tiling

Let $I_{\text{4K}} \in [0, 1]^{H \times W \times 3}$ be the Stage 2 globally consistent 4K base produced by lifting a 1024px Stage 1 composition lock ($960 \times 544$ for 16:9 UHD) through a $4\times$ neural super-resolution model (`4x-UltraSharp.safetensors`). Partition the canvas into $T$ overlapping tiles $\{\Omega_k\}_{k=0}^{T-1}$ of side $S = 1024$ and overlap $O = 256$ (stride $S - O = 768$; for $3840 \times 2160$, this yields $5 \times 3 = 15$ tiles).

For each tile $k$, convert to Rec. 709 luminance $Y_k = 0.2126 R + 0.7152 G + 0.0722 B$ and downsample to a $128 \times 128$ probe grid $\tilde{Y}_k$:
1. **Sobel Edge Density ($E_{\text{edge},k}$):** Compute discrete gradient magnitude $G_k = \sqrt{(\partial_x \tilde{Y}_k)^2 + (\partial_y \tilde{Y}_k)^2}$ and take the mean gradient energy clipped to $[0, 1]$.
2. **Fourier Spectral Deficit ($\Delta_{\text{FFT},k}$):** Natural sharp photographs follow an approximate power-law radial power spectral density $P(f) \propto 1/f^\beta$ with $\beta \approx 2$ (Field, 1987). Neural $4\times$ upscaling restores crisp edges at mid-frequencies while leaving a measurable deficit in the outer high-frequency annulus. Computing the radial 2D FFT power spectrum $P_k(r) = |\mathcal{F}(\tilde{Y}_k \odot W_{\text{hann}})|^2$, we measure mid-band energy $E_{\text{mid},k}$ ($0.14 r_{\max} \le r < 0.45 r_{\max}$) and high-band energy $E_{\text{high},k}$ ($0.45 r_{\max} \le r \le 0.92 r_{\max}$):

$$\Delta_{\text{FFT},k} = \text{clip}\!\left(\frac{E_{\text{mid},k}}{E_{\text{high},k} + \epsilon},\; 0,\; 3.0\right)$$

3. **Combined Focal Salience ($D_k$):** To prevent flat uniform tiles (where both $E_{\text{mid}}$ and $E_{\text{high}}$ are tiny) from spuriously scoring high on a ratio, multiply by a smooth edge gate:

$$D_k = E_{\text{edge},k} \cdot \left(0.65 + 0.35\,\Delta_{\text{FFT},k}\right)$$

**Proposition 1 (Sparse Compute Bound).** Selecting only the top-$K$ tiles $\mathcal{S}_K = \operatorname{TopK}(\{D_k\}_{k=0}^{T-1}, K)$ satisfying $D_k \ge \tau_{\min}$ reduces Stage 3 4K diffusion compute by:

$$\eta_{\text{saved}} = 1 - \frac{|\mathcal{S}_K|}{T}$$

while leaving every smooth sky, shadow, and shallow-DOF bokeh region untouched at its exact Stage 2 neural base. For $T = 15$ tiles at $3840 \times 2160$ and $K = 5$, $\eta_{\text{saved}} = 10/15 = \mathbf{66.7\%}$.

---

### 3.2 Proposition 2: Burt-Adelson Bandpass Zero-Seam Fusion

> **Intuition Box:** If you copy an entire refined tile onto a 4K canvas, you copy both its **macro lighting** (low frequencies) and its **micro texture** (high frequencies). The macro lighting is where exposure drift lives. By subtracting a blurred copy of each tile from itself, we keep 100% of the crisp micro-texture and 0% of the exposure drift.

Following the multiresolution spline framework of Burt & Adelson (1983), decompose each refined tile $I_{\text{tile},k}$ on $\Omega_k$ into a low-frequency illumination band and a zero-mean high-frequency detail residual using a separable Gaussian low-pass filter $G_\sigma$:

$$L_{\text{tile},k} = G_\sigma * I_{\text{tile},k}, \qquad H_{\text{tile},k} = I_{\text{tile},k} - L_{\text{tile},k}$$

Construct a 2D separable raised-cosine (Hann) feather mask $M_k(x, y) = w_x(x)\,w_y(y)$ over $\Omega_k$ with ramp width $r = O/2$:

$$w(t) = \frac{1}{2}\left(1 - \cos\!\left(\pi \frac{t}{r}\right)\right) \quad \text{for } t \in [0, r]$$

and fuse solely the highlight-protected high-frequency residual onto the global 4K canvas $I_{\text{4K}}$:

$$I_{\text{fused}}(x, y) = I_{\text{4K}}(x, y) + \frac{\sum_{k \in \mathcal{S}_K} M_k(x, y)\,\psi(I_{\text{4K}})\,H_{\text{tile},k}(x, y)}{\max\!\left(1,\; \sum_{k \in \mathcal{S}_K} M_k(x, y)\right)}$$

where $\psi(I_{\text{4K}}) \in [0, 1]$ smoothly rolls off detail injection near clipped specular highlights to prevent highlight ringing.

**Proposition 2 (Low-Frequency Invariance and $C^1$ Boundary Continuity).**
1. *Zero DC Exposure Drift:* Suppose tile $k$ experiences an arbitrary uniform exposure or color shift $I'_{\text{tile},k} = I_{\text{tile},k} + \Delta\mu$ with constant $\Delta\mu \in \mathbb{R}^3$. Because $G_\sigma * \Delta\mu = \Delta\mu$ identically, the high-frequency residual satisfies:
$$H'_{\text{tile},k} = (I_{\text{tile},k} + \Delta\mu) - (G_\sigma * I_{\text{tile},k} + \Delta\mu) = H_{\text{tile},k}$$
Thus constant photometric shifts across independently denoised tiles cancel algebraically before compositing, whereas raw RGB Hann blending leaks $M_k(x, y)\,\Delta\mu$ directly into the canvas.
2. *$C^1$ Seam Vanishing:* At every interior tile boundary $t \in \{0, S\}$, both the Hann mask and its normal derivative vanish:
$$w(0) = 0, \qquad w'(0) = \frac{\pi}{2r}\sin(0) = 0$$
Consequently, sparse focal tiles merge into unrefined neighbors with continuous value and continuous first derivative ($C^1$), driving seam-discontinuity energy $H^1_{\text{seam}} \to 0$.

---

### 3.3 Proposition 3: Anisotropic Structure-Tensor Coherence Gating (SPA-v3)

> **Intuition Box:** Classical unsharp masking sharpens everything equally, turning smooth cheeks, twilight skies, and creamy lens bokeh into grainy digital noise. The 2D structure tensor acts like a mathematical compass at every pixel: when gradients point in random directions (bokeh or flat sky), coherence is near 0 and sharpening shuts off completely; when gradients line up along a real physical edge (eyelashes, rock ridges, brushed metal), coherence approaches 1 and crisp micro-contrast activates along the edge.

Following Weickert (1998), compute spatial luminance gradients $(I_x, I_y) = \nabla Y$ and form the Gaussian-smoothed $2 \times 2$ symmetric positive-semidefinite structure tensor at each pixel:

$$J_\sigma(x, y) = G_\sigma * \begin{pmatrix} I_x^2 & I_x I_y \\ I_x I_y & I_y^2 \end{pmatrix} = \begin{pmatrix} J_{xx} & J_{xy} \\ J_{xy} & J_{yy} \end{pmatrix}$$

Its exact closed-form eigenvalues are computed in vectorized NumPy with zero iterative loops:

$$\lambda_{1,2} = \frac{J_{xx} + J_{yy} \pm \sqrt{(J_{xx} - J_{yy})^2 + 4 J_{xy}^2}}{2}, \qquad \lambda_1 \ge \lambda_2 \ge 0$$

Define the dimensionless **anisotropy coherence field** $C(x, y) \in [0, 1]$ and edge-energy gate $E(x, y) \in [0, 1]$:

$$C(x, y) = \left(\frac{\lambda_1 - \lambda_2}{\lambda_1 + \lambda_2 + \epsilon}\right)^2, \qquad E(x, y) = \frac{\lambda_1}{\lambda_1 + \tau_e}$$

The SPA-v3 luminance update applies local micro-contrast detail $\Delta Y_{\text{detail}} = Y - G_{\rho} * Y$ strictly weighted by $C(x,y)\,E(x,y)$ and a highlight-rolloff envelope $\phi(Y)$:

$$Y_{\text{out}} = \text{clip}\!\left(Y + \alpha\,C(x, y)\,E(x, y)\,\phi(Y)\,\Delta Y_{\text{detail}},\; 0,\; 1\right)$$

**Proposition 3 (Exact Smooth-Bokeh Invariance).** On any constant, linear-ramp, or isotropic smooth bokeh region where $\lambda_1 \approx \lambda_2 \ll \tau_e$, both $C(x, y) \to 0$ and $E(x, y) \to 0$, guaranteeing $|\Delta Y_{\text{bokeh}}| \to 0$ with zero noise amplification. On coherent physical edges ($\lambda_1 \gg \lambda_2$), $C(x, y) \to 1$ and $E(x, y) \to 1$, recovering full edge micro-contrast cleanly.

---

### 3.4 Proposition 4: Visual Sheaf $H^1$, Nyquist Aliasing Isolation, and Feynman-Kac Steering

Every rendered frame is audited on CPU (< 15 ms, 0.0 MB VRAM) via three deterministic diagnostics (`visual_critic.py` and `feynman_kac.py`):

1. **Spatial Visual Sheaf $H^1$ Coboundary Energy:** Divide the frame into a $4 \times 4$ patch lattice with 5D local sections $s_{r,c} = [\bar R, \bar G, \bar B, 4\bar g_x, 4\bar g_y] \in \mathbb{R}^5$ encoding local color temperature and illumination gradient. The mean coboundary norm across adjacent grid edges:
$$H^1_{\text{vis}} = \frac{1}{|\mathcal{E}|}\sum_{(u,v) \in \mathcal{E}} \|s_u - s_v\|_2$$
detects abrupt lighting discontinuities and cross-tile seam tension (`H1_seam`).
2. **Exact Nyquist Period-2 Checkerboard Isolation:** Demodulates local $8 \times 8$ blocks against the exact period-2 parity kernel $(-1)^{x+y}$ and compares the outer Nyquist corner $(\pm\pi, \pm\pi)$ against the surrounding high-frequency annulus. This isolates packed-latent checkerboard artifacts with zero false alarms on architectural grids or woven textures.
3. **Feynman-Kac Sequential Monte Carlo (SMC) Steering (Singhal et al., ICML 2025):** Generates $K$ Weyl-decorrelated initial noise seeds, scores early 2-step rectified-flow trajectory curvature $\kappa_k = \|x_0^{(k,2)} - x_0^{(k,1)}\|_2 / (\|x_0^{(k,1)}\|_2 + \epsilon)$ inside a Gibbs potential $R_k$, and computes Boltzmann importance weights $w_k \propto \exp(\beta R_k)$ and Effective Sample Size $\text{ESS} = (\sum_k w_k^2)^{-1}$ to promote the strongest trajectory without retraining any weights.

---

## 4. Bare-Metal Empirical Verification (ASUS ROG Flow Z13)

All measurements below were recorded live on an ASUS ROG Flow Z13 (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat` `stable-diffusion.cpp` build master-1299, `Z-Image-Turbo 6B Q8_0`, 0.0 MB Python GPU VRAM). Every metric is backed by a SHA-256-sealed JSON receipt committed in `assets/showcase/`.

### 4.1 Live End-to-End Image Synthesis Benchmarks

| Showcase Render | Pipeline Profile | Resolution | Wall Time | CPU Quality $Q$ | Global / Focal Sharpness | Visual Sheaf $H^1$ | Nyquist Aliasing | Native SHA-256 Prefix |
|---|---|---:|---:|---:|---:|---:|---|---|
| **Photonic Observatory** | **Sparse 4K (`apex_4k`)** | **3840 x 2176** | 134.72 s* | **0.929** | 0.852 / **1.000** | 0.2094 | `False` (2.72) | `a233f7dcec1899cd` |
| **Optical Engineer Portrait** | 2K Hero (`apex_hero_2k`) | 2048 x 1536 | 67.98 s | **0.938** | 0.895 / **0.983** | 0.3050 | `False` (1.37) | `c7ef4c29a079de54` |
| **Sapphire Photonic Core** | 2K Hero (`apex_hero_2k`) | 2048 x 2048 | 82.15 s | **0.989** | **1.000** / **1.000** | 0.2000 | `False` (3.55) | `9a97ef76a4c01176` |

*Note: Shot 1 (`134.72 s`) includes cold Vulkan server boot, Stage 1 1024px lock (`res_2s` + `bong_tangent`), Stage 2 Vulkan `4x-UltraSharp` lift, Stage 3 Sparse 4K refinement (**46.43 s** for 5/15 tiles, skipping 10 sky/fjord tiles, **66.7% GPU saved**, live `low_freq_drift = 0.00124`, `H1_seam = 0.0450`, `seamless_verified = True`), and Stage 4 Anamorphic SPA-v3 optics.*

### 4.2 Reproducible 0-MB-VRAM Sparse 4K Math Benchmark (`papex bench-4k`)

Running `papex bench-4k` directly on the Photonic Observatory hero composition at `3840 x 2160` (`tile_size=1024`, `overlap=256`, `max_focal_tiles=5`, synthetic per-tile exposure shift $\Delta\mu = +0.14$, receipt SHA `038663d3bb343e05`):

| Verification Metric | Photonic Apex (Sparse + Bandpass + SPA-v3) | Raw RGB Hann Baseline | Measured Advantage |
|---|---:|---:|---|
| 4K Tiles Refined / Total | **5 / 15** (T6, T7, T11, T12, T13) | 15 / 15 | **66.7% GPU compute saved** |
| Flat Sky / Bokeh Tiles Skipped | **10** (T0-T5, T8-T10, T14) | 0 | Preserves smooth bokeh untouched |
| Low-Frequency Exposure Drift ($\Delta\mu=+0.14$) | **0.00079** | 0.03084 | **39.0x lower photometric drift** |
| Visual Sheaf Seam Energy ($H^1_{\text{seam}}$) | **0.0351** (`seamless = True`) | Visible border step | Seamless $C^1$ boundary fusion |
| SPA-v3 Smooth-Bokeh Noise Delta | **0.0000** | Unbounded unsharp gain | Exact smooth-region protection |
| SPA-v3 Edge Micro-Contrast Gain | **1.0078x** | Global halo risk | Edge-locked micro-contrast |
| Python Process GPU VRAM | **0.0 MB** | N/A | Strict GPU isolation |

---

## 5. Honest Scope, Attribution, and Non-Claims

Photonic Apex builds openly on established signal-processing and diffusion foundations rather than claiming classical math as novel invention:
- **Bandpass Multiresolution Compositing** builds directly on Burt & Adelson (1983).
- **Anisotropic Structure-Tensor Coherence** builds directly on Förstner & Gülch (1987) and Weickert (1998).
- **Natural $1/f^\beta$ Image Statistics** build on Field (1987).
- **Feynman-Kac SMC Steering** implements training-free inference-time steering following Singhal et al. (ICML 2025).
- **Native Diffusion Acceleration** (`Vulkan KHR_coopmat`, `res_2s`, `bong_tangent`, `Spectrum` / `TaylorSeer` / `Cache-DiT`) is powered by upstream `stable-diffusion.cpp`.

**What Photonic Apex does not claim:**
- `papex refine` and `papex bench-4k` run 100% offline on CPU with zero neural weights; live text-to-image (`papex render`) requires the native `sd-server` binary and at least one installed `.safetensors` or `.gguf` model pack.
- CPU Visual Critic metrics measure mathematical signal integrity (sharpness, $H^1$ coherence, seam continuity, Nyquist aliasing); they do not substitute for human aesthetic review or vision-language semantic factuality checks.
- Canonical SHA-256 receipts prove file integrity and reproducible telemetry; they are not cryptographic copyright watermarks or content-authenticity signatures.

---

## References

1. P. J. Burt and E. H. Adelson, *"A Multiresolution Spline with Application to Image Mosaics,"* ACM Transactions on Graphics (TOG), vol. 2, no. 4, pp. 217-236, 1983.
2. D. J. Field, *"Relations between the statistics of natural images and the response properties of cortical cells,"* Journal of the Optical Society of America A, vol. 4, no. 12, pp. 2379-2394, 1987.
3. W. Förstner and E. Gülch, *"A Fast Operator for Detection and Precise Location of Distinct Points, Corners and Centres of Circular Features,"* ISPRS Intercommission Workshop, 1987.
4. J. Weickert, *"Anisotropic Diffusion in Image Processing,"* Teubner-Verlag, Stuttgart, 1998.
5. R. Singhal, Z. Horvitz, R. Teehan, M. Ren, Z. Yu, K. McKeown, and R. Ranganath, *"A General Framework for Inference-time Scaling and Steering of Diffusion Models,"* ICML, 2025.
6. `leejet/stable-diffusion.cpp`, *"Diffusion model inference in pure C/C++,"* GitHub repository (`Vulkan`, `CUDA`, `Metal`, `ROCm`, `res_2s`, `bong_tangent`, `Spectrum`), 2024-2026.
