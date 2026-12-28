# Photonic Apex v2.0: Dyadic 8K Quadtree Foveation, Phase-Locked Riesz Extrapolation, Orthogonal Bandpass Fusion, and Structure-Tensor Optics

**Author:** James Jackson (`photonic-apex` v2.0.0)  
**Repository:** `photonic-apex` (MIT License)  
**Verification Hardware:** ASUS ROG Flow Z13 (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat`, 0.0 MB Python GPU VRAM)  
**Companion Typeset PDF:** [photonic_apex_paper.pdf](photonic_apex_paper.pdf)

---

## Abstract

Scaling Diffusion Transformer (DiT) synthesis from 1K (`960 x 544`) to 4K (`3840 x 2160`, 8.3 MP) and 8K (`7680 x 4352`, 33.4 MP) hits three compounding walls: quadratic self-attention scaling ($256\times$ naive FLOPs at 4K; $4,096\times$ at 8K), context-starvation hallucinations when blind `1024 px` tiles cover only `1.8%` of an 8K canvas, and visible cross-tile photometric drift under standard RGB blending. **Photonic Apex v2.0** resolves all three inside a standalone, zero-PyTorch, zero-pickle Python orchestration layer (`NumPy` + `Pillow` + native C++ `stable-diffusion.cpp`) keeping Python strictly at **0.0 MB GPU VRAM**.

Building on Cartoon + Texture ($u + v$) image decomposition (Meyer, 2001) across dyadic spatial octaves (Mallat, 1989), we formalize five deterministic CPU-executable primitives:
1. **Spectral-Deficit Sparse 4K Tiling ($D(x,y)$):** Skips smooth sky and bokeh tiles at 4K (**66.7% GPU compute saved**, `5/15` tiles refined).
2. **Burt-Adelson Bandpass Zero-Seam Fusion (4K & Orthogonal 8K Octave 2):** Enforces algebraic DC exposure invariance, cutting low-frequency drift by **39.0x** at 4K (`0.00079` vs `0.03084`) and **239.7x** at 8K (`0.000296` vs `0.070945`) under `+0.14` exposure stress.
3. **Anisotropic Structure-Tensor Optics (SPA-v3):** Uses closed-form $2\times 2$ structure-tensor coherence $C(x,y)$ to sharpen real edges with exact **0.0000** noise gain on smooth bokeh.
4. **Streaming Phase-Locked Riesz Extrapolation ($u$) + Self-Similar Wavelet Lift ($v$) + Dyadic 8K Quadtree:** Reconstructs upper-octave 8K edges across all `33.4 MP` on multi-threaded CPU (`126.56 MB` peak strip buffer, **`0.0 px`** phase shift, **`1.6827x`** edge steepening, **`41.7x`** upper-octave harmonic gain, **`0.0000`** bokeh delta, **`0.0000`** Gibbs overshoot) while pruning `54-56` of `60` 8K tiles (**90.0%-93.3% GPU compute saved**; `100%` in zero-tile `flash-8k`).
5. **Zero-VRAM Visual Sheaf $H^1$, Nyquist Period-2 Isolation, and Feynman-Kac SMC Steering:** Audits every frame on CPU in `< 15 ms` and seals canonical SHA-256 receipts verifiable offline.

---

## 1. Plain-English Overview: Cracking Both 4K and 8K

> **Intuition Box (Read First):** At 8K (`7680 x 4352`, 33.4 megapixels), cutting a canvas into overlapping `1024 x 1024` tiles creates a **60-tile grid**. Running a 6B diffusion model on all 60 tiles takes 15-25 minutes, wastes ~90% of GPU work redrawing flat sky and mist, leaks brightness seams between tiles, and causes **context starvation** (each tile sees only 1.8% of the picture and hallucinates out-of-context details).
>
> **Photonic Apex v2.0 cracks 8K by splitting high-frequency detail into two physical halves:**
> 1. **Clean Geometric Edges ($u$, all 33.4 MP, 0 MB GPU):** Every sharp physical edge shares the same Fourier phase across 4K and 8K. Using the local structure-tensor normal, multi-threaded CPU strips steepen real edges into the missing 8K octave with **exact 0.0 px shift** and **0.0000 noise gain on bokeh/sky**.
> 2. **Stochastic Micro-Texture ($v$, only 4-6 of 60 tiles):** A Dyadic Quadtree prunes tiles outside the active 4K focal canopy, refines only the top 4-6 micro-texture tiles at low upper-octave strength ($s_2 \approx 0.15$ so macro objects cannot drift), and injects solely the tight `r = 6 px` high-frequency residual onto the locked global canvas.

---

## 2. System Architecture & Zero-Pickle Security Boundary

Photonic Apex enforces a strict two-domain architecture:
- **Python Mathematical Control Plane (`0.0 MB` GPU VRAM):** Pure `NumPy` + `Pillow` handles adaptive routing, Spectral-Deficit 4K and Dyadic 8K Quadtree scoring, multi-threaded strip Riesz extrapolation + wavelet lift, Burt-Adelson 2-octave bandpass compositing, SPA-v3 optics, Visual Sheaf $H^1$ / Nyquist auditing, and canonical SHA-256 sealing.
- **Native Compute Plane (`sd-server` / `sd-cli`):** Runs upstream `stable-diffusion.cpp` over Vulkan `KHR_coopmat`, CUDA, Metal, or CPU inside an isolated mutex-guarded Dual-Hot arbiter (`arbiter.py`) with kill-on-close job objects.
- **Zero-Pickle Weight Law:** Strictly allows `.safetensors`, `.gguf`, and `.onnx`; unconditionally rejects `.ckpt`, `.pt`, `.pth`, `.pkl`, and `.bin`.

---

## 3. Formal Signal Primitives and Guarantees

### 3.1 Proposition 1: Spectral-Deficit Sparse 4K Tiling ($D(x,y)$)

Given Stage 2 4K neural base $I_{\text{4K}}$ (`3840 x 2160`, $T = 15$ overlapping `1024 px` tiles at stride `768`), each tile $k$ is scored on a $128 \times 128$ Rec. 709 luminance probe via Sobel gradient density $E_{\text{edge},k}$ and radial 2D FFT spectral deficit $\Delta_{\text{FFT},k}$ relative to natural $1/f^\beta$ image power laws (Field, 1987):

$$\Delta_{\text{FFT},k} = \text{clip}\!\left(\sqrt{\frac{E_{\text{expected},k}}{P_{\text{high},k} + \epsilon}},\; 0.5,\; 2.5\right), \qquad D_k = E_{\text{edge},k} \cdot (0.55 + 0.45 \min(2.0, \Delta_{\text{FFT},k})) \cdot w_{\text{center},k}$$

Selecting top-$K$ tiles $\mathcal{S}_K$ above the edge floor saves $\eta_{\text{saved}} = 1 - |\mathcal{S}_K|/T$ of Stage 3 diffusion compute (**66.7%** for $K=5, T=15$) while leaving flat sky and bokeh untouched.

### 3.2 Proposition 2: Burt-Adelson Bandpass Zero-Seam Fusion (Octaves 1 & 2)

Following Burt & Adelson (1983), split each refined tile $I_{\text{tile},k}$ via separable Gaussian smoothing $G_\sigma$ into illumination $L_{\text{tile},k} = G_\sigma * I_{\text{tile},k}$ and zero-mean detail $H_{\text{tile},k} = I_{\text{tile},k} - L_{\text{tile},k}$, compositing exclusively the highlight-protected residual weighted by a zero-edge $C^1$ raised-cosine Hann mask $M_k(x,y)$:

$$I_{\text{fused}}(x, y) = I_{\text{base}}(x, y) + \frac{\sum_{k \in \mathcal{S}_K} M_k(x, y)\,\psi(I_{\text{base}})\,\big(H_{\text{tile},k}(x, y) - H_{\text{base},k}(x, y)\big)}{\max\!\left(1,\; \sum_{k \in \mathcal{S}_K} M_k(x, y)\right)}$$

**Algebraic DC Invariance & $C^1$ Continuity:** For any uniform tile brightness or color-temperature shift $I'_{\text{tile},k} = I_{\text{tile},k} + \Delta\mu$, Gaussian linearity gives $G_\sigma * (I_{\text{tile},k} + \Delta\mu) = L_{\text{tile},k} + \Delta\mu$, so $H'_{\text{tile},k} = H_{\text{tile},k}$ identically. At every tile border $t \in \{0, S\}$, $w(0) = 0$ and $w'(0) = 0$, guaranteeing $C^1$ boundary continuity ($H^1_{\text{seam}} \to 0$).

### 3.3 Proposition 3: Anisotropic Structure-Tensor Coherence Gating (SPA-v3)

From the smoothed $2\times 2$ structure tensor $J_\sigma = G_\sigma * (\nabla Y \nabla Y^\top)$ (Förstner & Gülch, 1987; Weickert, 1998) with closed-form eigenvalues $\lambda_1 \ge \lambda_2 \ge 0$, define coherence $C = ((\lambda_1 - \lambda_2)/(\lambda_1 + \lambda_2 + \epsilon))^2$ and edge energy gate $E = \lambda_1 / (\lambda_1 + \tau_e)$. Scaling local micro-contrast by $\alpha\,C(x,y)\,E(x,y)\,\phi(Y)$ guarantees exact smooth-bokeh invariance ($C \to 0 \implies \Delta Y_{\text{bokeh}} = 0.0000$) while crisply enhancing physical edges ($C \to 1$).

### 3.4 Proposition 4: Visual Sheaf $H^1$, Nyquist Period-2 Isolation, and Feynman-Kac SMC

Every frame is audited on CPU (`< 15 ms`) via a $4\times 4$ patch 5D section coboundary norm $H^1_{\text{vis}}$, exact $(-1)^{x+y}$ period-2 Nyquist checkerboard demodulation, and optional Feynman-Kac Boltzmann importance resampling $w_k \propto \exp(\beta R_k)$ over early rectified-flow previews (Singhal et al., ICML 2025).

### 3.5 Proposition 5: 8K Cartoon + Texture ($u + v$) Decomposition & Dyadic Quadtree

To crack 8K (`7680 x 4352`, `33.42 MP`, `60` tiles) without OOMs or context starvation, Photonic Apex v2.0 unifies four mechanisms:

1. **Streaming Phase-Locked Riesz / Shock-Harmonic Extrapolation ($u$, 0 MB GPU):** Partition the 33.4 MP canvas into overlapping horizontal strips (`height = 256`, `pad = 16`, `126.56 MB` peak working strip across 8 CPU threads). Compute the principal structure-tensor normal $\mathbf{n} = (\cos\theta, \sin\theta)$ with $\theta = \frac{1}{2}\operatorname{atan2}(2 J_{xy}, J_{xx} - J_{yy})$ and oriented second directional derivative $\partial_{\mathbf{n}}^2 Y = n_x^2 I_{xx} + 2 n_x n_y I_{xy} + n_y^2 I_{yy}$. Synthesize bounded upper-octave shock harmonics (Osher & Rudin, 1990; Morrone & Owens, 1987):
$$S(x, y) = -\tanh\!\big(22\,\partial_{\mathbf{n}}^2 Y\big)\,\tanh\!\big(\gamma\,|\nabla Y|\big), \qquad \Delta Y_u = \alpha\,C\,E\,\phi(Y)\,\big(S - G_2 * S\big)$$
Because $\partial_{\mathbf{n}}^2 Y = 0$ identically at any symmetric edge inflection point, edge-center phase shift is **exact `0.0 px`**, smooth bokeh stays **`0.0000`** ($C \to 0$), and bounded $\tanh$ prevents Gibbs ringing (`0.0000` overshoot) while restoring `41.7x` upper-octave energy (`1.6827x` edge steepening).
2. **Self-Similar Wavelet Micro-Texture Lift ($v_{\text{CPU}}$, 0 MB GPU):** Following Heeger & Bergen (1995) and Portilla & Simoncelli (2000), tangent-aligned detail $\partial_{\mathbf{t}} Y = -n_y I_x + n_x I_y$ modulated by local mid-band variance $\sqrt{\sigma_{\text{tex}}^2}$ and gated by a strict variance floor lifts fine organic micro-grain across all 33.4 MP while keeping smooth sky/bokeh untouched.
3. **Dyadic 60-Tile Quadtree Pruning + Upper-Octave SDE Lock ($v_{\text{GPU}}$):** Prunes all 8K child tiles outside the active Octave-1 4K focal canopy (`31-34` tiles pruned immediately) and refines only the top $K_2 = 4\text{--}6$ stochastic micro-texture tiles out of `60` (**90.0%-93.3% GPU saved**). Capping denoising strength to $s_2 \in [0.14, 0.16]$ restricts reverse-SDE edits strictly to upper spatial frequencies (Liu et al., 2023), eliminating 8K context-starvation hallucinations.
4. **Orthogonal 2-Octave Bandpass Pyramid ($I_{\text{8K}} = L_0 + B_1 + B_2$):** Octave 2 uses tight `lowpass_radius = 6 px` (`6x` frequency-separated from Octave 1) allocated strictly inside the tight bounding box of the active tiles (`49-77 MB` active ROI RAM instead of duplicating the 33.4 MP canvas).

---

## 4. Bare-Metal Empirical Verification (ASUS ROG Flow Z13)

All images, timings, and benchmarks below were recorded live on an **ASUS ROG Flow Z13** (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat` master-1299, Python GPU VRAM = `0.0 MB`), sealed in [`assets/showcase/showcase_manifest.json`](../assets/showcase/showcase_manifest.json) (SHA-256 `b89681ebd936c897`). Note that all three 8K speed-ladder runs executed on **18% DC battery power** (power-capped APU wattage); AC 200W Turbo provides additional wall-time headroom.

### 4.1 Live End-to-End 2K / 4K / 8K Showcase & Three-Tier 8K Speed Ladder

| Live Bare-Metal Render | Preset / Profile | Native Size | Wall Time (Z13) | GPU Tiles Refined (Saved) | Quality $Q$ | Sharp / Focal | Visual Sheaf $H^1$ | Aliasing | Native SHA-256 |
|---|---|---:|---:|---|---:|---:|---:|---|---|
| **Photonic Citadel (8K Hero)** | `8k` (`apex_8k`, 6B Dual-Octave) | **7680 x 4352** (33.42 MP) | `507.42 s` (cold, 18% DC) | **6 / 60 (90.0%)** | **0.938** | 0.863 / **0.989** | 0.2571 | `False` | `174c50de23de` |
| **Photonic Citadel (Turbo-8K)** | `turbo-8k` (6B -> 4B Q4 Dual-Hot) | **7680 x 4352** (33.42 MP) | **`230.14 s`** (warm, 18% DC, **2.20x**) | **4 / 60 (93.3%)** | **0.957** | 0.908 / **0.999** | 0.2225 | `False` | `8e63d1d540e8` |
| **Photonic Citadel (Flash-8K)** | `flash-8k` (4B Q4 + Riesz/Wavelet) | **7680 x 4352** (33.42 MP) | **`106.83 s`** (warm, 18% DC, **4.75x**) | **0 / 60 (100.0%)** | **0.979** | 0.973 / **1.000** | 0.2757 | `False` | `1464dfa0af64` |
| **Photonic Observatory (4K)** | `4k` (`apex_4k`, 6B Sparse 4K) | `3840 x 2176` (8.36 MP) | `134.72 s` (cold) | **5 / 15 (66.7%)** | **0.929** | 0.852 / **1.000** | 0.2094 | `False` | `a233f7dcec18` |
| **Optical Engineer Portrait** | `2k` (`apex_hero_2k`, SPA-v3) | `2048 x 1536` | `67.98 s` | Full + 2x Neural SR | **0.938** | 0.895 / **0.983** | 0.3050 | `False` | `c7ef4c29a079` |
| **Sapphire Photonic Core** | `2k` (`apex_hero_2k`, Macro) | `2048 x 2048` | `82.15 s` | Full + 2x Neural SR | **0.989** | **1.000** / **1.000** | 0.2000 | `False` | `9a97ef76a4c0` |

### 4.2 Controlled Offline 4K & 8K Ablations (`papex bench-4k` & `papex bench-8k`, 0.0 MB VRAM)

| Controlled Ablation Metric (`+0.14` Tile Exposure Stress) | 4K (`3840 x 2160`, SHA `038663d3`) | 8K (`7680 x 4320`, SHA `c24c15d5`) | Verified Outcome |
|---|---:|---:|---|
| Tiles Refined / Total Grid | **5 / 15** | **6 / 60** (`34` pruned by 4K canopy) | **66.7%** (4K) / **90.0%** (8K) GPU saved |
| Bandpass Low-Frequency Exposure Drift | **`0.00079`** | **`0.000296`** | **39.0x** (4K) / **239.7x** (8K) lower drift |
| Raw RGB Hann Baseline Exposure Drift | `0.03084` | `0.070945` | Severe cross-tile brightness leakage |
| Visual Sheaf Boundary Seam Energy ($H^1_{\text{seam}}$) | `0.0351` (`True`) | `0.0952` (`True`) | Seamless $C^1$ border vanishing |
| Phase-Locked Riesz Edge Shift / Overshoot | N/A | **`0.0 px`** / **`0.0000`** | Exact zero phase shift & zero ringing |
| Phase-Locked Riesz Steepening / Upper-Octave Gain | N/A | **`1.6827x`** / **`41.712x`** | True upper-octave restoration (`0.0 MB` GPU) |
| Smooth-Bokeh Noise Delta (SPA-v3 / Riesz) | **`0.0000`** | **`0.0000`** | Exact flat-bokeh protection |
| Peak Working Strip / ROI Buffer (Python VRAM = `0.0 MB`) | Full 4K | **`126.56 MB`** strip / **`76.12 MB`** ROI | Multi-threaded 8-core streaming (`9.91 s` for 33.2 MP) |

---

## 5. Honest Scope, Attribution, and References

Photonic Apex builds transparently on established signal processing and open diffusion runtimes rather than claiming classical math as new invention. Every classical and modern foundation is explicitly credited below, and all claims are strictly bounded in [`docs/CLAIMS_AND_SCOPE.md`](../docs/CLAIMS_AND_SCOPE.md).

1. P. J. Burt and E. H. Adelson, *"A Multiresolution Spline with Application to Image Mosaics,"* ACM TOG, vol. 2, no. 4, pp. 217-236, 1983.
2. D. J. Field, *"Relations between the statistics of natural images and the response properties of cortical cells,"* J. Opt. Soc. Am. A, vol. 4, no. 12, pp. 2379-2394, 1987.
3. W. Förstner and E. Gülch, *"A Fast Operator for Detection and Precise Location of Distinct Points, Corners and Centres of Circular Features,"* ISPRS Intercommission Workshop, 1987.
4. M. C. Morrone and R. A. Owens, *"Feature detection from local energy,"* Pattern Recognition Letters, vol. 6, no. 5, pp. 303-313, 1987.
5. S. G. Mallat, *"A Theory for Multiresolution Signal Decomposition: The Wavelet Representation,"* IEEE TPAMI, vol. 11, no. 7, pp. 674-693, 1989.
6. S. Osher and L. I. Rudin, *"Feature-Oriented Image Enhancement Using Shock Filters,"* SIAM J. Numer. Anal., vol. 27, no. 4, pp. 919-940, 1990.
7. D. J. Heeger and J. R. Bergen, *"Pyramid-Based Texture Analysis/Synthesis,"* Proc. ACM SIGGRAPH, pp. 229-238, 1995.
8. J. Weickert, *"Anisotropic Diffusion in Image Processing,"* Teubner-Verlag, Stuttgart, 1998.
9. J. Portilla and E. P. Simoncelli, *"A Parametric Texture Model Based on Joint Statistics of Complex Wavelet Coefficients,"* IJCV, vol. 40, no. 1, pp. 49-70, 2000.
10. M. Felsberg and G. Sommer, *"The Monogenic Signal,"* IEEE Trans. Signal Processing, vol. 49, no. 12, pp. 3136-3144, 2001.
11. Y. Meyer, *"Oscillating Patterns in Image Processing and Nonlinear Evolution Equations,"* AMS University Lecture Series, vol. 22, 2001.
12. X. Liu, C. Gong, and Q. Liu, *"Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow,"* ICLR, 2023.
13. R. Singhal et al., *"A General Framework for Inference-time Scaling and Steering of Diffusion Models,"* ICML, 2025.
14. `leejet/stable-diffusion.cpp`, *"Diffusion model inference in pure C/C++,"* GitHub repository, 2024-2026.
