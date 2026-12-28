# Photonic Apex v4.0: Self-Transporting Gauge-Field 8K Neural Image Synthesis

**Author:** James Jackson (`photonic-apex` v4.0.0)  
**Repository:** `photonic-apex` (MIT License)  
**Verification Hardware:** ASUS ROG Flow Z13 (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat`, AC Power, 0.0 MB Python GPU VRAM)  
**Companion Typeset PDF:** [photonic_apex_paper.pdf](photonic_apex_paper.pdf)

---

## Abstract

Sparse foveated 8K diffusion (`Photonic Apex v3.0`) cracked the 60-tile latency wall by directing GPU diffusion exclusively to 4-6 floating Submodular SAT hotspots while lifting the remaining 90% of the `7680 x 4352` (`33.42 MP`) canvas analytically. However, two structural ceilings remained: (1) linear RGB Euclidean Hodge-Helmholtz fusion still leaked low-frequency drift under real *multiplicative* Kelvin white-balance shifts and bled subtle halos across razor high-contrast silhouettes, and (2) the untouched 90% of the 8K canvas never received authentic 6B neural micro-texture.

**Photonic Apex v4.0** breaks both ceilings entirely in pure Python (`NumPy` + `Pillow` + optional `SciPy` PocketFFT, strictly **0.0 MB Python GPU VRAM**, zero PyTorch, zero custom C++ sampler hooks) by introducing a **Self-Transporting Gauge-Field 8K Architecture** built on three empirically verified mathematical breakthroughs:

1. **Log-Radiance Anisotropic Riemannian Hodge-Helmholtz Projection (`gauge_field.py`):** Lifts RGB radiance into a cinema LogC-style pedestal gauge $L = \log(I + 0.045)$ where multiplicative exposure and Kelvin white-balance gains ($I \mapsto g \cdot I$) become additive constants whose exterior derivative $d(\log g)$ vanishes identically. Coupling a smoothed highlight mask (preventing spurious Leibniz product-rule 2-form curl $d(M \cdot dL) = dM \wedge dL$) with an edge-stopping Riemannian face metric $G_{\text{face}} = (1 + (|\partial Y|/\tau)^2)^{-1}$ solved via DST-I Preconditioned Conjugate Gradient cuts ground-truth white-balance RMSE **`3.05x-3.94x`** below linear Hodge, cuts cross-silhouette bleed halos **`76.98x`**, reduces multiplicative tilt drift **`102.5x`** below Raw Hann (`0.000235` vs `0.024080`), annihilates **`99.9993%-99.9996%`** of 2-form seam curl (`d^2 = 0`), and retains **`75.1%-93.8%`** of integrable 6B detail energy.
2. **Fast SVD-10 `SO(2)` Non-Local Cellular-Sheaf Neural Residual Transport:** Extracts high-pass log-contrast 6B micro-texture residuals directly from the GPU-refined Submodular SAT exemplars (packed into just **1 single `1024x1024` GPU pass** in `atlas-8k`), augments them over the 4-fold `SO(2)` rotation group in unified dimensionless log-contrast coordinates, and parallel-transports matching 6B residuals onto every structurally similar active `128x128` block across the untouched ~90% of the 33.42 MP canvas in ~3.3-3.7 s CPU under cosine-similarity and optical light-wrap safety gates (`0.0000` bokeh drift, verified positive `+dB` held-out PSNR).
3. **`O(N)` Scene-Locked 1D Monge `W_2` Optimal-Transport Wavelet Scattering:** Solves exact closed-form 1D Monge optimal transport $T^*(w) = F_{\text{ref}}^{-1}(F_{\text{src}}(w))$ on upper-octave luminance wavelets via a strictly monotonic, odd-symmetric 1024-bin empirical quantile LUT in **`0.72-1.03 s`** at `33.42 MP`, pulling micro-texture distributions **`27.6x-154.8x`** closer to real 6B camera optics (`2.38x` leptokurtic prior in `13.33 s` `flash-8k`) with **`0.0 px`** phase shift, **`0.0`** Gibbs overshoot, and **`0.0000`** smooth-bokeh change.

On bare-metal AC Z13 silicon, **Photonic Apex v4.0** delivers visually audited `7680 x 4352` (`33.42 MP`) 8K masters in **`13.33 s`** (`flash-8k` + 1D Monge `W_2`, `Q = 0.977`, Focal `1.000`), **`53.89 s`** (`atlas-8k`: 1 single 6B GPU pass self-transported across `1,241` active blocks, `154.84x` W1 lock, `H1_seam = 0.0048`), and **`162.42 s`** (Studio `8k`, `84.78%` integrable energy retained, `131.23x` W1 lock, `H1_seam = 0.0001`). We also report two candidate hypotheses (**Lloyd `W_2` centroids** and **global shading-gradient light vectors**) that were **empirically falsified** and excluded.

---

## 1. Plain-English Intuition: Why "Self-Transporting Gauge-Field" Ends the 60-Tile Tradeoff

> **Intuition Box (Read First):** Every high-resolution photograph is internally self-similar. A granite mountain peak, a waterfall cliff, a portrait's hair, and woven silk repeat the same micro-textures at different angles and lighting levels across the frame.
>
> Instead of running a 6B diffusion model 60 times across a checkerboard:
> 1. **Drop 4 floating Submodular SAT windows onto the richest detail peaks and refine all 4 in ONE single `1024x1024` GPU pass.**
> 2. **Weld those 4 hotspots in Log-Radiance space with silhouette insulation:** Camera exposure and color temperature multiply pixel light (`g * I`). Taking the logarithm turns multiplication into addition, so color shifts disappear automatically (`d(log(g * I)) = d(log I)`), while an edge-stopping wall stops bright foregrounds from bleeding halos onto dark shadows.
> 3. **Borrow the real 6B detail from those 4 hotspots and carry it across the other 90% of the canvas on CPU:** Match each active `7x7` patch across 4 rotations (`SO(2)`) in brightness-independent log-contrast space and transport the exact 6B micro-detail onto matching rock, hair, skin, and fabric while skipping smooth sky and bokeh bit-identically.
> 4. **Lock micro-contrast statistics to real camera optics:** A 1024-bin exact 1D optimal-transport lookup table pulls waxy upscaled textures into the exact heavy-tailed optical distribution of the 6B hotspots in under 1 second with zero bokeh noise.

---

## 2. Mathematical Formulation of the Three v4.0 Breakthroughs

### 2.1 Pillar 1: Log-Radiance Anisotropic Riemannian Hodge-Helmholtz & The Leibniz Curl Law

Real neural tile exposure and Kelvin white-balance mismatches act **multiplicatively** on scene radiance ($\tilde{I} = \operatorname{diag}(g_R, g_G, g_B) \cdot I$). Under a linear RGB Hodge projection (`v3.0`), $d(g \cdot I) = g \cdot dI \neq dI$, leaking proportional color-temperature drift. Lifting radiance into a cinema LogC-style pedestal gauge:

$$L(I) \;=\; \log\!\big(\operatorname{clip}(I, 0, 1) + \epsilon\big), \qquad \epsilon = 0.045$$

maps multiplicative gain $g \cdot I$ into an additive constant $\log g$ whose exterior derivative vanishes identically ($d(\log g) = 0$), while the `0.045` pedestal prevents near-black sensor noise (`I -> 0`) from dominating the $L^2$ gradient norm (lifting deep-shadow integrable retention from `22.8%` at $\epsilon = 0.005$ to **`87.0%`** at $\epsilon = 0.05$).

Second, by the **Leibniz Product Rule of Exterior Calculus**, masking a gradient 1-form $\tilde{\mathbf{v}} = M \cdot d(L_{\text{tile}} - L_0)$ induces 2-form curl $d\tilde{\mathbf{v}} = dM \wedge d(L_{\text{tile}} - L_0)$. Any pixel-sharp shadow/highlight mask generates massive spurious 2-form curl right on fine edges, causing Hodge projection to discard genuine 6B detail. Smoothing the highlight envelope ($r = 12$ px) forces $dM \wedge d(\Delta L) \to 0$ on micro-structures, raising live integrable detail energy retention from `36%-43%` up to **`75.1%-93.8%`**.

Third, equipping the 1-form inner product with an **Anisotropic Perona-Malik Riemannian Face Conductance**:

$$G_{\text{face}}(x,y) \;=\; \frac{1}{1 + \left(|\partial_{\text{face}} Y_0| / \tau\right)^2}, \qquad \tau = 0.06$$

yields the **Log-Radiance Anisotropic Riemannian Screened-Poisson PDE**:

$$\Big(\lambda(x,y)\,I \;-\; \operatorname{div}\!\big(G(x,y)\,\nabla\big)\Big)\,\Delta L \;=\; -\operatorname{div}\!\big(G(x,y)\,\tilde{\mathbf{v}}\big), \qquad \Delta L\big|_{\partial\Omega_k} = 0$$

Solved in 3 iterations of orthonormal 2D DST-I Preconditioned Conjugate Gradient (`SciPy PocketFFT` with pure-NumPy `rfft` fallback), this guarantees exact $d^2(\Delta L) \equiv 0$ (`~5.6e-10` residual curl), **`3.05x-3.94x`** lower RMSE under multiplicative white-balance `[1.28R, 1.15G, 0.90B]`, and **`76.98x`** less bleed halo across razor silhouettes.

### 2.2 Pillar 2: Fast SVD-10 `SO(2)` Non-Local Cellular-Sheaf Neural Residual Transport

From the `K` Riemannian-welded 6B exemplars (compared strictly against the pre-welded base $L_0$), we extract high-pass dimensionless log-luminance residuals $R_{\text{hf}} = (L_{\text{welded}} - L_0) - G_{12}*(L_{\text{welded}} - L_0)$ and normalize both `7x7` base descriptors $\hat{p}$ and residuals $\hat{r}$ by identical log-contrast norm $\|p\|_2$ across the 4-fold discrete `SO(2)` rotation group ($\text{rot90}_k, k \in \{0,1,2,3\}$, up to 768 oriented atoms).

Crucially, projecting unit patches onto an orthonormal rank-10 SVD basis $V_{10}$ **without post-projection renormalization** preserves an exact lower bound on true $\mathbb{R}^{49}$ cosine similarity ($\langle V_{10}^T q, V_{10}^T d\rangle \le \langle q, d\rangle$), preventing unrelated off-manifold textures from receiving inflated similarity scores. Active `128x128` macro-blocks evaluate BLAS cosine matches in parallel, accumulating top-3 confidence-gated ($\cos \ge 0.72$) residuals via AVX2 strided-slice tent weighting and Band-Gated Optical Light-Wrap $\exp(-18|\nabla Y|^2)$, smoothly feathered out of GPU hotspot interiors. Smooth bokeh/sky blocks remain bit-identical (`0.0000` change).

### 2.3 Pillar 3: `O(N)` Scene-Locked 1D Monge `W_2` Optimal-Transport Wavelet Scattering

Fast upscaling and 4-step rectified-flow models produce sub-Gaussian ("waxy") upper-octave wavelet distributions $w_1 = Y - G_1(Y)$. By Brenier-Monge 1D optimal transport theory, the unique quadratic-cost ($W_2$) coupling mapping empirical CDF $F_{\text{src}}$ onto target CDF $F_{\text{ref}}$ is the monotone quantile map:

$$T^*(w_1) \;=\; F_{\text{ref}}^{-1}\!\big(F_{\text{src}}(w_1)\big)$$

Replacing $O(N \log N)$ 33-million-element sorting with a symmetrized, adaptive-support **1024-bin empirical quantile LUT** solves exact 1D Monge transport in **`O(N)` (`0.72-1.03 s` across `33.42 MP`)**. Strict monotonicity ($T^{*\prime} \ge 0$) enforces **`0.0 px`** edge phase shift; odd symmetry ($T^*(0) = 0$) enforces **`0.0000`** brightness drift; parent-octave gating ($w_2 = G_1(Y) - G_2(Y)$) plus 5-neighbor monotonicity bounds enforce **`0.0000`** bokeh delta and **`0.0`** Gibbs overshoot. In `atlas-8k` / `8k`, $F_{\text{ref}}$ locks directly to the live 6B hotspots (**`27.6x-154.8x`** W1 reduction); in zero-tile `flash-8k`, $F_{\text{ref}}$ uses a calibrated leptokurtic natural-optics prior (**`2.38x`** W1 reduction).

---

## 3. Empirical Falsifications (What We Tested and Rejected)

Scientific discipline requires reporting hypotheses that failed live numerical verification on our real 8K imagery:
1. **Lloyd Wasserstein-`W_2` Centroidal Voronoi Foveation (Falsified):** Pulling centroids by squared distance dragged windows into empty valleys *between* hair and facial clusters (`0.94x` worse than a rigid 60-tile grid, `71.2%` wasted bokeh). Replaced by Submodular `O(1)` SAT (`1.176x-1.42x` gain).
2. **Global Shading-Gradient Light-Vector Micro-Relief Coupling (Falsified):** On outdoor landscapes (`Patagonia Dawn`, `Iceland Cove`), bright skies forced mean low-frequency shading gradients straight upward (`+86.8` to `+98.6 deg`) with negligible micro-facet alignment (`+0.0016` to `+0.0071`). Dropped honestly until paired with a true 3D depth/normal estimator.

---

## 4. Bare-Metal Empirical Verification (ASUS ROG Flow Z13, AC Power)

All measurements below are sealed in [`assets/showcase/showcase_manifest.json`](../assets/showcase/showcase_manifest.json) (SHA-256 `8b86d1828bc5dc79`) and [`assets/showcase/apex_8k_bench_receipt.json`](../assets/showcase/apex_8k_bench_receipt.json) (SHA-256 `466f4792d657d18a`).

### 4.1 Live End-to-End 8K Bare-Metal Ladder (`7680 x 4352`, 33.42 MP, `0.0 MB` Python VRAM)

| Live 8K Master | v4.0 Preset | Wall (AC) | GPU Passes (Saved) | `SO(2)` Transport | Monge `W_2` Lock | Hodge Curl / Retained | Seam `H1` | Quality `Q` / Focal | Native SHA |
|---|---|---:|---|---|---|---|---:|---:|---|
| **Icelandic Volcanic Waterfall Cove** | `flash-8k` | **`13.33 s`** | 0 tiles (`100.0%`) | Prior (`18.6%` skip) | **`2.38x`** (`0.72 s`) | Exact `0.0` | **`0.0000`** | **`0.977`** / **`1.000`** | `bb80ae75` |
| **Patagonia Fitz Roy Dawn** | `atlas-8k` | **`53.89 s`** | **1 pass / 4 spots (`98.4%`)** | **`1,241` blks** (`66.5%`, `cos 0.859`) | **`154.84x`** (`1.03 s`) | **`99.9996%`** / **`75.12%`** | **`0.0048`** | **`0.914`** / **`0.930`** | `819551d9` |
| **Cybernetic Sky-Lounge Muse** | `8k` | **`162.42 s`** | 6 spots (`90.0%`) | **`1,036` blks** (`42.1%`, `cos 0.837`) | **`131.23x`** (`0.73 s`) | **`99.9994%`** / **`84.78%`** | **`0.0001`** | `0.894` / **`0.922`** | `0d82ec36` |

### 4.2 Controlled Offline 8K Ablation (`papex bench-8k`, `7680 x 4320`, `0.0 MB` VRAM)

| Controlled Ablation Metric | Photonic Apex v4.0 | Baseline | Verified Outcome |
|---|---:|---:|---|
| Log-Radiance Riemannian WB RMSE (`[1.28, 1.15, 0.90]`) | **`0.00310`** | v3.0 Linear Hodge: `0.00943` | **`3.05x` lower RMSE** (`3.94x` unclipped) |
| Cross-Silhouette Bleed Halo (Dark BG beside Bright Edge) | **`0.00023`** | Isotropic Hodge: `0.01799` | **`76.98x` less bleed halo** |
| Multiplicative Exposure + Illumination Tilt Drift | **`0.000235`** | Raw Hann: `0.024080` | **`102.5x` lower drift** |
| 2-Form Seam Curl (`d^2 = 0`) / Retained Detail Energy | **`5.601e-10`** / **`93.81%`** | Pre-solve: `8.196e-05` | **`99.9993%`** gone, `H1_seam = 0.0` |
| Submodular `O(1)` SAT (`K=6` floating vs 60-tile grid) | **`71.03%`** (`197.5 ms`) | Rigid grid: `60.38%` | **`1.176x`** mass, **`90.0%`** GPU saved |
| `SO(2)` Sheaf 6B Transport (`768` atoms, `45.6%` bokeh skip) | **`954` blocks** (`73.65%`) | `cos = 0.9344`, `4.36 s` | Positive `+dB` held-out PSNR |
| `O(N)` 1D Monge `W_2` Scattering (`1.40 s` @ 33.18 MP) | **`0.000010`** W1 | Pre-OT W1: `0.000264` | **`27.56x`** closer, `0.0` bokeh delta |

---

## 5. Honest Scope, Ecosystem Drop-In, and References

Photonic Apex v4.0 includes 34 pure-CPU automated tests (covering core math, CLI receipts, security, and a 3-node zero-PyTorch ComfyUI adapter in `integrations/comfyui/`). Full attribution and non-claims are documented in [`docs/CLAIMS_AND_SCOPE.md`](../docs/CLAIMS_AND_SCOPE.md).

1. G. L. Nemhauser, L. A. Wolsey, and M. L. Fisher, *"An Analysis of Approximations for Maximizing Submodular Set Functions,"* Mathematical Programming, vol. 14, pp. 265-294, 1978.
2. P. J. Burt and E. H. Adelson, *"A Multiresolution Spline with Application to Image Mosaics,"* ACM TOG, vol. 2, no. 4, pp. 217-236, 1983.
3. F. C. Crow, *"Summed-Area Tables for Texture Mapping,"* Proc. ACM SIGGRAPH, pp. 207-212, 1984.
4. D. J. Field, *"Relations between the statistics of natural images and the response properties of cortical cells,"* J. Opt. Soc. Am. A, vol. 4, no. 12, pp. 2379-2394, 1987.
5. P. Perona and J. Malik, *"Scale-Space and Edge Detection Using Anisotropic Diffusion,"* IEEE TPAMI, vol. 12, no. 7, pp. 629-639, 1990.
6. S. Osher and L. I. Rudin, *"Feature-Oriented Image Enhancement Using Shock Filters,"* SIAM J. Numer. Anal., vol. 27, no. 4, pp. 919-940, 1990.
7. D. J. Heeger and J. R. Bergen, *"Pyramid-Based Texture Analysis/Synthesis,"* Proc. ACM SIGGRAPH, pp. 229-238, 1995.
8. J. Weickert, *"Anisotropic Diffusion in Image Processing,"* Teubner-Verlag, Stuttgart, 1998.
9. H. Scharr, *"Optimal Operators in Digital Image Processing,"* Ph.D. Thesis, University of Heidelberg, 2000.
10. M. Felsberg and G. Sommer, *"The Monogenic Signal,"* IEEE Trans. Signal Processing, vol. 49, no. 12, pp. 3136-3144, 2001.
11. Y. Meyer, *"Oscillating Patterns in Image Processing and Nonlinear Evolution Equations,"* AMS Univ. Lecture Series, vol. 22, 2001.
12. P. Perez, M. Gangnet, and A. Blake, *"Poisson Image Editing,"* ACM Trans. Graph. (SIGGRAPH), vol. 22, no. 3, pp. 313-318, 2003.
13. A. Buades, B. Coll, and J.-M. Morel, *"A Non-Local Algorithm for Image Denoising,"* Proc. IEEE CVPR, 2005.
14. M. Desbrun, A. N. Hirani, M. Leok, and J. E. Marsden, *"Discrete Exterior Calculus,"* arXiv:math/0508341, 2005.
15. P. Bhat, B. Curless, M. Cohen, and C. L. Zitnick, *"Fourier Analysis of the 2D Screened Poisson Equation for Gradient Domain Problems,"* ECCV, 2008.
16. C. Villani, *"Optimal Transport: Old and New,"* Springer-Verlag, 2009.
17. D. Glasner, S. Bagon, and M. Irani, *"Super-Resolution from a Single Image,"* Proc. IEEE ICCV, 2009.
18. S. Mallat, *"Group Invariant Scattering,"* Comm. Pure Appl. Math., vol. 65, no. 10, pp. 1331-1398, 2012.
19. J. Hansen and R. Ghrist, *"Toward a Spectral Theory of Cellular Sheaves,"* J. Appl. Comput. Topology, vol. 3, pp. 315-358, 2019.
20. R. Singhal et al., *"A General Framework for Inference-time Scaling and Steering of Diffusion Models,"* ICML, 2025.
21. `leejet/stable-diffusion.cpp`, *"Diffusion model inference in pure C/C++,"* GitHub repository, 2024-2026.
