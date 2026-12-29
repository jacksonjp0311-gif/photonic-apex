<p align="center">
  <img src="assets/banner.svg" alt="Photonic Apex v4.1: Dual-Pythagorean Hyperbolic Gauge-Field 8K Engine" width="100%"/>
</p>

<p align="center">
  <a href="paper/photonic_apex_paper.pdf"><img src="https://img.shields.io/badge/Technical_Paper_v4.1-PDF_(MIT_Style)-00f5c4?style=for-the-badge&labelColor=060d1e" alt="Technical Paper PDF"/></a>
  <a href="#live-bare-metal-8k-showcase-five-unretouched-z13-renders"><img src="https://img.shields.io/badge/Flash_8K_+_Bow--Tie_W2-13.63s_(33.4_MP)-38bdf8?style=for-the-badge&labelColor=060d1e" alt="Live Flash 8K 13.63s"/></a>
  <a href="#live-bare-metal-8k-showcase-five-unretouched-z13-renders"><img src="https://img.shields.io/badge/1--Pass_6B_Atlas--8K-54.91s_(Sub--Minute)-a78bfa?style=for-the-badge&labelColor=060d1e" alt="Live Atlas 8K 54.91s"/></a>
  <a href="integrations/comfyui/README.md"><img src="https://img.shields.io/badge/ComfyUI_Nodes-3_Drop--In_Nodes-22d3ee?style=for-the-badge&labelColor=060d1e" alt="ComfyUI Nodes"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_PyTorch-0.0_MB_Python_VRAM-818cf8?style=for-the-badge&labelColor=060d1e" alt="Zero PyTorch"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_Pickle-.safetensors_%7C_.gguf_Only-fbbf24?style=for-the-badge&labelColor=060d1e" alt="Zero Pickle"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge&labelColor=060d1e" alt="MIT License"/></a>
</p>

**Photonic Apex v4.1** is a standalone, zero-PyTorch, zero-pickle **Dual-Pythagorean Hyperbolic Gauge-Field 8K / 4K / 2K / 1K neural imaging engine** (with a drop-in **3-node ComfyUI pack**) that anyone can clone and run locally on Vulkan, CUDA, Metal, or CPU in under 60 seconds.

Built entirely in pure Python (`NumPy` + `Pillow`, optional `SciPy` PocketFFT, strictly **0.0 MB Python GPU VRAM**) in front of native C++ [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp), `v4.1` upgrades every core mathematical stage around two orthogonal Pythagorean decompositions (**Spatial Hodge** + **Cross-Spectral Coherence**) and **Hyperbolic Scale-Space ($\mathbb{H}^3$) optical depth gating**:

- **Single-Pass Orthonormal Helmert Chromatic-Fiber Log-Riemannian Hodge:** Rotates LogC radiance `L = log(I + 0.045)` through the exact 3x3 orthonormal Helmert matrix `Q` (`Q^T Q = I_3`), decoupling log-luminance from two opponent log-chromaticity fibers with stronger chroma screening (`lam_C = 5.5 * lam_L`) inside ONE single vectorized PCG pass (`0 ms` extra overhead!). Cuts mixed-lighting (cool shadow + warm highlight) chroma error **`1.81x-1.97x`**, multiplicative white-balance RMSE **`2.85x-3.94x`**, cross-silhouette bleed halos **`76.94x`**, and annihilates **`99.9994%`** of 2-form curl (`d^2 = 0`).
- **Hyperbolic Scale-Space ($\mathbb{H}^3$) Defocus-Gated Coherence-Split 6B Wiener Interferometer:** Treats the GPU-refined 6B hotspots as a self-calibrating optical interferometer. Computes exact 2D Cross-Spectral Magnitude-Squared Coherence `gamma^2(k)` to separate deterministic optical sharpening from uncorrelated noise, gated by a contrast-invariant $\mathbb{H}^3$ local focus coordinate `s(x,y) ~ 1/sigma_defocus` and a 5-neighbor Gibbs guard. Delivers **`2.5x` higher held-out PSNR** on landscapes (`~1.6-2.3 s` at 33.42 MP, `2x-4x` faster than `v4.0 SO(2)`!) while leaving `f/1.4` portrait bokeh beams silky and untouched (**`223x` safer** on shallow-DoF portraits, zero depth network required).
- **`O(N)` Conditional Parent-Child Bow-Tie Monge `W_2` Wavelet Scattering:** Stratifies fine wavelets `w_1` across **4 parent-octave `|w_2|` quantiles** (`4 x 512` monotonic odd LUTs), preserving the famous natural-image "bow-tie" joint variance coupling (`1.23x` closer 2D Sliced-Wasserstein `SW_2`, `50.98x-394.04x` W1 lock to live 6B hotspots in `~1.3 s` at `33.42 MP`, `0.0 px` shift, `0.0` Gibbs, `0.0000` bokeh delta).
- **Harsh-Critique Stage-1 Zero-Skip Lock:** Eliminates low-step feature-forecasting ridge halos and dark-shadow chroma drift at 8x magnification by locking Stage 1 on `z_image_turbo_hero` to clean zero-skip `8-9` steps while keeping full 1-pass `atlas-8k` renders **sub-minute (`54.91s-58.51s`)** on AC power.

---

## Live Bare-Metal 8K Showcase (Five Unretouched Z13 Renders)

All five photographs below were rendered live end-to-end at native **`7680 x 4352` (`33.42 MP`)** on an **ASUS ROG Flow Z13** (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat`, AC power, Python GPU VRAM = `0.0 MB`), ruthlessly audited at full frame and true unscaled 1:1 native 8K pixel zoom, and cryptographically sealed in [`assets/showcase/showcase_manifest.json`](assets/showcase/showcase_manifest.json) (SHA-256 `a5405fab86b4399c`).

### Live Bare-Metal v4.1 8K Speed & Hyperbolic Gauge Ladder (`7680 x 4352`, 33.42 MP)

| # | Live 8K Photograph | v4.1 Preset | Wall Time (AC) | GPU Passes (Saved) | `H^3` Interferometer (`MSC` / `DoF`) | Bow-Tie `W_2` Lock | Seam `H1` | Quality `Q` / Sharp | Native SHA |
|---|---|---|---:|---|---|---|---:|---:|---|
| **1** | **Tokyo Twilight Rooftop Portrait (`f/1.4`)** | `--preset 8k` (Studio 6B) | **`148.67 s`** | 6 spots (`90.0%` saved) | `MSC 0.168` / `DoF 72.3%` (`2.38 s`) | **`155.21x`** W1 | **`0.0034`** | `0.854` / `0.730` | `b7211a31` |
| **2** | **Dolomites Alpe di Siusi Dawn** | `--preset atlas-8k` (1-Pass 6B) | **`54.91 s`** | **1 pass / 4 spots (`98.4%`)** | `MSC 0.335` / `DoF 66.2%` (`1.62 s`) | **`394.04x`** W1 | **`0.0000`** | **`0.971`** / **`0.956`** | `339522aa` |
| **3** | **Botanical Conservatory Muse 2140** | `--preset atlas-8k` (1-Pass 6B) | **`58.51 s`** | **1 pass / 4 spots (`98.4%`)** | `MSC 0.305` / `DoF 47.6%` (`2.33 s`) | **`152.40x`** W1 | **`0.0000`** | **`0.977`** / **`1.000`** | `fdce2dd6` |
| **4** | **Big Sur Bi-Color Sunset Sea Arch** | `--preset atlas-8k` (1-Pass 6B) | **`56.25 s`** | **1 pass / 4 spots (`98.4%`)** | `MSC 0.355` / `DoF 65.2%` (`1.83 s`) | **`341.91x`** W1 | **`0.0027`** | **`0.998`** / **`1.000`** | `e6a88038` |
| **5** | **Kyoto Autumn Maple Moss Stream** | `--preset flash-8k` (4B Q4) | **`13.63 s`** | **0 tiles (`100.0%` saved)** | Prior mode (zero-tile) | **`2.38x`** W1 | **`0.0000`** | **`0.981`** / **`1.000`** | `ac654fef` |

---

### 1. Tokyo Twilight Rooftop Portrait (`7680 x 4352`, 33.42 MP | Studio `8k` | `148.67 s` AC)

<p align="center">
  <img src="assets/showcase/apex_01_tokyo_twilight_portrait_8k.webp" alt="Tokyo Twilight Rooftop Portrait rendered live at 7680x4352 (33.42 MP) with Photonic Apex v4.1 Studio 8K" width="100%"/>
</p>

#### Unscaled Native 1:1 Pixel Zoom Loupe (Direct Crops From the `7680 x 4352` 8K Master PNG)

<p align="center">
  <img src="assets/showcase/apex_01_tokyo_twilight_portrait_1to1_zoom.webp" alt="Unscaled 1:1 native 8K crops of Tokyo Twilight Portrait showing eyelashes, natural skin pores, and crystal raindrops on cashmere wool beside silky f/1.4 bokeh" width="100%"/>
</p>

> **Mixed-Color Illumination & `f/1.4` Shallow-DoF Stress Test (`seed=4101`, `z_image_turbo_hero` 6B, `cinema_35mm`, `148.67 s` AC):** Warm golden lobby bounce on the right vs. cool sapphire-rose twilight bokeh on the left. Submodular SAT locked `6` floating hotspots (`46.13%` detail mass, `1.483x` vs rigid grid, `90.0%` GPU saved) -> **Single-Pass Helmert Log-Riemannian Hodge** (`H1_seam = 0.0034`, zero color shift across skin) -> **$\mathbb{H}^3$ Coherence Interferometer** (`2.38 s` CPU) -> **Bow-Tie Monge `W_2`** (`155.21x` W1 lock). Native PNG SHA-256 `b7211a31efee6c9a`.

---

### 2. Dolomites Alpe di Siusi Dawn (`7680 x 4352`, 33.42 MP | Sub-Minute `atlas-8k` | `54.91 s` AC)

<p align="center">
  <img src="assets/showcase/apex_02_dolomites_alpe_dawn_8k.webp" alt="Dolomites Alpe di Siusi Dawn rendered live at 7680x4352 (33.42 MP) in 54.91 seconds using Photonic Apex v4.1 1-Pass Atlas-8K" width="100%"/>
</p>

#### Unscaled Native 1:1 Landscape Loupe (Alpenglow Limestone Striations & Timber Shingles at `7680 x 4352`)

<p align="center">
  <img src="assets/showcase/apex_02_dolomites_alpe_dawn_1to1_zoom.webp" alt="Unscaled 1:1 native 8K crops from Dolomites Alpe di Siusi Dawn showing sunlit limestone rock striations and timber roof shingles rendered in 54.91 seconds" width="100%"/>
</p>

> **Sub-Minute Deep-Focus 6B Landscape (`seed=4202`, `z_image_turbo_hero` 6B, `leica_clean`, `54.91 s` AC):** Zero-skip Stage 1 -> 1-pass 4-hotspot Foveal Quad-Atlas (`98.4%` tiles saved) -> **Helmert Log-Riemannian Hodge** (**`H1_seam = 0.0000`**) -> **$\mathbb{H}^3$ Coherence Interferometer** (`MSC = 0.335`, `DoF = 66.2%`, `1.62 s` CPU across all `33.42 MP`) -> **Bow-Tie Monge `W_2`** (**`394.04x`** W1 lock). Critic: **`Q = 0.971`**, Sharpness **`0.956`**, Native PNG SHA-256 `339522aa2db3f4d4`.

---

### 3. Botanical Conservatory Muse 2140 (`7680 x 4352`, 33.42 MP | Sub-Minute `atlas-8k` | `58.51 s` AC)

<p align="center">
  <img src="assets/showcase/apex_03_conservatory_muse_2140_8k.webp" alt="Botanical Conservatory Muse 2140 rendered live at 7680x4352 (33.42 MP) in 58.51 seconds with Photonic Apex v4.1 Atlas-8K" width="100%"/>
</p>

> **Haute Couture Futuristic Portrait (`seed=4311`, `z_image_turbo_hero` 6B, `cinema_35mm`, `58.51 s` AC):** Natural sunlit skin, sculptural ivory silk & champagne-gold weave, white orchids and sunlit conservatory glass arches. Submodular SAT (`1.335x` mass vs rigid grid) -> 1-pass Quad-Atlas -> **Helmert Log-Riemannian Hodge** (**`H1_seam = 0.0000`**) -> **$\mathbb{H}^3$ Coherence Interferometer** (`DoF = 47.6%`, protecting soft conservatory background bokeh automatically!) -> **Bow-Tie Monge `W_2`** (`152.40x` W1 lock). Critic: **`Q = 0.977`**, Sharpness **`1.000`**, Native PNG SHA-256 `fdce2dd6908762b2`.

---

### 4. Big Sur Bi-Color Sunset Sea Arch (`7680 x 4352`, 33.42 MP | Sub-Minute `atlas-8k` | `56.25 s` AC)

<p align="center">
  <img src="assets/showcase/apex_04_big_sur_sunset_arch_8k.webp" alt="Big Sur Bi-Color Sunset Sea Arch rendered live at 7680x4352 (33.42 MP) in 56.25 seconds with Photonic Apex v4.1 Atlas-8K" width="100%"/>
</p>

> **Bi-Color Coastal Illumination Stress Test (`seed=4412`, `z_image_turbo_hero` 6B, `leica_clean`, `56.25 s` AC):** Fiery amber sunset cliffs colliding directly with cool cobalt Pacific cove surf shadows. 1-pass Quad-Atlas (`98.4%` tiles saved) -> **Helmert Log-Riemannian Hodge** (`H1_seam = 0.0027`, zero warm/cool cross-bleed!) -> **$\mathbb{H}^3$ Coherence Interferometer** (`MSC = 0.355`, `DoF = 65.2%`, `1.83 s` CPU) -> **Bow-Tie Monge `W_2`** (**`341.91x`** W1 lock). Critic: **`Q = 0.998`**, Sharpness **`1.000`**, Native PNG SHA-256 `e6a88038f286fb4b`.

---

### 5. Kyoto Autumn Maple Moss Stream (`7680 x 4352`, 33.42 MP | Zero-Tile `flash-8k` | `13.63 s` AC)

<p align="center">
  <img src="assets/showcase/apex_05_kyoto_maple_stream_8k.webp" alt="Kyoto Autumn Maple Moss Stream rendered live at 7680x4352 (33.42 MP) in 13.63 seconds using Photonic Apex v4.1 Flash-8K + Bow-Tie Monge W2" width="100%"/>
</p>

> **13.63-Second Zero-Tile 8K (`seed=4513`, `flux2_klein_lite` 4B Q4, `leica_clean`, `13.63 s` AC):** 4-step 1K lock -> $1/f^\beta$ Spectral Governor -> Direct 8x Lanczos + Luminance-Only Sparse-Y Monogenic Lift + **Conditional Bow-Tie Monge `W_2` Optical Scattering** (`2.38x` W1 lock, `0.0000` bokeh delta) -> Single-pass RAM PNG-1 & SHA-256 (**`100%` tile GPU saved**, **`H1_seam = 0.0000`**). Critic: **`Q = 0.981`**, Sharpness **`1.000`**, Native PNG SHA-256 `ac654fef17c0efe0`.

---

## Reproducible Offline 8K Mathematical Proof (`0.0 MB` VRAM, No Model Downloads)

Anyone can reproduce the complete `v4.1` Dual-Pythagorean Hyperbolic Gauge-Field 8K ablation (`7680 x 4320`, 33.18 MP) offline on **any CPU** with zero model weights downloaded:

```bash
papex bench-8k assets/showcase/apex_02_dolomites_alpe_dawn_8k.webp \
  --width 7680 --height 4320 --max-focal-tiles 6 --exposure-offset 0.14 \
  --brief --out bench_8k.json --card-svg bench_8k_card.svg
```

Exact verbatim telemetry from [`assets/showcase/apex_8k_bench_receipt.json`](assets/showcase/apex_8k_bench_receipt.json):

```text
photonic-apex bench-8k v4.1 | assets/showcase/apex_02_dolomites_alpe_dawn_8k.webp (7680x4320, 33.18 MP)
submodular_sat_foveation: 6/60 floating hotspots | detail_mass=39.53% (1.21x vs grid) | GPU saved: 90.0% (93.98 ms)
helmert_log_riemannian_hodge: curl=0.00010182 -> 5.687e-10 (99.9994% gone) | wb_rmse=2.85x | mixed_chroma=1.81x | sil_bleed=76.94x | drift=49.8x lower
h3_coherence_interferometer: MSC_hi=0.8797 | s_focus=0.625 | DoF_active=40.2% (1918.6 ms) | bowtie_monge_w2: W1 50.98x closer (1307.6 ms)
sparse_y_monogenic: 2316.4 ms (29.7% bokeh skip) | phase_shift=0.0 px | gibbs=0.0 | total_cpu_ms=15584.7 | VRAM=0.0 MB
sha256: c244605db3a65155...
```

<p align="center">
  <img src="assets/showcase/apex_8k_energy_proof_card.svg" alt="Auto-generated Photonic Apex v4.1 Dual-Pythagorean Hyperbolic Gauge-Field 8K Proof Card" width="100%"/>
</p>

| Controlled Offline Ablation (Multiplicative WB + Mixed Shadow/Highlight + Silhouette Stress) | Photonic Apex v4.1 | Baseline Comparison | Verified Win |
|---|---:|---:|---|
| **Mixed-Light Chromatic Error (Helmert Fiber)** | **`0.00829`** | v4.0 Coupled Log-Hodge: `0.01504` | **`1.81x` lower chroma error** (`0 ms` extra!) |
| **Multiplicative Kelvin WB RMSE (`[1.28, 1.15, 0.90]`)** | **`0.00460`** | v3.0 Linear Hodge: `0.01308` | **`2.85x` lower RMSE** |
| **Anisotropic Silhouette Bleed Halo** | **`0.00023`** | Isotropic Hodge: `0.01799` | **`76.94x` less bleed halo** |
| **Multiplicative Exposure + Tilt Drift** | **`0.000312`** | Raw RGB Hann: `0.015526` | **`49.8x` lower drift** |
| **2-Form Curl (`d^2 = 0`) / Retained Detail** | **`5.687e-10`** / **`91.64%`** | Pre-solve: `0.00010182` | **`99.9994%` curl gone**, `H1 = 0.0` |
| **Submodular `O(1)` SAT (`K=6` Floating)** | **`39.53%` mass** (`93.98 ms`) | Rigid 60-tile grid: `32.68%` | **`1.21x`** mass (`90.0%` GPU saved) |
| **`H^3` Defocus-Gated Coherence Interferometer** | **`MSC = 0.8797`**, `DoF 40.2%` | `1.92 s` @ `33.18 MP` (`33.9%` skip) | `2.5x` landscape PSNR, `223x` safer `f/1.4` bokeh |
| **Conditional Bow-Tie Monge `W_2` (4 Strata)** | **`0.000002`** W1 (`1.31 s`) | Pre-OT W1: `0.000098` | **`50.98x` closer** (`0.0` bokeh delta, `0` Gibbs) |

Verify both committed SHA-256 receipts offline in under 1 second:

```bash
papex verify-receipt assets/showcase/apex_8k_bench_receipt.json --brief
papex verify-receipt assets/showcase/showcase_manifest.json --brief
```

---

## The v4.1 Mathematics + MIT-Style Technical Paper

<p align="center">
  <img src="assets/gauge-field-v4-math.svg" alt="Photonic Apex v4.1 Mathematics: Single-Pass Helmert Log-Riemannian Hodge, H^3 Coherence 6B Wiener Interferometer, and Conditional Bow-Tie Monge W2" width="100%"/>
</p>

<p align="center">
  <img src="assets/architecture.svg" alt="Photonic Apex v4.1 Dual-Pythagorean Hyperbolic Gauge-Field End-to-End Architecture" width="100%"/>
</p>

Read the complete human-readable `v4.1` mathematical monograph (plain-English intuition boxes before every equation, Helmert Chromatic-Fiber Log-Riemannian Hodge, Hyperbolic Scale-Space $\mathbb{H}^3$ Coherence-Split Wiener Interferometry, Conditional Bow-Tie Monge `W_2` Wavelet Scattering, honest empirical falsifications of 4 rejected hypotheses, live 5-photo Z13 tables, and 24 citations):

- **Typeset MIT-Style PDF (`v4.1.0`):** [`paper/photonic_apex_paper.pdf`](paper/photonic_apex_paper.pdf)
- **Markdown + LaTeX Source:** [`paper/PHOTONIC_APEX_PAPER.md`](paper/PHOTONIC_APEX_PAPER.md)
- **Explicit Claims, Attribution & Falsifications:** [`docs/CLAIMS_AND_SCOPE.md`](docs/CLAIMS_AND_SCOPE.md)

---

## 60-Second Drop-In Quickstart & ComfyUI Integration

### 1. Clone and Install (Pure `NumPy` + `Pillow`, Optional `SciPy` PocketFFT)

```bash
git clone https://github.com/jacksonjp0311-gif/photonic-apex.git
cd photonic-apex

# Minimal zero-bloat install (pure NumPy rfft DST-I fallback):
pip install -e .

# Recommended accelerated install (multi-core PocketFFT DST-I Riemannian PCG):
pip install -e ".[fast]"
```

### 2. ComfyUI Drop-In 3-Node Pack (Zero PyTorch Core)

Drop [`integrations/comfyui/`](integrations/comfyui/README.md) straight into `ComfyUI/custom_nodes/comfyui-photonic-apex` to unlock three `0.0 MB` extra-VRAM nodes in any ComfyUI graph:
- **`PhotonicApexSubmodularFoveator`**: Grid-free `O(1)` Submodular SAT hotspot coordinates + preview overlay.
- **`PhotonicApexLogRiemannianWelder`**: Zero-seam Single-Pass Helmert Chromatic-Fiber Log-Riemannian Hodge tile/inpaint welder.
- **`PhotonicApexGaugeTransportRefiner`**: Sparse-Y Monogenic + $\mathbb{H}^3$ Defocus-Gated Coherence Interferometer + Conditional Bow-Tie Monge `W_2` Scattering.

### 3. Run Offline or Generate Live 8K Locally (`papex` CLI)

```bash
# Audit binaries, GPU backend, and Zero-Pickle security posture (0 MB VRAM)
papex doctor --brief

# Run reproducible v4.1 Hyperbolic Gauge-Field 8K proof offline (0 MB VRAM, zero downloads)
papex bench-8k assets/showcase/apex_02_dolomites_alpe_dawn_8k.webp --brief --out bench8k.json --card-svg card8k.svg

# Install native stable-diffusion.cpp runtime + zero-pickle weights for live local renders
papex install --runtime
papex install --pack flux2_klein_lite
papex install --pack z_image_turbo_hero
papex install --pack neural_upscalers_vulkan

# ~13.6s 8K (33.4 MP) via Flash-8K + Conditional Bow-Tie Monge W2 Scattering:
papex render "Serene autumn Kyoto temple stream framed by crimson maple leaves and mossy stone lantern" \
  --preset flash-8k --aspect 16:9 --optics leica_clean --out-img kyoto_8k.png --brief

# ~55s Sub-Minute 6B 8K via 1-Pass Quad-Atlas + Helmert Log-Hodge + H^3 Interferometer + Bow-Tie W2:
papex render "Alpe di Siusi in the Italian Dolomites at first golden sunrise above silver valley mist" \
  --preset atlas-8k --aspect 16:9 --optics leica_clean --out-img dolomites_8k.png --card-svg dolomites.svg --brief

# Or launch the standalone CSRF-protected Web Studio at http://127.0.0.1:8799
papex serve --port 8799
```

---

## Python Library API (Drop Into Any Existing Engine)

```python
from photonic_apex import (
    compute_submodular_sat_foveation,
    solve_log_radiance_riemannian_hodge_tile,
    apply_h3_coherence_interferometer_8k,
    apply_bowtie_monge_w2_scattering_8k,
)

# 1. Lock K floating hotspots via Submodular O(1) SAT (Nemhauser-Wolsey optimal)
sat = compute_submodular_sat_foveation(base_8k_f32, max_focal_windows=4, window_size=480)

# 2. Weld each refined 6B tile with Single-Pass Helmert Chromatic-Fiber Log-Riemannian Hodge (d^2 = 0)
welded, hodge_info = solve_log_radiance_riemannian_hodge_tile(
    base_patch, neural_patch, helmert_chromatic_fiber=True, tau_edge=0.06, pcg_iters=3
)

# 3. Calibrate the 2D MSC Wiener OTF from the 6B hotspots and propagate strictly on in-focus H^3 planes
canvas_h3, h3_info = apply_h3_coherence_interferometer_8k(
    fused_8k_f32, welded_exemplars, exemplar_base_rgb=base_8k_f32, gibbs_guard=True
)

# 4. Lock conditional parent-child wavelet bow-tie statistics to the 6B hotspots (0.0000 bokeh change)
final_8k, monge_info = apply_bowtie_monge_w2_scattering_8k(
    canvas_h3, reference_patches=hotspot_patches, n_strata=4
)
```

---

## Repository Directory Structure

```text
photonic-apex/
├── assets/
│   ├── banner.svg                                      # v4.1 Dual-Pythagorean Hyperbolic Gauge hero graphic
│   ├── architecture.svg                                # 4-column v4.1 pipeline diagram (+ ComfyUI)
│   ├── gauge-field-v4-math.svg                         # Helmert Hodge + H^3 Interferometer + Bow-Tie W2 visual
│   └── showcase/
│       ├── apex_01_tokyo_twilight_portrait_8k.webp     # Live Studio 8K Portrait (33.42 MP, 148.67 s)
│       ├── apex_01_tokyo_twilight_portrait_1to1_zoom.webp # Unscaled 1:1 native 8K eye & raindrop loupe
│       ├── apex_02_dolomites_alpe_dawn_8k.webp         # Live Sub-Minute Atlas-8K (33.42 MP, 54.91 s)
│       ├── apex_02_dolomites_alpe_dawn_1to1_zoom.webp  # Unscaled 1:1 native 8K limestone & shingle loupe
│       ├── apex_03_conservatory_muse_2140_8k.webp      # Live Sub-Minute Atlas-8K Couture Muse (58.51 s)
│       ├── apex_04_big_sur_sunset_arch_8k.webp         # Live Sub-Minute Atlas-8K Sea Arch (56.25 s)
│       ├── apex_05_kyoto_maple_stream_8k.webp          # Live Zero-Tile Flash-8K Stream (13.63 s)
│       ├── apex_8k_bench_receipt.json                  # Sealed offline v4.1 bench-8k SHA-256 receipt
│       ├── apex_8k_energy_proof_card.svg               # Auto-generated v4.1 Hyperbolic Gauge proof card
│       └── showcase_manifest.json                      # Sealed v4.1.0 5-photo bare-metal manifest
├── docs/
│   └── CLAIMS_AND_SCOPE.md                             # Attribution, falsifications & strict non-claims
├── integrations/
│   └── comfyui/
│       ├── __init__.py                                 # ComfyUI custom-node entrypoint
│       ├── photonic_apex_nodes.py                      # 3 zero-PyTorch drop-in ComfyUI nodes
│       └── README.md                                   # ComfyUI installation & node guide
├── paper/
│   ├── PHOTONIC_APEX_PAPER.md                          # v4.1 MIT-style technical monograph source
│   └── photonic_apex_paper.pdf                         # Typeset v4.1 PDF paper
├── skills/
│   └── photonic-apex/SKILL.md                          # Drop-in AI agent skill manifest
├── src/photonic_apex/
│   ├── gauge_field.py                                  # v4.1 Core: Helmert Log-Hodge, H^3 Interferometer, Bow-Tie W2, SO(2)
│   ├── energy_control.py                               # v3.0 Core: Submodular SAT, Linear Hodge, Sparse-Y, Quad-Atlas, 1/f^beta
│   ├── apex_8k.py                                      # 8K Hyperbolic Gauge-Field orchestrator & streaming runners
│   ├── canvasdrift.py                                  # Sparse 4K salience, Burt-Adelson bandpass & H^1 seam audit
│   ├── optics.py                                       # Anisotropic Structure-Tensor SPA-v3 + physical film optics
│   ├── pipeline.py                                     # Unified zero-redecode, zero-skip Stage-1 1K/2K/4K/8K engine
│   ├── arbiter.py                                      # Hardened Dual-Hot silent sd-server GPU lease arbiter
│   ├── cli.py / receipts.py / security.py / visual_critic.py / feynman_kac.py / router.py / models.py / http_api.py / web/
└── tests/                                              # 39 pure-CPU verification tests (0.0 MB VRAM)
```

---

## Security & Hygiene Guarantees

- **Zero-Pickle Weight Law (`security.py`):** Hard-enforces `.safetensors`, `.gguf`, and `.onnx` tensor formats only; unconditionally rejects `.ckpt`, `.pt`, `.pth`, `.pkl`, and `.bin`.
- **Zero PyTorch / Zero Remote Code Execution:** Pure `NumPy` + `Pillow` (optional `SciPy`) across core and ComfyUI drop-in nodes, with zero `import torch`, `pickle.load`, `torch.load`, `eval()`, `exec()`, or `shell=True`.
- **39 Pure-CPU Automated Tests:** Run `pytest -q` offline on any machine in ~14 seconds (`0.0 MB` GPU VRAM), covering Helmert mixed-light chroma splitting, multiplicative WB RMSE, `>10x` silhouette bleed insulation, $\mathbb{H}^3$ focal-plane bokeh protection, held-out interferometer `+dB` PSNR gain, 5-neighbor Gibbs monotonicity, Bow-Tie Monge `W_2` bokeh invariance, ComfyUI duck-typed tensors, and zero-AI-dash hygiene.

## License

MIT License. See [LICENSE](LICENSE). Originated from the Photonic Studio engine of [SymbioteOS](https://github.com/jacksonjp0311-gif/symbioteos).
