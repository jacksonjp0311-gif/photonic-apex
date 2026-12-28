<p align="center">
  <img src="assets/banner.svg" alt="Photonic Apex v4.0: Self-Transporting Gauge-Field 8K Engine" width="100%"/>
</p>

<p align="center">
  <a href="paper/photonic_apex_paper.pdf"><img src="https://img.shields.io/badge/Technical_Paper_v4.0-PDF_(MIT_Style)-00f5c4?style=for-the-badge&labelColor=060d1e" alt="Technical Paper PDF"/></a>
  <a href="#live-bare-metal-8k-showcase-unretouched-z13-renders"><img src="https://img.shields.io/badge/Flash_8K_+_Monge_W2-13.33s_(33.4_MP)-38bdf8?style=for-the-badge&labelColor=060d1e" alt="Live Flash 8K 13.33s"/></a>
  <a href="#live-bare-metal-8k-showcase-unretouched-z13-renders"><img src="https://img.shields.io/badge/1--Pass_6B_Transport-53.89s_(100%25_Canvas)-a78bfa?style=for-the-badge&labelColor=060d1e" alt="Self-Transporting Atlas 8K 53.89s"/></a>
  <a href="integrations/comfyui/README.md"><img src="https://img.shields.io/badge/ComfyUI_Nodes-3_Drop--In_Nodes-22d3ee?style=for-the-badge&labelColor=060d1e" alt="ComfyUI Nodes"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_PyTorch-0.0_MB_Python_VRAM-818cf8?style=for-the-badge&labelColor=060d1e" alt="Zero PyTorch"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_Pickle-.safetensors_%7C_.gguf_Only-fbbf24?style=for-the-badge&labelColor=060d1e" alt="Zero Pickle"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge&labelColor=060d1e" alt="MIT License"/></a>
</p>

**Photonic Apex v4.0** is a standalone, zero-PyTorch, zero-pickle **Self-Transporting Gauge-Field 8K / 4K / 2K / 1K neural imaging engine** (with a drop-in **3-node ComfyUI pack**) that anyone can clone and run locally on Vulkan, CUDA, Metal, or CPU in under 60 seconds.

In `v3.0`, 4 to 6 floating hotspots got real 6B neural texture while the untouched 90% of the 33.4 MP canvas relied on analytic sharpening. **`v4.0` closes that last gap completely in pure Python (`NumPy` + `Pillow`, optional `SciPy` PocketFFT, 0.0 MB Python GPU VRAM)** in front of native C++ [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp):

- **Log-Radiance Anisotropic Riemannian Hodge-Helmholtz Projection:** Maps RGB radiance into a cinema LogC pedestal (`L = log(I + 0.045)`) with a smoothed highlight envelope (`d(M * dL) = dM ^ dL -> 0`) and edge-stopping Riemannian face conductance `G(dY)`. Multiplicative Kelvin white-balance shifts cancel algebraically (**`3.05x-3.94x` lower RMSE** than linear Hodge), cross-silhouette bleed halos drop **`76.98x`** (`102.5x` lower drift than Raw Hann), **`99.9993%-99.9996%`** of 2-form curl is annihilated (`d^2 = 0`), and **`75%-94%`** of integrable 6B detail energy is preserved.
- **Fast SVD-10 `SO(2)` Non-Local Cellular-Sheaf 6B Residual Transport:** Runs the 6B GPU on **just 4 Submodular SAT exemplars packed into ONE single `1024x1024` pass** (`atlas-8k`, `53.89 s`), extracts their exact high-pass log-contrast 6B neural residuals across 4 `SO(2)` rotations, and parallel-transports real 6B texture onto every matching patch of rock, skin, hair, fabric, and water across all remaining active blocks of the 33.42 MP canvas (`1,036-1,241` blocks transported in ~3.3-3.7 s CPU, `0.0000` bokeh change).
- **`O(N)` Scene-Locked 1D Monge `W_2` Optimal-Transport Wavelet Scattering:** Solves exact monotonic 1024-bin quantile coupling `T*(w) = F_6B^{-1}(F_src(w))` in **`0.72-1.03 s`** across 33.42 MP, pulling micro-texture distributions **`27.6x-154.8x`** closer to real 6B camera optics (`2.38x` optical prior in `13.33 s` `flash-8k`) with **`0.0 px`** phase shift, **`0.0`** Gibbs overshoot, and **`0.0000`** smooth bokeh noise.

---

## Live Bare-Metal 8K Showcase (Unretouched Z13 Renders)

Every picture below was rendered live end-to-end at native **`7680 x 4352` (`33.42 MP`)** on an **ASUS ROG Flow Z13** (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat`, AC power, Python GPU VRAM = `0.0 MB`), audited visually at full frame and native 1:1 pixel zoom (both hotspot AND untouched non-hotspot regions), and cryptographically sealed in [`assets/showcase/showcase_manifest.json`](assets/showcase/showcase_manifest.json) (SHA-256 `8b86d1828bc5dc79`).

### Live Bare-Metal v4.0 8K Speed & Gauge-Field Ladder (`7680 x 4352`, 33.42 MP)

| Showcase Master | v4.0 Preset | Wall Time (AC) | GPU Passes (Saved) | `SO(2)` Transport | Monge `W_2` Lock | Hodge Curl / Retained | Seam `H1` | Quality `Q` / Focal | Native SHA |
|---|---|---:|---|---|---|---|---:|---:|---|
| **1. Cybernetic Sky-Lounge Muse** | `--preset 8k` (Studio 6B) | **`162.42 s`** | 6 spots (`90.0%` saved) | **`1,036` blks** (`cos 0.837`) | **`131.23x`** W1 (`0.73 s`) | **`99.9994%`** / **`84.78%`** | **`0.0001`** | `0.894` / **`0.922`** | `0d82ec36` |
| **2. Patagonia Fitz Roy Dawn** | `--preset atlas-8k` (1-Pass 6B) | **`53.89 s`** | **1 pass / 4 spots (`98.4%`)** | **`1,241` blks** (`cos 0.859`) | **`154.84x`** W1 (`1.03 s`) | **`99.9996%`** / **`75.12%`** | **`0.0048`** | **`0.914`** / **`0.930`** | `819551d9` |
| **3. Icelandic Volcanic Waterfall Cove** | `--preset flash-8k` (4B Q4) | **`13.33 s`** | **0 tiles (`100.0%` saved)** | Prior mode (`18.6%` skip) | **`2.38x`** W1 (`0.72 s`) | Exact `0.0` (zero-tile) | **`0.0000`** | **`0.977`** / **`1.000`** | `bb80ae75` |

---

### 1. Cybernetic Sky-Lounge Muse (`7680 x 4352`, 33.42 MP | Studio `8k` | `162.42 s` AC)

<p align="center">
  <img src="assets/showcase/apex_01_cybernetic_muse_8k.webp" alt="Cybernetic Sky-Lounge Muse rendered live at 7680x4352 (33.42 MP) with Photonic Apex v4.0 Studio 8K" width="100%"/>
</p>

#### Unscaled Native 1:1 Pixel Zoom Loupe (Direct Crops From the 61.3 MB `7680 x 4352` 8K PNG)

<p align="center">
  <img src="assets/showcase/apex_01_cybernetic_muse_zoom_loupe.webp" alt="Unscaled 1:1 native pixel crops from the 7680x4352 Cybernetic Sky-Lounge Muse v4.0 8K PNG showing eyelashes and skin pores, Log-Riemannian light wrap on the titanium earpiece, and untouched twilight bokeh" width="100%"/>
</p>

> **Verified v4.0 Telemetry (`seed=9445`, `z_image_turbo_hero` 6B + Realism LoRA, `cinema_35mm`, `162.42 s` warm AC):** Stage 1 1K lock (`24.67 s`) -> Vulkan `RealESRGAN_x4plus` 4x + Sparse 4K (`4/15`, `73.3%` saved) -> Sparse-Y Monogenic Lift (`2.41 s` CPU, **`41.6%`** bokeh skipped) -> Submodular SAT `6` floating hotspots (`56.06%` detail mass, `1.185x` vs rigid 60-tile grid, **`90.0%`** GPU saved) -> **Log-Radiance Anisotropic Riemannian Hodge** (**`99.9994%`** curl annihilated to `2.134e-09`, **`84.78%`** integrable 6B energy retained, `low_freq_drift = 0.000966`, **`H1_seam = 0.0001`**) -> **`SO(2)` Sheaf 6B Transport** (`1,036` active blocks, `42.13%` matched at `cos = 0.8372`, `42.2%` bokeh skipped) -> **Scene-Locked 1D Monge `W_2` Scattering** (**`131.23x`** W1 reduction in `727.4 ms`, kurtosis `2.90 -> 3.34`). Native 61.3 MB PNG SHA-256 `0d82ec3646e1523e`.

---

### 2. Patagonia Fitz Roy Dawn (`7680 x 4352`, 33.42 MP | 1-Pass `atlas-8k` + `SO(2)` Transport | `53.89 s` AC)

<p align="center">
  <img src="assets/showcase/apex_02_patagonia_dawn_8k.webp" alt="Patagonia Fitz Roy Dawn rendered live at 7680x4352 (33.42 MP) in 53.89 seconds using Photonic Apex v4.0 Single-Pass Quad-Atlas and SO(2) Sheaf Transport" width="100%"/>
</p>

#### Unscaled Native 1:1 `SO(2)` Self-Transport Loupe (Proving Real 6B Detail on Untouched Non-Hotspot Granite!)

<p align="center">
  <img src="assets/showcase/apex_02_patagonia_so2_zoom_loupe.webp" alt="Unscaled 1:1 native crops from the 7680x4352 Patagonia Fitz Roy Dawn v4.0 PNG showing alpenglow spires, SO(2)-transported 6B granite micro-texture on an untouched non-hotspot boulder, and untouched smooth valley mist" width="100%"/>
</p>

> **Verified v4.0 Telemetry (`seed=6722`, `z_image_turbo_hero` 6B + Realism LoRA, `cinema_35mm`, `53.89 s` warm AC):** Stage 1 `960x544` lock (`10.96 s`) -> Vulkan 4x Neural SR -> Sparse-Y Monogenic Lift (`2.39 s` CPU, **`38.1%`** mist/sky skipped) -> Submodular SAT top 4 native 1:1 `480x480` exemplars packed into **ONE single `1024x1024` GPU pass** (`98.4%` tiles saved) -> **Log-Radiance Riemannian Hodge** (`99.9996%` curl gone to `3.178e-09`, **`75.12%`** integrable detail retained, `low_freq_drift = 0.000416`, **`H1_seam = 0.0048`**) -> **`SO(2)` Sheaf 6B Transport** (`1,241 / 2,040` blocks, **`66.48%`** matched at `cos = 0.8588`, propagating 6B granite texture onto the untouched 90% in `3.68 s` CPU) -> **1D Monge `W_2` Scattering** (**`154.84x`** W1 reduction in `1.03 s`). Critic: **`Q = 0.914`**, Focal **`0.930`**, Native 62.4 MB PNG SHA-256 `819551d9384b2d2a`.

---

### 3. Icelandic Volcanic Waterfall Cove (`7680 x 4352`, 33.42 MP | `flash-8k` + 1D Monge `W_2` | `13.33 s` AC)

<p align="center">
  <img src="assets/showcase/apex_03_iceland_waterfall_8k.webp" alt="Icelandic Volcanic Waterfall Cove rendered live at 7680x4352 (33.42 MP) in 13.33 seconds using Photonic Apex v4.0 Flash-8K + 1D Monge W2" width="100%"/>
</p>

> **Verified v4.0 Telemetry (`seed=7351`, `flux2_klein_lite` 4B Q4, `cinema_35mm`, `13.33 s` warm AC):** Stage 1 `960x544` 4-step lock (`7.57 s`) -> In-memory optics + $1/f^\beta$ Governor ($\beta = 2.0842$) -> Direct 8x Lanczos + Sparse-Y Monogenic Lift (`3.18 s`, `18.6%` haze skipped) -> **`O(N)` 1D Monge `W_2` Optical Scattering** (`720.2 ms`, **`2.38x`** W1 reduction toward natural leptokurtic optics, kurtosis `1.93 -> 2.09`, `0.0000` bokeh delta) -> Single-pass RAM PNG-1 & SHA-256 (**`5.70 s` total post-GPU**, **`0.0000` seam energy**, **`100%` tile GPU saved**). Critic: **`Q = 0.977`**, Sharpness **`0.954`**, Focal **`1.000`**, Native 41.9 MB PNG SHA-256 `bb80ae75dfb66f09`.

---

## Reproducible Offline 8K Mathematical Proof (`0.0 MB` VRAM, No Model Downloads)

Anyone can reproduce the full `v4.0` Self-Transporting Gauge-Field 8K ablation (`7680 x 4320`, 33.18 MP) offline on **any CPU** with zero model weights downloaded:

```bash
papex bench-8k assets/showcase/apex_01_cybernetic_muse_8k.webp \
  --width 7680 --height 4320 --max-focal-tiles 6 --exposure-offset 0.14 \
  --brief --out bench_8k.json --card-svg bench_8k_card.svg
```

Exact verbatim telemetry from [`assets/showcase/apex_8k_bench_receipt.json`](assets/showcase/apex_8k_bench_receipt.json):

```text
photonic-apex bench-8k v4.0 | assets/showcase/apex_01_cybernetic_muse_8k.webp (7680x4320, 33.18 MP)
submodular_sat_foveation: 6/60 floating hotspots | detail_mass=71.03% (1.176x vs grid) | GPU saved: 90.0% (197.47 ms)
log_riemannian_hodge: curl=8.196e-05 -> 5.601e-10 (99.9993% gone) | wb_rmse=3.05x better | sil_bleed=76.98x less | drift=0.000235 vs raw=0.02408 (102.5x lower)
so2_sheaf_transport: 954/2040 blocks (73.65% matched, cos=0.9344, 4362.6 ms) | monge_w2: W1 27.56x closer (1401.9 ms)
sparse_y_monogenic: 3405.8 ms (43.3% bokeh skip) | phase_shift=0.0 px | gibbs=0.0 | total_cpu_ms=25579.8 | VRAM=0.0 MB
sha256: 466f4792d657d18a...
```

<p align="center">
  <img src="assets/showcase/apex_8k_energy_proof_card.svg" alt="Auto-generated Photonic Apex v4.0 Self-Transporting Gauge-Field 8K Proof Card" width="100%"/>
</p>

| Controlled Offline Ablation (Multiplicative WB `[1.28R, 1.15G, 0.90B]` + Tilt + Silhouette Stress) | Photonic Apex v4.0 | Baseline Comparison | Verified Win |
|---|---:|---:|---|
| **Log-Radiance Riemannian WB RMSE** | **`0.00310`** | v3.0 Linear Hodge: `0.00943` | **`3.05x` lower RMSE** (`3.94x` unclipped) |
| **Anisotropic Silhouette Bleed Halo** | **`0.00023`** | Isotropic Hodge: `0.01799` | **`76.98x` less bleed halo** |
| **Multiplicative Exposure + Tilt Drift** | **`0.000235`** | Raw RGB Hann: `0.024080` | **`102.5x` lower drift** |
| **2-Form Curl (`d^2 = 0`) / Retained Detail** | **`5.601e-10`** / **`93.81%`** | Pre-solve: `8.196e-05` | **`99.9993%` curl gone**, `H1 = 0.0` |
| **Submodular `O(1)` SAT (`K=6` Floating)** | **`71.03%` mass** | Rigid 60-tile grid: `60.38%` | **`1.176x`** mass (`90.0%` GPU saved) |
| **`SO(2)` Sheaf 6B Transport (Untouched ~90%)** | **`954` blocks** (`73.65%`) | `cos = 0.9344`, `45.6%` skip | Positive `+dB` held-out PSNR |
| **`O(N)` 1D Monge `W_2` Wavelet Scattering** | **`0.000010`** W1 (`1.40 s`) | Pre-OT W1: `0.000264` | **`27.56x` closer** (`0.0` bokeh delta) |

Verify both committed SHA-256 receipts offline in under 1 second:

```bash
papex verify-receipt assets/showcase/apex_8k_bench_receipt.json --brief
papex verify-receipt assets/showcase/showcase_manifest.json --brief
```

---

## The v4.0 Mathematics + MIT-Style Technical Paper

<p align="center">
  <img src="assets/gauge-field-v4-math.svg" alt="Photonic Apex v4.0 Mathematics: Log-Radiance Riemannian Hodge, SO(2) Sheaf 6B Transport, and O(N) 1D Monge W2 Scattering" width="100%"/>
</p>

<p align="center">
  <img src="assets/architecture.svg" alt="Photonic Apex v4.0 Self-Transporting Gauge-Field End-to-End Architecture" width="100%"/>
</p>

Read the complete human-readable `v4.0` mathematical monograph (plain-English intuition boxes before every equation, LogC-pedestal Riemannian Hodge + Leibniz `dM ^ dL` curl analysis, `SO(2)` Sheaf parallel transport, `O(N)` 1D Monge `W_2` quantile LUT, honest empirical falsifications of Lloyd `W_2` and sky-biased light vectors, bare-metal Z13 tables, and 21 citations):

- **Typeset MIT-Style PDF (`v4.0.0`):** [`paper/photonic_apex_paper.pdf`](paper/photonic_apex_paper.pdf)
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
- **`PhotonicApexLogRiemannianWelder`**: Zero-seam Log-Radiance Anisotropic Riemannian Hodge tile/inpaint welder.
- **`PhotonicApexGaugeTransportRefiner`**: Sparse-Y Monogenic + `SO(2)` Sheaf 6B Residual Transport + `O(N)` 1D Monge `W_2` Scattering.

### 3. Run Offline or Generate Live 8K Locally (`papex` CLI)

```bash
# Audit binaries, GPU backend, and Zero-Pickle security posture (0 MB VRAM)
papex doctor --brief

# Run reproducible v4.0 Gauge-Field 8K proof offline (0 MB VRAM, zero downloads)
papex bench-8k assets/showcase/apex_01_cybernetic_muse_8k.webp --brief --out bench8k.json --card-svg card8k.svg

# Install native stable-diffusion.cpp runtime + zero-pickle weights for live local renders
papex install --runtime
papex install --pack flux2_klein_lite
papex install --pack z_image_turbo_hero
papex install --pack neural_upscalers_vulkan

# ~13s 8K (33.4 MP) via Flash-8K + 1D Monge W2 Optical Scattering:
papex render "Volcanic sea cliffs and emerald waterfall in Iceland at golden sunset" \
  --preset flash-8k --aspect 16:9 --optics cinema_35mm --out-img iceland_8k.png --brief

# ~54s Canvas-Wide 6B 8K via 1-Pass Quad-Atlas + Log-Riemannian Hodge + SO(2) Sheaf Transport:
papex render "Patagonia Fitz Roy granite spires at golden sunrise with valley mist" \
  --preset atlas-8k --aspect 16:9 --optics cinema_35mm --out-img patagonia_8k.png --card-svg patagonia.svg --brief

# Or launch the standalone CSRF-protected Web Studio at http://127.0.0.1:8799
papex serve --port 8799
```

---

## Python Library API (Drop Into Any Existing Engine)

```python
from photonic_apex import (
    compute_submodular_sat_foveation,
    solve_log_radiance_riemannian_hodge_tile,
    transport_so2_neural_residuals_8k,
    apply_monge_w2_wavelet_scattering_8k,
)

# 1. Lock K floating hotspots via Submodular O(1) SAT (Nemhauser-Wolsey optimal)
sat = compute_submodular_sat_foveation(base_8k_f32, max_focal_windows=4, window_size=480)

# 2. Weld each refined 6B tile with Log-Radiance Anisotropic Riemannian Hodge (d^2 = 0, WB & silhouette locked)
welded_tile, hodge_info = solve_log_radiance_riemannian_hodge_tile(base_patch, neural_patch, tau_edge=0.06, pcg_iters=3)

# 3. Parallel-transport real 6B log-residuals across all matching active regions of the untouched ~90%
canvas_so2, so2_info = transport_so2_neural_residuals_8k(fused_8k_f32, welded_exemplars, exemplar_base_rgb=base_8k_f32)

# 4. Lock canvas-wide upper-octave wavelet distribution to the live 6B hotspots (0.0000 bokeh change)
final_8k, monge_info = apply_monge_w2_wavelet_scattering_8k(canvas_so2, reference_patches=hotspot_patches)
```

---

## Repository Directory Structure

```text
photonic-apex/
├── assets/
│   ├── banner.svg                                  # v4.0 Self-Transporting Gauge-Field hero graphic
│   ├── architecture.svg                            # 4-column v4.0 pipeline diagram (+ ComfyUI)
│   ├── gauge-field-v4-math.svg                     # Log-Riemannian Hodge + SO(2) Sheaf + Monge W2 visual
│   └── showcase/
│       ├── apex_01_cybernetic_muse_8k.webp         # Live Studio 8K Hero (33.42 MP, 162.42 s)
│       ├── apex_01_cybernetic_muse_zoom_loupe.webp # Unscaled 1:1 native 8K portrait + earpiece loupe
│       ├── apex_02_patagonia_dawn_8k.webp          # Live 1-Pass 6B Quad-Atlas + SO(2) 8K (53.89 s)
│       ├── apex_02_patagonia_so2_zoom_loupe.webp   # Unscaled 1:1 non-hotspot SO(2) granite transport loupe
│       ├── apex_03_iceland_waterfall_8k.webp       # Live Flash-8K + 1D Monge W2 (13.33 s)
│       ├── apex_8k_bench_receipt.json              # Sealed offline v4.0 bench-8k SHA-256 receipt
│       ├── apex_8k_energy_proof_card.svg           # Auto-generated v4.0 Gauge-Field proof card
│       └── showcase_manifest.json                  # Sealed v4.0.0 bare-metal showcase manifest
├── docs/
│   └── CLAIMS_AND_SCOPE.md                         # Attribution, falsifications & strict non-claims
├── integrations/
│   └── comfyui/
│       ├── __init__.py                             # ComfyUI custom-node entrypoint
│       ├── photonic_apex_nodes.py                  # 3 zero-PyTorch drop-in ComfyUI nodes
│       └── README.md                               # ComfyUI installation & node guide
├── paper/
│   ├── PHOTONIC_APEX_PAPER.md                      # v4.0 MIT-style technical monograph source
│   └── photonic_apex_paper.pdf                     # Typeset v4.0 PDF paper
├── skills/
│   └── photonic-apex/SKILL.md                      # Drop-in AI agent skill manifest
├── src/photonic_apex/
│   ├── gauge_field.py                              # v4.0 Core: Log-Riemannian Hodge, SO(2) Sheaf, 1D Monge W2
│   ├── energy_control.py                           # v3.0 Core: Submodular SAT, Linear Hodge, Sparse-Y, Quad-Atlas, 1/f^beta
│   ├── apex_8k.py                                  # 8K Gauge-Field orchestrator & streaming runners
│   ├── canvasdrift.py                              # Sparse 4K salience, Burt-Adelson bandpass & H^1 seam audit
│   ├── optics.py                                   # Anisotropic Structure-Tensor SPA-v3 + physical film optics
│   ├── pipeline.py                                 # Unified zero-redecode 1K/2K/4K/8K/Edit/Video engine
│   ├── arbiter.py                                  # Hardened Dual-Hot silent sd-server GPU lease arbiter
│   ├── cli.py / receipts.py / security.py / visual_critic.py / feynman_kac.py / router.py / models.py / http_api.py / web/
└── tests/                                          # 34 pure-CPU verification tests (0.0 MB VRAM)
```

---

## Security & Hygiene Guarantees

- **Zero-Pickle Weight Law (`security.py`):** Hard-enforces `.safetensors`, `.gguf`, and `.onnx` tensor formats only; unconditionally rejects `.ckpt`, `.pt`, `.pth`, `.pkl`, and `.bin`.
- **Zero PyTorch / Zero Remote Code Execution:** Pure `NumPy` + `Pillow` (optional `SciPy`) across core and ComfyUI drop-in nodes, with zero `import torch`, `pickle.load`, `torch.load`, `eval()`, `exec()`, or `shell=True`.
- **34 Pure-CPU Automated Tests:** Run `pytest -q` offline on any machine in ~12 seconds (`0.0 MB` GPU VRAM), covering multiplicative white-balance RMSE reduction, `>10x` silhouette bleed insulation, held-out `SO(2)` PSNR gain, `O(N)` 1D Monge `W_2` bokeh invariance, ComfyUI duck-typed tensors, and zero-AI-dash hygiene.

## License

MIT License. See [LICENSE](LICENSE). Originated from the Photonic Studio engine of [SymbioteOS](https://github.com/jacksonjp0311-gif/symbioteos).
