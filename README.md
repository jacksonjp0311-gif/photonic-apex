<p align="center">
  <img src="assets/banner.svg" alt="Photonic Apex v3.0: Variational Visual Energy Control 8K Engine" width="100%"/>
</p>

<p align="center">
  <a href="paper/photonic_apex_paper.pdf"><img src="https://img.shields.io/badge/Technical_Paper_v3.0-PDF_(MIT_Style)-00f5c4?style=for-the-badge&labelColor=060d1e" alt="Technical Paper PDF"/></a>
  <a href="#live-bare-metal-8k-showcase-unretouched-z13-renders"><img src="https://img.shields.io/badge/Live_Flash_8K-11.35s_(33.4_MP)-38bdf8?style=for-the-badge&labelColor=060d1e" alt="Live Flash 8K 11.35s"/></a>
  <a href="#live-bare-metal-8k-showcase-unretouched-z13-renders"><img src="https://img.shields.io/badge/Quad_Atlas_8K-46.70s_(6B_Refined)-a78bfa?style=for-the-badge&labelColor=060d1e" alt="Quad Atlas 8K 46.70s"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_PyTorch-0.0_MB_Python_VRAM-818cf8?style=for-the-badge&labelColor=060d1e" alt="Zero PyTorch"/></a>
  <a href="docs/CLAIMS_AND_SCOPE.md"><img src="https://img.shields.io/badge/Zero_Pickle-.safetensors_%7C_.gguf_Only-fbbf24?style=for-the-badge&labelColor=060d1e" alt="Zero Pickle"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-94a3b8?style=for-the-badge&labelColor=060d1e" alt="MIT License"/></a>
</p>

**Photonic Apex v3.0** is a standalone, zero-PyTorch, zero-pickle **Variational Visual Energy Control 8K / 4K / 2K / 1K neural imaging engine** that anyone can clone and run locally on Vulkan, CUDA, Metal, or CPU in under 60 seconds.

Instead of brute-forcing 60 rigid tiles through a heavy diffusion model for 15 minutes and pasting pixel colors with visible seams, `v3.0` treats an **8K (`7680 x 4352`, 33.42 MP)** image as a **closed-loop visual energy field** running in pure Python (`NumPy` + `Pillow`, optional `SciPy` PocketFFT, **0.0 MB Python GPU VRAM**) in front of native C++ [`stable-diffusion.cpp`](https://github.com/leejet/stable-diffusion.cpp):

- **11.35-Second Live 8K (`flash-8k` AC):** Luminance-Only Block-Sparse Monogenic 8K Lift with a **Band-Gated Optical Light-Wrap Envelope** (prevents cutout halos on sharp material borders) + closed-loop $1/f^\beta$ spectral calibration + zero-redecode in-memory critic & SHA-256 streaming.
- **46.70-Second Neural-Refined 6B 8K (`atlas-8k` AC):** `4x` Vulkan Neural SR + top 4 native 1:1 **Submodular $O(1)$ SAT** floating hotspots packed into **ONE single `1024x1024` GPU refinement pass** (`98.4%` tiles saved) and sealed with **Exact DEC Hodge-Helmholtz Projection** (`99.9998%` 2-form seam curl annihilated).
- **Studio-Grade Floating-Hotspot 8K (`8k`, `149.25 s` AC):** Replaces rigid lattices (and empirically falsified Lloyd $W_2$ centroids) with grid-free **Submodular Integral-Image Foveation** (`1.16x-1.19x` more detail mass captured) and **Spatially Adaptive-$\lambda(x,y)$ Hodge-Helmholtz PCG** (**222.4x lower exposure + linear tilt drift** than Raw Hann, live `H1_seam = 0.0001`).

---

## Live Bare-Metal 8K Showcase (Unretouched Z13 Renders)

Every picture below was rendered live end-to-end at native **`7680 x 4352` (`33.42 MP`)** on an **ASUS ROG Flow Z13** (AMD Ryzen AI MAX+ 395, Radeon 8060S, Vulkan `KHR_coopmat`, AC power, Python GPU VRAM = `0.0 MB`), visually audited at both full frame and 1:1 native pixel resolution, and cryptographically sealed in [`assets/showcase/showcase_manifest.json`](assets/showcase/showcase_manifest.json) (SHA-256 `787da679ee2bd322`).

### Live Bare-Metal 8K Speed & Energy Ladder (`7680 x 4352`, 33.42 MP)

| Showcase Master | v3.0 Preset | Exact Z13 Wall Time (AC) | GPU Passes (Saved) | Bokeh Blocks Skipped | Hodge 2-Form Curl Gone | Seam `H1` | Quality `Q` / Focal | Native PNG SHA-256 |
|---|---|---:|---|---:|---:|---:|---:|---|
| **1. Cybernetic Sky-Lounge Muse** | `--preset 8k` (Studio 6B) | **`149.25 s`** | 6 hotspots (`90.0%` saved) | **`41.6%`** (`2.04 s` CPU) | **`99.9998%`** (`5.02e-10`) | **`0.0001`** | `0.893` / **`0.922`** | `8da0757827c7` |
| **2. Patagonia Fitz Roy Dawn** | `--preset atlas-8k` (6B Quad-Atlas) | **`46.70 s`** | **1 pass for 4 spots (`98.4%` tiles)** | **`38.1%`** (`2.06 s` CPU) | **`99.9998%`** (`7.44e-10`) | **`0.0044`** | **`0.916`** / **`0.935`** | `39912d055133` |
| **3. Icelandic Volcanic Waterfall Cove** | `--preset flash-8k` (4B Q4) | **`11.35 s`** | **0 tiles (`100.0%` tile GPU saved)** | **`18.4%`** (`2.64 s` CPU) | Exact `0.0` (zero-tile) | **`0.0000`** | **`0.980`** / **`1.000`** | `2bcaa0b76197` |

---

### 1. Cybernetic Sky-Lounge Muse (`7680 x 4352`, 33.42 MP | Studio `8k` | `149.25 s` AC)

<p align="center">
  <img src="assets/showcase/apex_01_cybernetic_muse_8k.webp" alt="Cybernetic Sky-Lounge Muse rendered live at 7680x4352 (33.42 MP) with Photonic Apex v3.0 Studio 8K" width="100%"/>
</p>

#### Unscaled Native 1:1 Pixel Zoom Loupe (Direct Crops From the 61.3 MB `7680 x 4352` 8K PNG)

<p align="center">
  <img src="assets/showcase/apex_01_cybernetic_muse_zoom_loupe.webp" alt="Unscaled 1:1 native pixel crops from the 7680x4352 Cybernetic Sky-Lounge Muse 8K PNG showing eye lashes and natural skin, liquid-titanium earpiece light wrap inside the ear, and untouched smooth twilight skyline bokeh" width="100%"/>
</p>

> **Verified v3.0 Telemetry (`seed=9445`, `z_image_turbo_hero` 6B + Realism LoRA, `cinema_35mm`, `149.25 s` warm AC):** Stage 1 1K lock (`22.50 s`) -> Stage 2 Vulkan `RealESRGAN_x4plus` 4x lift -> Sparse 4K (`4/15`, `73.3%` saved) -> Stage 3 **Luminance-Only Sparse-Y Monogenic 8K Lift** with Band-Gated Optical Light-Wrap (**`2.04 s` CPU**, skipping **`41.6%`** of smooth twilight bokeh blocks) -> **Submodular $O(1)$ SAT** locked `6` floating `1024x1024` hotspots directly onto her eyes, ear, hair rim light, and architectural satin collar (**`56.06%`** of total image energy mass, **`1.185x`** over rigid 60-tile grid, **`90.0%`** GPU saved) -> **Adaptive-$\lambda(x,y)$ DEC Hodge-Helmholtz Projection** annihilated **`99.9998%`** of 2-form seam curl (`5.016e-10`), retained **`97.01%`** integrable detail energy, locked `low_freq_drift = 0.000782`, and achieved **`H1_seam = 0.0001`** (`seamless_verified = True`). Focal Sharpness **`0.922`**, Native 61.3 MB PNG SHA-256 `8da0757827c7662a`.

---

### 2. Patagonia Fitz Roy Dawn (`7680 x 4352`, 33.42 MP | Single-Pass `atlas-8k` | `46.70 s` AC)

<p align="center">
  <img src="assets/showcase/apex_02_patagonia_dawn_8k.webp" alt="Patagonia Fitz Roy Dawn rendered live at 7680x4352 (33.42 MP) in 46.70 seconds using Photonic Apex v3.0 Single-Pass Foveal Quad-Atlas" width="100%"/>
</p>

> **Verified v3.0 Telemetry (`seed=6722`, `z_image_turbo_hero` 6B + Realism LoRA, `cinema_35mm`, `46.70 s` warm AC):** Stage 1 `960x544` lock (`10.51 s`) -> Stage 2 Vulkan `RealESRGAN_x4plus` 4x neural base -> **Sparse-Y Monogenic Lift (`2.06 s` CPU, `38.1%` mist/sky blocks skipped)** -> **Submodular $O(1)$ SAT** selected the top 4 native 1:1 `480x480` hotspots (`1.175x` vs rigid lattice, **`98.4%`** tile compute saved) and packed all 4 into **ONE single `1024x1024` Foveal Quad-Atlas GPU pass** with 16 px reflective mirror gutters (zero downscale blur) -> Unpacked and sealed via **Adaptive DEC Hodge-Helmholtz** (**`99.9998%`** curl dissipated, `7.442e-10`, `low_freq_drift = 0.000279`, **`H1_seam = 0.0044`**, `93.07%` integrable energy retained). CPU Critic: **`Q = 0.916`**, Focal Sharpness **`0.935`**, Native 62.2 MB PNG SHA-256 `39912d0551339b7a`.

---

### 3. Icelandic Volcanic Waterfall Cove (`7680 x 4352`, 33.42 MP | Sub-12s `flash-8k` | `11.35 s` AC)

<p align="center">
  <img src="assets/showcase/apex_03_iceland_waterfall_8k.webp" alt="Icelandic Volcanic Waterfall Cove rendered live at 7680x4352 (33.42 MP) in 11.35 seconds using Photonic Apex v3.0 Flash-8K" width="100%"/>
</p>

> **Verified v3.0 Telemetry (`seed=7351`, `flux2_klein_lite` 4B Q4, `cinema_35mm`, `11.35 s` warm AC):** Stage 1 `960x544` 4-step lock (`7.34 s`) -> In-memory `cinema_35mm` optics + `$1/f^\beta` Spectral Governor ($\beta = 2.0451$) -> Direct 8x Lanczos + **Luminance-Only Block-Sparse Monogenic Lift (`2.64 s` CPU, `18.4%` sky/haze blocks skipped)** -> Single-pass in-memory PNG-1 write & SHA-256 (**`3.94 s` total post-GPU** across all `33.42 MP`, **0.0000 seam energy**, **100% tile GPU saved**). CPU Critic: **`Q = 0.980`**, Sharpness **`0.962`**, Focal Sharpness **`1.000`**, Native 42.1 MB PNG SHA-256 `2bcaa0b761971536`.

---

## Reproducible Offline 8K Mathematical Proof (`0.0 MB` VRAM, No Model Downloads)

Anyone can reproduce the full v3.0 Variational Energy Control 8K ablation (`7680 x 4320`, 33.18 MP) offline on **any CPU in ~9 seconds** with zero model weights downloaded:

```bash
papex bench-8k assets/showcase/apex_01_cybernetic_muse_8k.webp \
  --width 7680 --height 4320 --max-focal-tiles 6 --exposure-offset 0.14 \
  --brief --out bench_8k.json --card-svg bench_8k_card.svg
```

Exact verbatim telemetry from [`assets/showcase/apex_8k_bench_receipt.json`](assets/showcase/apex_8k_bench_receipt.json):

```text
photonic-apex bench-8k v3.0 | assets/showcase/apex_01_cybernetic_muse_8k.webp (7680x4320, 33.18 MP)
submodular_sat_foveation: 6/60 floating hotspots | detail_mass=69.18% (1.163x vs grid) | GPU saved: 90.0% (95.45 ms)
hodge_helmholtz_dec: curl=1.945e-05 -> 8.225e-11 (99.9996% dissipated) | energy_retained=95.43% | drift=0.000184 vs raw=0.040917 (222.4x lower)
sparse_y_monogenic: 2333.7 ms (37.1% bokeh blocks skipped) | phase_shift=0.0 px | gibbs=0.0 | beta=2.9261
total_cpu_ms=9039.7 | python_gpu_vram_mb=0.0
sha256: 30969c49c968fc82...
```

<p align="center">
  <img src="assets/showcase/apex_8k_energy_proof_card.svg" alt="Auto-generated Photonic Apex v3.0 Submodular SAT and DEC Hodge-Helmholtz 8K Proof Card" width="100%"/>
</p>

| Controlled Offline Ablation (`+0.14` Exposure + Linear Illumination Tilt Stress, `0.0 MB` VRAM) | Photonic Apex v3.0 | Baseline Comparison | Verified Win |
|---|---:|---:|---|
| **Submodular $O(1)$ SAT Floating Hotspots (`K=6`)** | **`69.18%` mass** (`95.5 ms`) | Rigid 60-tile grid: `59.48%` | **`1.163x`** mass (`90.0%` GPU saved) |
| **DEC Hodge-Helmholtz Low-Freq Drift (Exposure + Tilt)** | **`0.000184`** | Raw RGB Hann: `0.040917` | **`222.4x` lower drift** |
| **2-Form Seam Curl Obstruction ($\|dv\|_2$)** | **`8.225e-11`** (`99.9996%` gone) | Pre-projection: `1.945e-05` | Exact algebraic $d^2 = 0$ lock |
| **Integrable Detail Energy Retained** | **`95.43%`** | Adaptive $\lambda(x,y)$ PCG | Quiet bokeh + crisp focal edges |
| **Sparse-Y Monogenic 33.18 MP Time / Peak RAM** | **`2.33 s`** / **`8.0 MB`** | v2.0 Full-RGB: `6.11 s` / `126.6 MB` | **`2.6x` faster, `15.8x` less RAM** |
| **Phase Shift / Gibbs Overshoot / Smooth Bokeh Delta** | **`0.0 px` / `0.0` / `0.0`** | Light-wrap + $Y$-ratio | Zero halos, zero color fringing |

Verify both committed SHA-256 receipts offline in under 1 second:

```bash
papex verify-receipt assets/showcase/apex_8k_bench_receipt.json --brief
papex verify-receipt assets/showcase/showcase_manifest.json --brief
```

---

## The v3.0 Mathematics + MIT-Style Technical Paper

<p align="center">
  <img src="assets/energy-control-v3-math.svg" alt="Photonic Apex v3.0 Mathematics: Submodular SAT Foveation, DEC Hodge-Helmholtz Projection, and Sparse-Y Monogenic 1/f^beta Control" width="100%"/>
</p>

<p align="center">
  <img src="assets/architecture.svg" alt="Photonic Apex v3.0 Variational Visual Energy Control End-to-End Architecture" width="100%"/>
</p>

Read the complete human-readable `v3.0` mathematical monograph (plain-English intuition boxes before every derivation, unified variational energy functional, empirical falsification of Lloyd $W_2$ centroids, band-gated optical light-wrap law, live `11.35 s` / `46.70 s` / `149.25 s` bare-metal tables, and 17 transparent citations):

- **Typeset MIT-Style PDF (`v3.0.0`):** [`paper/photonic_apex_paper.pdf`](paper/photonic_apex_paper.pdf)
- **Markdown + LaTeX Source:** [`paper/PHOTONIC_APEX_PAPER.md`](paper/PHOTONIC_APEX_PAPER.md)
- **Explicit Claims & Attribution Scope:** [`docs/CLAIMS_AND_SCOPE.md`](docs/CLAIMS_AND_SCOPE.md)

---

## 60-Second Drop-In Quickstart

### 1. Clone and Install (Pure `NumPy` + `Pillow`, Optional `SciPy` PocketFFT)

```bash
git clone https://github.com/jacksonjp0311-gif/photonic-apex.git
cd photonic-apex

# Minimal zero-bloat install (pure NumPy rfft DST-I fallback):
pip install -e .

# Recommended accelerated install (~69 ms multi-core PocketFFT DST-I Hodge solver):
pip install -e ".[fast]"
```

### 2. Run Offline Immediately (`0.0 MB` GPU VRAM, Zero Model Downloads)

```bash
# Audit your machine, GPU backend, binaries, and Zero-Pickle security posture
papex doctor --brief

# Run the v3.0 8K Energy Control benchmark (Submodular SAT + Hodge-Helmholtz + Sparse-Y)
papex bench-8k assets/showcase/apex_01_cybernetic_muse_8k.webp --brief --out bench8k.json --card-svg card8k.svg

# Apply Anisotropic Structure-Tensor SPA-v3 + 35mm cinema optics to any PNG/JPG/WebP
papex refine my_photo.png --optics cinema_35mm --out-img my_photo_apex.png --brief

# Verify any sealed JSON receipt offline against tampering
papex verify-receipt assets/showcase/apex_8k_bench_receipt.json --brief
```

### 3. Generate Live 8K Images Locally (Vulkan / CUDA / Metal / CPU)

```bash
# Install verified native stable-diffusion.cpp runtime + zero-pickle tensor weights
papex install --runtime
papex install --pack flux2_klein_lite
papex install --pack z_image_turbo_hero
papex install --pack neural_upscalers_vulkan

# Sub-12-second 8K (33.4 MP) via Flash-8K (Sparse-Y Monogenic + Zero-Redecode):
papex render "Dramatic volcanic sea cliffs and emerald waterfall in Iceland at golden sunset" \
  --preset flash-8k --aspect 16:9 --optics cinema_35mm --out-img iceland_8k.png --brief

# ~46-second Neural-Refined 6B 8K via Single-Pass Foveal Quad-Atlas + Hodge-Helmholtz:
papex render "Patagonia Fitz Roy granite spires at golden sunrise with valley mist" \
  --preset atlas-8k --aspect 16:9 --optics cinema_35mm --out-img patagonia_8k.png --card-svg patagonia.svg --brief

# Full Studio 8K (Submodular SAT 6 floating hotspots + Adaptive DEC Hodge-Helmholtz):
papex render "Editorial portrait of an elegant futuristic woman in a twilight glass lounge, Leica 85mm" \
  --preset 8k --aspect 16:9 --optics cinema_35mm --out-img portrait_8k.png --card-svg portrait.svg --brief

# Or launch the standalone CSRF-protected Web Studio at http://127.0.0.1:8799
papex serve --port 8799
```

---

## Python Library API (Drop Into Any Existing Engine)

```python
import numpy as np
from photonic_apex import (
    compute_submodular_sat_foveation,
    solve_hodge_helmholtz_tile,
    monogenic_sparse_y_lift_8k,
    measure_spectral_energy_law,
)

# 1. Measure native 1/f^beta optical energy slope
spec = measure_spectral_energy_law(rgb_1k_f32)

# 2. Lift 33.4 MP in 1-channel Luminance Y on active 128x128 blocks (~2 s CPU, 0 MB VRAM)
lifted_u8, mono_meta = monogenic_sparse_y_lift_8k(upscaled_8k_u8, strength=spec["recommended_riesz_strength"])

# 3. Lock K floating hotspots via Submodular O(1) SAT (~18-95 ms, Nemhauser-Wolsey optimal)
sat = compute_submodular_sat_foveation(lifted_f32, max_focal_windows=6, window_size=1024)

# 4. Fuse any refined neural tile with zero 2-form curl (d^2 = 0) & adaptive bokeh lock
fused_tile, hodge_info = solve_hodge_helmholtz_tile(base_patch, neural_patch, adaptive=True, pcg_iters=2)
print(hodge_info["curl_dissipated_pct"], hodge_info["integrable_energy_retained_pct"])
```

---

## Complete CLI Command Reference (`papex` / `photonic-apex`)

| Command | Python VRAM | What It Does |
|---|---:|---|
| `papex doctor [--brief]` | `0.0 MB` | Audits native binaries, GPU backend, installed packs, and Zero-Pickle security |
| `papex models [--brief]` | `0.0 MB` | Lists all zero-pickle `.safetensors` / `.gguf` packs and install status |
| `papex install --runtime \| --pack <id>` | `0.0 MB` | Downloads SHA-256-verified native `sd.cpp` binaries or zero-pickle model packs |
| `papex render "<prompt>" --preset 1k\|2k\|4k\|8k\|atlas-8k\|turbo-8k\|flash-8k` | `0.0 MB`* | Live local 1K to 33.4 MP 8K synthesis via isolated `sd-server` with auto-shutdown |
| `papex bench-8k <image> [options]` | `0.0 MB` | Offline v3.0 8K Submodular SAT + Adaptive Hodge-Helmholtz + Sparse-Y proof & SVG card |
| `papex bench-4k <image> [options]` | `0.0 MB` | Offline 4K Sparse Salience + Burt-Adelson Bandpass vs. Raw Hann + SPA-v3 proof |
| `papex refine <image> [options]` | `0.0 MB` | Offline SPA-v2 + Anisotropic Structure-Tensor SPA-v3 + Cinema/Anamorphic optics |
| `papex serve [--host 127.0.0.1 --port 8799]` | `0.0 MB`* | Launches standalone CSRF-protected Futurist Computation Web Studio UI |
| `papex verify-receipt <receipt.json>` | `0.0 MB` | Verifies canonical SHA-256 receipt integrity offline (`0` valid, `1` tampered) |

*\*Python stays strictly at `0.0 MB` GPU VRAM; native C++ `sd-server` holds GPU memory only during active neural synthesis and releases it automatically on exit unless `--keep-warm` is passed.*

---

## Repository Directory Structure

```text
photonic-apex/
├── assets/
│   ├── banner.svg                                  # v3.0 Variational Energy Control hero graphic
│   ├── architecture.svg                            # 4-stage v3.0 pipeline diagram
│   ├── energy-control-v3-math.svg                  # Submodular SAT + Hodge-Helmholtz + Sparse-Y visual
│   └── showcase/
│       ├── apex_01_cybernetic_muse_8k.webp         # Live Studio 8K Hero (33.42 MP, 149.25 s)
│       ├── apex_01_cybernetic_muse_zoom_loupe.webp # Unscaled 1:1 native 8K zoom loupe
│       ├── apex_02_patagonia_dawn_8k.webp          # Live Single-Pass Quad-Atlas 8K (33.42 MP, 46.70 s)
│       ├── apex_03_iceland_waterfall_8k.webp       # Live Sub-12s Flash-8K (33.42 MP, 11.35 s)
│       ├── apex_8k_bench_receipt.json              # Sealed offline v3.0 bench-8k SHA-256 receipt
│       ├── apex_8k_energy_proof_card.svg           # Auto-generated Submodular SAT + Hodge proof card
│       └── showcase_manifest.json                  # Sealed bare-metal showcase provenance manifest
├── docs/
│   └── CLAIMS_AND_SCOPE.md                         # Mathematical attribution & strict non-claims
├── paper/
│   ├── PHOTONIC_APEX_PAPER.md                      # v3.0 MIT-style technical monograph source
│   └── photonic_apex_paper.pdf                     # Typeset v3.0 PDF paper
├── skills/
│   └── photonic-apex/SKILL.md                      # Drop-in AI agent skill manifest
├── src/photonic_apex/
│   ├── energy_control.py                           # v3.0 Core: Submodular SAT, Hodge-Helmholtz PCG, Sparse-Y, Quad-Atlas, 1/f^beta
│   ├── apex_8k.py                                  # 8K orchestrator & streaming Energy Control runners
│   ├── canvasdrift.py                              # Sparse 4K salience, Burt-Adelson bandpass & H^1 seam audit
│   ├── optics.py                                   # Anisotropic Structure-Tensor SPA-v3 + physical film optics
│   ├── pipeline.py                                 # Unified zero-redecode 1K/2K/4K/8K/Edit/Video engine
│   ├── arbiter.py                                  # Dual-Hot silent sd-server GPU lease arbiter
│   ├── cli.py                                      # Human & AI agent CLI (`papex` / `photonic-apex`)
│   ├── receipts.py                                 # Canonical SHA-256 sealing & Futurist SVG proof cards
│   ├── security.py                                 # Zero-Pickle weight law, path jailing & Win32 Job Object
│   ├── visual_critic.py                            # 0-MB-VRAM 2D FFT sharpness, Sheaf H^1 & Nyquist auditor
│   ├── feynman_kac.py                              # Training-free Feynman-Kac SMC particle steering
│   ├── router.py / models.py / visual_bandit.py / http_api.py / web/
└── tests/                                          # 27 pure-CPU verification tests (0.0 MB VRAM)
```

---

## Security & Hygiene Guarantees

- **Zero-Pickle Weight Law (`security.py`):** Hard-enforces `.safetensors`, `.gguf`, and `.onnx` tensor formats only; unconditionally rejects `.ckpt`, `.pt`, `.pth`, `.pkl`, and `.bin`.
- **Zero PyTorch / Zero Remote Code Execution:** Pure `NumPy` + `Pillow` (optional `SciPy`) with zero `pickle.load`, `torch.load`, `eval()`, `exec()`, or `shell=True`.
- **Path Jailing & CSRF Protection:** Strict canonical path resolution inside media roots, isolated localhost server binding with per-session CSRF tokens, and Win32 `KILL_ON_JOB_CLOSE` Job Objects so child workers never orphan.
- **27 Pure-CPU Automated Tests:** Run `pytest -q` offline on any machine in ~15 seconds (`0.0 MB` GPU VRAM), including optical light-wrap and grain-robust block-sparsity regression guards.

## License

MIT License. See [LICENSE](LICENSE). Originated from the Photonic Studio engine of [SymbioteOS](https://github.com/jacksonjp0311-gif/symbioteos).
